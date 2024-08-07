use crate::kv_cache::IncrementalKvCache;
use pp_types::{ErrorCode, PrefixPilotError, Result};
use serde::{Deserialize, Serialize};

/// Symmetric per-token Int8 slab storing quantized K/V activations alongside per-position
/// float32 scale factors (`scale = max_abs / 127.0`), reducing KV RAM ~3.7x.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantizedKvLayerSlab {
    pub d_model: usize,
    pub max_seq_len: usize,
    pub seq_len: usize,
    pub k_q: Vec<i8>,
    pub v_q: Vec<i8>,
    pub k_scales: Vec<f32>,
    pub v_scales: Vec<f32>,
}

/// Fidelity and memory-savings audit comparing quantized Int8 KV cache vs f32 reference.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KvQuantizationReport {
    pub tokens_cached: usize,
    pub f32_bytes: usize,
    pub int8_bytes: usize,
    pub compression_ratio: f64,
    pub mean_k_cosine_sim: f64,
    pub mean_v_cosine_sim: f64,
}

impl QuantizedKvLayerSlab {
    pub fn new(d_model: usize, max_seq_len: usize) -> Self {
        Self {
            d_model,
            max_seq_len,
            seq_len: 0,
            k_q: Vec::with_capacity(max_seq_len * d_model),
            v_q: Vec::with_capacity(max_seq_len * d_model),
            k_scales: Vec::with_capacity(max_seq_len),
            v_scales: Vec::with_capacity(max_seq_len),
        }
    }

    pub fn push_f32(&mut self, k_row: &[f32], v_row: &[f32]) -> Result<()> {
        if self.seq_len >= self.max_seq_len {
            return Err(PrefixPilotError::new(
                ErrorCode::ResourceLimitExceeded,
                "QuantizedKvLayerSlab capacity exceeded",
            ));
        }
        if k_row.len() != self.d_model || v_row.len() != self.d_model {
            return Err(PrefixPilotError::new(
                ErrorCode::ConfigInvalid,
                "Quantized KV row dimension mismatch",
            ));
        }
        let (kq, ks) = quantize_row_i8(k_row);
        let (vq, vs) = quantize_row_i8(v_row);
        self.k_q.extend_from_slice(&kq);
        self.v_q.extend_from_slice(&vq);
        self.k_scales.push(ks);
        self.v_scales.push(vs);
        self.seq_len += 1;
        Ok(())
    }

    pub fn dequantize_key(&self, pos: usize) -> Result<Vec<f32>> {
        if pos >= self.seq_len {
            return Err(PrefixPilotError::new(
                ErrorCode::InvalidOffset,
                "Quantized KV key position out of bounds",
            ));
        }
        let start = pos * self.d_model;
        let s = self.k_scales[pos];
        Ok(self.k_q[start..start + self.d_model]
            .iter()
            .map(|&q| (q as f32) * s)
            .collect())
    }

    pub fn dequantize_value(&self, pos: usize) -> Result<Vec<f32>> {
        if pos >= self.seq_len {
            return Err(PrefixPilotError::new(
                ErrorCode::InvalidOffset,
                "Quantized KV value position out of bounds",
            ));
        }
        let start = pos * self.d_model;
        let s = self.v_scales[pos];
        Ok(self.v_q[start..start + self.d_model]
            .iter()
            .map(|&q| (q as f32) * s)
            .collect())
    }

    pub fn memory_bytes(&self) -> usize {
        self.k_q.len() + self.v_q.len() + (self.k_scales.len() + self.v_scales.len()) * 4
    }
}

/// Multi-layer Int8 KV cache mirrored from an `IncrementalKvCache` for low-memory deployment
/// and quantized reconstruction verification.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantizedKvCache {
    pub layers: Vec<QuantizedKvLayerSlab>,
    pub cached_tokens: Vec<usize>,
}

impl QuantizedKvCache {
    pub fn from_f32_cache(src: &IncrementalKvCache) -> Result<(Self, KvQuantizationReport)> {
        let mut layers = Vec::with_capacity(src.layers.len());
        let mut int8_bytes = 0usize;
        let mut k_cos_sum = 0.0_f64;
        let mut v_cos_sum = 0.0_f64;
        let mut pos_cnt = 0usize;

        let mut f32_active_bytes = 0usize;
        for layer in &src.layers {
            let mut slab = QuantizedKvLayerSlab::new(layer.d_model, src.max_seq_len);
            for pos in 0..layer.len {
                let k_orig = layer.key_at(pos);
                let v_orig = layer.value_at(pos);
                slab.push_f32(k_orig, v_orig)?;
                let k_rec = slab.dequantize_key(pos)?;
                let v_rec = slab.dequantize_value(pos)?;
                k_cos_sum += cosine_sim(k_orig, &k_rec);
                v_cos_sum += cosine_sim(v_orig, &v_rec);
                pos_cnt += 1;
            }
            f32_active_bytes += layer.len * layer.d_model * 2 * std::mem::size_of::<f32>();
            int8_bytes += slab.memory_bytes();
            layers.push(slab);
        }

        let f32_bytes = f32_active_bytes.max(src.stats.allocated_bytes.min(f32_active_bytes));
        let report = KvQuantizationReport {
            tokens_cached: src.cached_tokens.len(),
            f32_bytes,
            int8_bytes,
            compression_ratio: f32_bytes as f64 / int8_bytes.max(1) as f64,
            mean_k_cosine_sim: if pos_cnt == 0 { 1.0 } else { k_cos_sum / pos_cnt as f64 },
            mean_v_cosine_sim: if pos_cnt == 0 { 1.0 } else { v_cos_sum / pos_cnt as f64 },
        };

        Ok((
            Self {
                layers,
                cached_tokens: src.cached_tokens.clone(),
            },
            report,
        ))
    }
}

fn quantize_row_i8(row: &[f32]) -> (Vec<i8>, f32) {
    let max_abs = row.iter().fold(0.0_f32, |m, &x| m.max(x.abs()));
    if max_abs < 1e-8 {
        return (vec![0i8; row.len()], 1e-8);
    }
    let scale = max_abs / 127.0_f32;
    let inv = 1.0_f32 / scale;
    let q = row
        .iter()
        .map(|&x| (x * inv).round().clamp(-127.0, 127.0) as i8)
        .collect();
    (q, scale)
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom < 1e-12 {
        1.0
    } else {
        (dot / denom).clamp(-1.0, 1.0)
    }
}
