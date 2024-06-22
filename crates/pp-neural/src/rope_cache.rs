use crate::tensor::softmax_inplace;
use pp_types::{ErrorCode, PrefixPilotError, Result};
use serde::{Deserialize, Serialize};

/// Scaling policy for extrapolating Rotary Position Embeddings beyond training context length.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum RopeScalingPolicy {
    None,
    Linear { factor: f32 },
    NtkAware { alpha: f32 },
    Yarn { scale: f32, beta_fast: f32, beta_slow: f32 },
}

/// Configuration for precomputing cached sin/cos rotary tables across heads and positions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RopeTableConfig {
    pub head_dim: usize,
    pub max_seq_len: usize,
    pub base_theta: f32,
    pub scaling: RopeScalingPolicy,
}

impl Default for RopeTableConfig {
    fn default() -> Self {
        Self {
            head_dim: 16,
            max_seq_len: 256,
            base_theta: 10_000.0,
            scaling: RopeScalingPolicy::None,
        }
    }
}

/// Precomputed sin/cos lookup table and head-wise rotary transformation kernels.
///
/// Precomputing trigonometric pairs eliminates repeated `cosf`/`sinf` calls along the
/// autoregressive decoding hot path while preserving bitwise-reversible inverse rotation
/// for analytical backpropagation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RopeLookupTable {
    pub config: RopeTableConfig,
    pub half_dim: usize,
    /// Flattened `[max_seq_len, half_dim]` cosine cache.
    pub cos_table: Vec<f32>,
    /// Flattened `[max_seq_len, half_dim]` sine cache.
    pub sin_table: Vec<f32>,
    /// Frequency exponents `inv_freq[k]` for diagnostics.
    pub inv_freq: Vec<f32>,
    /// MScale gain applied to rotated Q/K vectors when YaRN scaling is active.
    pub attention_mscale: f32,
}

impl RopeLookupTable {
    pub fn build(config: RopeTableConfig) -> Result<Self> {
        if config.head_dim == 0 || config.head_dim % 2 != 0 {
            return Err(PrefixPilotError::new(
                ErrorCode::ConfigInvalid,
                "RoPE head_dim must be non-zero and even",
            ));
        }
        if config.max_seq_len == 0 {
            return Err(PrefixPilotError::new(
                ErrorCode::ConfigInvalid,
                "RoPE max_seq_len must be > 0",
            ));
        }

        let half_dim = config.head_dim / 2;
        let effective_base = match config.scaling {
            RopeScalingPolicy::NtkAware { alpha } => {
                let exp = config.head_dim as f32 / (config.head_dim.saturating_sub(2).max(1)) as f32;
                config.base_theta * alpha.max(1.0).powf(exp)
            }
            _ => config.base_theta,
        };

        let mut inv_freq = Vec::with_capacity(half_dim);
        for pair in 0..half_dim {
            let exponent = (2 * pair) as f32 / config.head_dim as f32;
            let mut freq = 1.0_f32 / effective_base.powf(exponent);
            if let RopeScalingPolicy::Linear { factor } = config.scaling {
                freq /= factor.max(1.0);
            } else if let RopeScalingPolicy::Yarn {
                scale,
                beta_fast,
                beta_slow,
            } = config.scaling
            {
                let low = (config.head_dim as f32 * (config.max_seq_len as f32 / (beta_fast * 2.0 * std::f32::consts::PI)).ln())
                    / (2.0 * (config.base_theta).ln());
                let high = (config.head_dim as f32 * (config.max_seq_len as f32 / (beta_slow * 2.0 * std::f32::consts::PI)).ln())
                    / (2.0 * (config.base_theta).ln());
                let span = (high - low).max(1e-3);
                let ramp = ((pair as f32 - low) / span).clamp(0.0, 1.0);
                let interp_freq = (1.0 - ramp) * (freq / scale.max(1.0)) + ramp * freq;
                freq = interp_freq;
            }
            inv_freq.push(freq);
        }

        let attention_mscale = match config.scaling {
            RopeScalingPolicy::Yarn { scale, .. } if scale > 1.0 => 0.1 * scale.ln() + 1.0,
            _ => 1.0,
        };

        let mut cos_table = Vec::with_capacity(config.max_seq_len * half_dim);
        let mut sin_table = Vec::with_capacity(config.max_seq_len * half_dim);
        for pos in 0..config.max_seq_len {
            let p = pos as f32;
            for &freq in &inv_freq {
                let angle = p * freq;
                cos_table.push(angle.cos() * attention_mscale);
                sin_table.push(angle.sin() * attention_mscale);
            }
        }

        Ok(Self {
            config,
            half_dim,
            cos_table,
            sin_table,
            inv_freq,
            attention_mscale,
        })
    }

    pub fn cos_row(&self, pos: usize) -> Result<&[f32]> {
        if pos >= self.config.max_seq_len {
            return Err(PrefixPilotError::new(
                ErrorCode::ConfigInvalid,
                format!("RoPE position {} exceeds table max_seq_len {}", pos, self.config.max_seq_len),
            ));
        }
        let start = pos * self.half_dim;
        Ok(&self.cos_table[start..start + self.half_dim])
    }

    pub fn sin_row(&self, pos: usize) -> Result<&[f32]> {
        if pos >= self.config.max_seq_len {
            return Err(PrefixPilotError::new(
                ErrorCode::ConfigInvalid,
                format!("RoPE position {} exceeds table max_seq_len {}", pos, self.config.max_seq_len),
            ));
        }
        let start = pos * self.half_dim;
        Ok(&self.sin_table[start..start + self.half_dim])
    }

    /// Applies interleaved pairwise rotation `[2k, 2k+1]` to a single head vector at `pos`.
    pub fn rotate_interleaved_head(&self, head_vec: &mut [f32], pos: usize) -> Result<()> {
        if head_vec.len() != self.config.head_dim {
            return Err(PrefixPilotError::new(
                ErrorCode::ConfigInvalid,
                format!("Expected head_dim {}, got {}", self.config.head_dim, head_vec.len()),
            ));
        }
        let cos = self.cos_row(pos)?;
        let sin = self.sin_row(pos)?;
        for k in 0..self.half_dim {
            let x0 = head_vec[2 * k];
            let x1 = head_vec[2 * k + 1];
            head_vec[2 * k] = x0 * cos[k] - x1 * sin[k];
            head_vec[2 * k + 1] = x0 * sin[k] + x1 * cos[k];
        }
        Ok(())
    }

    /// Exact transpose Jacobian of `rotate_interleaved_head` for backprop.
    pub fn rotate_interleaved_head_backward(&self, d_head_vec: &mut [f32], pos: usize) -> Result<()> {
        if d_head_vec.len() != self.config.head_dim {
            return Err(PrefixPilotError::new(
                ErrorCode::ConfigInvalid,
                format!("Expected head_dim {}, got {}", self.config.head_dim, d_head_vec.len()),
            ));
        }
        let cos = self.cos_row(pos)?;
        let sin = self.sin_row(pos)?;
        for k in 0..self.half_dim {
            let g0 = d_head_vec[2 * k];
            let g1 = d_head_vec[2 * k + 1];
            d_head_vec[2 * k] = g0 * cos[k] + g1 * sin[k];
            d_head_vec[2 * k + 1] = -g0 * sin[k] + g1 * cos[k];
        }
        Ok(())
    }

    /// Applies half-split rotary rotation `(x[k], x[k + half_dim])` used in GPT-NeoX / Llama layouts.
    pub fn rotate_half_split_head(&self, head_vec: &mut [f32], pos: usize) -> Result<()> {
        if head_vec.len() != self.config.head_dim {
            return Err(PrefixPilotError::new(
                ErrorCode::ConfigInvalid,
                "Head dimension mismatch in half-split RoPE",
            ));
        }
        let cos = self.cos_row(pos)?;
        let sin = self.sin_row(pos)?;
        for k in 0..self.half_dim {
            let x0 = head_vec[k];
            let x1 = head_vec[k + self.half_dim];
            head_vec[k] = x0 * cos[k] - x1 * sin[k];
            head_vec[k + self.half_dim] = x0 * sin[k] + x1 * cos[k];
        }
        Ok(())
    }

    /// Exact transpose Jacobian of `rotate_half_split_head`.
    pub fn rotate_half_split_head_backward(&self, d_head_vec: &mut [f32], pos: usize) -> Result<()> {
        if d_head_vec.len() != self.config.head_dim {
            return Err(PrefixPilotError::new(
                ErrorCode::ConfigInvalid,
                "Head dimension mismatch in half-split RoPE backward",
            ));
        }
        let cos = self.cos_row(pos)?;
        let sin = self.sin_row(pos)?;
        for k in 0..self.half_dim {
            let g0 = d_head_vec[k];
            let g1 = d_head_vec[k + self.half_dim];
            d_head_vec[k] = g0 * cos[k] + g1 * sin[k];
            d_head_vec[k + self.half_dim] = -g0 * sin[k] + g1 * cos[k];
        }
        Ok(())
    }

    /// Rotates all heads in a packed `[n_heads * head_dim]` model vector in place.
    pub fn rotate_all_heads_interleaved(
        &self,
        model_vec: &mut [f32],
        n_heads: usize,
        pos: usize,
    ) -> Result<()> {
        if model_vec.len() != n_heads * self.config.head_dim {
            return Err(PrefixPilotError::new(
                ErrorCode::ConfigInvalid,
                "Model vector length does not equal n_heads * head_dim",
            ));
        }
        for h in 0..n_heads {
            let start = h * self.config.head_dim;
            self.rotate_interleaved_head(&mut model_vec[start..start + self.config.head_dim], pos)?;
        }
        Ok(())
    }
}

/// Multi-head KV cache arranged head-first (`[n_heads, max_seq_len, head_dim]`) so
/// attention inner loops over a single head read strictly contiguous memory without stride jumps.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HeadContiguousKvLayer {
    pub n_heads: usize,
    pub head_dim: usize,
    pub max_seq_len: usize,
    pub seq_len: usize,
    pub keys: Vec<f32>,
    pub values: Vec<f32>,
}

impl HeadContiguousKvLayer {
    pub fn new(n_heads: usize, head_dim: usize, max_seq_len: usize) -> Self {
        let cap = n_heads * max_seq_len * head_dim;
        Self {
            n_heads,
            head_dim,
            max_seq_len,
            seq_len: 0,
            keys: vec![0.0; cap],
            values: vec![0.0; cap],
        }
    }

    pub fn d_model(&self) -> usize {
        self.n_heads * self.head_dim
    }

    pub fn truncate(&mut self, new_len: usize) {
        self.seq_len = new_len.min(self.seq_len);
    }

    /// Appends one interleaved `[n_heads * head_dim]` K/V pair into contiguous per-head slabs.
    pub fn push_token(&mut self, k_interleaved: &[f32], v_interleaved: &[f32]) -> Result<()> {
        if self.seq_len >= self.max_seq_len {
            return Err(PrefixPilotError::new(
                ErrorCode::ConfigInvalid,
                "HeadContiguousKvLayer capacity exceeded",
            ));
        }
        if k_interleaved.len() != self.d_model() || v_interleaved.len() != self.d_model() {
            return Err(PrefixPilotError::new(
                ErrorCode::ConfigInvalid,
                "KV vector dimension mismatch",
            ));
        }
        let pos = self.seq_len;
        for h in 0..self.n_heads {
            let src_start = h * self.head_dim;
            let dst_start = (h * self.max_seq_len + pos) * self.head_dim;
            self.keys[dst_start..dst_start + self.head_dim]
                .copy_from_slice(&k_interleaved[src_start..src_start + self.head_dim]);
            self.values[dst_start..dst_start + self.head_dim]
                .copy_from_slice(&v_interleaved[src_start..src_start + self.head_dim]);
        }
        self.seq_len += 1;
        Ok(())
    }

    /// Computes causal multi-head scaled dot-product attention for query vector `q`
    /// at step `seq_len - 1` (covering positions `0..self.seq_len`), writing output into `out`.
    pub fn attend_last_query(&self, q_interleaved: &[f32], out_interleaved: &mut [f32]) -> Result<()> {
        if self.seq_len == 0 {
            return Err(PrefixPilotError::new(
                ErrorCode::ConfigInvalid,
                "Cannot attend over empty HeadContiguousKvLayer",
            ));
        }
        if q_interleaved.len() != self.d_model() || out_interleaved.len() != self.d_model() {
            return Err(PrefixPilotError::new(
                ErrorCode::ConfigInvalid,
                "Query/output vector dimension mismatch",
            ));
        }
        let scale = 1.0_f32 / (self.head_dim as f32).sqrt();
        let mut scores = vec![0.0_f32; self.seq_len];

        for h in 0..self.n_heads {
            let q_slice = &q_interleaved[h * self.head_dim..(h + 1) * self.head_dim];
            let head_base = h * self.max_seq_len * self.head_dim;
            for t in 0..self.seq_len {
                let k_slice = &self.keys[head_base + t * self.head_dim..head_base + (t + 1) * self.head_dim];
                let mut dot = 0.0_f32;
                for i in 0..self.head_dim {
                    dot += q_slice[i] * k_slice[i];
                }
                scores[t] = dot * scale;
            }
            softmax_inplace(&mut scores);

            let out_slice = &mut out_interleaved[h * self.head_dim..(h + 1) * self.head_dim];
            out_slice.fill(0.0);
            for t in 0..self.seq_len {
                let w = scores[t];
                if w < 1e-7 {
                    continue;
                }
                let v_slice =
                    &self.values[head_base + t * self.head_dim..head_base + (t + 1) * self.head_dim];
                for i in 0..self.head_dim {
                    out_slice[i] += w * v_slice[i];
                }
            }
        }
        Ok(())
    }

    pub fn memory_bytes(&self) -> usize {
        (self.keys.len() + self.values.len()) * std::mem::size_of::<f32>()
    }
}

/// T5 / ALiBi-style log-bucket relative position bias table for diagnostic probing.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RelativePositionBuckets {
    pub num_buckets: usize,
    pub max_distance: usize,
    pub slopes: Vec<f32>,
}

impl RelativePositionBuckets {
    pub fn alibi_default(n_heads: usize) -> Self {
        let mut slopes = Vec::with_capacity(n_heads);
        let ratio = 2.0_f32.powf(-8.0 / (n_heads.max(1) as f32));
        let mut cur = ratio;
        for _ in 0..n_heads {
            slopes.push(cur);
            cur *= ratio;
        }
        Self {
            num_buckets: 32,
            max_distance: 128,
            slopes,
        }
    }

    pub fn alibi_bias(&self, head: usize, query_pos: usize, key_pos: usize) -> f32 {
        if key_pos > query_pos {
            return f32::NEG_INFINITY;
        }
        let slope = *self.slopes.get(head).unwrap_or(&0.0);
        let dist = (query_pos - key_pos) as f32;
        -slope * dist
    }

    pub fn bucket_index(&self, distance: usize) -> usize {
        let half = self.num_buckets / 2;
        if distance < half {
            return distance;
        }
        let max_exact = half.max(1);
        let ratio = (distance as f32 / max_exact as f32).ln()
            / ((self.max_distance.max(max_exact + 1) as f32 / max_exact as f32).ln());
        let scaled = max_exact + (ratio * (self.num_buckets - max_exact) as f32) as usize;
        scaled.min(self.num_buckets.saturating_sub(1))
    }
}
