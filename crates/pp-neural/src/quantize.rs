use crate::tensor::Matrix;
use crate::transformer::FluencyTransformer;
use serde::{Deserialize, Serialize};

/// Symmetric per-row `i8` quantized matrix (`scale = max(|row|) / 127.0`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuantizedMatrix {
    pub rows: usize,
    pub cols: usize,
    pub scales: Vec<f32>,
    pub data: Vec<i8>,
}

impl QuantizedMatrix {
    pub fn from_f32(mat: &Matrix) -> Self {
        let mut scales = Vec::with_capacity(mat.rows);
        let mut data = Vec::with_capacity(mat.rows * mat.cols);
        for r in 0..mat.rows {
            let row = mat.row(r);
            let max_abs = row.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
            let scale = if max_abs < 1e-8 { 1.0 } else { max_abs / 127.0 };
            scales.push(scale);
            let inv = 1.0 / scale;
            for &v in row {
                let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
                data.push(q);
            }
        }
        Self {
            rows: mat.rows,
            cols: mat.cols,
            scales,
            data,
        }
    }

    pub fn dequantize(&self) -> Matrix {
        let mut out = Matrix::zeros(self.rows, self.cols);
        for r in 0..self.rows {
            let s = self.scales[r];
            let src = &self.data[r * self.cols..(r + 1) * self.cols];
            let dst = out.row_mut(r);
            for c in 0..self.cols {
                dst[c] = (src[c] as f32) * s;
            }
        }
        out
    }

    /// Computes `y = x * Q^T` directly from `i8` weights + per-row scales.
    pub fn matvec_row_dot(&self, x: &[f32]) -> Vec<f32> {
        debug_assert_eq!(x.len(), self.cols);
        let mut out = Vec::with_capacity(self.rows);
        for r in 0..self.rows {
            let s = self.scales[r];
            let row = &self.data[r * self.cols..(r + 1) * self.cols];
            let mut acc = 0.0_f32;
            for c in 0..self.cols {
                acc += x[c] * (row[c] as f32);
            }
            out.push(acc * s);
        }
        out
    }

    pub fn byte_size(&self) -> usize {
        self.data.len() + self.scales.len() * std::mem::size_of::<f32>()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuantizationAudit {
    pub f32_weight_bytes: usize,
    pub int8_weight_bytes: usize,
    pub compression_ratio: f64,
    pub mean_sq_error: f64,
    pub signal_to_noise_db: f64,
    pub cosine_similarity: f64,
}

/// Audits `i8` quantization fidelity on a `FluencyTransformer`'s embedding and
/// projection matrices (`wte`, `wq`, `wk`, `wv`, `wo`, `w_up`, `w_down`).
pub fn audit_transformer_quantization(model: &FluencyTransformer) -> QuantizationAudit {
    let mut matrices: Vec<&Matrix> = vec![&model.wte.val];
    for l in &model.layers {
        matrices.push(&l.wq.val);
        matrices.push(&l.wk.val);
        matrices.push(&l.wv.val);
        matrices.push(&l.wo.val);
        matrices.push(&l.w_up.val);
        matrices.push(&l.w_down.val);
    }

    let mut f32_bytes = 0usize;
    let mut int8_bytes = 0usize;
    let mut signal_sq = 0.0_f64;
    let mut err_sq = 0.0_f64;
    let mut dot = 0.0_f64;
    let mut dq_sq = 0.0_f64;
    let mut total_elems = 0usize;

    for m in matrices {
        f32_bytes += m.data.len() * std::mem::size_of::<f32>();
        let q = QuantizedMatrix::from_f32(m);
        int8_bytes += q.byte_size();
        let dq = q.dequantize();
        for (&orig, &rec) in m.data.iter().zip(dq.data.iter()) {
            let o = orig as f64;
            let r = rec as f64;
            let diff = o - r;
            signal_sq += o * o;
            err_sq += diff * diff;
            dot += o * r;
            dq_sq += r * r;
            total_elems += 1;
        }
    }

    let mse = err_sq / (total_elems.max(1) as f64);
    let snr_db = 10.0 * (signal_sq / err_sq.max(1e-12)).log10();
    let cos = dot / ((signal_sq.sqrt() * dq_sq.sqrt()).max(1e-12));

    QuantizationAudit {
        f32_weight_bytes: f32_bytes,
        int8_weight_bytes: int8_bytes,
        compression_ratio: f32_bytes as f64 / (int8_bytes.max(1) as f64),
        mean_sq_error: mse,
        signal_to_noise_db: snr_db,
        cosine_similarity: cos,
    }
}
