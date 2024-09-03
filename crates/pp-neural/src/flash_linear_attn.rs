use crate::tensor::{matmul_a_bt_into, Matrix, ParamState};
use pp_types::{ErrorCode, PrefixPilotError, Result};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

/// Summary comparing exact causal cumulative linear-attention pass against recurrent step pass.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LinearAttentionAudit {
    pub seq_len: usize,
    pub d_model: usize,
    pub max_step_vs_parallel_diff: f32,
    pub recurrent_state_bytes: usize,
}

#[inline]
pub fn elu_plus_one(x: f32) -> f32 {
    if x >= 0.0 {
        x + 1.0
    } else {
        x.exp()
    }
}

/// Causal Linear Transformer Attention (`phi(q) (sum_{j<=i} phi(k_j)^T v_j) / (phi(q) sum_{j<=i} phi(k_j)^T)`),
/// maintaining fixed `O(d^2)` recurrent matrix state (`S`, `Z`) instead of growing `O(T * d)` KV history.
#[derive(Debug, Clone)]
pub struct CausalLinearAttention {
    pub d_model: usize,
    pub w_q: ParamState,
    pub w_k: ParamState,
    pub w_v: ParamState,
    pub w_o: ParamState,
}

impl CausalLinearAttention {
    pub fn from_random_init(d_model: usize, seed: u64) -> Self {
        let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0x4C49_4E41);
        let scale = (1.0 / (d_model.max(1) as f32)).sqrt();
        Self {
            d_model,
            w_q: ParamState::new(Matrix::rand_normal_scaled(d_model, d_model, scale, &mut rng)),
            w_k: ParamState::new(Matrix::rand_normal_scaled(d_model, d_model, scale, &mut rng)),
            w_v: ParamState::new(Matrix::rand_normal_scaled(d_model, d_model, scale, &mut rng)),
            w_o: ParamState::new(Matrix::rand_normal_scaled(d_model, d_model, scale, &mut rng)),
        }
    }

    pub fn recurrent_state_bytes(&self) -> usize {
        (self.d_model * self.d_model + self.d_model) * std::mem::size_of::<f32>()
    }

    /// Runs causal cumulative linear attention over input matrix `x [seq x d_model]`,
    /// returning output `[seq x d_model]`.
    pub fn forward_sequence(&self, x: &Matrix) -> Result<Matrix> {
        if x.cols != self.d_model {
            return Err(PrefixPilotError::new(
                ErrorCode::ConfigInvalid,
                "CausalLinearAttention input dimension mismatch",
            ));
        }
        let seq = x.rows;
        let d = self.d_model;
        let mut q = Matrix::zeros(seq, d);
        let mut k = Matrix::zeros(seq, d);
        let mut v = Matrix::zeros(seq, d);
        matmul_a_bt_into(x, &self.w_q.val, &mut q);
        matmul_a_bt_into(x, &self.w_k.val, &mut k);
        matmul_a_bt_into(x, &self.w_v.val, &mut v);

        // Recurrent KV outer-product accumulator S [d x d] and normalizer Z [d]
        let mut state_s = vec![0.0_f32; d * d];
        let mut state_z = vec![0.0_f32; d];
        let mut att_out = Matrix::zeros(seq, d);

        for t in 0..seq {
            let q_row = q.row(t);
            let k_row = k.row(t);
            let v_row = v.row(t);

            for i in 0..d {
                let phi_k = elu_plus_one(k_row[i]);
                state_z[i] += phi_k;
                let s_row = &mut state_s[i * d..(i + 1) * d];
                for j in 0..d {
                    s_row[j] += phi_k * v_row[j];
                }
            }

            let mut denom = 1e-6_f32;
            let out_row = att_out.row_mut(t);
            for i in 0..d {
                let phi_q = elu_plus_one(q_row[i]);
                denom += phi_q * state_z[i];
                let s_row = &state_s[i * d..(i + 1) * d];
                for j in 0..d {
                    out_row[j] += phi_q * s_row[j];
                }
            }
            for j in 0..d {
                out_row[j] /= denom;
            }
        }

        let mut projected = Matrix::zeros(seq, d);
        matmul_a_bt_into(&att_out, &self.w_o.val, &mut projected);
        Ok(projected)
    }

    /// Single-token O(d^2) recurrent update matching `forward_sequence` row-by-row.
    pub fn step_recurrent(
        &self,
        x_t: &[f32],
        state_s: &mut [f32],
        state_z: &mut [f32],
    ) -> Result<Vec<f32>> {
        let d = self.d_model;
        if x_t.len() != d || state_s.len() != d * d || state_z.len() != d {
            return Err(PrefixPilotError::new(
                ErrorCode::ConfigInvalid,
                "LinearAttention recurrent state dimension mismatch",
            ));
        }

        let q = matvec(&self.w_q.val, x_t);
        let k = matvec(&self.w_k.val, x_t);
        let v = matvec(&self.w_v.val, x_t);

        for i in 0..d {
            let phi_k = elu_plus_one(k[i]);
            state_z[i] += phi_k;
            let s_row = &mut state_s[i * d..(i + 1) * d];
            for j in 0..d {
                s_row[j] += phi_k * v[j];
            }
        }

        let mut att = vec![0.0_f32; d];
        let mut denom = 1e-6_f32;
        for i in 0..d {
            let phi_q = elu_plus_one(q[i]);
            denom += phi_q * state_z[i];
            let s_row = &state_s[i * d..(i + 1) * d];
            for j in 0..d {
                att[j] += phi_q * s_row[j];
            }
        }
        for val in &mut att {
            *val /= denom;
        }
        Ok(matvec(&self.w_o.val, &att))
    }

    /// Verifies equivalence between chunked full-sequence execution and token-by-token recurrence.
    pub fn audit_recurrence_equivalence(&self, x: &Matrix) -> Result<LinearAttentionAudit> {
        let full = self.forward_sequence(x)?;
        let d = self.d_model;
        let mut s = vec![0.0_f32; d * d];
        let mut z = vec![0.0_f32; d];
        let mut max_diff = 0.0_f32;

        for t in 0..x.rows {
            let step_out = self.step_recurrent(x.row(t), &mut s, &mut z)?;
            let full_row = full.row(t);
            for j in 0..d {
                max_diff = max_diff.max((step_out[j] - full_row[j]).abs());
            }
        }

        Ok(LinearAttentionAudit {
            seq_len: x.rows,
            d_model: d,
            max_step_vs_parallel_diff: max_diff,
            recurrent_state_bytes: self.recurrent_state_bytes(),
        })
    }
}

fn matvec(w: &Matrix, x: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0_f32; w.rows];
    for r in 0..w.rows {
        let row = w.row(r);
        let mut sum = 0.0_f32;
        for c in 0..w.cols {
            sum += row[c] * x[c];
        }
        out[r] = sum;
    }
    out
}
