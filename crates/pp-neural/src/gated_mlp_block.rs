use crate::tensor::{matmul_a_bt_into, matmul_at_b_into, Matrix, ParamState};
use pp_types::{ErrorCode, PrefixPilotError, Result};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

/// SwiGLU Gated Feed-Forward Network block (`SwiGLU(x) = (SiLU(x W_gate) * (x W_up)) W_down`)
/// with analytical reverse-mode backpropagation through every projection and SiLU gate.
#[derive(Debug, Clone)]
pub struct SwiGluFfn {
    pub d_model: usize,
    pub d_ff: usize,
    /// `[d_ff x d_model]` gate projection.
    pub w_gate: ParamState,
    /// `[d_ff x d_model]` up projection.
    pub w_up: ParamState,
    /// `[d_model x d_ff]` down projection.
    pub w_down: ParamState,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SwiGluSnapshot {
    pub d_model: usize,
    pub d_ff: usize,
    pub w_gate: Matrix,
    pub w_up: Matrix,
    pub w_down: Matrix,
}

/// Forward activations cached for analytical reverse-mode autodiff.
#[derive(Debug, Clone)]
pub struct SwiGluCache {
    pub x_in: Matrix,
    pub pre_gate: Matrix,
    pub silu_gate: Matrix,
    pub up_val: Matrix,
    pub fused_hidden: Matrix,
}

#[inline]
pub fn silu(x: f32) -> f32 {
    let sig = 1.0_f32 / (1.0_f32 + (-x).exp());
    x * sig
}

#[inline]
pub fn silu_grad(x: f32) -> f32 {
    let sig = 1.0_f32 / (1.0_f32 + (-x).exp());
    sig * (1.0_f32 + x * (1.0_f32 - sig))
}

impl SwiGluFfn {
    pub fn from_random_init(d_model: usize, d_ff: usize, seed: u64) -> Self {
        let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0x5716_0001);
        let scale_in = (1.0 / (d_model.max(1) as f32)).sqrt();
        let scale_out = (1.0 / (d_ff.max(1) as f32)).sqrt();
        Self {
            d_model,
            d_ff,
            w_gate: ParamState::new(Matrix::rand_normal_scaled(d_ff, d_model, scale_in, &mut rng)),
            w_up: ParamState::new(Matrix::rand_normal_scaled(d_ff, d_model, scale_in, &mut rng)),
            w_down: ParamState::new(Matrix::rand_normal_scaled(d_model, d_ff, scale_out, &mut rng)),
        }
    }

    pub fn to_snapshot(&self) -> SwiGluSnapshot {
        SwiGluSnapshot {
            d_model: self.d_model,
            d_ff: self.d_ff,
            w_gate: self.w_gate.val.clone(),
            w_up: self.w_up.val.clone(),
            w_down: self.w_down.val.clone(),
        }
    }

    pub fn param_count(&self) -> usize {
        self.w_gate.val.data.len() + self.w_up.val.data.len() + self.w_down.val.data.len()
    }

    pub fn zero_grad(&mut self) {
        self.w_gate.zero_grad();
        self.w_up.zero_grad();
        self.w_down.zero_grad();
    }

    /// Forward pass returning `(out [seq x d_model], cache)` for training.
    pub fn forward(&self, x: &Matrix) -> Result<(Matrix, SwiGluCache)> {
        if x.cols != self.d_model {
            return Err(PrefixPilotError::new(
                ErrorCode::ConfigInvalid,
                format!("SwiGLU expected d_model {}, got {}", self.d_model, x.cols),
            ));
        }
        let seq = x.rows;
        let mut pre_gate = Matrix::zeros(seq, self.d_ff);
        let mut up_val = Matrix::zeros(seq, self.d_ff);
        matmul_a_bt_into(x, &self.w_gate.val, &mut pre_gate);
        matmul_a_bt_into(x, &self.w_up.val, &mut up_val);

        let mut silu_gate = Matrix::zeros(seq, self.d_ff);
        let mut fused_hidden = Matrix::zeros(seq, self.d_ff);
        for i in 0..pre_gate.data.len() {
            let sg = silu(pre_gate.data[i]);
            silu_gate.data[i] = sg;
            fused_hidden.data[i] = sg * up_val.data[i];
        }

        let mut out = Matrix::zeros(seq, self.d_model);
        matmul_a_bt_into(&fused_hidden, &self.w_down.val, &mut out);

        Ok((
            out,
            SwiGluCache {
                x_in: x.clone(),
                pre_gate,
                silu_gate,
                up_val,
                fused_hidden,
            },
        ))
    }

    /// Reverse-mode analytical backpropagation accumulating parameter gradients
    /// into `self.w_down.grad`, `self.w_up.grad`, and `self.w_gate.grad`, and
    /// returning `d_x [seq x d_model]`.
    pub fn backward(&mut self, cache: &SwiGluCache, d_out: &Matrix) -> Result<Matrix> {
        let seq = cache.x_in.rows;
        if d_out.rows != seq || d_out.cols != self.d_model {
            return Err(PrefixPilotError::new(
                ErrorCode::ConfigInvalid,
                "SwiGLU backward d_out shape mismatch",
            ));
        }

        // out = fused_hidden @ W_down^T
        // d_w_down += d_out^T @ fused_hidden
        matmul_at_b_into(d_out, &cache.fused_hidden, &mut self.w_down.grad);

        // d_fused = d_out @ W_down  ([seq x d_model] @ [d_model x d_ff] -> [seq x d_ff])
        let mut d_fused = Matrix::zeros(seq, self.d_ff);
        for t in 0..seq {
            let dout_row = d_out.row(t);
            let df_row = d_fused.row_mut(t);
            for d in 0..self.d_model {
                let g = dout_row[d];
                let w_row = self.w_down.val.row(d);
                for f in 0..self.d_ff {
                    df_row[f] += g * w_row[f];
                }
            }
        }

        // fused = silu(pre_gate) * up_val
        let mut d_pre_gate = Matrix::zeros(seq, self.d_ff);
        let mut d_up = Matrix::zeros(seq, self.d_ff);
        for i in 0..d_fused.data.len() {
            let df = d_fused.data[i];
            d_up.data[i] = df * cache.silu_gate.data[i];
            d_pre_gate.data[i] = df * cache.up_val.data[i] * silu_grad(cache.pre_gate.data[i]);
        }

        // pre_gate = x @ W_gate^T, up_val = x @ W_up^T
        matmul_at_b_into(&d_pre_gate, &cache.x_in, &mut self.w_gate.grad);
        matmul_at_b_into(&d_up, &cache.x_in, &mut self.w_up.grad);

        let mut d_x = Matrix::zeros(seq, self.d_model);
        for t in 0..seq {
            let dpg_row = d_pre_gate.row(t);
            let dup_row = d_up.row(t);
            let dx_row = d_x.row_mut(t);
            for f in 0..self.d_ff {
                let pg = dpg_row[f];
                let ug = dup_row[f];
                let wg = self.w_gate.val.row(f);
                let wu = self.w_up.val.row(f);
                for d in 0..self.d_model {
                    dx_row[d] += pg * wg[d] + ug * wu[d];
                }
            }
        }

        Ok(d_x)
    }

    /// Runs AdamW optimizer update with norm diagnostics.
    pub fn step_adamw(&mut self, lr: f32, weight_decay: f32, step: usize) -> f64 {
        let norm_sq =
            self.w_gate.grad_sq_norm() + self.w_up.grad_sq_norm() + self.w_down.grad_sq_norm();
        let norm = norm_sq.sqrt();
        if norm > 1.0 {
            let s = (1.0 / norm) as f32;
            self.w_gate.scale_grad(s);
            self.w_up.scale_grad(s);
            self.w_down.scale_grad(s);
        }
        self.w_gate.adamw_step(lr, 0.9, 0.999, 1e-8, weight_decay, step);
        self.w_up.adamw_step(lr, 0.9, 0.999, 1e-8, weight_decay, step);
        self.w_down.adamw_step(lr, 0.9, 0.999, 1e-8, weight_decay, step);
        norm
    }

    /// Single-token incremental forward vector `[d_model] -> [d_model]` without allocating matrix caches.
    pub fn forward_vec(&self, x: &[f32]) -> Vec<f32> {
        let mut hidden = vec![0.0_f32; self.d_ff];
        for f in 0..self.d_ff {
            let wg = self.w_gate.val.row(f);
            let wu = self.w_up.val.row(f);
            let mut g_sum = 0.0_f32;
            let mut u_sum = 0.0_f32;
            for d in 0..self.d_model {
                g_sum += x[d] * wg[d];
                u_sum += x[d] * wu[d];
            }
            hidden[f] = silu(g_sum) * u_sum;
        }
        let mut out = vec![0.0_f32; self.d_model];
        for (d, ov) in out.iter_mut().enumerate() {
            let wd = self.w_down.val.row(d);
            let mut sum = 0.0_f32;
            for f in 0..self.d_ff {
                sum += hidden[f] * wd[f];
            }
            *ov = sum;
        }
        out
    }
}
