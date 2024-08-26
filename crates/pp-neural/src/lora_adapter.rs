use crate::tensor::{matmul_a_bt_into, matmul_at_b_into, Matrix, ParamState};
use pp_types::{ErrorCode, PrefixPilotError, Result};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

/// Low-Rank Adaptation (`Delta W = (alpha / r) * B^T @ A`) wrapping a frozen base linear layer `[out_dim x in_dim]`.
/// `A` (`[rank x in_dim]`) is Gaussian-initialized and `B` (`[out_dim x rank]`) is zero-initialized
/// so adaptation begins as an exact identity perturbation at step 0.
#[derive(Debug, Clone)]
pub struct LoraLinearLayer {
    pub in_dim: usize,
    pub out_dim: usize,
    pub rank: usize,
    pub alpha: f32,
    pub w_base: Matrix,
    /// Down-projection `[rank x in_dim]`.
    pub lora_a: ParamState,
    /// Up-projection `[out_dim x rank]`.
    pub lora_b: ParamState,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoraSnapshot {
    pub in_dim: usize,
    pub out_dim: usize,
    pub rank: usize,
    pub alpha: f32,
    pub lora_a: Matrix,
    pub lora_b: Matrix,
}

/// Forward pass cache for analytical LoRA reverse-mode gradients.
#[derive(Debug, Clone)]
pub struct LoraForwardCache {
    pub x_in: Matrix,
    pub z_low: Matrix,
}

impl LoraLinearLayer {
    pub fn wrap_frozen(base: Matrix, rank: usize, alpha: f32, seed: u64) -> Result<Self> {
        if rank == 0 {
            return Err(PrefixPilotError::new(
                ErrorCode::ConfigInvalid,
                "LoRA rank must be >= 1",
            ));
        }
        let out_dim = base.rows;
        let in_dim = base.cols;
        let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0x4C6F_5241);
        let std_a = (1.0 / (in_dim.max(1) as f32)).sqrt();
        let a = Matrix::rand_normal_scaled(rank, in_dim, std_a, &mut rng);
        let b = Matrix::zeros(out_dim, rank);
        Ok(Self {
            in_dim,
            out_dim,
            rank,
            alpha,
            w_base: base,
            lora_a: ParamState::new(a),
            lora_b: ParamState::new(b),
        })
    }

    #[inline]
    pub fn scaling(&self) -> f32 {
        self.alpha / (self.rank as f32)
    }

    pub fn zero_grad(&mut self) {
        self.lora_a.zero_grad();
        self.lora_b.zero_grad();
    }

    /// Computes `Y = X W_base^T + scale * (X A^T) B^T` (`[seq x in_dim] -> [seq x out_dim]`).
    pub fn forward(&self, x: &Matrix) -> Result<(Matrix, LoraForwardCache)> {
        if x.cols != self.in_dim {
            return Err(PrefixPilotError::new(
                ErrorCode::ConfigInvalid,
                "LoRA forward input dimension mismatch",
            ));
        }
        let seq = x.rows;
        let mut out = Matrix::zeros(seq, self.out_dim);
        matmul_a_bt_into(x, &self.w_base, &mut out);

        let mut z_low = Matrix::zeros(seq, self.rank);
        matmul_a_bt_into(x, &self.lora_a.val, &mut z_low);

        let mut delta = Matrix::zeros(seq, self.out_dim);
        matmul_a_bt_into(&z_low, &self.lora_b.val, &mut delta);

        out.add_scaled(&delta, self.scaling());
        Ok((
            out,
            LoraForwardCache {
                x_in: x.clone(),
                z_low,
            },
        ))
    }

    /// Accumulates exact gradients into `lora_b.grad` and `lora_a.grad` without touching frozen `w_base`,
    /// returning `d_x [seq x in_dim]`.
    pub fn backward(&mut self, cache: &LoraForwardCache, d_out: &Matrix) -> Result<Matrix> {
        let seq = cache.x_in.rows;
        if d_out.rows != seq || d_out.cols != self.out_dim {
            return Err(PrefixPilotError::new(
                ErrorCode::ConfigInvalid,
                "LoRA backward d_out shape mismatch",
            ));
        }
        let scale = self.scaling();

        // Scale d_out for the low-rank branch: g_scaled = scale * d_out
        let mut d_scaled = d_out.clone();
        for v in &mut d_scaled.data {
            *v *= scale;
        }

        // delta = z_low @ B^T -> dB += d_scaled^T @ z_low
        matmul_at_b_into(&d_scaled, &cache.z_low, &mut self.lora_b.grad);

        // d_z_low = d_scaled @ B ([seq x out_dim] @ [out_dim x rank] -> [seq x rank])
        let mut d_z = Matrix::zeros(seq, self.rank);
        for t in 0..seq {
            let ds_row = d_scaled.row(t);
            let dz_row = d_z.row_mut(t);
            for o in 0..self.out_dim {
                let g = ds_row[o];
                let b_row = self.lora_b.val.row(o);
                for r in 0..self.rank {
                    dz_row[r] += g * b_row[r];
                }
            }
        }

        // z_low = x_in @ A^T -> dA += d_z^T @ x_in
        matmul_at_b_into(&d_z, &cache.x_in, &mut self.lora_a.grad);

        // d_x = d_out @ W_base + d_z @ A
        let mut d_x = Matrix::zeros(seq, self.in_dim);
        for t in 0..seq {
            let dout_row = d_out.row(t);
            let dz_row = d_z.row(t);
            let dx_row = d_x.row_mut(t);
            for o in 0..self.out_dim {
                let g = dout_row[o];
                let wb_row = self.w_base.row(o);
                for i in 0..self.in_dim {
                    dx_row[i] += g * wb_row[i];
                }
            }
            for r in 0..self.rank {
                let g = dz_row[r];
                let a_row = self.lora_a.val.row(r);
                for i in 0..self.in_dim {
                    dx_row[i] += g * a_row[i];
                }
            }
        }

        Ok(d_x)
    }

    pub fn step_adamw(&mut self, lr: f32, weight_decay: f32, step: usize) {
        self.lora_a.adamw_step(lr, 0.9, 0.999, 1e-8, weight_decay, step);
        self.lora_b.adamw_step(lr, 0.9, 0.999, 1e-8, weight_decay, step);
    }

    /// Merges `(alpha / r) * B @ A` into a consolidated dense `[out_dim x in_dim]` weight matrix
    /// for zero-overhead inference deployment.
    pub fn merge_into_dense(&self) -> Matrix {
        let mut merged = self.w_base.clone();
        let scale = self.scaling();
        for o in 0..self.out_dim {
            let b_row = self.lora_b.val.row(o);
            let m_row = merged.row_mut(o);
            for i in 0..self.in_dim {
                let mut delta = 0.0_f32;
                for r in 0..self.rank {
                    delta += b_row[r] * self.lora_a.val.row(r)[i];
                }
                m_row[i] += scale * delta;
            }
        }
        merged
    }

    pub fn to_snapshot(&self) -> LoraSnapshot {
        LoraSnapshot {
            in_dim: self.in_dim,
            out_dim: self.out_dim,
            rank: self.rank,
            alpha: self.alpha,
            lora_a: self.lora_a.val.clone(),
            lora_b: self.lora_b.val.clone(),
        }
    }

    pub fn trainable_param_count(&self) -> usize {
        self.lora_a.val.data.len() + self.lora_b.val.data.len()
    }
}
