use crate::tensor::{Matrix, ParamState};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrossContextSnapshot {
    pub vocab_size: usize,
    pub d_proj: usize,
    pub w_ctx: Matrix,
    pub w_cand: Matrix,
    pub w_bilinear: Matrix,
}

/// Bilinear cross-context neural scorer measuring compatibility between pooled
/// left-context token embeddings and candidate subword embeddings.
#[derive(Debug, Clone)]
pub struct CrossContextScorer {
    pub vocab_size: usize,
    pub d_proj: usize,
    pub w_ctx: ParamState,
    pub w_cand: ParamState,
    pub w_bilinear: ParamState,
}

impl CrossContextScorer {
    pub fn from_random_init(vocab_size: usize, d_proj: usize, seed: u64) -> Self {
        let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0xB171);
        let s = (1.0 / (d_proj as f32)).sqrt();
        Self {
            vocab_size,
            d_proj,
            w_ctx: ParamState::new(Matrix::rand_normal_scaled(vocab_size, d_proj, 0.05, &mut rng)),
            w_cand: ParamState::new(Matrix::rand_normal_scaled(vocab_size, d_proj, 0.05, &mut rng)),
            w_bilinear: ParamState::new(Matrix::rand_normal_scaled(d_proj, d_proj, s, &mut rng)),
        }
    }

    pub fn pool_tokens(table: &Matrix, tokens: &[usize]) -> Vec<f32> {
        let d = table.cols;
        let mut out = vec![0.0_f32; d];
        if tokens.is_empty() {
            return out;
        }
        let inv = 1.0 / (tokens.len() as f32);
        for &tid in tokens {
            let safe = tid.min(table.rows - 1);
            let row = table.row(safe);
            for i in 0..d {
                out[i] += row[i] * inv;
            }
        }
        out
    }

    pub fn score_pair(&self, ctx_tokens: &[usize], cand_tokens: &[usize]) -> f32 {
        let u = Self::pool_tokens(&self.w_ctx.val, ctx_tokens);
        let v = Self::pool_tokens(&self.w_cand.val, cand_tokens);
        let d = self.d_proj;
        let mut proj = vec![0.0_f32; d];
        for i in 0..d {
            let row = self.w_bilinear.val.row(i);
            let mut acc = 0.0_f32;
            for j in 0..d {
                acc += row[j] * v[j];
            }
            proj[i] = acc;
        }
        u.iter().zip(proj.iter()).map(|(a, b)| a * b).sum()
    }

    /// Contrastive InfoNCE loss + analytical update pushing `(ctx, pos_cand)` above `neg_cands`.
    pub fn train_contrastive_step(
        &mut self,
        ctx_tokens: &[usize],
        pos_cand: &[usize],
        neg_cands: &[&[usize]],
        lr: f32,
        step: usize,
    ) -> f32 {
        self.w_ctx.zero_grad();
        self.w_cand.zero_grad();
        self.w_bilinear.zero_grad();

        let mut all_cands: Vec<&[usize]> = Vec::with_capacity(1 + neg_cands.len());
        all_cands.push(pos_cand);
        all_cands.extend_from_slice(neg_cands);

        let mut logits: Vec<f32> = all_cands
            .iter()
            .map(|c| self.score_pair(ctx_tokens, c))
            .collect();
        let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = logits.iter().map(|&l| (l - max_l).exp()).collect();
        let sum_e: f32 = exps.iter().sum::<f32>().max(1e-9);
        let probs: Vec<f32> = exps.iter().map(|&e| e / sum_e).collect();
        let loss = -probs[0].max(1e-9).ln();

        let u = Self::pool_tokens(&self.w_ctx.val, ctx_tokens);
        let d = self.d_proj;

        for (idx, cand) in all_cands.iter().enumerate() {
            let y = if idx == 0 { 1.0 } else { 0.0 };
            let dl = probs[idx] - y;
            let v = Self::pool_tokens(&self.w_cand.val, cand);

            // d_w_bilinear += dl * (u * v^T)
            for i in 0..d {
                let row_g = self.w_bilinear.grad.row_mut(i);
                for j in 0..d {
                    row_g[j] += dl * u[i] * v[j];
                }
            }
            // d_u += dl * (W * v)
            let inv_ctx = 1.0 / (ctx_tokens.len().max(1) as f32);
            for i in 0..d {
                let wv: f32 = self.w_bilinear.val.row(i).iter().zip(v.iter()).map(|(a, b)| a * b).sum();
                let du_i = dl * wv * inv_ctx;
                for &tid in ctx_tokens {
                    let safe = tid.min(self.vocab_size - 1);
                    self.w_ctx.grad.row_mut(safe)[i] += du_i;
                }
            }
            // d_v += dl * (W^T * u)
            let inv_cand = 1.0 / (cand.len().max(1) as f32);
            for j in 0..d {
                let mut wu = 0.0_f32;
                for i in 0..d {
                    wu += self.w_bilinear.val.row(i)[j] * u[i];
                }
                let dv_j = dl * wu * inv_cand;
                for &tid in *cand {
                    let safe = tid.min(self.vocab_size - 1);
                    self.w_cand.grad.row_mut(safe)[j] += dv_j;
                }
            }
        }

        self.w_ctx.adamw_step(lr, 0.9, 0.999, 1e-8, 1e-4, step);
        self.w_cand.adamw_step(lr, 0.9, 0.999, 1e-8, 1e-4, step);
        self.w_bilinear.adamw_step(lr, 0.9, 0.999, 1e-8, 1e-4, step);
        logits.clear();
        loss
    }
}
