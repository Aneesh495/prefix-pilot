use crate::tensor::{Matrix, ParamState};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Low-rank (`rank = r`) residual output adapter (`delta = scale * (A * B)`)
/// isolated per `origin_scope` so personalization updates adapt output logits
/// locally without modifying frozen base Transformer weights and can be wiped
/// instantaneously on scope purge.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScopeLowRankDelta {
    pub d_model: usize,
    pub vocab_size: usize,
    pub rank: usize,
    pub alpha: f32,
    pub a: Matrix,
    pub b: Matrix,
    pub updates_applied: u64,
}

impl ScopeLowRankDelta {
    pub fn new(d_model: usize, vocab_size: usize, rank: usize, seed: u64) -> Self {
        let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0x4C6F_5261);
        let s = (1.0 / (d_model as f32)).sqrt() * 0.25;
        Self {
            d_model,
            vocab_size,
            rank,
            alpha: 1.0 / (rank.max(1) as f32),
            a: Matrix::rand_normal_scaled(d_model, rank, s, &mut rng),
            // Initialize B to zero so adapter starts as an exact identity no-op
            b: Matrix::zeros(rank, vocab_size),
            updates_applied: 0,
        }
    }

    pub fn forward_logit_delta(&self, hidden: &[f32]) -> Vec<f32> {
        let mut mid = vec![0.0_f32; self.rank];
        for i in 0..self.d_model {
            let hi = hidden[i];
            if hi == 0.0 {
                continue;
            }
            let row = self.a.row(i);
            for r in 0..self.rank {
                mid[r] += hi * row[r];
            }
        }
        let mut out = vec![0.0_f32; self.vocab_size];
        for r in 0..self.rank {
            let mr = mid[r] * self.alpha;
            if mr == 0.0 {
                continue;
            }
            let row = self.b.row(r);
            for v in 0..self.vocab_size {
                out[v] += mr * row[v];
            }
        }
        out
    }

    /// Performs a bounded single-step SGD/AdamW-free update on `(hidden, target_token_id)`
    /// when a user accepts a completion in non-private mode.
    pub fn adapt_on_accept(&mut self, hidden: &[f32], target_tid: usize, lr: f32) {
        if target_tid >= self.vocab_size || hidden.len() != self.d_model {
            return;
        }
        let mut mid = vec![0.0_f32; self.rank];
        for i in 0..self.d_model {
            let row = self.a.row(i);
            for r in 0..self.rank {
                mid[r] += hidden[i] * row[r];
            }
        }
        // Push target token logit upward while applying gentle L2 decay on B
        let step = lr * self.alpha;
        for r in 0..self.rank {
            let grad_b = mid[r];
            let bv = self.b.row_mut(r);
            bv[target_tid] = (bv[target_tid] * (1.0 - 1e-3) + step * grad_b).clamp(-1.5, 1.5);
        }
        let mut a_state = ParamState::new(self.a.clone());
        for i in 0..self.d_model {
            let row = a_state.grad.row_mut(i);
            for r in 0..self.rank {
                row[r] = -hidden[i] * self.b.row(r)[target_tid] * self.alpha;
            }
        }
        a_state.adamw_step(lr * 0.25, 0.9, 0.999, 1e-8, 1e-4, (self.updates_applied + 1) as usize);
        self.a = a_state.val;
        self.updates_applied += 1;
    }
}

/// Origin-scoped registry of `ScopeLowRankDelta` adapters so purging an origin
/// scope deletes its neural adaptation state instantaneously.
#[derive(Debug, Clone, Default)]
pub struct ScopedAdapterRegistry {
    adapters: BTreeMap<String, ScopeLowRankDelta>,
}

impl ScopedAdapterRegistry {
    pub fn get_or_create(
        &mut self,
        scope: &str,
        d_model: usize,
        vocab_size: usize,
        rank: usize,
    ) -> &mut ScopeLowRankDelta {
        self.adapters
            .entry(scope.to_string())
            .or_insert_with(|| ScopeLowRankDelta::new(d_model, vocab_size, rank, 42))
    }

    pub fn get(&self, scope: &str) -> Option<&ScopeLowRankDelta> {
        self.adapters.get(scope)
    }

    pub fn purge_scope(&mut self, scope: &str) -> bool {
        self.adapters.remove(scope).is_some()
    }

    pub fn scope_count(&self) -> usize {
        self.adapters.len()
    }
}
