use crate::gated_mlp_block::SwiGluFfn;
use crate::tensor::{matmul_a_bt_into, matmul_at_b_into, softmax_inplace, Matrix, ParamState};
use pp_types::{ErrorCode, PrefixPilotError, Result};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

/// Per-expert utilization & routing weight telemetry for Switch/Top-k MoE layers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExpertRoutingStat {
    pub expert_id: usize,
    pub tokens_routed: usize,
    pub fraction_tokens: f64,
    pub mean_router_prob: f64,
}

/// Complete Switch/Top-k Mixture-of-Experts forward report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MoeRoutingSummary {
    pub num_experts: usize,
    pub top_k: usize,
    pub aux_load_balance_loss: f64,
    pub expert_stats: Vec<ExpertRoutingStat>,
}

/// Sparse Top-k Mixture-of-Experts FFN layer combining a learned linear gate router
/// with `num_experts` SwiGLU expert networks and Switch-style auxiliary load-balancing loss.
#[derive(Debug, Clone)]
pub struct SparseMoeBlock {
    pub d_model: usize,
    pub d_ff_expert: usize,
    pub top_k: usize,
    /// `[num_experts x d_model]` router weights.
    pub w_router: ParamState,
    pub experts: Vec<SwiGluFfn>,
}

impl SparseMoeBlock {
    pub fn from_random_init(
        d_model: usize,
        d_ff_expert: usize,
        num_experts: usize,
        top_k: usize,
        seed: u64,
    ) -> Result<Self> {
        if num_experts == 0 || top_k == 0 || top_k > num_experts {
            return Err(PrefixPilotError::new(
                ErrorCode::ConfigInvalid,
                "Invalid SparseMoeBlock expert/top_k configuration",
            ));
        }
        let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0x4D6F_4531);
        let scale = (1.0 / (d_model.max(1) as f32)).sqrt();
        let w_router = ParamState::new(Matrix::rand_normal_scaled(
            num_experts,
            d_model,
            scale,
            &mut rng,
        ));
        let mut experts = Vec::with_capacity(num_experts);
        for e in 0..num_experts {
            experts.push(SwiGluFfn::from_random_init(
                d_model,
                d_ff_expert,
                seed.wrapping_add((e as u64 + 1) * 97),
            ));
        }
        Ok(Self {
            d_model,
            d_ff_expert,
            top_k,
            w_router,
            experts,
        })
    }

    pub fn num_experts(&self) -> usize {
        self.experts.len()
    }

    pub fn zero_grad(&mut self) {
        self.w_router.zero_grad();
        for ex in &mut self.experts {
            ex.zero_grad();
        }
    }

    /// Computes sparse Top-k routed output `[seq x d_model]` plus load-balancing auxiliary loss.
    pub fn forward(&self, x: &Matrix) -> Result<(Matrix, MoeRoutingSummary)> {
        if x.cols != self.d_model {
            return Err(PrefixPilotError::new(
                ErrorCode::ConfigInvalid,
                "SparseMoeBlock input d_model mismatch",
            ));
        }
        let seq = x.rows;
        let ne = self.experts.len();
        let mut router_logits = Matrix::zeros(seq, ne);
        matmul_a_bt_into(x, &self.w_router.val, &mut router_logits);

        let mut token_counts = vec![0usize; ne];
        let mut prob_sums = vec![0.0_f64; ne];
        let mut out = Matrix::zeros(seq, self.d_model);

        for t in 0..seq {
            let mut probs = router_logits.row(t).to_vec();
            softmax_inplace(&mut probs);

            for e in 0..ne {
                prob_sums[e] += probs[e] as f64;
            }

            let mut indexed: Vec<(usize, f32)> = probs.into_iter().enumerate().collect();
            indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
            indexed.truncate(self.top_k);

            let top_sum: f32 = indexed.iter().map(|x| x.1).sum::<f32>().max(1e-9);
            let x_row = x.row(t);
            let out_row = out.row_mut(t);

            for (eid, raw_p) in indexed {
                token_counts[eid] += 1;
                let w = raw_p / top_sum;
                let ex_out = self.experts[eid].forward_vec(x_row);
                for (d, val) in ex_out.into_iter().enumerate() {
                    out_row[d] += w * val;
                }
            }
        }

        // Switch auxiliary loss: N * sum_e( f_e * P_e ) where ideally == 1.0 under uniform routing
        let n_tok = seq.max(1) as f64;
        let mut aux_loss = 0.0_f64;
        let mut expert_stats = Vec::with_capacity(ne);
        for e in 0..ne {
            let f_e = token_counts[e] as f64 / n_tok;
            let p_e = prob_sums[e] / n_tok;
            aux_loss += f_e * p_e;
            expert_stats.push(ExpertRoutingStat {
                expert_id: e,
                tokens_routed: token_counts[e],
                fraction_tokens: f_e,
                mean_router_prob: p_e,
            });
        }
        aux_loss *= ne as f64;

        Ok((
            out,
            MoeRoutingSummary {
                num_experts: ne,
                top_k: self.top_k,
                aux_load_balance_loss: aux_loss,
                expert_stats,
            },
        ))
    }

    /// Updates router parameters directly against a target routing gradient matrix `[seq x num_experts]`.
    pub fn backward_router(&mut self, x: &Matrix, d_router_logits: &Matrix) {
        matmul_at_b_into(d_router_logits, x, &mut self.w_router.grad);
    }

    pub fn param_count(&self) -> usize {
        self.w_router.val.data.len() + self.experts.iter().map(SwiGluFfn::param_count).sum::<usize>()
    }
}
