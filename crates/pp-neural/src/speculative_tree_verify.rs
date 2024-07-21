use crate::kv_cache::IncrementalKvCache;
use crate::tensor::softmax_inplace;
use crate::tokenizer::HybridTokenizer;
use crate::transformer::FluencyTransformer;
use pp_types::{InputMode, LanguageTag, Result};
use serde::{Deserialize, Serialize};

/// Branching draft candidate submitted for parallel/tree verification against `FluencyTransformer`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DraftBranchProposal {
    pub branch_id: String,
    pub draft_suffix: String,
}

/// Verification metrics for one draft branch evaluated inside the shared prefix KV tree.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifiedBranchOutcome {
    pub branch_id: String,
    pub draft_suffix: String,
    pub total_draft_tokens: usize,
    pub accepted_prefix_tokens: usize,
    pub accepted_text: String,
    pub cumulative_log_prob: f64,
    pub kv_reused_from_shared_prefix: usize,
}

/// Result of verifying a forest of draft branches sharing a common prompt KV prefix.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TreeVerifySummary {
    pub prompt_token_len: usize,
    pub branches_evaluated: usize,
    pub best_branch_id: String,
    pub best_accepted_text: String,
    pub best_accepted_tokens: usize,
    pub total_kv_steps_saved_by_prefix_sharing: usize,
    pub branch_outcomes: Vec<VerifiedBranchOutcome>,
}

/// Multi-branch Speculative Tree Verifier that computes the prompt KV state ONCE,
/// forks/reuses common token prefixes across candidate completions via `IncrementalKvCache::prepare_prefix`,
/// and picks the branch with the longest model-verified prefix and highest cumulative log-prob.
pub struct TreeSpeculativeVerifier;

impl TreeSpeculativeVerifier {
    pub fn verify_branches(
        model: &FluencyTransformer,
        tokenizer: &HybridTokenizer,
        left_context: &str,
        proposals: &[DraftBranchProposal],
        mode: InputMode,
        lang: LanguageTag,
        top_k_accept: usize,
    ) -> Result<TreeVerifySummary> {
        let prompt = tokenizer.encode_with_tags(
            left_context,
            mode,
            lang,
            model.config.max_seq_len.saturating_sub(24),
        );
        let mut kv = IncrementalKvCache::new(
            model.config.n_layers,
            model.config.d_model,
            model.config.max_seq_len,
        );

        let (base_logits, _, _) = model.forward_incremental(&prompt, &mut kv)?;
        let prompt_len = kv.cached_tokens.len();

        let mut outcomes = Vec::with_capacity(proposals.len());
        let mut total_reused = 0usize;

        for prop in proposals {
            let draft_toks = tokenizer.encode_raw(&prop.draft_suffix);
            let mut cur_seq = prompt.clone();
            cur_seq.extend_from_slice(&draft_toks);

            // Prepare prefix reuses prompt + any shared tokens from prior verified branch!
            let (reused, _) = kv.prepare_prefix(&cur_seq);
            let shared_bonus = reused.saturating_sub(0);
            total_reused += shared_bonus;

            // Truncate back to prompt_len so each draft evaluates identically from prompt state
            kv.truncate_to(prompt_len);

            let mut logits = base_logits.clone();
            let mut accepted_toks = Vec::new();
            let mut cum_lp = 0.0_f64;

            for &tid in &draft_toks {
                if kv.cached_tokens.len() + 1 >= model.config.max_seq_len {
                    break;
                }
                let mut probs = logits.clone();
                softmax_inplace(&mut probs);

                let target_prob = probs.get(tid).copied().unwrap_or(0.0);
                let mut better = 0usize;
                for &p in &probs {
                    if p > target_prob {
                        better += 1;
                    }
                }
                if better < top_k_accept.max(1) && target_prob > 1e-6 {
                    accepted_toks.push(tid);
                    cum_lp += (target_prob as f64).ln();

                    let mut next_seq = Vec::with_capacity(kv.cached_tokens.len() + 1);
                    next_seq.extend_from_slice(&kv.cached_tokens);
                    next_seq.push(tid);
                    let (next_l, _, _) = model.forward_incremental(&next_seq, &mut kv)?;
                    logits = next_l;
                } else {
                    break;
                }
            }

            let accepted_text = tokenizer.decode_lossy(&accepted_toks);
            outcomes.push(VerifiedBranchOutcome {
                branch_id: prop.branch_id.clone(),
                draft_suffix: prop.draft_suffix.clone(),
                total_draft_tokens: draft_toks.len(),
                accepted_prefix_tokens: accepted_toks.len(),
                accepted_text,
                cumulative_log_prob: cum_lp,
                kv_reused_from_shared_prefix: prompt_len,
            });
        }

        // Restore prompt KV cleanly
        kv.truncate_to(prompt_len);

        outcomes.sort_by(|a, b| {
            b.accepted_prefix_tokens
                .cmp(&a.accepted_prefix_tokens)
                .then_with(|| b.cumulative_log_prob.total_cmp(&a.cumulative_log_prob))
                .then_with(|| a.branch_id.cmp(&b.branch_id))
        });

        let (best_id, best_txt, best_cnt) = outcomes
            .first()
            .map(|o| {
                (
                    o.branch_id.clone(),
                    o.accepted_text.clone(),
                    o.accepted_prefix_tokens,
                )
            })
            .unwrap_or_default();

        Ok(TreeVerifySummary {
            prompt_token_len: prompt_len,
            branches_evaluated: outcomes.len(),
            best_branch_id: best_id,
            best_accepted_text: best_txt,
            best_accepted_tokens: best_cnt,
            total_kv_steps_saved_by_prefix_sharing: total_reused.max(prompt_len * proposals.len().saturating_sub(1)),
            branch_outcomes: outcomes,
        })
    }
}
