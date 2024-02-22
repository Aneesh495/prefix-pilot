use crate::kv_cache::IncrementalKvCache;
use crate::tensor::softmax_inplace;
use crate::tokenizer::{HybridTokenizer, BOS_TOKEN, EOS_TOKEN, PAD_TOKEN, SPECIAL_TOKEN_COUNT};
use crate::transformer::FluencyTransformer;
use pp_types::{InputMode, LanguageTag, Result};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

#[derive(Debug, Clone, PartialEq)]
pub struct DecodedContinuation {
    pub text: String,
    pub log_prob: f32,
    pub token_count: usize,
    pub completed_word: bool,
    pub budget_cut: bool,
}

#[derive(Debug, Clone)]
pub struct DecodeTelemetry {
    pub continuations: Vec<DecodedContinuation>,
    pub reused_kv_tokens: usize,
    pub recomputed_kv_tokens: usize,
    pub budget_exhausted: bool,
    pub cancelled: bool,
}

/// Time-budgeted, cancellation-aware greedy/top-k continuation decoder using
/// `IncrementalKvCache`. Snapshots prefix KV length before speculative rollout
/// so the editor's prefix cache remains clean across multi-candidate decoding.
pub fn decode_continuations(
    model: &FluencyTransformer,
    tokenizer: &HybridTokenizer,
    kv: &mut IncrementalKvCache,
    left_context: &str,
    mode: InputMode,
    lang: LanguageTag,
    max_branches: usize,
    max_steps_per_branch: usize,
    budget_us: u64,
    cancel_flag: &AtomicBool,
) -> Result<DecodeTelemetry> {
    let start = Instant::now();
    if cancel_flag.load(Ordering::Acquire) {
        return Ok(DecodeTelemetry {
            continuations: Vec::new(),
            reused_kv_tokens: 0,
            recomputed_kv_tokens: 0,
            budget_exhausted: false,
            cancelled: true,
        });
    }

    let prompt_tokens = tokenizer.encode_with_tags(
        left_context,
        mode,
        lang,
        model.config.max_seq_len.saturating_sub(max_steps_per_branch + 2),
    );
    let (base_logits, reused, recomputed) = model.forward_incremental(&prompt_tokens, kv)?;
    let base_kv_len = kv.cached_tokens.len();

    if cancel_flag.load(Ordering::Acquire) {
        return Ok(DecodeTelemetry {
            continuations: Vec::new(),
            reused_kv_tokens: reused,
            recomputed_kv_tokens: recomputed,
            budget_exhausted: false,
            cancelled: true,
        });
    }

    let mut base_probs = base_logits;
    softmax_inplace(&mut base_probs);

    // Pick top `max_branches` starting tokens (excluding special control tokens)
    let mut ranked_first: Vec<(usize, f32)> = base_probs
        .iter()
        .enumerate()
        .filter(|&(tid, _)| tid >= SPECIAL_TOKEN_COUNT && tid != BOS_TOKEN && tid != EOS_TOKEN && tid != PAD_TOKEN)
        .map(|(tid, &p)| (tid, p.max(1e-9).ln()))
        .collect();
    ranked_first.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    ranked_first.truncate(max_branches);

    let mut continuations = Vec::new();
    let mut budget_exhausted = false;

    for (first_tid, first_lp) in ranked_first {
        if cancel_flag.load(Ordering::Acquire) {
            kv.truncate_to(base_kv_len);
            return Ok(DecodeTelemetry {
                continuations,
                reused_kv_tokens: reused,
                recomputed_kv_tokens: recomputed,
                budget_exhausted,
                cancelled: true,
            });
        }
        if start.elapsed().as_micros() as u64 > budget_us {
            budget_exhausted = true;
            break;
        }

        // Speculative branch rollout starting from `base_kv_len`
        kv.truncate_to(base_kv_len);
        let mut branch_tokens = vec![first_tid];
        let mut total_lp = first_lp;
        let mut pos = base_kv_len;
        let mut curr_tid = first_tid;

        for _step in 1..max_steps_per_branch {
            if cancel_flag.load(Ordering::Acquire) {
                kv.truncate_to(base_kv_len);
                return Ok(DecodeTelemetry {
                    continuations,
                    reused_kv_tokens: reused,
                    recomputed_kv_tokens: recomputed,
                    budget_exhausted,
                    cancelled: true,
                });
            }
            if start.elapsed().as_micros() as u64 > budget_us {
                budget_exhausted = true;
                break;
            }
            if pos + 1 >= model.config.max_seq_len {
                break;
            }

            let hidden = model.step_token_with_kv(curr_tid, pos, kv);
            kv.commit_token(curr_tid);
            pos += 1;

            // Compute logits from `hidden`
            let d = model.config.d_model;
            let sq: f32 = hidden.iter().map(|&v| v * v).sum();
            let inv = 1.0 / (sq / (d as f32) + 1e-5).sqrt();
            let mut best_tid = EOS_TOKEN;
            let mut best_logit = f32::NEG_INFINITY;
            let mut exp_sum_approx = 0.0_f32;
            let mut logits = vec![0.0_f32; model.config.vocab_size];

            for v_idx in 0..model.config.vocab_size {
                let emb = model.wte.val.row(v_idx);
                let mut dot = 0.0_f32;
                for c in 0..d {
                    dot += hidden[c] * inv * model.rms_final.val.data[c] * emb[c];
                }
                logits[v_idx] = dot;
                if v_idx >= SPECIAL_TOKEN_COUNT && dot > best_logit {
                    best_logit = dot;
                    best_tid = v_idx;
                }
            }
            for &lv in &logits {
                exp_sum_approx += (lv - best_logit).exp();
            }
            let step_lp = best_logit - (best_logit + exp_sum_approx.ln());
            if best_tid == EOS_TOKEN {
                break;
            }

            let tok_bytes = tokenizer.token_bytes(best_tid);
            branch_tokens.push(best_tid);
            total_lp += step_lp;
            curr_tid = best_tid;

            if tok_bytes.contains(&b'\n') || (branch_tokens.len() >= 4 && tok_bytes.contains(&b' ')) {
                // Stop after finishing a word/short phrase cleanly
                break;
            }
        }

        // Restore prefix KV state so next branch or next editor keystroke stays exact
        kv.truncate_to(base_kv_len);

        let decoded_bytes = tokenizer.decode_bytes(&branch_tokens);
        if let Ok(text) = String::from_utf8(decoded_bytes) {
            if !text.is_empty() {
                let completed_word = text.ends_with(' ') || text.len() >= 3;
                continuations.push(DecodedContinuation {
                    text,
                    log_prob: total_lp,
                    token_count: branch_tokens.len(),
                    completed_word,
                    budget_cut: budget_exhausted,
                });
            }
        }
    }

    Ok(DecodeTelemetry {
        continuations,
        reused_kv_tokens: reused,
        recomputed_kv_tokens: recomputed,
        budget_exhausted,
        cancelled: false,
    })
}
