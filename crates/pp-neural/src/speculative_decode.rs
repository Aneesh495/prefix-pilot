use crate::kv_cache::IncrementalKvCache;
use crate::tensor::softmax_inplace;
use crate::tokenizer::HybridTokenizer;
use crate::transformer::FluencyTransformer;
use pp_types::{InputMode, LanguageTag, Result};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeculativeVerifyResult {
    pub draft_text: String,
    pub accepted_prefix_tokens: usize,
    pub accepted_text: String,
    pub mean_log_prob: f32,
    pub acceptance_rate: f64,
}

/// Draft-Verify Speculative Decoder: accepts a fast multi-token draft proposal
/// (from Trie, Vault, or Kneser-Ney) and verifies how many draft tokens agree
/// with the `FluencyTransformer` top-p/top-k target distribution in a single
/// incremental KV-cached pass, rolling back cleanly at the first mismatch.
pub struct SpeculativeDecoder;

impl SpeculativeDecoder {
    pub fn verify_draft(
        model: &FluencyTransformer,
        tokenizer: &HybridTokenizer,
        kv: &mut IncrementalKvCache,
        left_context: &str,
        draft_suffix: &str,
        mode: InputMode,
        lang: LanguageTag,
        top_k_accept: usize,
    ) -> Result<SpeculativeVerifyResult> {
        let prompt = tokenizer.encode_with_tags(
            left_context,
            mode,
            lang,
            model.config.max_seq_len.saturating_sub(16),
        );
        let (mut logits, _, _) = model.forward_incremental(&prompt, kv)?;
        let base_len = kv.cached_tokens.len();

        let draft_tokens = tokenizer.encode_raw(draft_suffix);
        if draft_tokens.is_empty() {
            return Ok(SpeculativeVerifyResult {
                draft_text: draft_suffix.to_string(),
                accepted_prefix_tokens: 0,
                accepted_text: String::new(),
                mean_log_prob: 0.0,
                acceptance_rate: 0.0,
            });
        }

        let mut accepted = Vec::new();
        let mut lp_sum = 0.0_f32;
        let mut pos = base_len;

        for &dtid in &draft_tokens {
            if pos + 1 >= model.config.max_seq_len {
                break;
            }
            let mut probs = logits.clone();
            softmax_inplace(&mut probs);

            let safe_dtid = dtid.min(model.config.vocab_size - 1);
            let target_p = probs[safe_dtid];

            // Accept if draft token lies within top-k predicted tokens or prob >= 0.05
            let mut rank = 1usize;
            for &p in &probs {
                if p > target_p {
                    rank += 1;
                }
            }
            if rank > top_k_accept && target_p < 0.05 {
                break;
            }

            accepted.push(safe_dtid);
            lp_sum += target_p.max(1e-9).ln();

            let hidden = model.step_token_with_kv(safe_dtid, pos, kv);
            kv.commit_token(safe_dtid);
            pos += 1;

            // Next step logits
            let d = model.config.d_model;
            let sq: f32 = hidden.iter().map(|&v| v * v).sum();
            let inv = 1.0 / (sq / (d as f32) + 1e-5).sqrt();
            logits = vec![0.0_f32; model.config.vocab_size];
            for v_idx in 0..model.config.vocab_size {
                let emb = model.wte.val.row(v_idx);
                let mut dot = 0.0_f32;
                for c in 0..d {
                    dot += hidden[c] * inv * model.rms_final.val.data[c] * emb[c];
                }
                logits[v_idx] = dot;
            }
        }

        kv.truncate_to(base_len);
        let accepted_text = tokenizer.decode_lossy(&accepted);
        let acc_rate = accepted.len() as f64 / (draft_tokens.len().max(1) as f64);

        Ok(SpeculativeVerifyResult {
            draft_text: draft_suffix.to_string(),
            accepted_prefix_tokens: accepted.len(),
            accepted_text,
            mean_log_prob: if accepted.is_empty() {
                -9.0
            } else {
                lp_sum / (accepted.len() as f32)
            },
            acceptance_rate: acc_rate,
        })
    }
}
