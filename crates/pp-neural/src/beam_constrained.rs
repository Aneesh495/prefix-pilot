use crate::kv_cache::IncrementalKvCache;
use crate::tensor::softmax_inplace;
use crate::token_lattice::SuffixConstraintMask;
use crate::tokenizer::HybridTokenizer;
use crate::transformer::FluencyTransformer;
use pp_types::{InputMode, LanguageTag, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

/// Hyperparameters governing constrained beam search with length normalization
/// and no-repeat bigram blocking.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConstrainedBeamConfig {
    pub beam_width: usize,
    pub max_new_tokens: usize,
    pub length_penalty_alpha: f64,
    pub block_repeat_bigrams: bool,
}

impl Default for ConstrainedBeamConfig {
    fn default() -> Self {
        Self {
            beam_width: 3,
            max_new_tokens: 8,
            length_penalty_alpha: 0.7,
            block_repeat_bigrams: true,
        }
    }
}

/// One decoded constrained completion with normalized length-adjusted log probability.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConstrainedHypothesis {
    pub text: String,
    pub token_ids: Vec<usize>,
    pub raw_log_prob: f64,
    pub length_normalized_score: f64,
}

/// Lexically & suffix-constrained incremental KV beam decoder enforcing exact
/// prefix continuation alignment and anti-repetition guards.
pub struct ConstrainedBeamDecoder;

impl ConstrainedBeamDecoder {
    pub fn decode_constrained(
        model: &FluencyTransformer,
        tokenizer: &HybridTokenizer,
        left_context: &str,
        partial_prefix: &str,
        right_suffix: &str,
        allowed_lexemes: &[String],
        mode: InputMode,
        lang: LanguageTag,
        cfg: &ConstrainedBeamConfig,
    ) -> Result<Vec<ConstrainedHypothesis>> {
        let prompt = tokenizer.encode_with_tags(
            left_context,
            mode,
            lang,
            model.config.max_seq_len.saturating_sub(cfg.max_new_tokens + 4),
        );
        let first_step_mask = SuffixConstraintMask::from_prefix_and_lexicon(
            tokenizer,
            partial_prefix,
            right_suffix,
            allowed_lexemes,
        );

        #[derive(Clone)]
        struct BeamItem {
            seq: Vec<usize>,
            gen_toks: Vec<usize>,
            raw_lp: f64,
            bigrams: HashSet<(usize, usize)>,
        }

        let mut kv = IncrementalKvCache::new(
            model.config.n_layers,
            model.config.d_model,
            model.config.max_seq_len,
        );
        let (mut base_logits, _, _) = model.forward_incremental(&prompt, &mut kv)?;
        first_step_mask.apply_to_logits(&mut base_logits);

        let mut beams = vec![BeamItem {
            seq: prompt.clone(),
            gen_toks: Vec::new(),
            raw_lp: 0.0,
            bigrams: HashSet::new(),
        }];

        for step in 0..cfg.max_new_tokens.max(1) {
            let mut candidates: Vec<BeamItem> = Vec::new();
            for beam in &beams {
                if beam.seq.len() + 1 >= model.config.max_seq_len {
                    candidates.push(beam.clone());
                    continue;
                }
                let mut step_logits = if step == 0 {
                    base_logits.clone()
                } else {
                    let (l, _, _) = model.forward_incremental(&beam.seq, &mut kv)?;
                    l
                };

                if cfg.block_repeat_bigrams && !beam.seq.is_empty() {
                    let prev = *beam.seq.last().unwrap();
                    for tid in 0..step_logits.len() {
                        if beam.bigrams.contains(&(prev, tid)) {
                            step_logits[tid] = -1e9;
                        }
                    }
                }

                let mut probs = step_logits;
                softmax_inplace(&mut probs);

                let mut scored: Vec<(usize, f64)> = probs
                    .iter()
                    .enumerate()
                    .filter(|(tid, p)| *tid >= crate::tokenizer::BYTE_BASE_OFFSET && **p > 1e-6)
                    .map(|(tid, p)| (tid, (*p as f64).ln()))
                    .collect();
                scored.sort_by(|a, b| b.1.total_cmp(&a.1));

                for (tid, lp) in scored.into_iter().take(cfg.beam_width.max(1) * 2) {
                    let mut next = beam.clone();
                    if let Some(&prev) = next.seq.last() {
                        next.bigrams.insert((prev, tid));
                    }
                    next.seq.push(tid);
                    next.gen_toks.push(tid);
                    next.raw_lp += lp;
                    candidates.push(next);
                }
            }

            if candidates.is_empty() {
                break;
            }
            candidates.sort_by(|a, b| {
                length_norm(b.raw_lp, b.gen_toks.len(), cfg.length_penalty_alpha)
                    .total_cmp(&length_norm(a.raw_lp, a.gen_toks.len(), cfg.length_penalty_alpha))
            });
            candidates.truncate(cfg.beam_width.max(1));
            beams = candidates;
        }

        let mut results: Vec<ConstrainedHypothesis> = beams
            .into_iter()
            .filter(|b| !b.gen_toks.is_empty())
            .map(|b| {
                let norm_score = length_norm(b.raw_lp, b.gen_toks.len(), cfg.length_penalty_alpha);
                let text = tokenizer.decode_lossy(&b.gen_toks);
                ConstrainedHypothesis {
                    text,
                    token_ids: b.gen_toks,
                    raw_log_prob: b.raw_lp,
                    length_normalized_score: norm_score,
                }
            })
            .collect();
        results.sort_by(|a, b| b.length_normalized_score.total_cmp(&a.length_normalized_score));
        Ok(results)
    }
}

fn length_norm(raw_lp: f64, len: usize, alpha: f64) -> f64 {
    let denom = ((5.0 + len as f64) / 6.0).powf(alpha.max(0.0));
    raw_lp / denom
}
