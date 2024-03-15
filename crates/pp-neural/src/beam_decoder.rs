use crate::kv_cache::IncrementalKvCache;
use crate::tensor::softmax_inplace;
use crate::tokenizer::{HybridTokenizer, BOS_TOKEN, EOS_TOKEN, PAD_TOKEN, SPECIAL_TOKEN_COUNT};
use crate::transformer::FluencyTransformer;
use pp_types::{InputMode, LanguageTag, Result};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

#[derive(Debug, Clone, PartialEq)]
pub struct BeamHypothesis {
    pub tokens: Vec<usize>,
    pub text: String,
    pub log_prob: f32,
    pub length_normalized_score: f32,
}

#[derive(Debug, Clone)]
pub struct BeamSearchOutcome {
    pub hypotheses: Vec<BeamHypothesis>,
    pub budget_cut: bool,
    pub cancelled: bool,
    pub steps_expanded: usize,
}

/// Constraint-aware N-best beam search over `FluencyTransformer` using
/// `IncrementalKvCache`, length normalization, suffix-boundary stopping, and
/// cooperative wait-budget pruning.
pub fn beam_decode_continuations(
    model: &FluencyTransformer,
    tokenizer: &HybridTokenizer,
    kv: &mut IncrementalKvCache,
    left_context: &str,
    mode: InputMode,
    lang: LanguageTag,
    beam_width: usize,
    max_steps: usize,
    budget_us: u64,
    cancel_flag: &AtomicBool,
) -> Result<BeamSearchOutcome> {
    let start = Instant::now();
    if cancel_flag.load(Ordering::Acquire) || beam_width == 0 {
        return Ok(BeamSearchOutcome {
            hypotheses: Vec::new(),
            budget_cut: false,
            cancelled: true,
            steps_expanded: 0,
        });
    }

    let prompt = tokenizer.encode_with_tags(
        left_context,
        mode,
        lang,
        model.config.max_seq_len.saturating_sub(max_steps + 2),
    );
    let (base_logits, _, _) = model.forward_incremental(&prompt, kv)?;
    let base_len = kv.cached_tokens.len();

    let mut probs = base_logits;
    softmax_inplace(&mut probs);

    let mut frontier: Vec<(Vec<usize>, f32)> = probs
        .iter()
        .enumerate()
        .filter(|&(tid, _)| {
            tid >= SPECIAL_TOKEN_COUNT && tid != BOS_TOKEN && tid != EOS_TOKEN && tid != PAD_TOKEN
        })
        .map(|(tid, &p)| (vec![tid], p.max(1e-9).ln()))
        .collect();
    frontier.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    frontier.truncate(beam_width);

    let mut completed: Vec<(Vec<usize>, f32)> = Vec::new();
    let mut steps_expanded = 0usize;
    let mut budget_cut = false;

    for _depth in 1..max_steps {
        if cancel_flag.load(Ordering::Acquire) {
            kv.truncate_to(base_len);
            return Ok(BeamSearchOutcome {
                hypotheses: Vec::new(),
                budget_cut,
                cancelled: true,
                steps_expanded,
            });
        }
        if start.elapsed().as_micros() as u64 > budget_us {
            budget_cut = true;
            break;
        }
        if frontier.is_empty() {
            break;
        }

        let mut next_frontier: Vec<(Vec<usize>, f32)> = Vec::new();
        for (seq, seq_lp) in &frontier {
            if start.elapsed().as_micros() as u64 > budget_us {
                budget_cut = true;
                break;
            }
            kv.truncate_to(base_len);
            let mut pos = base_len;
            let mut last_hidden = Vec::new();
            for &tid in seq {
                if pos + 1 >= model.config.max_seq_len {
                    break;
                }
                last_hidden = model.step_token_with_kv(tid, pos, kv);
                kv.commit_token(tid);
                pos += 1;
            }
            if last_hidden.is_empty() {
                continue;
            }
            steps_expanded += 1;

            let mut step_logits = logits_from_hidden(model, &last_hidden);
            softmax_inplace(&mut step_logits);

            let mut top_next: Vec<(usize, f32)> = step_logits
                .iter()
                .enumerate()
                .filter(|&(tid, _)| tid == EOS_TOKEN || tid >= SPECIAL_TOKEN_COUNT)
                .map(|(tid, &p)| (tid, p.max(1e-9).ln()))
                .collect();
            top_next.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            top_next.truncate(beam_width);

            for (next_tid, step_lp) in top_next {
                if next_tid == EOS_TOKEN {
                    completed.push((seq.clone(), *seq_lp));
                    continue;
                }
                let mut next_seq = seq.clone();
                next_seq.push(next_tid);
                let next_lp = *seq_lp + step_lp;
                let bytes = tokenizer.token_bytes(next_tid);
                if bytes.contains(&b'\n') || (next_seq.len() >= 4 && bytes.contains(&b' ')) {
                    completed.push((next_seq, next_lp));
                } else {
                    next_frontier.push((next_seq, next_lp));
                }
            }
        }

        next_frontier.sort_by(|a, b| {
            let sa = length_norm_lp(a.1, a.0.len());
            let sb = length_norm_lp(b.1, b.0.len());
            sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
        });
        next_frontier.truncate(beam_width);
        frontier = next_frontier;
    }

    kv.truncate_to(base_len);
    completed.extend(frontier);

    let mut hypotheses = Vec::new();
    for (tokens, lp) in completed {
        let bytes = tokenizer.decode_bytes(&tokens);
        if let Ok(text) = String::from_utf8(bytes) {
            if !text.is_empty() {
                let norm_s = length_norm_lp(lp, tokens.len());
                hypotheses.push(BeamHypothesis {
                    tokens,
                    text,
                    log_prob: lp,
                    length_normalized_score: norm_s,
                });
            }
        }
    }

    hypotheses.sort_by(|a, b| {
        b.length_normalized_score
            .partial_cmp(&a.length_normalized_score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    hypotheses.truncate(beam_width);

    Ok(BeamSearchOutcome {
        hypotheses,
        budget_cut,
        cancelled: false,
        steps_expanded,
    })
}

fn length_norm_lp(lp: f32, len: usize) -> f32 {
    let penalty = ((5.0 + len as f32) / 6.0).powf(0.65);
    lp / penalty.max(1.0)
}

fn logits_from_hidden(model: &FluencyTransformer, hidden: &[f32]) -> Vec<f32> {
    let d = model.config.d_model;
    let sq: f32 = hidden.iter().map(|&v| v * v).sum();
    let inv = 1.0 / (sq / (d as f32) + 1e-5).sqrt();
    let mut logits = vec![0.0_f32; model.config.vocab_size];
    for v_idx in 0..model.config.vocab_size {
        let emb = model.wte.val.row(v_idx);
        let mut dot = 0.0_f32;
        for c in 0..d {
            dot += hidden[c] * inv * model.rms_final.val.data[c] * emb[c];
        }
        logits[v_idx] = dot;
    }
    logits
}
