use pp_types::{Candidate, CasePolicy};
use pp_unicode::fold_diacritics_and_case;
use std::collections::HashMap;
use unicode_segmentation::UnicodeSegmentation;

/// Trims overlapping suffix from `insert_text` when `right_suffix` immediately
/// follows the cursor (e.g. cursor midword `func|tion` + completion `functional` -> `al`).
pub fn apply_suffix_agreement(
    insert_text: &str,
    right_suffix: &str,
    require_agreement: bool,
) -> (String, f32) {
    if right_suffix.is_empty() || insert_text.is_empty() || !require_agreement {
        return (insert_text.to_string(), 1.0);
    }
    let lower_ins = insert_text.to_lowercase();
    let lower_right = right_suffix.to_lowercase();

    // Check if the insertion ends with `right_suffix`, or overlaps with its prefix
    if lower_ins.ends_with(&lower_right) && insert_text.len() >= right_suffix.len() {
        let cut = insert_text.len() - right_suffix.len();
        if insert_text.is_char_boundary(cut) {
            return (insert_text[..cut].to_string(), 0.95);
        }
    }
    // Check overlap between tail of `insert_text` and head of `right_suffix`
    let right_chars: Vec<char> = right_suffix.chars().collect();
    let ins_chars: Vec<char> = insert_text.chars().collect();
    let max_ov = right_chars.len().min(ins_chars.len());
    for ov in (1..=max_ov).rev() {
        let tail_matches = ins_chars[ins_chars.len() - ov..]
            .iter()
            .zip(right_chars[..ov].iter())
            .all(|(a, b)| a.to_lowercase().eq(b.to_lowercase()));
        if tail_matches {
            let trimmed: String = ins_chars[..ins_chars.len() - ov].iter().collect();
            return (trimmed, 0.85);
        }
    }

    (insert_text.to_string(), 0.45)
}

/// Adapts candidate casing to `CasePolicy` and user prefix casing.
pub fn apply_case_policy(
    typed_prefix: &str,
    full_surface: &str,
    policy: CasePolicy,
) -> String {
    if typed_prefix.is_empty() || full_surface.is_empty() {
        return full_surface.to_string();
    }
    match policy {
        CasePolicy::CaseSensitive => full_surface.to_string(),
        CasePolicy::CaseInsensitive => full_surface.to_string(),
        CasePolicy::SmartCase => {
            let all_upper = typed_prefix.chars().all(|c| !c.is_alphabetic() || c.is_uppercase());
            let first_upper = typed_prefix.chars().next().is_some_and(|c| c.is_uppercase());
            if all_upper && typed_prefix.chars().any(|c| c.is_alphabetic()) {
                full_surface.to_uppercase()
            } else if first_upper {
                let mut chars = full_surface.chars();
                match chars.next() {
                    Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
                    None => String::new(),
                }
            } else {
                full_surface.to_string()
            }
        }
    }
}

/// Deduplicates candidates sharing the same effective `(replace_left_bytes, folded_insert)`
/// while merging multi-source score signals (e.g. if both Trie and LM agree).
pub fn deduplicate_candidates(candidates: Vec<Candidate>, case_policy: CasePolicy) -> Vec<Candidate> {
    let mut best_by_key: HashMap<(usize, String), Candidate> = HashMap::new();
    for cand in candidates {
        if cand.insert_text.is_empty() && cand.replace_left_bytes == 0 {
            continue;
        }
        let norm_ins = match case_policy {
            CasePolicy::CaseSensitive => cand.insert_text.clone(),
            CasePolicy::CaseInsensitive | CasePolicy::SmartCase => {
                fold_diacritics_and_case(&cand.insert_text)
            }
        };
        let key = (cand.replace_left_bytes, norm_ins);
        match best_by_key.get_mut(&key) {
            Some(existing) => {
                // Merge strongest signal from duplicate sources
                existing.breakdown.trie_prior = existing.breakdown.trie_prior.max(cand.breakdown.trie_prior);
                existing.breakdown.vault_recency_score = existing
                    .breakdown
                    .vault_recency_score
                    .max(cand.breakdown.vault_recency_score);
                existing.breakdown.corpus_bm25_score = existing
                    .breakdown
                    .corpus_bm25_score
                    .max(cand.breakdown.corpus_bm25_score);
                existing.breakdown.lm_log_prob = existing.breakdown.lm_log_prob.max(cand.breakdown.lm_log_prob);
                existing.breakdown.ngram_log_prob = existing
                    .breakdown
                    .ngram_log_prob
                    .max(cand.breakdown.ngram_log_prob);
                if cand.breakdown.reranker_logit > existing.breakdown.reranker_logit {
                    existing.display_text = cand.display_text;
                    existing.insert_text = cand.insert_text;
                    existing.primary_source = cand.primary_source;
                    existing.breakdown.reranker_logit = cand.breakdown.reranker_logit;
                }
            }
            None => {
                best_by_key.insert(key, cand);
            }
        }
    }
    best_by_key.into_values().collect()
}

/// Calibrates candidate confidence in `[0.05, 0.99]` using softmax probability over
/// reranker logits combined with raw feature support.
pub fn calibrate_confidences(candidates: &mut [Candidate]) {
    if candidates.is_empty() {
        return;
    }
    let max_logit = candidates
        .iter()
        .map(|c| c.breakdown.reranker_logit)
        .fold(f32::NEG_INFINITY, f32::max);
    let mut exps: Vec<f32> = candidates
        .iter()
        .map(|c| ((c.breakdown.reranker_logit - max_logit) * 0.85).exp())
        .collect();
    let sum: f32 = exps.iter().sum::<f32>().max(1e-6);
    for (c, e) in candidates.iter_mut().zip(exps.iter_mut()) {
        let p = *e / sum;
        let support_bonus = (c.breakdown.trie_prior * 0.04
            + c.breakdown.vault_recency_score * 0.05
            + c.breakdown.corpus_bm25_score * 0.03)
            .clamp(0.0, 0.25);
        c.confidence = (0.15 + 0.72 * p + support_bonus).clamp(0.05, 0.98);
    }
}

/// Extracts the first `max_tokens` (space-delimited words or single grapheme step)
/// from `insert_text` for partial multi-token acceptance (`Ctrl+Right`).
pub fn slice_partial_tokens(insert_text: &str, token_count: usize) -> String {
    if insert_text.is_empty() || token_count == 0 {
        return String::new();
    }
    let mut tokens_seen = 0usize;
    let mut in_space = false;
    let mut end_byte = 0usize;

    for (idx, g) in insert_text.grapheme_indices(true) {
        let is_ws = g.chars().all(char::is_whitespace);
        if is_ws {
            if !in_space && end_byte > 0 {
                tokens_seen += 1;
                if tokens_seen >= token_count {
                    end_byte = idx + g.len();
                    break;
                }
            }
            in_space = true;
        } else {
            in_space = false;
        }
        end_byte = idx + g.len();
    }
    insert_text[..end_byte].to_string()
}
