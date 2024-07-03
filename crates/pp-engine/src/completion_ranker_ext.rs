use pp_neural::{FluencyTransformer, HybridTokenizer, IncrementalKvCache, SpeculativeDecoder};
use pp_trie::LexiconMembershipFilter;
use pp_types::{Candidate, CandidateKind, CasePolicy, InputMode, LanguageTag};
use pp_unicode::UnicodeCaseEngine;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

/// Audit record capturing why each candidate was adjusted, boosted, or filtered
/// by `CompletionRankerExt`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RankingAuditRow {
    pub candidate_id: String,
    pub original_display: String,
    pub adapted_display: String,
    pub bloom_lexicon_member: bool,
    pub speculative_accepted_tokens: usize,
    pub mmr_diversity_penalty: f64,
    pub regret_risk_penalty: f64,
    pub final_rank_score: f64,
}

/// Final-stage ranking policy combining:
/// 1) Locale-aware SmartCase adaptation (`UnicodeCaseEngine`)
/// 2) O(1) split-block Bloom membership verification (`LexiconMembershipFilter`)
/// 3) Optional draft-verify speculative multi-token confidence boost (`SpeculativeDecoder`)
/// 4) Maximal Marginal Relevance (MMR) lexical diversity to prevent redundant suffix variants
/// 5) Keystroke-regret safety penalty for aggressive long repairs
#[derive(Debug, Clone)]
pub struct CompletionRankerExt {
    pub mmr_lambda: f64,
    pub speculative_boost_weight: f64,
    pub repair_regret_penalty_weight: f64,
    pub bloom_oov_penalty: f64,
}

impl Default for CompletionRankerExt {
    fn default() -> Self {
        Self {
            mmr_lambda: 0.78,
            speculative_boost_weight: 0.14,
            repair_regret_penalty_weight: 0.08,
            bloom_oov_penalty: 0.04,
        }
    }
}

impl CompletionRankerExt {
    /// Post-processes, diversifies, and re-scores `candidates`, returning the reordered
    /// candidates together with per-candidate audit diagnostics.
    #[allow(clippy::too_many_arguments)]
    pub fn rerank_with_diversity_and_case(
        &self,
        candidates: Vec<Candidate>,
        partial_prefix: &str,
        left_context: &str,
        case_policy: CasePolicy,
        mode: InputMode,
        lang: LanguageTag,
        bloom: Option<&LexiconMembershipFilter>,
        verify_top_speculative: Option<(&FluencyTransformer, &HybridTokenizer)>,
    ) -> (Vec<Candidate>, Vec<RankingAuditRow>) {
        if candidates.is_empty() {
            return (Vec::new(), Vec::new());
        }

        let mut kv = verify_top_speculative.map(|(m, _)| {
            IncrementalKvCache::new(m.config.n_layers, m.config.d_model, m.config.max_seq_len)
        });

        struct ScoredItem {
            cand: Candidate,
            orig_display: String,
            bloom_hit: bool,
            spec_tokens: usize,
            regret_pen: f64,
            base_score: f64,
        }

        let mut items: Vec<ScoredItem> = Vec::with_capacity(candidates.len());
        for (idx, mut c) in candidates.into_iter().enumerate() {
            let orig_display = c.display_text.clone();
            let adapted = UnicodeCaseEngine::adapt_candidate_casing(
                partial_prefix,
                &c.display_text,
                if mode == InputMode::Code {
                    CasePolicy::CaseSensitive
                } else {
                    case_policy
                },
                lang,
            );
            c.display_text = adapted;

            let first_word = c
                .display_text
                .split_whitespace()
                .next()
                .unwrap_or(&c.display_text);
            let bloom_hit = bloom
                .map(|b| b.probably_contains(&first_word.to_lowercase()))
                .unwrap_or(true);

            let mut spec_tokens = 0usize;
            let mut spec_bonus = 0.0_f64;
            if idx < 2
                && (c.kind == CandidateKind::MultiToken || c.kind == CandidateKind::PhraseCompletion)
                && !c.insert_text.is_empty()
            {
                if let (Some((model, tok)), Some(ref mut kvc)) = (verify_top_speculative, kv.as_mut())
                {
                    if let Ok(ver) = SpeculativeDecoder::verify_draft(
                        model,
                        tok,
                        kvc,
                        left_context,
                        &c.insert_text,
                        mode,
                        lang,
                        48,
                    ) {
                        spec_tokens = ver.accepted_prefix_tokens;
                        spec_bonus = ver.acceptance_rate * self.speculative_boost_weight;
                    }
                }
            }

            let regret_pen = if c.kind.is_repair() && c.replace_left_bytes > 5 {
                self.repair_regret_penalty_weight * ((c.replace_left_bytes - 5) as f64)
            } else {
                0.0
            };

            let oov_pen = if bloom_hit || mode == InputMode::Code {
                0.0
            } else {
                self.bloom_oov_penalty
            };

            let base_score = c.breakdown.reranker_logit as f64
                + (c.confidence as f64) * 0.25
                + spec_bonus
                - regret_pen
                - oov_pen;
            items.push(ScoredItem {
                cand: c,
                orig_display,
                bloom_hit,
                spec_tokens,
                regret_pen,
                base_score,
            });
        }

        let mut selected: Vec<Candidate> = Vec::with_capacity(items.len());
        let mut audits: Vec<RankingAuditRow> = Vec::with_capacity(items.len());
        let mut used = vec![false; items.len()];

        for _step in 0..items.len() {
            let mut best_idx = None;
            let mut best_mmr = f64::NEG_INFINITY;
            let mut best_div_pen = 0.0;

            for (i, item) in items.iter().enumerate() {
                if used[i] {
                    continue;
                }
                let max_sim = selected
                    .iter()
                    .map(|sel| bigram_jaccard(&sel.display_text, &item.cand.display_text))
                    .fold(0.0_f64, f64::max);
                let mmr = self.mmr_lambda * item.base_score - (1.0 - self.mmr_lambda) * max_sim;
                if mmr > best_mmr {
                    best_mmr = mmr;
                    best_idx = Some(i);
                    best_div_pen = (1.0 - self.mmr_lambda) * max_sim;
                }
            }

            let Some(winner) = best_idx else { break };
            used[winner] = true;
            let w = &items[winner];
            audits.push(RankingAuditRow {
                candidate_id: w.cand.candidate_id.clone(),
                original_display: w.orig_display.clone(),
                adapted_display: w.cand.display_text.clone(),
                bloom_lexicon_member: w.bloom_hit,
                speculative_accepted_tokens: w.spec_tokens,
                mmr_diversity_penalty: best_div_pen,
                regret_risk_penalty: w.regret_pen,
                final_rank_score: best_mmr,
            });
            selected.push(w.cand.clone());
        }

        (selected, audits)
    }
}

fn bigram_jaccard(a: &str, b: &str) -> f64 {
    let al: Vec<char> = a.to_lowercase().chars().collect();
    let bl: Vec<char> = b.to_lowercase().chars().collect();
    if al.len() < 2 || bl.len() < 2 {
        return if al == bl { 1.0 } else { 0.0 };
    }
    let sa: HashSet<(char, char)> = al.windows(2).map(|w| (w[0], w[1])).collect();
    let sb: HashSet<(char, char)> = bl.windows(2).map(|w| (w[0], w[1])).collect();
    let inter = sa.intersection(&sb).count();
    let union = sa.union(&sb).count();
    if union == 0 {
        0.0
    } else {
        inter as f64 / union as f64
    }
}
