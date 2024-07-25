use pp_types::{Candidate, PredictionBatch};
use serde::{Deserialize, Serialize};

/// Attribution share of a single subsystem signal in a candidate's ranking decision.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FeatureContribution {
    pub factor_name: String,
    pub raw_value: f64,
    pub weighted_impact: f64,
    pub share_pct: f64,
}

/// Complete human-readable explanation for why one candidate appears at its rank.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CandidateExplanation {
    pub candidate_id: String,
    pub rank: usize,
    pub display_text: String,
    pub confidence: f32,
    pub primary_source: String,
    pub dominant_reason: String,
    pub contributions: Vec<FeatureContribution>,
}

/// Counterfactual comparison explaining why candidate #1 outranked candidate #2.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairwiseMarginComparison {
    pub winner_text: String,
    pub runner_up_text: String,
    pub total_logit_margin: f64,
    pub top_deciding_factor: String,
    pub factor_deltas: Vec<(String, f64)>,
}

/// Batch-level explanation report emitted for CLI diagnostics and Web UI drawers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchExplanationReport {
    pub batch_id: String,
    pub mode: String,
    pub budget_status: String,
    pub candidate_explanations: Vec<CandidateExplanation>,
    pub top_pair_comparison: Option<PairwiseMarginComparison>,
}

/// Generates calibrated per-candidate attribution breakdowns and counterfactual
/// winner-vs-runner-up comparisons from a `PredictionBatch`.
pub struct SuggestionExplainer;

impl SuggestionExplainer {
    pub fn explain_batch(batch: &PredictionBatch) -> BatchExplanationReport {
        let candidate_explanations: Vec<CandidateExplanation> = batch
            .candidates
            .iter()
            .enumerate()
            .map(|(idx, c)| Self::explain_candidate(c, idx + 1))
            .collect();

        let top_pair_comparison = if batch.candidates.len() >= 2 {
            Some(Self::compare_top_two(&batch.candidates[0], &batch.candidates[1]))
        } else {
            None
        };

        BatchExplanationReport {
            batch_id: batch.batch_id.clone(),
            mode: format!("{:?}", batch.mode),
            budget_status: format!("{:?}", batch.budget_status),
            candidate_explanations,
            top_pair_comparison,
        }
    }

    pub fn explain_candidate(c: &Candidate, rank: usize) -> CandidateExplanation {
        let b = &c.breakdown;
        let raw_factors = [
            ("Trie Prefix Prior", b.trie_prior as f64, 0.45 * b.trie_prior as f64),
            (
                "Personal Vault Recency",
                b.vault_recency_score as f64,
                0.70 * b.vault_recency_score as f64,
            ),
            (
                "Safe Corpus BM25",
                b.corpus_bm25_score as f64,
                0.55 * b.corpus_bm25_score as f64,
            ),
            (
                "Neural LM LogProb",
                b.lm_log_prob as f64,
                0.40 * (b.lm_log_prob as f64 + 9.0).max(0.0),
            ),
            (
                "N-gram Margin",
                b.ngram_log_prob as f64,
                0.80 * (b.ngram_log_prob as f64 + 9.0).max(0.0),
            ),
            (
                "Keyboard Proximity",
                b.keyboard_proximity_score as f64,
                0.60 * b.keyboard_proximity_score as f64,
            ),
            (
                "Suffix Boundary Fit",
                b.suffix_agreement_score as f64,
                0.50 * b.suffix_agreement_score as f64,
            ),
            (
                "Domain Alignment",
                b.domain_match_score as f64,
                0.35 * b.domain_match_score as f64,
            ),
            (
                "Edit Distance Penalty",
                b.edit_distance_cost as f64,
                -0.90 * b.edit_distance_cost as f64,
            ),
        ];

        let total_abs: f64 = raw_factors
            .iter()
            .map(|(_, _, imp)| imp.abs())
            .sum::<f64>()
            .max(1e-6);

        let mut contributions: Vec<FeatureContribution> = raw_factors
            .iter()
            .map(|(name, raw, imp)| FeatureContribution {
                factor_name: (*name).to_string(),
                raw_value: *raw,
                weighted_impact: *imp,
                share_pct: (imp.abs() / total_abs) * 100.0,
            })
            .collect();
        contributions.sort_by(|a, b| b.weighted_impact.abs().total_cmp(&a.weighted_impact.abs()));

        let dominant_reason = contributions
            .iter()
            .find(|f| f.weighted_impact > 0.0)
            .map(|f| format!("Driven primarily by {} ({:.1}% attribution)", f.factor_name, f.share_pct))
            .unwrap_or_else(|| "Fallback lexical prior".to_string());

        CandidateExplanation {
            candidate_id: c.candidate_id.clone(),
            rank,
            display_text: c.display_text.clone(),
            confidence: c.confidence,
            primary_source: format!("{:?}", c.primary_source),
            dominant_reason,
            contributions,
        }
    }

    pub fn compare_top_two(winner: &Candidate, runner_up: &Candidate) -> PairwiseMarginComparison {
        let w = &winner.breakdown;
        let r = &runner_up.breakdown;
        let mut factor_deltas = vec![
            ("Trie Prefix Prior".to_string(), 0.45 * (w.trie_prior - r.trie_prior) as f64),
            (
                "Vault Recency".to_string(),
                0.70 * (w.vault_recency_score - r.vault_recency_score) as f64,
            ),
            (
                "Corpus BM25".to_string(),
                0.55 * (w.corpus_bm25_score - r.corpus_bm25_score) as f64,
            ),
            (
                "N-gram LogProb".to_string(),
                0.80 * (w.ngram_log_prob - r.ngram_log_prob) as f64,
            ),
            (
                "Neural LM LogProb".to_string(),
                0.40 * (w.lm_log_prob - r.lm_log_prob) as f64,
            ),
            (
                "Edit Penalty Advantage".to_string(),
                -0.90 * (w.edit_distance_cost - r.edit_distance_cost) as f64,
            ),
        ];
        factor_deltas.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
        let top_deciding = factor_deltas
            .first()
            .map(|(n, d)| format!("{} ({:+.3})", n, d))
            .unwrap_or_default();

        PairwiseMarginComparison {
            winner_text: winner.display_text.clone(),
            runner_up_text: runner_up.display_text.clone(),
            total_logit_margin: (w.reranker_logit - r.reranker_logit) as f64,
            top_deciding_factor: top_deciding,
            factor_deltas,
        }
    }
}
