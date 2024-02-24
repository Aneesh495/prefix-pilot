use crate::pipeline::PrefixPilotEngine;
use pp_types::{
    InputMode, KeystrokeCreditReport, LanguageTag, Result, SimulatedPolicyConfig, TraceSession,
};
use serde::{Deserialize, Serialize};
use unicode_segmentation::UnicodeSegmentation;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimulationSummary {
    pub doc_id: String,
    pub mode: InputMode,
    pub language: LanguageTag,
    pub target_text: String,
    pub credit_report: KeystrokeCreditReport,
    pub mrr_sum: f64,
    pub prediction_queries: usize,
    pub p50_latency_us: u64,
    pub p95_latency_us: u64,
    pub baseline_freq_mrr_sum: f64,
    pub baseline_ngram_mrr_sum: f64,
    pub trace: TraceSession,
}

/// Simulates human entry of `target_text` under `policy` using a real
/// `PrefixPilotEngine` instance. Explicitly marked `SimulatedEvaluation` so
/// simulated acceptance is never mixed with observed live UI/CLI savings.
pub fn simulate_document_entry(
    engine: &mut PrefixPilotEngine,
    doc_id: &str,
    target_text: &str,
    mode: InputMode,
    language: LanguageTag,
    policy: &SimulatedPolicyConfig,
) -> Result<SimulationSummary> {
    engine.switch_mode(mode, language);
    let target_graphemes: Vec<&str> = target_text.graphemes(true).collect();
    let mut cursor_target_idx = 0usize;
    let mut mrr_sum = 0.0_f64;
    let mut baseline_freq_mrr_sum = 0.0_f64;
    let mut baseline_ngram_mrr_sum = 0.0_f64;
    let mut queries = 0usize;

    while cursor_target_idx < target_graphemes.len() {
        let g = target_graphemes[cursor_target_idx];
        engine.apply_insert(g)?;
        cursor_target_idx += 1;

        // Predict after typing at least 2 characters of a word
        let left = engine.buffer.left_context_window(64);
        let cur_word: String = left
            .chars()
            .rev()
            .take_while(|c| c.is_alphanumeric() || *c == '_')
            .collect::<String>()
            .chars()
            .rev()
            .collect();

        if cur_word.chars().count() < 2 || cursor_target_idx >= target_graphemes.len() {
            continue;
        }

        // Determine remainder of the target word/phrase for fair MRR & simulation check
        let rem_str: String = target_graphemes[cursor_target_idx..].concat();
        let next_word_rem: String = rem_str
            .chars()
            .take_while(|c| c.is_alphanumeric() || *c == '_')
            .collect();
        if next_word_rem.is_empty() {
            continue;
        }
        let target_full_word = format!("{}{}", cur_word, next_word_rem);

        // Score baselines on the exact same prefix
        queries += 1;
        let freq_hits = engine.freq_baseline.top_prefix(&cur_word, 6);
        if let Some(pos) = freq_hits
            .iter()
            .position(|(w, _)| w.eq_ignore_ascii_case(&target_full_word))
        {
            baseline_freq_mrr_sum += 1.0 / ((pos + 1) as f64);
        }

        let words_before: Vec<&str> = left.split_whitespace().collect();
        let prev1 = if words_before.len() >= 2 {
            Some(words_before[words_before.len() - 2])
        } else {
            None
        };
        let prev2 = if words_before.len() >= 3 {
            Some(words_before[words_before.len() - 3])
        } else {
            None
        };
        let ng_hits = engine
            .ngram_baseline
            .predict_prefix(prev2, prev1, &cur_word, 6);
        if let Some(pos) = ng_hits
            .iter()
            .position(|(w, _)| w.eq_ignore_ascii_case(&target_full_word))
        {
            baseline_ngram_mrr_sum += 1.0 / ((pos + 1) as f64);
        }

        // Run real PrefixPilotEngine prediction
        let batch = engine.predict()?;
        if let Some(pos) = batch.candidates.iter().position(|c| {
            c.replace_left_bytes == 0 && rem_str.starts_with(&c.insert_text) && !c.insert_text.is_empty()
        }) {
            mrr_sum += 1.0 / ((pos + 1) as f64);
            let cand = &batch.candidates[pos];
            if pos < policy.accept_top_k && cand.confidence >= policy.min_confidence_to_accept {
                let gain_g = cand.insert_text.graphemes(true).count();
                if gain_g > 0 && cursor_target_idx + gain_g <= target_graphemes.len() {
                    engine.accept_candidate(&batch.batch_id, &cand.candidate_id, None)?;
                    cursor_target_idx += gain_g;
                }
            } else {
                engine.reject_batch(&batch.batch_id, "below_confidence_or_rank");
            }
        } else if !batch.candidates.is_empty() {
            engine.reject_batch(&batch.batch_id, "no_prefix_match");
        }
    }

    let report = engine.credit_report();
    let p50 = engine.telemetry.p50_latency_us();
    let p95 = engine.telemetry.p95_latency_us();
    let trace = engine.export_trace();

    Ok(SimulationSummary {
        doc_id: doc_id.to_string(),
        mode,
        language,
        target_text: target_text.to_string(),
        credit_report: report,
        mrr_sum,
        prediction_queries: queries,
        p50_latency_us: p50,
        p95_latency_us: p95,
        baseline_freq_mrr_sum,
        baseline_ngram_mrr_sum,
        trace,
    })
}
