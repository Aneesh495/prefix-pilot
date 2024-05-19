use pp_unicode::fold_diacritics_and_case;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Tracks a decaying exponential moving window of recent document vocabulary so
/// candidates matching the active topic receive a calibrated contextual prior boost.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextualTopicBias {
    term_weights: HashMap<String, f64>,
    decay_factor: f64,
    max_tracked_terms: usize,
}

impl Default for ContextualTopicBias {
    fn default() -> Self {
        Self::new(0.96, 512)
    }
}

impl ContextualTopicBias {
    pub fn new(decay_factor: f64, max_tracked_terms: usize) -> Self {
        Self {
            term_weights: HashMap::new(),
            decay_factor: decay_factor.clamp(0.5, 0.999),
            max_tracked_terms: max_tracked_terms.max(16),
        }
    }

    pub fn observe_context_window(&mut self, text: &str) {
        for val in self.term_weights.values_mut() {
            *val *= self.decay_factor;
        }
        for raw in text.split_whitespace().rev().take(48) {
            let clean = raw.trim_matches(|c: char| !c.is_alphanumeric() && c != '_');
            if clean.len() < 4 {
                continue;
            }
            let folded = fold_diacritics_and_case(clean);
            *self.term_weights.entry(folded).or_insert(0.0) += 1.0;
        }
        if self.term_weights.len() > self.max_tracked_terms {
            let mut items: Vec<(String, f64)> = self.term_weights.drain().collect();
            items.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            items.truncate(self.max_tracked_terms);
            self.term_weights = items.into_iter().collect();
        }
    }

    pub fn score_term(&self, candidate: &str) -> f64 {
        let mut total = 0.0_f64;
        for part in candidate.split_whitespace() {
            let clean = part.trim_matches(|c: char| !c.is_alphanumeric() && c != '_');
            if clean.is_empty() {
                continue;
            }
            let folded = fold_diacritics_and_case(clean);
            if let Some(&w) = self.term_weights.get(&folded) {
                total += w.ln_1p();
            }
        }
        total.min(3.5)
    }
}
