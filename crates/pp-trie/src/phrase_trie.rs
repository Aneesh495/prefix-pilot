use pp_types::InputMode;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhraseMatch {
    pub phrase: String,
    pub frequency: u64,
    pub pmi_score: f64,
    pub token_count: usize,
}

/// Multi-word phrase & collocation index storing 2..=5-word continuations
/// ranked by frequency and Pointwise Mutual Information (PMI).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PhraseContinuationTrie {
    unigram_counts: HashMap<String, u64>,
    phrase_counts: HashMap<Vec<String>, (u64, InputMode)>,
    total_tokens: u64,
}

impl PhraseContinuationTrie {
    pub fn observe_document(&mut self, text: &str, mode: InputMode) {
        let words: Vec<String> = text
            .split_whitespace()
            .map(|w| w.trim_matches(|c: char| c == ',' || c == ';'))
            .filter(|w| !w.is_empty())
            .map(|w| w.to_lowercase())
            .collect();
        for w in &words {
            *self.unigram_counts.entry(w.clone()).or_insert(0) += 1;
            self.total_tokens += 1;
        }
        for n in 2..=4 {
            for win in words.windows(n) {
                let key = win.to_vec();
                let e = self.phrase_counts.entry(key).or_insert((0, mode));
                e.0 += 1;
            }
        }
    }

    pub fn predict_phrase_continuations(
        &self,
        prev_word: Option<&str>,
        current_prefix: &str,
        mode: InputMode,
        top_k: usize,
    ) -> Vec<PhraseMatch> {
        if current_prefix.is_empty() || top_k == 0 {
            return Vec::new();
        }
        let pref_l = current_prefix.to_lowercase();
        let prev_l = prev_word.map(|p| p.to_lowercase());
        let tot = self.total_tokens.max(1) as f64;
        let mut hits = Vec::new();

        for (seq, &(freq, p_mode)) in &self.phrase_counts {
            if seq.len() < 2 {
                continue;
            }
            let (match_slice, ctx_bonus) = if let Some(pl) = &prev_l {
                if seq[0] == *pl && seq[1].starts_with(&pref_l) {
                    (&seq[1..], 1.55)
                } else if seq[0].starts_with(&pref_l) {
                    (&seq[..], 1.0)
                } else {
                    continue;
                }
            } else if seq[0].starts_with(&pref_l) {
                (&seq[..], 1.0)
            } else {
                continue;
            };

            let phrase = match_slice.join(" ");
            if phrase.len() <= current_prefix.len() {
                continue;
            }
            let p_phrase = (freq as f64) / tot;
            let p_prod: f64 = match_slice
                .iter()
                .map(|w| (self.unigram_counts.get(w).copied().unwrap_or(1) as f64) / tot)
                .product::<f64>()
                .max(1e-12);
            let pmi = (p_phrase / p_prod).max(1e-6).ln();
            let mode_mult = if p_mode == mode { 1.25 } else { 0.85 };

            hits.push(PhraseMatch {
                phrase,
                frequency: freq,
                pmi_score: (pmi + (freq as f64).ln_1p()) * ctx_bonus * mode_mult,
                token_count: match_slice.len(),
            });
        }

        hits.sort_by(|a, b| {
            b.pmi_score
                .partial_cmp(&a.pmi_score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.phrase.cmp(&b.phrase))
        });
        hits.truncate(top_k);
        hits
    }
}
