use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Pure frequency baseline for fair G02 comparison against neural + reranker paths.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FrequencyBaseline {
    counts: HashMap<String, u64>,
    total: u64,
}

impl FrequencyBaseline {
    pub fn observe_tokens<'a>(&mut self, tokens: impl IntoIterator<Item = &'a str>) {
        for tok in tokens {
            if !tok.is_empty() {
                *self.counts.entry(tok.to_string()).or_insert(0) += 1;
                self.total += 1;
            }
        }
    }

    pub fn top_prefix(&self, prefix: &str, top_k: usize) -> Vec<(String, f64)> {
        if prefix.is_empty() {
            return Vec::new();
        }
        let lower = prefix.to_lowercase();
        let mut hits: Vec<(String, f64)> = self
            .counts
            .iter()
            .filter(|(k, _)| k.to_lowercase().starts_with(&lower))
            .map(|(k, &c)| {
                let p = (c as f64 + 1e-6) / (self.total.max(1) as f64);
                (k.clone(), p.ln())
            })
            .collect();
        hits.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        hits.truncate(top_k);
        hits
    }

    pub fn log_prob(&self, token: &str) -> f64 {
        let c = self.counts.get(token).copied().unwrap_or(0) as f64;
        ((c + 0.5) / (self.total as f64 + 0.5 * (self.counts.len().max(1) as f64))).ln()
    }
}

/// Smoothed Stupid-Backoff word-level N-gram (1..=3-gram) baseline for G02 comparison.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct NgramBaseline {
    unigrams: HashMap<String, u64>,
    bigrams: HashMap<(String, String), u64>,
    trigrams: HashMap<(String, String, String), u64>,
    total_tokens: u64,
}

impl NgramBaseline {
    pub fn train_on_corpus(&mut self, docs: &[&str]) {
        for doc in docs {
            let tokens: Vec<String> = doc
                .split_whitespace()
                .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric() && c != '_' && c != '\''))
                .filter(|w| !w.is_empty())
                .map(|w| w.to_lowercase())
                .collect();
            for i in 0..tokens.len() {
                *self.unigrams.entry(tokens[i].clone()).or_insert(0) += 1;
                self.total_tokens += 1;
                if i >= 1 {
                    *self
                        .bigrams
                        .entry((tokens[i - 1].clone(), tokens[i].clone()))
                        .or_insert(0) += 1;
                }
                if i >= 2 {
                    *self
                        .trigrams
                        .entry((tokens[i - 2].clone(), tokens[i - 1].clone(), tokens[i].clone()))
                        .or_insert(0) += 1;
                }
            }
        }
    }

    pub fn score_next(&self, prev2: Option<&str>, prev1: Option<&str>, candidate: &str) -> f64 {
        let cand_l = candidate.to_lowercase();
        let alpha = 0.4_f64;
        if let (Some(p2), Some(p1)) = (prev2, prev1) {
            let p2l = p2.to_lowercase();
            let p1l = p1.to_lowercase();
            if let Some(&tri) = self.trigrams.get(&(p2l.clone(), p1l.clone(), cand_l.clone())) {
                let bi_den = self.bigrams.get(&(p2l, p1l)).copied().unwrap_or(1).max(1);
                return (tri as f64 / bi_den as f64).ln();
            }
        }
        if let Some(p1) = prev1 {
            let p1l = p1.to_lowercase();
            if let Some(&bi) = self.bigrams.get(&(p1l.clone(), cand_l.clone())) {
                let uni_den = self.unigrams.get(&p1l).copied().unwrap_or(1).max(1);
                return (alpha * (bi as f64 / uni_den as f64)).ln();
            }
        }
        let uni = self.unigrams.get(&cand_l).copied().unwrap_or(0) as f64;
        let p = (uni + 0.5) / (self.total_tokens as f64 + 0.5 * (self.unigrams.len().max(1) as f64));
        (alpha * alpha * p).ln()
    }

    pub fn predict_prefix(
        &self,
        prev2: Option<&str>,
        prev1: Option<&str>,
        prefix: &str,
        top_k: usize,
    ) -> Vec<(String, f64)> {
        let lower_prefix = prefix.to_lowercase();
        let mut candidates: Vec<(String, f64)> = self
            .unigrams
            .keys()
            .filter(|tok| lower_prefix.is_empty() || tok.starts_with(&lower_prefix))
            .map(|tok| {
                let s = self.score_next(prev2, prev1, tok);
                (tok.clone(), s)
            })
            .collect();
        candidates.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        candidates.truncate(top_k);
        candidates
    }
}
