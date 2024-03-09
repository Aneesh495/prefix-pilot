use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

/// Interpolated Modified Kneser-Ney 3-gram language model with absolute
/// discounting (`d1`, `d2`, `d3+`) and continuation counts.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModifiedKneserNey {
    unigrams: HashMap<String, u64>,
    bigrams: HashMap<(String, String), u64>,
    trigrams: HashMap<(String, String, String), u64>,
    /// Number of unique left contexts `u` preceding `w`: `|{u : c(u, w) > 0}|`.
    continuation_left_uni: HashMap<String, usize>,
    /// Number of distinct words `w` following `h`: `|{w : c(h, w) > 0}|`.
    follower_count_uni: HashMap<String, usize>,
    follower_count_bi: HashMap<(String, String), usize>,
    total_bigram_types: usize,
    d1: f64,
    d2: f64,
    d3_plus: f64,
}

impl Default for ModifiedKneserNey {
    fn default() -> Self {
        Self {
            unigrams: HashMap::new(),
            bigrams: HashMap::new(),
            trigrams: HashMap::new(),
            continuation_left_uni: HashMap::new(),
            follower_count_uni: HashMap::new(),
            follower_count_bi: HashMap::new(),
            total_bigram_types: 0,
            d1: 0.45,
            d2: 0.65,
            d3_plus: 0.80,
        }
    }
}

impl ModifiedKneserNey {
    pub fn train(&mut self, docs: &[&str]) {
        let mut left_sets: HashMap<String, HashSet<String>> = HashMap::new();
        let mut right_uni_sets: HashMap<String, HashSet<String>> = HashMap::new();
        let mut right_bi_sets: HashMap<(String, String), HashSet<String>> = HashMap::new();

        for doc in docs {
            let tokens: Vec<String> = doc
                .split_whitespace()
                .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric() && c != '_'))
                .filter(|w| !w.is_empty())
                .map(|w| w.to_lowercase())
                .collect();

            for i in 0..tokens.len() {
                *self.unigrams.entry(tokens[i].clone()).or_insert(0) += 1;
                if i >= 1 {
                    let prev = tokens[i - 1].clone();
                    let curr = tokens[i].clone();
                    *self.bigrams.entry((prev.clone(), curr.clone())).or_insert(0) += 1;
                    left_sets.entry(curr.clone()).or_default().insert(prev.clone());
                    right_uni_sets.entry(prev).or_default().insert(curr);
                }
                if i >= 2 {
                    let p2 = tokens[i - 2].clone();
                    let p1 = tokens[i - 1].clone();
                    let curr = tokens[i].clone();
                    *self
                        .trigrams
                        .entry((p2.clone(), p1.clone(), curr.clone()))
                        .or_insert(0) += 1;
                    right_bi_sets.entry((p2, p1)).or_default().insert(curr);
                }
            }
        }

        self.total_bigram_types = self.bigrams.len().max(1);
        for (w, set) in left_sets {
            self.continuation_left_uni.insert(w, set.len());
        }
        for (h, set) in right_uni_sets {
            self.follower_count_uni.insert(h, set.len());
        }
        for (h, set) in right_bi_sets {
            self.follower_count_bi.insert(h, set.len());
        }
    }

    fn discount_for(&self, count: u64) -> f64 {
        match count {
            0 => 0.0,
            1 => self.d1,
            2 => self.d2,
            _ => self.d3_plus,
        }
    }

    pub fn prob_unigram_cont(&self, w: &str) -> f64 {
        let cont = self
            .continuation_left_uni
            .get(&w.to_lowercase())
            .copied()
            .unwrap_or(0) as f64;
        ((cont + 0.5) / (self.total_bigram_types as f64 + 1.0)).clamp(1e-7, 1.0)
    }

    pub fn prob_bigram(&self, prev1: &str, w: &str) -> f64 {
        let p1 = prev1.to_lowercase();
        let wl = w.to_lowercase();
        let p_cont = self.prob_unigram_cont(&wl);
        let c_p1 = self.unigrams.get(&p1).copied().unwrap_or(0);
        if c_p1 == 0 {
            return p_cont;
        }
        let c_bi = self.bigrams.get(&(p1.clone(), wl)).copied().unwrap_or(0);
        let followers = self.follower_count_uni.get(&p1).copied().unwrap_or(1) as f64;
        let d = self.discount_for(c_bi);
        let first = ((c_bi as f64) - d).max(0.0) / (c_p1 as f64);
        let lambda = (self.d1 * followers) / (c_p1 as f64);
        (first + lambda * p_cont).clamp(1e-8, 1.0)
    }

    pub fn prob_trigram(&self, prev2: Option<&str>, prev1: Option<&str>, w: &str) -> f64 {
        let Some(p1) = prev1 else {
            return self.prob_unigram_cont(w);
        };
        let p_bi = self.prob_bigram(p1, w);
        let Some(p2) = prev2 else {
            return p_bi;
        };
        let p2l = p2.to_lowercase();
        let p1l = p1.to_lowercase();
        let wl = w.to_lowercase();
        let c_ctx = self.bigrams.get(&(p2l.clone(), p1l.clone())).copied().unwrap_or(0);
        if c_ctx == 0 {
            return p_bi;
        }
        let c_tri = self
            .trigrams
            .get(&(p2l.clone(), p1l.clone(), wl))
            .copied()
            .unwrap_or(0);
        let followers = self
            .follower_count_bi
            .get(&(p2l, p1l))
            .copied()
            .unwrap_or(1) as f64;
        let d = self.discount_for(c_tri);
        let first = ((c_tri as f64) - d).max(0.0) / (c_ctx as f64);
        let lambda = (self.d1 * followers) / (c_ctx as f64);
        (first + lambda * p_bi).clamp(1e-8, 1.0)
    }

    pub fn log_prob(&self, prev2: Option<&str>, prev1: Option<&str>, w: &str) -> f64 {
        self.prob_trigram(prev2, prev1, w).ln()
    }
}
