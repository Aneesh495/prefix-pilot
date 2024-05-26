use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UnigramPiece {
    pub piece: String,
    pub log_prob: f64,
}

/// Unigram Language Model subword tokenizer using Viterbi shortest-path DP
/// segmentation (with lossless byte-fallback) for tokenizer ablation studies
/// against `HybridTokenizer` BPE.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UnigramLmTokenizer {
    pub pieces: Vec<UnigramPiece>,
    #[serde(skip)]
    lookup: HashMap<String, (usize, f64)>,
}

impl UnigramLmTokenizer {
    pub fn train_from_corpus(docs: &[&str], max_multi_pieces: usize) -> Self {
        let mut substr_counts: HashMap<String, usize> = HashMap::new();
        for doc in docs {
            for word in doc.split_whitespace() {
                let chars: Vec<char> = word.chars().collect();
                for i in 0..chars.len() {
                    for len in 1..=6.min(chars.len() - i) {
                        let sub: String = chars[i..i + len].iter().collect();
                        *substr_counts.entry(sub).or_insert(0) += 1;
                    }
                }
            }
        }

        let mut ranked: Vec<(String, usize)> = substr_counts
            .into_iter()
            .filter(|(s, c)| s.chars().count() >= 2 && *c >= 2)
            .collect();
        ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked.truncate(max_multi_pieces);

        let total_freq: f64 = ranked.iter().map(|(_, c)| *c as f64).sum::<f64>().max(1.0);
        let mut pieces = Vec::new();
        // Ensure all single printable ASCII + whitespace chars exist with floor prob
        for b in 0u8..=127u8 {
            pieces.push(UnigramPiece {
                piece: (b as char).to_string(),
                log_prob: -7.5,
            });
        }
        for (sub, cnt) in ranked {
            if sub.chars().count() > 1 {
                pieces.push(UnigramPiece {
                    piece: sub,
                    log_prob: ((cnt as f64) / total_freq).ln(),
                });
            }
        }

        let mut tok = Self {
            pieces,
            lookup: HashMap::new(),
        };
        tok.rebuild_lookup();
        tok
    }

    pub fn rebuild_lookup(&mut self) {
        self.lookup.clear();
        for (idx, p) in self.pieces.iter().enumerate() {
            self.lookup.insert(p.piece.clone(), (idx, p.log_prob));
        }
    }

    /// Viterbi optimal segmentation of `text` maximizing sum of subword log-probs.
    pub fn tokenize_viterbi(&self, text: &str) -> Vec<String> {
        let chars: Vec<char> = text.chars().collect();
        let n = chars.len();
        if n == 0 {
            return Vec::new();
        }
        let mut best_score = vec![f64::NEG_INFINITY; n + 1];
        let mut back_len = vec![1usize; n + 1];
        best_score[0] = 0.0;

        for i in 0..n {
            if !best_score[i].is_finite() {
                continue;
            }
            for len in 1..=6.min(n - i) {
                let sub: String = chars[i..i + len].iter().collect();
                let step_lp = if let Some(&(_, lp)) = self.lookup.get(&sub) {
                    lp
                } else if len == 1 {
                    -10.0
                } else {
                    continue;
                };
                let cand = best_score[i] + step_lp;
                if cand > best_score[i + len] {
                    best_score[i + len] = cand;
                    back_len[i + len] = len;
                }
            }
        }

        let mut tokens = Vec::new();
        let mut pos = n;
        while pos > 0 {
            let l = back_len[pos];
            let start = pos - l;
            tokens.push(chars[start..pos].iter().collect());
            pos = start;
        }
        tokens.reverse();
        tokens
    }
}
