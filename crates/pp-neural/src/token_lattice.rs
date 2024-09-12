use crate::tokenizer::{HybridTokenizer, BYTE_BASE_OFFSET as TOKEN_OFFSET_BYTE};
use pp_types::{ErrorCode, PrefixPilotError, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BinaryHeap, HashMap};

/// Single weighted arc in a subword tokenization lattice over UTF-8 byte spans.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LatticeArc {
    pub start_byte: usize,
    pub end_byte: usize,
    pub token_id: usize,
    pub text: String,
    /// Log-prior preference (longer BPE merges receive higher prior score).
    pub arc_score: f32,
}

/// Complete Directed Acyclic Tokenization Lattice built over `input_text`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubwordLattice {
    pub byte_len: usize,
    pub arcs_by_start: Vec<Vec<LatticeArc>>,
    pub total_arc_count: usize,
}

/// One scored segmentation path extracted from `SubwordLattice`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LatticePath {
    pub token_ids: Vec<usize>,
    pub pieces: Vec<String>,
    pub total_score: f32,
    pub posterior_prob: f64,
}

impl SubwordLattice {
    /// Builds all valid BPE/byte tokenization arcs over `text` using the tokenizer's
    /// merge vocabulary table.
    pub fn build(tokenizer: &HybridTokenizer, text: &str) -> Self {
        let bytes = text.as_bytes();
        let n = bytes.len();
        let mut arcs_by_start = vec![Vec::new(); n + 1];

        // Index multi-byte tokens from tokenizer vocab for fast byte-span matching
        let mut vocab_by_first_byte: Vec<Vec<(usize, Vec<u8>)>> = vec![Vec::new(); 256];
        let mut max_piece_len = 1_usize;
        for tid in TOKEN_OFFSET_BYTE..tokenizer.vocab_size {
            let tb = tokenizer.token_bytes(tid);
            if !tb.is_empty() {
                max_piece_len = max_piece_len.max(tb.len());
                vocab_by_first_byte[tb[0] as usize].push((tid, tb.to_vec()));
            }
        }

        let mut total_arc_count = 0usize;
        for pos in 0..n {
            let b0 = bytes[pos];
            let candidates = &vocab_by_first_byte[b0 as usize];
            let mut matched_single = false;
            for (tid, tb) in candidates {
                let end = pos + tb.len();
                if end <= n && &bytes[pos..end] == tb.as_slice() {
                    if tb.len() == 1 {
                        matched_single = true;
                    }
                    // Longer valid merges are exponentially cheaper in log-bit coding
                    let piece_bonus = if tb.len() == 1 {
                        -2.2_f32
                    } else {
                        -(2.2_f32 - 0.55 * (tb.len() as f32 - 1.0)).max(0.25)
                    };
                    let piece_text = String::from_utf8_lossy(tb).into_owned();
                    arcs_by_start[pos].push(LatticeArc {
                        start_byte: pos,
                        end_byte: end,
                        token_id: *tid,
                        text: piece_text,
                        arc_score: piece_bonus,
                    });
                    total_arc_count += 1;
                }
            }
            if !matched_single {
                let fallback_tid = TOKEN_OFFSET_BYTE + b0 as usize;
                arcs_by_start[pos].push(LatticeArc {
                    start_byte: pos,
                    end_byte: pos + 1,
                    token_id: fallback_tid,
                    text: String::from_utf8_lossy(&[b0]).into_owned(),
                    arc_score: -3.0,
                });
                total_arc_count += 1;
            }
            // Sort deterministically longest-first
            arcs_by_start[pos].sort_by(|a, b| b.end_byte.cmp(&a.end_byte).then(a.token_id.cmp(&b.token_id)));
        }

        let _ = max_piece_len;
        Self {
            byte_len: n,
            arcs_by_start,
            total_arc_count,
        }
    }

    /// Computes total log-partition Z and top-k shortest/highest-score subword segmentations
    /// via exact Viterbi forward-DP + backward A* Yen-style k-best extraction.
    pub fn n_best_paths(&self, k: usize) -> Result<Vec<LatticePath>> {
        if k == 0 {
            return Ok(Vec::new());
        }
        if self.byte_len == 0 {
            return Ok(vec![LatticePath {
                token_ids: Vec::new(),
                pieces: Vec::new(),
                total_score: 0.0,
                posterior_prob: 1.0,
            }]);
        }

        // Backward best-to-end heuristic `h[pos]` for exact A* search
        let mut best_to_end = vec![f32::NEG_INFINITY; self.byte_len + 1];
        best_to_end[self.byte_len] = 0.0;
        for pos in (0..self.byte_len).rev() {
            let mut best = f32::NEG_INFINITY;
            for arc in &self.arcs_by_start[pos] {
                let cand = arc.arc_score + best_to_end[arc.end_byte];
                if cand > best {
                    best = cand;
                }
            }
            best_to_end[pos] = best;
        }

        // Also compute log-sum-exp partition over lattice for posterior probabilities
        let mut log_beta = vec![f32::NEG_INFINITY; self.byte_len + 1];
        log_beta[self.byte_len] = 0.0;
        for pos in (0..self.byte_len).rev() {
            let mut terms = Vec::with_capacity(self.arcs_by_start[pos].len());
            for arc in &self.arcs_by_start[pos] {
                let v = arc.arc_score + log_beta[arc.end_byte];
                if v.is_finite() {
                    terms.push(v);
                }
            }
            if !terms.is_empty() {
                log_beta[pos] = log_sum_exp(&terms);
            }
        }
        let log_z = log_beta[0];

        #[derive(Clone)]
        struct SearchNode {
            pos: usize,
            g_score: f32,
            f_score: f32,
            token_ids: Vec<usize>,
            pieces: Vec<String>,
        }
        impl PartialEq for SearchNode {
            fn eq(&self, other: &Self) -> bool {
                self.f_score.to_bits() == other.f_score.to_bits() && self.pos == other.pos
            }
        }
        impl Eq for SearchNode {}
        impl PartialOrd for SearchNode {
            fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
                Some(self.cmp(other))
            }
        }
        impl Ord for SearchNode {
            fn cmp(&self, other: &Self) -> std::cmp::Ordering {
                self.f_score
                    .total_cmp(&other.f_score)
                    .then_with(|| self.pos.cmp(&other.pos))
            }
        }

        let mut heap = BinaryHeap::new();
        heap.push(SearchNode {
            pos: 0,
            g_score: 0.0,
            f_score: best_to_end[0],
            token_ids: Vec::new(),
            pieces: Vec::new(),
        });

        let mut results = Vec::with_capacity(k);
        let max_pops = (k * 64).max(256);
        let mut pops = 0usize;

        while let Some(node) = heap.pop() {
            pops += 1;
            if pops > max_pops && !results.is_empty() {
                break;
            }
            if node.pos == self.byte_len {
                let post = if log_z.is_finite() {
                    ((node.g_score - log_z) as f64).exp().clamp(0.0, 1.0)
                } else {
                    1.0
                };
                results.push(LatticePath {
                    token_ids: node.token_ids,
                    pieces: node.pieces,
                    total_score: node.g_score,
                    posterior_prob: post,
                });
                if results.len() >= k {
                    break;
                }
                continue;
            }

            for arc in &self.arcs_by_start[node.pos] {
                if !best_to_end[arc.end_byte].is_finite() {
                    continue;
                }
                let next_g = node.g_score + arc.arc_score;
                let mut next_ids = node.token_ids.clone();
                next_ids.push(arc.token_id);
                let mut next_pieces = node.pieces.clone();
                next_pieces.push(arc.text.clone());
                heap.push(SearchNode {
                    pos: arc.end_byte,
                    g_score: next_g,
                    f_score: next_g + best_to_end[arc.end_byte],
                    token_ids: next_ids,
                    pieces: next_pieces,
                });
            }
        }

        if results.is_empty() {
            return Err(PrefixPilotError::new(
                ErrorCode::InvalidSpan,
                "Failed to extract any segmentation path from lattice",
            ));
        }
        Ok(results)
    }

    /// Computes exact marginal posterior probability of every `(start_byte, end_byte, token_id)` arc.
    pub fn arc_marginal_posteriors(&self) -> HashMap<(usize, usize, usize), f64> {
        let mut log_alpha = vec![f32::NEG_INFINITY; self.byte_len + 1];
        log_alpha[0] = 0.0;
        let mut incoming: Vec<Vec<(usize, f32)>> = vec![Vec::new(); self.byte_len + 1];
        for start in 0..self.byte_len {
            for arc in &self.arcs_by_start[start] {
                incoming[arc.end_byte].push((start, arc.arc_score));
            }
        }
        for pos in 1..=self.byte_len {
            let terms: Vec<f32> = incoming[pos]
                .iter()
                .filter_map(|(prev, w)| {
                    let v = log_alpha[*prev] + *w;
                    v.is_finite().then_some(v)
                })
                .collect();
            if !terms.is_empty() {
                log_alpha[pos] = log_sum_exp(&terms);
            }
        }

        let mut log_beta = vec![f32::NEG_INFINITY; self.byte_len + 1];
        log_beta[self.byte_len] = 0.0;
        for pos in (0..self.byte_len).rev() {
            let terms: Vec<f32> = self.arcs_by_start[pos]
                .iter()
                .filter_map(|arc| {
                    let v = arc.arc_score + log_beta[arc.end_byte];
                    v.is_finite().then_some(v)
                })
                .collect();
            if !terms.is_empty() {
                log_beta[pos] = log_sum_exp(&terms);
            }
        }

        let log_z = log_alpha[self.byte_len];
        let mut marginals = HashMap::new();
        if !log_z.is_finite() {
            return marginals;
        }
        for start in 0..self.byte_len {
            for arc in &self.arcs_by_start[start] {
                let lp = log_alpha[start] + arc.arc_score + log_beta[arc.end_byte] - log_z;
                if lp.is_finite() {
                    marginals.insert((arc.start_byte, arc.end_byte, arc.token_id), (lp as f64).exp().clamp(0.0, 1.0));
                }
            }
        }
        marginals
    }
}

/// Constrains neural next-token logits so decoded text stays strictly aligned with
/// an existing typed partial prefix (and optionally bridges cleanly before a midword suffix).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SuffixConstraintMask {
    pub allowed_token_ids: Vec<bool>,
    pub valid_count: usize,
    pub active_prefix: String,
    pub required_right_boundary_chars: Vec<char>,
}

impl SuffixConstraintMask {
    /// Builds a vocabulary mask permitting only tokens that begin with whitespace,
    /// complete one of the candidate lexemes extending `partial_prefix`, or continue
    /// syntactically before `midword_right_suffix`.
    pub fn from_prefix_and_lexicon(
        tokenizer: &HybridTokenizer,
        partial_prefix: &str,
        midword_right_suffix: &str,
        candidate_lexemes: &[String],
    ) -> Self {
        let vocab_size = tokenizer.vocab_size;
        let mut allowed = vec![false; vocab_size];
        let mut valid_count = 0usize;

        // Gather remaining tails after `partial_prefix`
        let lower_pref = partial_prefix.to_lowercase();
        let mut expected_tails: Vec<Vec<u8>> = Vec::new();
        for cand in candidate_lexemes {
            if cand.to_lowercase().starts_with(&lower_pref)
                && cand.len() > partial_prefix.len()
                && cand.is_char_boundary(partial_prefix.len())
            {
                expected_tails.push(cand.as_bytes()[partial_prefix.len()..].to_vec());
            }
        }

        for tid in TOKEN_OFFSET_BYTE..vocab_size {
            let tb = tokenizer.token_bytes(tid);
            if tb.is_empty() {
                continue;
            }
            let allow = if expected_tails.is_empty() {
                // Without narrow lexicon hints, permit valid UTF-8 word/punct bytes unless midword
                if !midword_right_suffix.is_empty() {
                    !tb.contains(&b'\n') && !tb.contains(&b'\r')
                } else {
                    true
                }
            } else {
                expected_tails
                    .iter()
                    .any(|tail| tail.starts_with(tb) || tb.starts_with(tail))
            };
            if allow {
                allowed[tid] = true;
                valid_count += 1;
            }
        }

        // Guarantee EOS / fallback never leaves an all-infinity logit row
        if valid_count == 0 && vocab_size > TOKEN_OFFSET_BYTE {
            for tid in TOKEN_OFFSET_BYTE..vocab_size {
                allowed[tid] = true;
            }
            valid_count = vocab_size - TOKEN_OFFSET_BYTE;
        }

        Self {
            allowed_token_ids: allowed,
            valid_count,
            active_prefix: partial_prefix.to_string(),
            required_right_boundary_chars: midword_right_suffix.chars().take(2).collect(),
        }
    }

    /// Masks disallowed logits to `-1e9` in-place prior to softmax / top-k selection.
    pub fn apply_to_logits(&self, logits: &mut [f32]) {
        for (idx, val) in logits.iter_mut().enumerate() {
            if !self.allowed_token_ids.get(idx).copied().unwrap_or(false) {
                *val = -1e9;
            }
        }
    }
}

fn log_sum_exp(xs: &[f32]) -> f32 {
    let max_v = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !max_v.is_finite() {
        return f32::NEG_INFINITY;
    }
    let sum_exp: f32 = xs.iter().map(|&x| (x - max_v).exp()).sum();
    max_v + sum_exp.ln()
}
