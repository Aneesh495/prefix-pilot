use crate::radix_trie::CompactRadixTrie;
use pp_types::KeyboardGeometry;
use pp_unicode::fold_diacritics_and_case;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RepairCandidate {
    pub replacement: String,
    pub weighted_edit_cost: f32,
    pub raw_damerau_distance: usize,
    pub keyboard_proximity_score: f32,
    pub prior_score: f64,
    pub is_exact_prefix_typo: bool,
}

/// Computes spatial-keyboard-weighted optimal string alignment (restricted
/// Damerau-Levenshtein) and searches the lexicon for autocorrect & spelling hints.
pub struct FuzzyErrorModel;

impl FuzzyErrorModel {
    /// Weighted Damerau-Levenshtein distance using physical key geometry
    /// for substitutions and cross-hand transposition discounts.
    pub fn weighted_edit_distance(
        typed: &str,
        target: &str,
        geom: &KeyboardGeometry,
    ) -> (f32, usize) {
        let a: Vec<char> = typed.chars().collect();
        let b: Vec<char> = target.chars().collect();
        let n = a.len();
        let m = b.len();
        if n == 0 {
            return (m as f32, m);
        }
        if m == 0 {
            return (n as f32, n);
        }

        let mut w_dp = vec![vec![0.0_f32; m + 1]; n + 1];
        let mut r_dp = vec![vec![0usize; m + 1]; n + 1];
        for i in 0..=n {
            w_dp[i][0] = i as f32 * 0.9;
            r_dp[i][0] = i;
        }
        for j in 0..=m {
            w_dp[0][j] = j as f32 * 0.9;
            r_dp[0][j] = j;
        }

        for i in 1..=n {
            for j in 1..=m {
                let ca = a[i - 1];
                let cb = b[j - 1];
                let sub_w = geom.substitution_cost(ca, cb);
                let sub_r = usize::from(ca.to_lowercase().next() != cb.to_lowercase().next());

                let del_w = w_dp[i - 1][j] + 0.88;
                let ins_w = w_dp[i][j - 1] + 0.88;
                let rep_w = w_dp[i - 1][j - 1] + sub_w;

                let mut best_w = del_w.min(ins_w).min(rep_w);
                let mut best_r = (r_dp[i - 1][j] + 1)
                    .min(r_dp[i][j - 1] + 1)
                    .min(r_dp[i - 1][j - 1] + sub_r);

                if i > 1
                    && j > 1
                    && a[i - 1].to_lowercase().eq(b[j - 2].to_lowercase())
                    && a[i - 2].to_lowercase().eq(b[j - 1].to_lowercase())
                    && !a[i - 1].to_lowercase().eq(a[i - 2].to_lowercase())
                {
                    let trans_cost = if geom.is_cross_hand(a[i - 1], a[i - 2]) {
                        0.32
                    } else {
                        0.48
                    };
                    let t_w = w_dp[i - 2][j - 2] + trans_cost;
                    if t_w < best_w {
                        best_w = t_w;
                    }
                    let t_r = r_dp[i - 2][j - 2] + 1;
                    if t_r < best_r {
                        best_r = t_r;
                    }
                }

                w_dp[i][j] = best_w;
                r_dp[i][j] = best_r;
            }
        }

        (w_dp[n][m], r_dp[n][m])
    }

    /// Searches `trie` entries within `max_edit_distance` of `typed_prefix`
    /// (excluding exact matches so pure completions come from the trie path).
    pub fn suggest_repairs(
        typed_token: &str,
        trie: &CompactRadixTrie,
        geom: &KeyboardGeometry,
        max_edit_distance: usize,
        top_k: usize,
    ) -> Vec<RepairCandidate> {
        let t_len = typed_token.chars().count();
        if t_len < 2 || top_k == 0 {
            return Vec::new();
        }
        let folded_typed = fold_diacritics_and_case(typed_token);
        let mut out = Vec::new();

        for entry in trie.entries() {
            if entry.folded == folded_typed {
                continue;
            }
            let e_len = entry.folded.chars().count();
            if e_len.abs_diff(t_len) > max_edit_distance {
                continue;
            }
            // Fast character-bag lower bound before running full Damerau DP
            if char_bag_lower_bound(&folded_typed, &entry.folded) > max_edit_distance {
                continue;
            }
            let (weighted_cost, raw_dist) =
                Self::weighted_edit_distance(&folded_typed, &entry.folded, geom);
            if raw_dist == 0 || raw_dist > max_edit_distance {
                continue;
            }
            let proximity_score = 1.0 / (1.0 + weighted_cost);
            let prior = (entry.frequency as f64).ln_1p();
            out.push(RepairCandidate {
                replacement: match_initial_case(typed_token, &entry.surface),
                weighted_edit_cost: weighted_cost,
                raw_damerau_distance: raw_dist,
                keyboard_proximity_score: proximity_score,
                prior_score: prior,
                is_exact_prefix_typo: raw_dist == 1,
            });
        }

        out.sort_by(|a, b| {
            let sa = a.prior_score * 0.45 + (a.keyboard_proximity_score as f64) * 2.5;
            let sb = b.prior_score * 0.45 + (b.keyboard_proximity_score as f64) * 2.5;
            sb.partial_cmp(&sa)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.replacement.cmp(&b.replacement))
        });
        out.truncate(top_k);
        out
    }
}

fn char_bag_lower_bound(a: &str, b: &str) -> usize {
    let mut counts = [0i32; 128];
    let mut extra = 0usize;
    for ch in a.chars() {
        let idx = ch as usize;
        if idx < 128 {
            counts[idx] += 1;
        } else {
            extra += 1;
        }
    }
    for ch in b.chars() {
        let idx = ch as usize;
        if idx < 128 {
            counts[idx] -= 1;
        } else {
            extra += 1;
        }
    }
    let ascii_diff: usize = counts.iter().map(|c| c.unsigned_abs() as usize).sum();
    (ascii_diff + extra) / 2
}

fn match_initial_case(typed: &str, candidate: &str) -> String {
    let first_upper = typed.chars().next().is_some_and(|c| c.is_uppercase());
    if !first_upper {
        return candidate.to_string();
    }
    let mut chars = candidate.chars();
    match chars.next() {
        Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
        None => String::new(),
    }
}
