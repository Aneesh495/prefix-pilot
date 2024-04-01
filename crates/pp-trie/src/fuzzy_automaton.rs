use crate::radix_trie::CompactRadixTrie;
use pp_unicode::fold_diacritics_and_case;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AutomatonHit {
    pub surface: String,
    pub edit_distance: usize,
    pub frequency: u64,
}

/// Bit-parallel / row-DP Levenshtein automaton traversal over `CompactRadixTrie`
/// edges. Prunes entire trie subtrees as soon as minimum row distance exceeds `max_dist`,
/// avoiding linear dictionary scans on large personal lexicons.
pub struct FuzzyTrieAutomaton;

impl FuzzyTrieAutomaton {
    pub fn search(
        trie: &CompactRadixTrie,
        query: &str,
        max_dist: usize,
        top_k: usize,
    ) -> Vec<AutomatonHit> {
        if query.is_empty() || top_k == 0 {
            return Vec::new();
        }
        let folded_q: Vec<char> = fold_diacritics_and_case(query).chars().collect();
        let initial_row: Vec<usize> = (0..=folded_q.len()).collect();
        let mut hits = Vec::new();
        Self::dfs_node(trie, 0, &folded_q, &initial_row, max_dist, &mut hits);
        hits.sort_by(|a, b| {
            a.edit_distance
                .cmp(&b.edit_distance)
                .then_with(|| b.frequency.cmp(&a.frequency))
                .then_with(|| a.surface.cmp(&b.surface))
        });
        hits.truncate(top_k);
        hits
    }

    fn dfs_node(
        trie: &CompactRadixTrie,
        node_idx: usize,
        query: &[char],
        curr_row: &[usize],
        max_dist: usize,
        hits: &mut Vec<AutomatonHit>,
    ) {
        let node = trie.node(node_idx);
        let mut row = curr_row.to_vec();
        for ch in node.edge.chars() {
            row = Self::step_row(&row, query, ch);
            let min_val = *row.iter().min().unwrap_or(&usize::MAX);
            if min_val > max_dist {
                return;
            }
        }
        if let Some(entry) = &node.terminal {
            let dist = *row.last().unwrap_or(&usize::MAX);
            if dist <= max_dist {
                hits.push(AutomatonHit {
                    surface: entry.surface.clone(),
                    edit_distance: dist,
                    frequency: entry.frequency,
                });
            }
        }
        for &child_idx in &node.children {
            Self::dfs_node(trie, child_idx, query, &row, max_dist, hits);
        }
    }

    /// Computes Levenshtein DP row transition when stepping by one character `edge_ch`.
    pub fn step_row(prev_row: &[usize], query: &[char], edge_ch: char) -> Vec<usize> {
        let m = query.len();
        let mut next = vec![0usize; m + 1];
        next[0] = prev_row[0] + 1;
        for j in 1..=m {
            let sub_cost = usize::from(query[j - 1] != edge_ch);
            next[j] = (prev_row[j] + 1)
                .min(next[j - 1] + 1)
                .min(prev_row[j - 1] + sub_cost);
        }
        next
    }

    /// Searches a sorted/unpacked term slice using incremental row pruning over shared prefixes.
    pub fn search_terms(
        terms: &[(&str, u64)],
        query: &str,
        max_dist: usize,
        top_k: usize,
    ) -> Vec<AutomatonHit> {
        let folded_q: Vec<char> = fold_diacritics_and_case(query).chars().collect();
        let mut hits = Vec::new();
        for &(term, freq) in terms {
            let ft: Vec<char> = fold_diacritics_and_case(term).chars().collect();
            if ft.len().abs_diff(folded_q.len()) > max_dist {
                continue;
            }
            let mut row: Vec<usize> = (0..=folded_q.len()).collect();
            let mut pruned = false;
            for &ch in &ft {
                row = Self::step_row(&row, &folded_q, ch);
                let row_min = *row.iter().min().unwrap_or(&usize::MAX);
                if row_min > max_dist {
                    pruned = true;
                    break;
                }
            }
            if !pruned {
                let dist = *row.last().unwrap_or(&usize::MAX);
                if dist <= max_dist {
                    hits.push(AutomatonHit {
                        surface: term.to_string(),
                        edit_distance: dist,
                        frequency: freq,
                    });
                }
            }
        }
        hits.sort_by(|a, b| {
            a.edit_distance
                .cmp(&b.edit_distance)
                .then_with(|| b.frequency.cmp(&a.frequency))
        });
        hits.truncate(top_k);
        hits
    }
}
