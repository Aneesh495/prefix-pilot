use pp_types::{CasePolicy, InputMode, LanguageTag};
use pp_unicode::fold_diacritics_and_case;
use serde::{Deserialize, Serialize};
use std::collections::BinaryHeap;

/// Compact compressed radix/prefix trie storing tokens/phrases with frequency,
/// exponential recency decay timestamps, domain mode masks, and language tags.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrieNode {
    pub edge: String,
    pub children: Vec<usize>,
    pub terminal: Option<TrieEntry>,
    pub max_subtree_weight: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrieEntry {
    pub surface: String,
    pub folded: String,
    pub frequency: u64,
    pub recency_weight: f64,
    pub last_seen_ts_sec: u64,
    pub mode_mask: u8,
    pub language: LanguageTag,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrieMatch {
    pub surface: String,
    pub frequency: u64,
    pub score: f64,
    pub language: LanguageTag,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompactRadixTrie {
    nodes: Vec<TrieNode>,
    entry_count: usize,
    half_life_sec: f64,
}

impl Default for CompactRadixTrie {
    fn default() -> Self {
        Self::new(168.0 * 3600.0)
    }
}

impl CompactRadixTrie {
    pub fn new(half_life_sec: f64) -> Self {
        Self {
            nodes: vec![TrieNode {
                edge: String::new(),
                children: Vec::new(),
                terminal: None,
                max_subtree_weight: 0.0,
            }],
            entry_count: 0,
            half_life_sec: half_life_sec.max(60.0),
        }
    }

    pub fn len(&self) -> usize {
        self.entry_count
    }

    pub fn is_empty(&self) -> bool {
        self.entry_count == 0
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    pub fn node(&self, idx: usize) -> &TrieNode {
        &self.nodes[idx]
    }

    fn mode_bit(mode: InputMode) -> u8 {
        match mode {
            InputMode::Prose => 1 << 0,
            InputMode::Code => 1 << 1,
            InputMode::EmailForm => 1 << 2,
            InputMode::Multilingual => 1 << 3,
            InputMode::Technical => 1 << 4,
        }
    }

    /// Inserts or updates a term/phrase with frequency, recency timestamp, and domain mode.
    pub fn insert(
        &mut self,
        surface: &str,
        delta_freq: u64,
        ts_sec: u64,
        mode: InputMode,
        language: LanguageTag,
    ) {
        if surface.is_empty() {
            return;
        }
        let folded = fold_diacritics_and_case(surface);
        let key = folded.as_str();
        let entry_weight = (delta_freq.max(1) as f64).ln_1p() + 1.0;

        let mut curr = 0usize;
        let mut remaining = key;

        loop {
            if entry_weight > self.nodes[curr].max_subtree_weight {
                self.nodes[curr].max_subtree_weight = entry_weight;
            }
            if remaining.is_empty() {
                let bit = Self::mode_bit(mode);
                match &mut self.nodes[curr].terminal {
                    Some(existing) => {
                        existing.frequency += delta_freq.max(1);
                        existing.recency_weight = (existing.recency_weight + delta_freq as f64).min(1e6);
                        existing.last_seen_ts_sec = existing.last_seen_ts_sec.max(ts_sec);
                        existing.mode_mask |= bit;
                        if surface.chars().any(|c| c.is_uppercase()) && existing.surface == existing.folded {
                            // keep lowercase canonical if mixed unless user prefers capitalized
                        } else if delta_freq > 1 {
                            existing.surface = surface.to_string();
                        }
                    }
                    None => {
                        self.nodes[curr].terminal = Some(TrieEntry {
                            surface: surface.to_string(),
                            folded: folded.clone(),
                            frequency: delta_freq.max(1),
                            recency_weight: delta_freq.max(1) as f64,
                            last_seen_ts_sec: ts_sec,
                            mode_mask: bit,
                            language,
                        });
                        self.entry_count += 1;
                    }
                }
                let updated_w = self.nodes[curr]
                    .terminal
                    .as_ref()
                    .map(|e| (e.frequency as f64).ln_1p() + e.recency_weight.ln_1p())
                    .unwrap_or(0.0);
                if updated_w > self.nodes[curr].max_subtree_weight {
                    self.nodes[curr].max_subtree_weight = updated_w;
                }
                return;
            }

            let children = self.nodes[curr].children.clone();
            let mut matched_child: Option<(usize, usize)> = None;
            for child_idx in children {
                let edge = &self.nodes[child_idx].edge;
                let lcp = common_char_prefix_bytes(edge, remaining);
                if lcp > 0 {
                    matched_child = Some((child_idx, lcp));
                    break;
                }
            }

            match matched_child {
                None => {
                    let new_idx = self.nodes.len();
                    let bit = Self::mode_bit(mode);
                    self.nodes.push(TrieNode {
                        edge: remaining.to_string(),
                        children: Vec::new(),
                        terminal: Some(TrieEntry {
                            surface: surface.to_string(),
                            folded,
                            frequency: delta_freq.max(1),
                            recency_weight: delta_freq.max(1) as f64,
                            last_seen_ts_sec: ts_sec,
                            mode_mask: bit,
                            language,
                        }),
                        max_subtree_weight: entry_weight,
                    });
                    self.nodes[curr].children.push(new_idx);
                    self.entry_count += 1;
                    return;
                }
                Some((child_idx, lcp)) => {
                    let edge_len = self.nodes[child_idx].edge.len();
                    if lcp < edge_len {
                        // Split edge at `lcp`
                        let prefix_edge = self.nodes[child_idx].edge[..lcp].to_string();
                        let suffix_edge = self.nodes[child_idx].edge[lcp..].to_string();
                        let split_child_idx = self.nodes.len();
                        let old_children = std::mem::take(&mut self.nodes[child_idx].children);
                        let old_terminal = self.nodes[child_idx].terminal.take();
                        let old_max = self.nodes[child_idx].max_subtree_weight;
                        self.nodes.push(TrieNode {
                            edge: suffix_edge,
                            children: old_children,
                            terminal: old_terminal,
                            max_subtree_weight: old_max,
                        });
                        self.nodes[child_idx].edge = prefix_edge;
                        self.nodes[child_idx].children = vec![split_child_idx];
                        self.nodes[child_idx].max_subtree_weight = old_max.max(entry_weight);
                    }
                    curr = child_idx;
                    remaining = &remaining[lcp..];
                }
            }
        }
    }

    /// Queries top-K completions matching `prefix` under the requested case & mode policy.
    pub fn query_prefix(
        &self,
        prefix: &str,
        now_ts_sec: u64,
        mode: InputMode,
        case_policy: CasePolicy,
        top_k: usize,
    ) -> Vec<TrieMatch> {
        if prefix.is_empty() || top_k == 0 {
            return Vec::new();
        }
        let folded_prefix = fold_diacritics_and_case(prefix);
        let mut curr = 0usize;
        let mut rem = folded_prefix.as_str();
        let mut collected_folded = String::new();

        while !rem.is_empty() {
            let mut next: Option<usize> = None;
            for &child_idx in &self.nodes[curr].children {
                let edge = &self.nodes[child_idx].edge;
                if rem.starts_with(edge.as_str()) {
                    collected_folded.push_str(edge);
                    rem = &rem[edge.len()..];
                    next = Some(child_idx);
                    break;
                } else if edge.starts_with(rem) {
                    collected_folded.push_str(edge);
                    rem = "";
                    next = Some(child_idx);
                    break;
                }
            }
            match next {
                Some(idx) => curr = idx,
                None => return Vec::new(),
            }
        }

        // Best-first subtree traversal bounded by a node exploration cap.
        #[derive(PartialEq)]
        struct HeapItem {
            bound: f64,
            node_idx: usize,
        }
        impl Eq for HeapItem {}
        impl Ord for HeapItem {
            fn cmp(&self, other: &Self) -> std::cmp::Ordering {
                self.bound
                    .partial_cmp(&other.bound)
                    .unwrap_or(std::cmp::Ordering::Equal)
            }
        }
        impl PartialOrd for HeapItem {
            fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
                Some(self.cmp(other))
            }
        }

        let mut heap = BinaryHeap::new();
        heap.push(HeapItem {
            bound: self.nodes[curr].max_subtree_weight,
            node_idx: curr,
        });

        let mut results: Vec<TrieMatch> = Vec::new();
        let mode_bit = Self::mode_bit(mode);
        let mut visited = 0usize;

        while let Some(HeapItem { node_idx, .. }) = heap.pop() {
            visited += 1;
            if visited > 512 && results.len() >= top_k * 3 {
                break;
            }
            let node = &self.nodes[node_idx];
            if let Some(entry) = &node.terminal {
                if Self::matches_case_policy(prefix, &entry.surface, case_policy) {
                    let age_sec = now_ts_sec.saturating_sub(entry.last_seen_ts_sec) as f64;
                    let decay = (-age_sec * std::f64::consts::LN_2 / self.half_life_sec).exp();
                    let mode_bonus = if (entry.mode_mask & mode_bit) != 0 {
                        1.35
                    } else {
                        0.85
                    };
                    let score = ((entry.frequency as f64).ln_1p()
                        + 0.7 * (entry.recency_weight * decay).ln_1p())
                        * mode_bonus;
                    results.push(TrieMatch {
                        surface: entry.surface.clone(),
                        frequency: entry.frequency,
                        score,
                        language: entry.language,
                    });
                }
            }
            for &child_idx in &node.children {
                heap.push(HeapItem {
                    bound: self.nodes[child_idx].max_subtree_weight,
                    node_idx: child_idx,
                });
            }
        }

        results.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.surface.cmp(&b.surface))
        });
        results.truncate(top_k);
        results
    }

    fn matches_case_policy(prefix: &str, surface: &str, policy: CasePolicy) -> bool {
        match policy {
            CasePolicy::CaseInsensitive => true,
            CasePolicy::CaseSensitive => surface.starts_with(prefix),
            CasePolicy::SmartCase => {
                let prefix_has_upper = prefix.chars().any(|c| c.is_uppercase());
                if prefix_has_upper {
                    let p_chars: Vec<char> = prefix.chars().collect();
                    let s_chars: Vec<char> = surface.chars().collect();
                    if s_chars.len() < p_chars.len() {
                        return false;
                    }
                    p_chars.iter().zip(s_chars.iter()).all(|(pc, sc)| {
                        if pc.is_uppercase() {
                            pc == sc
                        } else {
                            pc.to_lowercase().eq(sc.to_lowercase())
                        }
                    })
                } else {
                    true
                }
            }
        }
    }

    /// Collects all entries for fuzzy error-model search (bounded dictionary scan or export).
    pub fn entries(&self) -> Vec<&TrieEntry> {
        self.nodes
            .iter()
            .filter_map(|n| n.terminal.as_ref())
            .collect()
    }
}

fn common_char_prefix_bytes(a: &str, b: &str) -> usize {
    let mut byte_len = 0usize;
    for (ca, cb) in a.chars().zip(b.chars()) {
        if ca == cb {
            byte_len += ca.len_utf8();
        } else {
            break;
        }
    }
    byte_len
}
