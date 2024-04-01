use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

/// Suffix-minimized Directed Acyclic Word Graph (DAWG) built from sorted
/// lexicographical entries, sharing identical suffix subtrees to reduce memory
/// on large personal and domain lexicons.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DawgNode {
    pub terminal: bool,
    pub frequency: u64,
    pub edges: BTreeMap<char, usize>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DawgStats {
    pub word_count: usize,
    pub unminimized_states: usize,
    pub minimized_states: usize,
    pub compression_ratio: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompactDawg {
    nodes: Vec<DawgNode>,
    root: usize,
    word_count: usize,
    unminimized_states: usize,
}

impl Default for CompactDawg {
    fn default() -> Self {
        Self::from_sorted_terms(&[])
    }
}

impl CompactDawg {
    /// Constructs a suffix-minimized DAWG from `(term, frequency)` pairs.
    /// Automatically sorts and deduplicates input terms before Daciuk construction.
    pub fn from_sorted_terms(terms: &[(&str, u64)]) -> Self {
        let mut sorted: Vec<(String, u64)> = terms
            .iter()
            .filter(|(t, _)| !t.is_empty())
            .map(|(t, f)| (t.to_string(), *f))
            .collect();
        sorted.sort_by(|a, b| a.0.cmp(&b.0));

        let mut builder = DawgBuilder::new();
        for (term, freq) in sorted {
            builder.insert(&term, freq);
        }
        builder.finish()
    }

    pub fn contains(&self, word: &str) -> bool {
        let mut curr = self.root;
        for ch in word.chars() {
            match self.nodes[curr].edges.get(&ch) {
                Some(&nxt) => curr = nxt,
                None => return false,
            }
        }
        self.nodes[curr].terminal
    }

    pub fn prefix_completions(&self, prefix: &str, limit: usize) -> Vec<(String, u64)> {
        let mut curr = self.root;
        for ch in prefix.chars() {
            match self.nodes[curr].edges.get(&ch) {
                Some(&nxt) => curr = nxt,
                None => return Vec::new(),
            }
        }
        let mut out = Vec::new();
        let mut buf = prefix.to_string();
        self.collect_dfs(curr, &mut buf, limit * 4, &mut out);
        out.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        out.truncate(limit);
        out
    }

    fn collect_dfs(
        &self,
        node_idx: usize,
        buf: &mut String,
        cap: usize,
        out: &mut Vec<(String, u64)>,
    ) {
        if out.len() >= cap {
            return;
        }
        let node = &self.nodes[node_idx];
        if node.terminal {
            out.push((buf.clone(), node.frequency));
        }
        for (&ch, &child) in &node.edges {
            buf.push(ch);
            self.collect_dfs(child, buf, cap, out);
            buf.pop();
            if out.len() >= cap {
                return;
            }
        }
    }

    pub fn stats(&self) -> DawgStats {
        let min_s = self.nodes.len();
        DawgStats {
            word_count: self.word_count,
            unminimized_states: self.unminimized_states,
            minimized_states: min_s,
            compression_ratio: self.unminimized_states as f64 / (min_s.max(1) as f64),
        }
    }
}

#[derive(Hash, PartialEq, Eq, Clone)]
struct NodeSignature {
    terminal: bool,
    frequency: u64,
    edges: Vec<(char, usize)>,
}

struct DawgBuilder {
    nodes: Vec<DawgNode>,
    unchecked: Vec<(usize, char, usize)>,
    registry: HashMap<NodeSignature, usize>,
    prev_word: Vec<char>,
    word_count: usize,
    unminimized_states: usize,
}

impl DawgBuilder {
    fn new() -> Self {
        Self {
            nodes: vec![DawgNode {
                terminal: false,
                frequency: 0,
                edges: BTreeMap::new(),
            }],
            unchecked: Vec::new(),
            registry: HashMap::new(),
            prev_word: Vec::new(),
            word_count: 0,
            unminimized_states: 1,
        }
    }

    fn insert(&mut self, word: &str, freq: u64) {
        let chars: Vec<char> = word.chars().collect();
        let mut lcp = 0usize;
        while lcp < chars.len() && lcp < self.prev_word.len() && chars[lcp] == self.prev_word[lcp] {
            lcp += 1;
        }
        self.minimize(lcp);

        let mut curr = if self.unchecked.is_empty() {
            0usize
        } else {
            self.unchecked.last().unwrap().2
        };

        for &ch in &chars[lcp..] {
            let next_idx = self.nodes.len();
            self.nodes.push(DawgNode {
                terminal: false,
                frequency: 0,
                edges: BTreeMap::new(),
            });
            self.unminimized_states += 1;
            self.nodes[curr].edges.insert(ch, next_idx);
            self.unchecked.push((curr, ch, next_idx));
            curr = next_idx;
        }
        if !self.nodes[curr].terminal {
            self.word_count += 1;
        }
        self.nodes[curr].terminal = true;
        self.nodes[curr].frequency = self.nodes[curr].frequency.max(freq);
        self.prev_word = chars;
    }

    fn minimize(&mut self, down_to: usize) {
        while self.unchecked.len() > down_to {
            let (parent, ch, child) = self.unchecked.pop().unwrap();
            let sig = NodeSignature {
                terminal: self.nodes[child].terminal,
                frequency: self.nodes[child].frequency,
                edges: self.nodes[child].edges.iter().map(|(&k, &v)| (k, v)).collect(),
            };
            if let Some(&existing_id) = self.registry.get(&sig) {
                self.nodes[parent].edges.insert(ch, existing_id);
            } else {
                self.registry.insert(sig, child);
            }
        }
    }

    fn finish(mut self) -> CompactDawg {
        self.minimize(0);
        // Compact out unreferenced minimized nodes via BFS from root=0
        let mut remap = vec![usize::MAX; self.nodes.len()];
        let mut queue = std::collections::VecDeque::new();
        let mut compact = Vec::new();
        remap[0] = 0;
        queue.push_back(0usize);
        while let Some(old_id) = queue.pop_front() {
            let new_id = compact.len();
            debug_assert_eq!(remap[old_id], new_id);
            compact.push(self.nodes[old_id].clone());
            for &child in self.nodes[old_id].edges.values() {
                if remap[child] == usize::MAX {
                    remap[child] = queue.len() + compact.len();
                    queue.push_back(child);
                }
            }
        }
        for node in &mut compact {
            for target in node.edges.values_mut() {
                *target = remap[*target];
            }
        }
        CompactDawg {
            nodes: compact,
            root: 0,
            word_count: self.word_count,
            unminimized_states: self.unminimized_states,
        }
    }
}
