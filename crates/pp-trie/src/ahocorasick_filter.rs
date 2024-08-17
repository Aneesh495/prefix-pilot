use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PatternMatch {
    pub pattern_id: usize,
    pub pattern: String,
    pub start_byte: usize,
    pub end_byte: usize,
}

#[derive(Debug, Clone, Default)]
struct AcNode {
    transitions: HashMap<u8, usize>,
    fail: usize,
    outputs: Vec<usize>,
}

/// Pure-Rust Aho-Corasick multi-pattern finite automaton for single-pass O(n) scanning
/// of sensitive API prefixes, blocklisted tokens, and domain snippet triggers.
#[derive(Debug, Clone)]
pub struct AhoCorasickScanner {
    patterns: Vec<String>,
    nodes: Vec<AcNode>,
}

impl AhoCorasickScanner {
    pub fn build(patterns: &[&str]) -> Self {
        let mut nodes = vec![AcNode::default()];
        let mut stored_patterns = Vec::new();

        for &pat in patterns {
            if pat.is_empty() {
                continue;
            }
            let pid = stored_patterns.len();
            stored_patterns.push(pat.to_string());
            let mut state = 0usize;
            for &b in pat.as_bytes() {
                let next = if let Some(&ns) = nodes[state].transitions.get(&b) {
                    ns
                } else {
                    let ns = nodes.len();
                    nodes.push(AcNode::default());
                    nodes[state].transitions.insert(b, ns);
                    ns
                };
                state = next;
            }
            nodes[state].outputs.push(pid);
        }

        // BFS failure link construction
        let mut queue = VecDeque::new();
        let root_children: Vec<(u8, usize)> = nodes[0]
            .transitions
            .iter()
            .map(|(&b, &s)| (b, s))
            .collect();
        for (_b, child) in root_children {
            nodes[child].fail = 0;
            queue.push_back(child);
        }

        while let Some(u) = queue.pop_front() {
            let edges: Vec<(u8, usize)> = nodes[u]
                .transitions
                .iter()
                .map(|(&b, &s)| (b, s))
                .collect();
            for (b, v) in edges {
                let mut f = nodes[u].fail;
                while f != 0 && !nodes[f].transitions.contains_key(&b) {
                    f = nodes[f].fail;
                }
                let fail_target = nodes[f].transitions.get(&b).copied().unwrap_or(0);
                nodes[v].fail = fail_target;
                let extra_outputs = nodes[fail_target].outputs.clone();
                nodes[v].outputs.extend(extra_outputs);
                queue.push_back(v);
            }
        }

        Self {
            patterns: stored_patterns,
            nodes,
        }
    }

    /// Scans `haystack` in a single O(haystack.len() + matches) linear pass.
    pub fn find_all(&self, haystack: &str) -> Vec<PatternMatch> {
        let mut matches = Vec::new();
        let mut state = 0usize;

        for (pos, &b) in haystack.as_bytes().iter().enumerate() {
            while state != 0 && !self.nodes[state].transitions.contains_key(&b) {
                state = self.nodes[state].fail;
            }
            state = self.nodes[state].transitions.get(&b).copied().unwrap_or(0);
            for &pid in &self.nodes[state].outputs {
                let pat = &self.patterns[pid];
                let end_byte = pos + 1;
                let start_byte = end_byte.saturating_sub(pat.len());
                matches.push(PatternMatch {
                    pattern_id: pid,
                    pattern: pat.clone(),
                    start_byte,
                    end_byte,
                });
            }
        }
        matches
    }

    pub fn contains_any(&self, haystack: &str) -> bool {
        let mut state = 0usize;
        for &b in haystack.as_bytes() {
            while state != 0 && !self.nodes[state].transitions.contains_key(&b) {
                state = self.nodes[state].fail;
            }
            state = self.nodes[state].transitions.get(&b).copied().unwrap_or(0);
            if !self.nodes[state].outputs.is_empty() {
                return true;
            }
        }
        false
    }

    pub fn pattern_count(&self) -> usize {
        self.patterns.len()
    }
}
