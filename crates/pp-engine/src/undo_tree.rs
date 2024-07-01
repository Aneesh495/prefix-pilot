use pp_types::{ErrorCode, PrefixPilotError, Result};
use pp_unicode::diff_grapheme_texts;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Classification of the edit action that created a node in the undo DAG.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UndoActionKind {
    Root,
    ManualInsert,
    ManualDelete,
    AcceptCompletion,
    AcceptRepair,
    ImeCommit,
    BranchRestore,
}

/// One immutable state snapshot in the branching undo tree.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UndoNode {
    pub node_id: u64,
    pub parent_id: Option<u64>,
    pub children: Vec<u64>,
    pub sequence_no: u64,
    pub timestamp_ms: u64,
    pub text: String,
    pub cursor_grapheme: usize,
    pub version_id: u64,
    pub action: UndoActionKind,
    pub label: String,
    /// Optional credited keystrokes saved attached to this node (revoked if rolled past).
    pub credited_savings: usize,
}

/// Summary comparing two states across undo branches.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BranchDiffSummary {
    pub from_node: u64,
    pub to_node: u64,
    pub grapheme_ops: usize,
    pub common_ancestor: u64,
    pub target_text: String,
}

/// Non-linear branching Undo/Redo tree preserving alternate accepted continuations
/// after a user undoes an acceptance and takes a different typing path.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UndoTree {
    nodes: HashMap<u64, UndoNode>,
    current_id: u64,
    next_id: u64,
    next_seq: u64,
}

impl Default for UndoTree {
    fn default() -> Self {
        Self::new("", 0, 1, 0)
    }
}

impl UndoTree {
    pub fn new(initial_text: &str, cursor_grapheme: usize, version_id: u64, ts_ms: u64) -> Self {
        let root = UndoNode {
            node_id: 0,
            parent_id: None,
            children: Vec::new(),
            sequence_no: 0,
            timestamp_ms: ts_ms,
            text: initial_text.to_string(),
            cursor_grapheme,
            version_id,
            action: UndoActionKind::Root,
            label: "initial buffer".to_string(),
            credited_savings: 0,
        };
        let mut nodes = HashMap::new();
        nodes.insert(0, root);
        Self {
            nodes,
            current_id: 0,
            next_id: 1,
            next_seq: 1,
        }
    }

    pub fn current_node(&self) -> &UndoNode {
        self.nodes.get(&self.current_id).expect("current node present")
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Records a new state child under `self.current_id` without discarding any existing
    /// sibling branches at `self.current_id`.
    pub fn push_state(
        &mut self,
        text: impl Into<String>,
        cursor_grapheme: usize,
        version_id: u64,
        ts_ms: u64,
        action: UndoActionKind,
        label: impl Into<String>,
        credited_savings: usize,
    ) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        let seq = self.next_seq;
        self.next_seq += 1;
        let parent = self.current_id;

        let node = UndoNode {
            node_id: id,
            parent_id: Some(parent),
            children: Vec::new(),
            sequence_no: seq,
            timestamp_ms: ts_ms,
            text: text.into(),
            cursor_grapheme,
            version_id,
            action,
            label: label.into(),
            credited_savings,
        };
        if let Some(p) = self.nodes.get_mut(&parent) {
            p.children.push(id);
        }
        self.nodes.insert(id, node);
        self.current_id = id;
        id
    }

    /// Steps backward to the parent of `current_id`, returning the restored node if one exists.
    pub fn step_undo(&mut self) -> Option<&UndoNode> {
        let parent = self.nodes.get(&self.current_id)?.parent_id?;
        self.current_id = parent;
        self.nodes.get(&self.current_id)
    }

    /// Steps forward along the most recently created child branch (or explicit `branch_idx`),
    /// returning the new current node if available.
    pub fn step_redo(&mut self, branch_idx: Option<usize>) -> Option<&UndoNode> {
        let children = &self.nodes.get(&self.current_id)?.children;
        if children.is_empty() {
            return None;
        }
        let target_id = match branch_idx {
            Some(i) => *children.get(i)?,
            None => *children.last()?,
        };
        self.current_id = target_id;
        self.nodes.get(&self.current_id)
    }

    /// Jumps directly to any preserved node `node_id` (enabling alternate-branch restoration).
    pub fn checkout_node(&mut self, node_id: u64) -> Result<&UndoNode> {
        if !self.nodes.contains_key(&node_id) {
            return Err(PrefixPilotError::new(
                ErrorCode::InvalidOffset,
                format!("UndoTree node {} does not exist", node_id),
            ));
        }
        self.current_id = node_id;
        Ok(self.nodes.get(&self.current_id).expect("verified exists"))
    }

    /// Lists all branch fork points (nodes with >= 2 child continuations).
    pub fn fork_nodes(&self) -> Vec<&UndoNode> {
        let mut out: Vec<&UndoNode> = self
            .nodes
            .values()
            .filter(|n| n.children.len() >= 2)
            .collect();
        out.sort_by_key(|n| n.node_id);
        out
    }

    /// Computes total credited keystroke savings along the active path from root -> `current_id`.
    pub fn active_branch_credited_savings(&self) -> usize {
        let mut cur = Some(self.current_id);
        let mut total = 0usize;
        while let Some(id) = cur {
            if let Some(node) = self.nodes.get(&id) {
                total += node.credited_savings;
                cur = node.parent_id;
            } else {
                break;
            }
        }
        total
    }

    /// Computes shortest path LCA + grapheme diff between `from_node` and `to_node`.
    pub fn diff_nodes(&self, from_node: u64, to_node: u64) -> Result<BranchDiffSummary> {
        let a = self.nodes.get(&from_node).ok_or_else(|| {
            PrefixPilotError::new(ErrorCode::InvalidOffset, "from_node missing")
        })?;
        let b = self.nodes.get(&to_node).ok_or_else(|| {
            PrefixPilotError::new(ErrorCode::InvalidOffset, "to_node missing")
        })?;

        let anc_a = self.ancestors(from_node);
        let mut cur = Some(to_node);
        let mut lca = 0u64;
        while let Some(id) = cur {
            if anc_a.contains(&id) {
                lca = id;
                break;
            }
            cur = self.nodes.get(&id).and_then(|n| n.parent_id);
        }

        let ops = diff_grapheme_texts(&a.text, &b.text);
        Ok(BranchDiffSummary {
            from_node,
            to_node,
            grapheme_ops: ops.len(),
            common_ancestor: lca,
            target_text: b.text.clone(),
        })
    }

    /// Returns all nodes sorted by creation `node_id` for UI/timeline rendering.
    pub fn all_nodes_ordered(&self) -> Vec<UndoNode> {
        let mut list: Vec<UndoNode> = self.nodes.values().cloned().collect();
        list.sort_by_key(|n| n.node_id);
        list
    }

    /// Renders a clean Mermaid `flowchart LR` representation of the branching undo DAG.
    pub fn export_mermaid(&self) -> String {
        let mut lines = vec!["flowchart LR".to_string()];
        let nodes = self.all_nodes_ordered();
        for n in &nodes {
            let marker = if n.node_id == self.current_id { "*" } else { "" };
            let clean_label = n.label.replace('"', "'");
            lines.push(format!(
                "  n{}[\"{}#{}: {} (v{})\"]",
                n.node_id, marker, n.node_id, clean_label, n.version_id
            ));
            for &c in &n.children {
                lines.push(format!("  n{} --> n{}", n.node_id, c));
            }
        }
        lines.join("\n")
    }

    fn ancestors(&self, node_id: u64) -> Vec<u64> {
        let mut out = Vec::new();
        let mut cur = Some(node_id);
        while let Some(id) = cur {
            out.push(id);
            cur = self.nodes.get(&id).and_then(|n| n.parent_id);
        }
        out
    }
}
