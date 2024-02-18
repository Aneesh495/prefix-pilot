use serde::{Deserialize, Serialize};
use unicode_segmentation::UnicodeSegmentation;

/// Lifecycle state for Input Method Editor (IME) composition (Japanese, Chinese,
/// Korean Hangul, accented dead-key sequences).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum ImePhase {
    Idle,
    Composing {
        anchor_grapheme: usize,
        preedit: String,
        clauses: Vec<String>,
        active_clause_idx: usize,
        started_ts_ms: u64,
        update_count: u32,
    },
}

impl Default for ImePhase {
    fn default() -> Self {
        Self::Idle
    }
}

/// Manages IME composition updates, clause splits, delayed commits, and
/// cancellation-safe interactions with autocomplete.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ImeSession {
    pub phase: ImePhase,
    pub last_commit_delay_ms: u64,
    pub delayed_commit_count: u64,
    pub cancelled_count: u64,
}

impl ImeSession {
    pub fn is_composing(&self) -> bool {
        matches!(self.phase, ImePhase::Composing { .. })
    }

    pub fn start(&mut self, anchor_grapheme: usize, preedit: &str, now_ms: u64) {
        let clauses = segment_ime_clauses(preedit);
        self.phase = ImePhase::Composing {
            anchor_grapheme,
            preedit: preedit.to_string(),
            clauses,
            active_clause_idx: 0,
            started_ts_ms: now_ms,
            update_count: 1,
        };
    }

    pub fn update(&mut self, anchor_grapheme: usize, preedit: &str, active_clause_idx: usize, now_ms: u64) {
        let clauses = segment_ime_clauses(preedit);
        let safe_idx = if clauses.is_empty() {
            0
        } else {
            active_clause_idx.min(clauses.len() - 1)
        };
        match &mut self.phase {
            ImePhase::Composing {
                preedit: p,
                clauses: c,
                active_clause_idx: idx,
                update_count,
                ..
            } => {
                *p = preedit.to_string();
                *c = clauses;
                *idx = safe_idx;
                *update_count += 1;
            }
            ImePhase::Idle => {
                self.phase = ImePhase::Composing {
                    anchor_grapheme,
                    preedit: preedit.to_string(),
                    clauses,
                    active_clause_idx: safe_idx,
                    started_ts_ms: now_ms,
                    update_count: 1,
                };
            }
        }
    }

    /// Completes composition, tracking delayed commits (> 250ms) so evaluation
    /// can surface delayed-IME latency and suppression compliance.
    pub fn commit(&mut self, delayed_ms: u64) -> Option<(usize, String)> {
        let prev = std::mem::replace(&mut self.phase, ImePhase::Idle);
        match prev {
            ImePhase::Composing {
                anchor_grapheme,
                preedit,
                ..
            } => {
                self.last_commit_delay_ms = delayed_ms;
                if delayed_ms >= 250 {
                    self.delayed_commit_count += 1;
                }
                Some((anchor_grapheme, preedit))
            }
            ImePhase::Idle => {
                self.last_commit_delay_ms = delayed_ms;
                if delayed_ms >= 250 {
                    self.delayed_commit_count += 1;
                }
                None
            }
        }
    }

    pub fn cancel(&mut self) {
        if self.is_composing() {
            self.cancelled_count += 1;
        }
        self.phase = ImePhase::Idle;
    }

    pub fn preedit_text(&self) -> Option<&str> {
        match &self.phase {
            ImePhase::Composing { preedit, .. } => Some(preedit.as_str()),
            ImePhase::Idle => None,
        }
    }
}

fn segment_ime_clauses(preedit: &str) -> Vec<String> {
    if preedit.is_empty() {
        return Vec::new();
    }
    let mut clauses = Vec::new();
    let mut current = String::new();
    for g in preedit.graphemes(true) {
        current.push_str(g);
        if g == " " || g == "、" || g == "。" || g == "・" {
            if !current.trim().is_empty() {
                clauses.push(current.trim().to_string());
            }
            current.clear();
        }
    }
    if !current.is_empty() {
        clauses.push(current);
    }
    clauses
}
