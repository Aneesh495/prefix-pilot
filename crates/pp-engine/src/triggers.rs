use pp_types::{BoundaryTag, BudgetConfig, InputMode};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum TriggerDecision {
    TriggerImmediate,
    TriggerAfterPause,
    SuppressBackspaceHysteresis,
    SuppressTooShortPrefix,
    SuppressBoundary,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TriggerState {
    pub consecutive_deletes: u32,
    pub last_event_ts_ms: u64,
    pub last_delete_ts_ms: u64,
}

/// Evaluates pause thresholds, rapid-backspace hysteresis, and domain context
/// triggers before launching prediction pipelines.
pub struct TriggerPolicyEngine;

impl TriggerPolicyEngine {
    pub fn evaluate(
        state: &TriggerState,
        now_ms: u64,
        prefix_graphemes: usize,
        boundary: BoundaryTag,
        mode: InputMode,
        budget: &BudgetConfig,
    ) -> TriggerDecision {
        if boundary.suppresses_inline_ghost() {
            return TriggerDecision::SuppressBoundary;
        }
        // Avoid popping suggestions immediately during rapid backspacing bursts
        if state.consecutive_deletes >= 2
            && now_ms.saturating_sub(state.last_delete_ts_ms) < budget.pause_threshold_ms * 2
        {
            return TriggerDecision::SuppressBackspaceHysteresis;
        }
        if matches!(boundary, BoundaryTag::CodeMemberAccess | BoundaryTag::FormFieldStart) {
            return TriggerDecision::TriggerImmediate;
        }
        if prefix_graphemes >= budget.min_prefix_graphemes {
            return TriggerDecision::TriggerImmediate;
        }
        if matches!(mode, InputMode::Prose | InputMode::EmailForm)
            && matches!(boundary, BoundaryTag::Whitespace | BoundaryTag::SentenceStart)
            && now_ms.saturating_sub(state.last_event_ts_ms) >= budget.pause_threshold_ms
        {
            return TriggerDecision::TriggerAfterPause;
        }
        TriggerDecision::SuppressTooShortPrefix
    }

    /// Generates lightweight structured hints for repetitive form entry fields
    /// (such as status labels, ISO date prefixes, or CLI flags) when no token prefix exists yet.
    pub fn structured_form_hints(left_context: &str, mode: InputMode) -> Vec<String> {
        if mode != InputMode::EmailForm && mode != InputMode::Technical {
            return Vec::new();
        }
        let line = left_context.rsplit('\n').next().unwrap_or(left_context).trim_start();
        let lower = line.to_lowercase();
        if lower.starts_with("status:") {
            return vec!["verified".into(), "resolved".into(), "pending_review".into()];
        }
        if lower.starts_with("environment:") {
            return vec!["local-mac-aarch64".into(), "staging-cluster".into(), "production".into()];
        }
        if lower.starts_with("subject:") {
            return vec!["Weekly Release Verification".into(), "Deployment Readiness Checklist".into()];
        }
        Vec::new()
    }
}
