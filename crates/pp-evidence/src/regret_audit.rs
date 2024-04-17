use pp_engine::summarize_trace_analytics;
use pp_types::{InputMode, TraceSession};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RegretAuditReport {
    pub session_id: String,
    pub accept_count: usize,
    pub immediate_undo_regrets: usize,
    pub regret_rate: f64,
    pub mean_latency_us: f64,
    pub passed: bool,
}

/// Audits a `TraceSession` for user regret (immediate undo after accepting a
/// suggestion) and verifies regret stays within calibrated human-control thresholds.
pub fn audit_session_regret(trace: &TraceSession, max_regret_rate: f64) -> RegretAuditReport {
    let summary = summarize_trace_analytics(&trace.events, trace.initial_context.mode);
    let mut accept_count = 0usize;
    let mut immediate_undo_regrets = 0usize;
    for m in summary.by_mode.values() {
        accept_count += m.accepted;
        immediate_undo_regrets += m.immediate_undone;
    }
    let passed = summary.regret_undo_rate <= max_regret_rate;
    RegretAuditReport {
        session_id: trace.session_id.clone(),
        accept_count,
        immediate_undo_regrets,
        regret_rate: summary.regret_undo_rate,
        mean_latency_us: summary.mean_prediction_latency_us,
        passed,
    }
}

pub fn default_mode_label(mode: InputMode) -> &'static str {
    mode.as_str()
}
