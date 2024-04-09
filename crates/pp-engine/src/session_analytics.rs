use pp_types::{CandidateKind, InputMode, TraceEvent, TraceEventPayload};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ModeAnalytics {
    pub shown_batches: usize,
    pub accepted: usize,
    pub rejected: usize,
    pub immediate_undone: usize,
    pub total_latency_us: u64,
    pub repair_accepts: usize,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SessionAnalyticsReport {
    pub total_events: usize,
    pub active_mode_at_end: String,
    pub mean_prediction_latency_us: f64,
    pub accept_rate: f64,
    pub regret_undo_rate: f64,
    pub by_mode: BTreeMap<String, ModeAnalytics>,
}

/// Aggregates fine-grained session analytics from any `TraceEvent` stream,
/// tracking per-mode acceptance, regret (immediate undo after accept), and latency.
pub fn summarize_trace_analytics(
    events: &[TraceEvent],
    initial_mode: InputMode,
) -> SessionAnalyticsReport {
    let mut mode = initial_mode;
    let mut by_mode: BTreeMap<String, ModeAnalytics> = BTreeMap::new();
    let mut last_event_was_accept_in: Option<String> = None;
    let mut last_batch_kinds: std::collections::HashMap<String, CandidateKind> =
        std::collections::HashMap::new();
    let mut total_shown = 0usize;
    let mut total_acc = 0usize;
    let mut total_undone = 0usize;
    let mut total_lat_us = 0u64;

    for ev in events {
        let key = mode.as_str().to_string();
        match &ev.payload {
            TraceEventPayload::ModeSwitch { mode: next_m, .. } => {
                mode = *next_m;
                last_event_was_accept_in = None;
            }
            TraceEventPayload::PredictShown {
                batch_id,
                candidates,
                latency_us,
                ..
            } => {
                let entry = by_mode.entry(key).or_default();
                entry.shown_batches += 1;
                entry.total_latency_us += *latency_us;
                total_shown += 1;
                total_lat_us += *latency_us;
                if let Some(top) = candidates.first() {
                    last_batch_kinds.insert(batch_id.clone(), top.kind);
                }
                last_event_was_accept_in = None;
            }
            TraceEventPayload::Accept { batch_id, .. } => {
                let entry = by_mode.entry(key.clone()).or_default();
                entry.accepted += 1;
                if last_batch_kinds
                    .get(batch_id)
                    .is_some_and(|k| k.is_repair())
                {
                    entry.repair_accepts += 1;
                }
                total_acc += 1;
                last_event_was_accept_in = Some(key);
            }
            TraceEventPayload::Reject { .. } => {
                let entry = by_mode.entry(key).or_default();
                entry.rejected += 1;
                last_event_was_accept_in = None;
            }
            TraceEventPayload::Undo => {
                if let Some(acc_mode) = last_event_was_accept_in.take() {
                    let entry = by_mode.entry(acc_mode).or_default();
                    entry.immediate_undone += 1;
                    total_undone += 1;
                }
            }
            _ => {
                last_event_was_accept_in = None;
            }
        }
    }

    SessionAnalyticsReport {
        total_events: events.len(),
        active_mode_at_end: mode.as_str().to_string(),
        mean_prediction_latency_us: total_lat_us as f64 / (total_shown.max(1) as f64),
        accept_rate: total_acc as f64 / (total_shown.max(1) as f64),
        regret_undo_rate: total_undone as f64 / (total_acc.max(1) as f64),
        by_mode,
    }
}
