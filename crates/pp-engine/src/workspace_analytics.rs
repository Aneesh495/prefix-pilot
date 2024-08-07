use crate::interactive_session::WorkspaceSessionManager;
use pp_types::InputMode;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Activity and keystroke efficiency metrics aggregated for a single document scope/tab.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TabEfficiencyRow {
    pub tab_id: String,
    pub origin_scope: String,
    pub mode: InputMode,
    pub grapheme_len: usize,
    pub manual_graphemes: usize,
    pub credited_saved: usize,
    pub savings_ratio: f64,
    pub p50_latency_us: u64,
    pub prefetch_hit_rate: f64,
    pub undo_nodes: usize,
    pub audit_ledger_entries: usize,
}

/// Workspace-wide telemetry roll-up across all active tabs & origin scopes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkspaceAnalyticsReport {
    pub tab_count: usize,
    pub active_tab_id: String,
    pub total_graphemes: usize,
    pub total_credited_saved: usize,
    pub overall_savings_ratio: f64,
    pub mode_tab_counts: BTreeMap<String, usize>,
    pub tabs: Vec<TabEfficiencyRow>,
}

/// Aggregates workspace-wide productivity, prefetch hit rates, and privacy ledger counts
/// across every open tab in `WorkspaceSessionManager`.
pub struct WorkspaceAnalytics;

impl WorkspaceAnalytics {
    pub fn summarize(manager: &mut WorkspaceSessionManager) -> WorkspaceAnalyticsReport {
        let summaries = manager.list_tabs();
        let active_tab_id = summaries
            .iter()
            .find(|t| t.is_active)
            .map(|t| t.tab_id.clone())
            .unwrap_or_else(|| "tab_main".to_string());

        let mut rows = Vec::with_capacity(summaries.len());
        let mut mode_counts: BTreeMap<String, usize> = BTreeMap::new();
        let mut total_g = 0usize;
        let mut total_saved = 0usize;
        let mut total_manual = 0usize;

        let tab_ids: Vec<String> = summaries.iter().map(|t| t.tab_id.clone()).collect();
        for tid in tab_ids {
            if manager.switch_tab(&tid).is_ok() {
                let eng = manager.active_engine_mut();
                let credit = eng.credit_report();
                let mode_str = format!("{:?}", eng.context.mode);
                *mode_counts.entry(mode_str).or_insert(0) += 1;

                total_g += eng.buffer.grapheme_len();
                total_saved += credit.credited_graphemes_saved;
                total_manual += credit.manual_graphemes_typed;

                rows.push(TabEfficiencyRow {
                    tab_id: tid,
                    origin_scope: eng.context.origin_scope.clone(),
                    mode: eng.context.mode,
                    grapheme_len: eng.buffer.grapheme_len(),
                    manual_graphemes: credit.manual_graphemes_typed,
                    credited_saved: credit.credited_graphemes_saved,
                    savings_ratio: credit.keystroke_savings_ratio,
                    p50_latency_us: eng.telemetry.p50_latency_us(),
                    prefetch_hit_rate: eng.prefetcher.stats.hit_rate(),
                    undo_nodes: eng.undo_tree.node_count(),
                    audit_ledger_entries: eng.audit_ledger.len(),
                });
            }
        }
        let _ = manager.switch_tab(&active_tab_id);

        let overall_savings_ratio = if total_saved + total_manual == 0 {
            0.0
        } else {
            total_saved as f64 / (total_saved + total_manual) as f64
        };

        WorkspaceAnalyticsReport {
            tab_count: rows.len(),
            active_tab_id,
            total_graphemes: total_g,
            total_credited_saved: total_saved,
            overall_savings_ratio,
            mode_tab_counts: mode_counts,
            tabs: rows,
        }
    }
}
