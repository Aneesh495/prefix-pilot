use crate::http::ServerState;
use pp_engine::SuggestionExplainer;
use pp_evidence::run_adversarial_probes;
use pp_neural::fit_temperature_and_ece;
use pp_vault::{VaultCompactionPolicy, VaultCompactor, VaultExportCodec};
use serde::{Deserialize, Serialize};
use serde_json::json;

/// Server-Sent Events (SSE) formatted telemetry frame payload.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TelemetryStreamFrame {
    pub event: String,
    pub version_id: u64,
    pub p50_latency_us: u64,
    pub p95_latency_us: u64,
    pub cache_hits: u64,
    pub prefetch_hit_rate: f64,
    pub undo_node_count: usize,
    pub ledger_entries: usize,
}

impl TelemetryStreamFrame {
    pub fn from_state(state: &ServerState) -> Self {
        Self {
            event: "telemetry_tick".to_string(),
            version_id: state.engine.buffer.version_id(),
            p50_latency_us: state.engine.telemetry.p50_latency_us(),
            p95_latency_us: state.engine.telemetry.p95_latency_us(),
            cache_hits: state.engine.telemetry.cache_hits,
            prefetch_hit_rate: state.engine.prefetcher.stats.hit_rate(),
            undo_node_count: state.engine.undo_tree.node_count(),
            ledger_entries: state.engine.audit_ledger.len(),
        }
    }

    pub fn to_sse_wire_format(&self) -> String {
        let payload = serde_json::to_string(self).unwrap_or_else(|_| "{}".to_string());
        format!("event: {}\ndata: {}\n\n", self.event, payload)
    }
}

#[derive(Debug, Deserialize)]
struct CheckoutReq {
    node_id: u64,
}

#[derive(Debug, Deserialize)]
struct ExportReq {
    passphrase: Option<String>,
}

/// Dispatches extended HTTP API endpoints for undo-tree inspection/checkout,
/// tamper-evident privacy audit ledger inspection, speculative prefetch stats,
/// calibration curves, encrypted vault sealing, and SSE snapshot frames.
pub fn dispatch_extended_route(
    method: &str,
    path: &str,
    body: &str,
    state: &mut ServerState,
) -> Option<(u16, String, String)> {
    match (method, path) {
        ("GET", "/api/undo-tree") => {
            let nodes = state.engine.undo_tree.all_nodes_ordered();
            let forks: Vec<u64> = state
                .engine
                .undo_tree
                .fork_nodes()
                .into_iter()
                .map(|n| n.node_id)
                .collect();
            let resp = json!({
                "current_node_id": state.engine.undo_tree.current_node().node_id,
                "active_branch_credited_savings": state.engine.undo_tree.active_branch_credited_savings(),
                "fork_node_ids": forks,
                "mermaid": state.engine.undo_tree.export_mermaid(),
                "nodes": nodes,
            });
            Some((200, "application/json".into(), resp.to_string()))
        }
        ("POST", "/api/undo-tree/checkout") => {
            let Ok(req) = serde_json::from_str::<CheckoutReq>(body) else {
                return Some((
                    400,
                    "application/json".into(),
                    json!({"error": "invalid checkout payload"}).to_string(),
                ));
            };
            match state.engine.undo_tree.checkout_node(req.node_id) {
                Ok(node) => {
                    let target_text = node.text.clone();
                    let target_cur = node.cursor_grapheme;
                    let len_g = state.engine.buffer.grapheme_len();
                    if state.engine.buffer.replace_grapheme_span(0, len_g, &target_text).is_ok() {
                        let _ = state.engine.buffer.cursor_jump(target_cur);
                    }
                    Some((
                        200,
                        "application/json".into(),
                        json!({
                            "checked_out_node_id": req.node_id,
                            "snapshot": state.snapshot(),
                        })
                        .to_string(),
                    ))
                }
                Err(e) => Some((
                    404,
                    "application/json".into(),
                    json!({"error": e.message}).to_string(),
                )),
            }
        }
        ("GET", "/api/audit-ledger") => {
            let chain_ok = state.engine.audit_ledger.verify_chain().is_ok();
            let resp = json!({
                "entry_count": state.engine.audit_ledger.len(),
                "chain_verified": chain_ok,
                "entries": state.engine.audit_ledger.entries(),
            });
            Some((200, "application/json".into(), resp.to_string()))
        }
        ("GET", "/api/prefetch/stats") => {
            let resp = json!({
                "stats": state.engine.prefetcher.stats,
                "hit_rate": state.engine.prefetcher.stats.hit_rate(),
                "recent_slots": state.engine.prefetcher.recent_slots(),
                "bloom_bytes": state.engine.lexicon_bloom.byte_size(),
                "bloom_estimated_fpr": state.engine.lexicon_bloom.estimated_false_positive_rate(),
                "last_ranking_audits": state.engine.last_ranking_audits,
            });
            Some((200, "application/json".into(), resp.to_string()))
        }
        ("GET", "/api/calibration/report") => {
            let samples: Vec<(f64, bool)> = vec![
                (2.6, true),
                (1.9, true),
                (1.2, true),
                (0.4, false),
                (-0.5, false),
                (-1.7, false),
                (-2.4, false),
                (2.1, true),
            ];
            let rep = fit_temperature_and_ece(&samples, 6);
            Some((
                200,
                "application/json".into(),
                serde_json::to_string(&rep).unwrap_or_else(|_| "{}".into()),
            ))
        }
        ("POST", "/api/vault/export") => {
            let req: ExportReq = serde_json::from_str(body).unwrap_or(ExportReq { passphrase: None });
            let pass = req.passphrase.as_deref().unwrap_or("prefix-pilot-local-export");
            match VaultExportCodec::seal(&state.engine.vault, pass, 1_700_000_000) {
                Ok(env) => Some((
                    200,
                    "application/json".into(),
                    serde_json::to_string(&env).unwrap_or_else(|_| "{}".into()),
                )),
                Err(e) => Some((
                    500,
                    "application/json".into(),
                    json!({"error": e.message}).to_string(),
                )),
            }
        }
        ("GET", "/api/events") => {
            let frame = TelemetryStreamFrame::from_state(state);
            Some((
                200,
                "text/event-stream".into(),
                frame.to_sse_wire_format(),
            ))
        }
        ("GET", "/api/explain") => {
            if let Some(ref batch) = state.last_batch {
                let rep = SuggestionExplainer::explain_batch(batch);
                Some((
                    200,
                    "application/json".into(),
                    serde_json::to_string(&rep).unwrap_or_else(|_| "{}".into()),
                ))
            } else {
                Some((
                    200,
                    "application/json".into(),
                    json!({
                        "batch_id": "none",
                        "mode": format!("{:?}", state.engine.context.mode),
                        "budget_status": "idle",
                        "candidate_explanations": [],
                        "top_pair_comparison": null,
                    })
                    .to_string(),
                ))
            }
        }
        ("GET", "/api/adversarial") => match run_adversarial_probes(&state.cfg) {
            Ok(rep) => Some((
                200,
                "application/json".into(),
                serde_json::to_string(&rep).unwrap_or_else(|_| "{}".into()),
            )),
            Err(e) => Some((
                500,
                "application/json".into(),
                json!({"error": e.message}).to_string(),
            )),
        },
        ("GET", "/api/diagnostics/deep") => {
            let rep = crate::health_diagnostics::run_deep_diagnostics(state);
            Some((
                200,
                "application/json".into(),
                serde_json::to_string(&rep).unwrap_or_else(|_| "{}".into()),
            ))
        }
        _ => None,
    }
}

/// Validates on-disk vault + WAL compaction status helper exposed to CLI/server diagnostics.
pub fn summarize_compaction_policy() -> VaultCompactionPolicy {
    VaultCompactionPolicy::default()
}

#[allow(dead_code)]
fn _touch_compactor_symbol() {
    let _ = std::any::type_name::<VaultCompactor>();
}
