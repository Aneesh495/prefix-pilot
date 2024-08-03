use crate::error::{ErrorCode, PrefixPilotError, Result};
use serde::{Deserialize, Serialize};

pub const API_PROTOCOL_VERSION: &str = "pp.http_api.v1";

/// Machine-readable descriptor of every HTTP & Desktop IPC contract endpoint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EndpointContractSpec {
    pub method: String,
    pub path: String,
    pub summary: String,
    pub mutates_buffer: bool,
    pub privacy_sensitive: bool,
}

/// Complete registry of Prefix Pilot protocol contracts for runtime introspection.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProtocolSchemaCatalog {
    pub protocol_version: String,
    pub desktop_ipc_version: String,
    pub trace_schema_version: String,
    pub endpoints: Vec<EndpointContractSpec>,
}

impl ProtocolSchemaCatalog {
    pub fn built_in() -> Self {
        let eps = [
            ("GET", "/api/health", "Liveness probe and server build tag", false, false),
            ("GET", "/api/state", "Current editor buffer, cursor offsets, credit report, and prediction batch", false, true),
            ("POST", "/api/reset", "Reset active workspace editor buffer cleanly", true, false),
            ("POST", "/api/edit", "Apply insert, delete, cursor_jump, selection, IME lifecycle, or undo/redo", true, true),
            ("POST", "/api/predict", "Run incremental autocomplete + repair + reranker pipeline", false, true),
            ("POST", "/api/accept", "Accept ranked candidate (full or partial multi-token) with version lock", true, true),
            ("POST", "/api/reject", "Explicitly dismiss current prediction batch and log rejection event", false, false),
            ("POST", "/api/mode", "Switch domain mode, language, origin scope, or privacy/password gates", false, false),
            ("GET", "/api/vault", "Inspect personal vault terms scoped strictly to current origin", false, true),
            ("POST", "/api/vault/purge", "Selectively purge scope/term or trigger exponential half-life aging", true, false),
            ("POST", "/api/vault/export", "Seal vault snapshot into password-protected SHA-256 encrypted envelope", false, true),
            ("GET", "/api/trace", "Export deterministic replay trace for verification", false, true),
            ("POST", "/api/replay/verify", "Independently verify trace keystroke credit and privacy invariants", false, false),
            ("GET", "/api/undo-tree", "Retrieve non-linear branching Undo DAG and active credit branch", false, true),
            ("POST", "/api/undo-tree/checkout", "Checkout an arbitrary preserved undo-tree branch node", true, true),
            ("GET", "/api/audit-ledger", "Inspect SHA-256 hash-chained privacy & purge ledger", false, false),
            ("GET", "/api/prefetch/stats", "Query next-keystroke prefetch hit rate, Bloom footprint, and MMR audits", false, false),
            ("GET", "/api/calibration/report", "Compute temperature scaling ECE and Brier reliability bins", false, false),
            ("GET", "/api/events", "Emit Server-Sent Events (SSE) telemetry frame", false, false),
            ("GET", "/api/desktop/conformance", "Run live desktop integration conformance assertions", false, false),
        ];

        Self {
            protocol_version: API_PROTOCOL_VERSION.to_string(),
            desktop_ipc_version: "pp.desktop.v1".to_string(),
            trace_schema_version: crate::TRACE_SCHEMA_VERSION.to_string(),
            endpoints: eps
                .into_iter()
                .map(|(m, p, s, mutates, priv_s)| EndpointContractSpec {
                    method: m.to_string(),
                    path: p.to_string(),
                    summary: s.to_string(),
                    mutates_buffer: mutates,
                    privacy_sensitive: priv_s,
                })
                .collect(),
        }
    }

    pub fn validate_endpoint_registered(&self, method: &str, path: &str) -> Result<()> {
        let found = self
            .endpoints
            .iter()
            .any(|e| e.method.eq_ignore_ascii_case(method) && e.path == path);
        if found {
            Ok(())
        } else {
            Err(PrefixPilotError::new(
                ErrorCode::ConfigInvalid,
                format!("Endpoint {} {} is missing from protocol schema catalog", method, path),
            ))
        }
    }
}
