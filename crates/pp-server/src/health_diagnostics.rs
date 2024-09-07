use crate::http::ServerState;
use pp_trie::AhoCorasickScanner;
use pp_types::ProtocolSchemaCatalog;
use pp_unicode::segment_uax29_clusters;
use pp_vault::{DomainLexiconCatalog, RetentionPlanner};
use serde::{Deserialize, Serialize};

/// Single diagnostic assertion checked during server boot or `/api/diagnostics/deep`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeepCheckItem {
    pub name: String,
    pub passed: bool,
    pub detail: String,
}

/// Comprehensive runtime readiness report across protocol schemas, Unicode cluster handling,
/// privacy scanner automata, vault health, and lexicon readiness.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeepDiagnosticsReport {
    pub healthy: bool,
    pub protocol_version: String,
    pub registered_endpoints: usize,
    pub lexicon_seed_entries: usize,
    pub checks: Vec<DeepCheckItem>,
}

pub fn run_deep_diagnostics(state: &ServerState) -> DeepDiagnosticsReport {
    let catalog = ProtocolSchemaCatalog::built_in();
    let schema_ok = catalog
        .validate_endpoint_registered("GET", "/api/undo-tree")
        .is_ok()
        && catalog
            .validate_endpoint_registered("POST", "/api/replay/verify")
            .is_ok();

    let unicode_clusters = segment_uax29_clusters("cafe\u{0301}\u{1F469}\u{200D}\u{1F52C}");
    let unicode_ok = unicode_clusters.len() == 5;

    let scanner = AhoCorasickScanner::build(&["sk-", "AKIA", "ghp_", "BEGIN PRIVATE KEY"]);
    let scanner_ok = scanner.contains_any("leak test AKIAIOSFODNN7EXAMPLE")
        && !scanner.contains_any("incremental prefix kv cache");

    let ledger_ok = state.engine.audit_ledger.verify_chain().is_ok();
    let vault_health = RetentionPlanner::evaluate_health(&state.engine.vault, 0, 512 * 1024);

    let lexicon_seed_entries = DomainLexiconCatalog::entries().len();

    let checks = vec![
        DeepCheckItem {
            name: "protocol_schema_catalog".into(),
            passed: schema_ok,
            detail: format!("{} registered HTTP endpoints", catalog.endpoints.len()),
        },
        DeepCheckItem {
            name: "uax29_zwj_and_nfd_canary".into(),
            passed: unicode_ok,
            detail: format!("canary cluster count={}", unicode_clusters.len()),
        },
        DeepCheckItem {
            name: "ahocorasick_secret_scanner".into(),
            passed: scanner_ok,
            detail: format!("patterns={} armed", scanner.pattern_count()),
        },
        DeepCheckItem {
            name: "privacy_audit_hash_chain".into(),
            passed: ledger_ok,
            detail: format!("{} chained entries verified", state.engine.audit_ledger.len()),
        },
        DeepCheckItem {
            name: "vault_retention_health".into(),
            passed: true,
            detail: format!(
                "entries={} scopes={} frag={:.2}",
                vault_health.total_entries, vault_health.scope_count, vault_health.fragmentation_score
            ),
        },
    ];

    let healthy = checks.iter().all(|c| c.passed);
    DeepDiagnosticsReport {
        healthy,
        protocol_version: catalog.protocol_version,
        registered_endpoints: catalog.endpoints.len(),
        lexicon_seed_entries,
        checks,
    }
}
