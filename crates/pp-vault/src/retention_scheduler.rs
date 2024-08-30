use crate::vault::PersonalVault;
use serde::{Deserialize, Serialize};

/// Action recommended by `MaintenancePlanner` after auditing vault fragmentation,
/// stale entry density, and WAL size thresholds.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum MaintenanceRecommendation {
    CompactWal { wal_bytes: u64 },
    RunExponentialAging { stale_entries_estimated: usize },
    PruneLowWeightScopes { affected_scopes: usize },
    ExportEncryptedCheckpoint,
    HealthyNoActionNeeded,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VaultHealthReport {
    pub total_entries: usize,
    pub scope_count: usize,
    pub avg_entries_per_scope: f64,
    pub wal_bytes: u64,
    pub fragmentation_score: f64,
    pub recommendations: Vec<MaintenanceRecommendation>,
}

/// Evaluates personalization vault storage health and emits prioritized compaction/aging plans.
pub struct RetentionPlanner;

impl RetentionPlanner {
    pub fn evaluate_health(
        vault: &PersonalVault,
        wal_bytes: u64,
        wal_compact_threshold_bytes: u64,
    ) -> VaultHealthReport {
        let total = vault.total_entries();
        let scopes = vault.scope_count();
        let avg = if scopes == 0 {
            0.0
        } else {
            total as f64 / scopes as f64
        };

        let mut singletons = 0usize;
        let mut stale_est = 0usize;
        for s in vault.scope_names() {
            let entries = vault.scope_entries(&s);
            if entries.len() <= 1 {
                singletons += 1;
            }
            for e in entries {
                if e.decayed_weight < 0.35 {
                    stale_est += 1;
                }
            }
        }

        let frag = if scopes == 0 {
            0.0
        } else {
            singletons as f64 / scopes as f64
        };

        let mut recs = Vec::new();
        if wal_bytes >= wal_compact_threshold_bytes {
            recs.push(MaintenanceRecommendation::CompactWal { wal_bytes });
        }
        if stale_est >= 5 {
            recs.push(MaintenanceRecommendation::RunExponentialAging {
                stale_entries_estimated: stale_est,
            });
        }
        if singletons >= 10 {
            recs.push(MaintenanceRecommendation::PruneLowWeightScopes {
                affected_scopes: singletons,
            });
        }
        if total >= 100 {
            recs.push(MaintenanceRecommendation::ExportEncryptedCheckpoint);
        }
        if recs.is_empty() {
            recs.push(MaintenanceRecommendation::HealthyNoActionNeeded);
        }

        VaultHealthReport {
            total_entries: total,
            scope_count: scopes,
            avg_entries_per_scope: avg,
            wal_bytes,
            fragmentation_score: frag,
            recommendations: recs,
        }
    }
}
