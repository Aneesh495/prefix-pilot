use crate::vault::{PersonalVault, VaultEntry};
use pp_types::{FieldContext, PrivacyPolicy, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Tombstone preventing purged or forgotten personal terms from re-appearing
/// when older replica snapshots are merged across local devices/profiles.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeletionTombstone {
    pub origin_scope: Option<String>,
    pub term: Option<String>,
    pub purge_all: bool,
    pub deleted_at_ts_sec: u64,
    pub reason: String,
}

/// Exportable replica state combining a serialized `PersonalVault` with its purge tombstones
/// and monotonic Lamport clock for conflict-free local synchronization.
#[derive(Debug, Clone)]
pub struct VaultReplicaState {
    pub replica_id: String,
    pub lamport_clock: u64,
    pub tombstones: Vec<DeletionTombstone>,
    pub vault: PersonalVault,
}

/// Summary report returned after CRDT reconciliation between two replicas.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VaultMergeReport {
    pub replica_a_id: String,
    pub replica_b_id: String,
    pub merged_lamport_clock: u64,
    pub merged_entries: usize,
    pub suppressed_by_tombstone: usize,
    pub active_tombstones: usize,
}

/// Conflict-free Replicated Data Type (LWW-Element-Set + tombstone barrier)
/// reconciler for merging isolated local personalization vaults safely.
pub struct VaultMergeReconciler;

impl VaultMergeReconciler {
    pub fn reconcile(
        a: &VaultReplicaState,
        b: &VaultReplicaState,
        policy: PrivacyPolicy,
    ) -> Result<(VaultReplicaState, VaultMergeReport)> {
        let merged_clock = a.lamport_clock.max(b.lamport_clock) + 1;

        // Deduplicate tombstones preserving latest deletion timestamp per selector
        let mut tomb_map: HashMap<(Option<String>, Option<String>, bool), DeletionTombstone> =
            HashMap::new();
        for t in a.tombstones.iter().chain(b.tombstones.iter()) {
            let key = (t.origin_scope.clone(), t.term.clone(), t.purge_all);
            tomb_map
                .entry(key)
                .and_modify(|existing| {
                    if t.deleted_at_ts_sec > existing.deleted_at_ts_sec {
                        *existing = t.clone();
                    }
                })
                .or_insert_with(|| t.clone());
        }
        let tombstones: Vec<DeletionTombstone> = tomb_map.into_values().collect();

        let mut merged_vault = PersonalVault::new(policy);
        let mut suppressed_by_tombstone = 0usize;

        // Collect all (scope, term) entries from both vaults; accumulate frequencies without resurrection past tombstones
        let scopes_a = collect_all_entries(&a.vault);
        let scopes_b = collect_all_entries(&b.vault);
        let mut combined: HashMap<(String, String), (VaultEntry, u64)> = HashMap::new();

        for e in scopes_a.into_iter().chain(scopes_b.into_iter()) {
            if is_killed_by_tombstone(&e.origin_scope, &e.term, e.last_seen_ts_sec, &tombstones) {
                suppressed_by_tombstone += 1;
                continue;
            }
            let key = (e.origin_scope.clone(), e.term.clone());
            combined
                .entry(key)
                .and_modify(|(acc, _)| {
                    acc.frequency = acc.frequency.max(e.frequency);
                    acc.decayed_weight = acc.decayed_weight.max(e.decayed_weight);
                    acc.last_seen_ts_sec = acc.last_seen_ts_sec.max(e.last_seen_ts_sec);
                })
                .or_insert_with(|| {
                    let ts = e.last_seen_ts_sec;
                    (e, ts)
                });
        }

        for ((_scope, _term), (entry, ts)) in combined {
            let ctx = FieldContext {
                origin_scope: entry.origin_scope.clone(),
                field_id: "crdt_merge".to_string(),
                is_password: false,
                is_hidden: false,
                autocomplete_off: false,
                private_mode: false,
                allow_personal_learning: true,
                mode: entry.mode,
                language: entry.language,
            };
            let _ = merged_vault.learn_term(&ctx, &entry.term, None, ts, entry.decayed_weight);
        }

        let merged_entries = merged_vault.total_entries();
        let active_tombstones = tombstones.len();

        let state = VaultReplicaState {
            replica_id: format!("{}<->{}", a.replica_id, b.replica_id),
            lamport_clock: merged_clock,
            tombstones,
            vault: merged_vault,
        };
        let report = VaultMergeReport {
            replica_a_id: a.replica_id.clone(),
            replica_b_id: b.replica_id.clone(),
            merged_lamport_clock: merged_clock,
            merged_entries,
            suppressed_by_tombstone,
            active_tombstones,
        };
        Ok((state, report))
    }
}

fn collect_all_entries(vault: &PersonalVault) -> Vec<VaultEntry> {
    let mut out = Vec::new();
    for scope in vault.scope_names() {
        out.extend(vault.scope_entries(&scope));
    }
    out
}

fn is_killed_by_tombstone(
    scope: &str,
    term: &str,
    entry_ts: u64,
    tombstones: &[DeletionTombstone],
) -> bool {
    let low_term = term.to_lowercase();
    for t in tombstones {
        if t.deleted_at_ts_sec < entry_ts {
            continue;
        }
        if t.purge_all {
            return true;
        }
        let scope_match = match &t.origin_scope {
            Some(s) => s == scope,
            None => true,
        };
        let term_match = match &t.term {
            Some(tm) => low_term.contains(&tm.to_lowercase()),
            None => true,
        };
        if scope_match && term_match {
            return true;
        }
    }
    false
}
