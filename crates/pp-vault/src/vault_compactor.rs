use crate::encrypted_export::{EncryptedVaultEnvelope, VaultExportCodec};
use crate::vault::PersonalVault;
use crate::wal::VaultWal;
use pp_types::{PrivacyPolicy, Result};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Policy triggering automatic WAL compaction and snapshot aging.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VaultCompactionPolicy {
    pub age_hours_per_compaction: f64,
    pub purge_empty_scopes: bool,
    pub create_encrypted_backup: bool,
    pub backup_epoch_sec: u64,
}

impl Default for VaultCompactionPolicy {
    fn default() -> Self {
        Self {
            age_hours_per_compaction: 24.0,
            purge_empty_scopes: true,
            create_encrypted_backup: false,
            backup_epoch_sec: 1_700_000_000,
        }
    }
}

/// Auditable result returned by `VaultCompactor::compact_wal_and_rotate`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VaultCompactionReport {
    pub wal_records_replayed: usize,
    pub entries_before_aging: usize,
    pub entries_pruned_by_aging: usize,
    pub entries_after: usize,
    pub active_scopes: usize,
    pub snapshot_sha256: String,
    pub encrypted_backup_bytes: usize,
}

/// Combines WAL crash recovery, periodic exponential aging, orphaned-entry cleanup,
/// atomic snapshot commit, and optional encrypted archival sealing into one operation.
pub struct VaultCompactor;

impl VaultCompactor {
    pub fn compact_wal_and_rotate(
        wal_path: &Path,
        snapshot_path: &Path,
        encrypted_backup_path: Option<&Path>,
        passphrase: Option<&str>,
        policy: PrivacyPolicy,
        compaction_policy: &VaultCompactionPolicy,
    ) -> Result<(PersonalVault, VaultCompactionReport)> {
        let base_snapshot = if snapshot_path.exists() {
            Some(snapshot_path)
        } else {
            None
        };

        let (mut vault, recovery) = VaultWal::recover_into(wal_path, policy.clone(), base_snapshot)?;
        let entries_before_aging = vault.total_entries();
        let entries_pruned_by_aging = vault.age_entries(compaction_policy.age_hours_per_compaction);
        let entries_after = vault.total_entries();

        // Compact via VaultWal atomic writer so both snapshot and rotated WAL stay synchronized
        let mut wal = VaultWal::open(wal_path)?;
        let snapshot_sha256 = wal.compact(&vault, snapshot_path)?;

        let mut encrypted_backup_bytes = 0usize;
        if compaction_policy.create_encrypted_backup {
            if let (Some(bpath), Some(pass)) = (encrypted_backup_path, passphrase) {
                let env: EncryptedVaultEnvelope =
                    VaultExportCodec::seal(&vault, pass, compaction_policy.backup_epoch_sec)?;
                let json = serde_json::to_vec_pretty(&env)?;
                encrypted_backup_bytes = json.len();
                if let Some(parent) = bpath.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                let tmp = bpath.with_extension("seal.tmp");
                std::fs::write(&tmp, &json)?;
                std::fs::rename(&tmp, bpath)?;
            }
        }

        let active_scopes = vault.scope_count();
        Ok((
            vault,
            VaultCompactionReport {
                wal_records_replayed: recovery.records_replayed,
                entries_before_aging,
                entries_pruned_by_aging,
                entries_after,
                active_scopes,
                snapshot_sha256,
                encrypted_backup_bytes,
            },
        ))
    }
}
