use pp_types::{sha256_hex, ErrorCode, PrefixPilotError, Result};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum PrivacyAuditAction {
    PrivacyEnabled { origin_scope: String },
    PrivacyDisabled { origin_scope: String },
    HiddenFieldBlocked { field_id: String },
    SelectivePurge { origin_scope: Option<String>, term: Option<String>, removed: usize },
    VaultAged { hours: u64, pruned: usize },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrivacyAuditEntry {
    pub seq: u64,
    pub ts_sec: u64,
    pub action: PrivacyAuditAction,
    pub prev_hash: String,
    pub entry_hash: String,
}

/// Tamper-evident hash-chained ledger of privacy toggles, hidden-field
/// suppressions, and selective vault purges.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PrivacyAuditLedger {
    entries: Vec<PrivacyAuditEntry>,
}

impl PrivacyAuditLedger {
    pub fn record(&mut self, ts_sec: u64, action: PrivacyAuditAction) -> &PrivacyAuditEntry {
        let seq = (self.entries.len() as u64) + 1;
        let prev_hash = self
            .entries
            .last()
            .map(|e| e.entry_hash.clone())
            .unwrap_or_else(|| "0".repeat(64));
        let action_json = serde_json::to_string(&action).unwrap_or_default();
        let entry_hash = sha256_hex(format!("{}|{}|{}|{}", seq, ts_sec, prev_hash, action_json).as_bytes());
        self.entries.push(PrivacyAuditEntry {
            seq,
            ts_sec,
            action,
            prev_hash,
            entry_hash,
        });
        self.entries.last().unwrap()
    }

    pub fn verify_chain(&self) -> Result<()> {
        let mut expected_prev = "0".repeat(64);
        for (idx, entry) in self.entries.iter().enumerate() {
            if entry.seq != (idx as u64) + 1 || entry.prev_hash != expected_prev {
                return Err(PrefixPilotError::new(
                    ErrorCode::IntegrityViolation,
                    format!("privacy audit ledger chain broken at seq {}", entry.seq),
                ));
            }
            let action_json = serde_json::to_string(&entry.action)?;
            let recomputed = sha256_hex(
                format!("{}|{}|{}|{}", entry.seq, entry.ts_sec, entry.prev_hash, action_json)
                    .as_bytes(),
            );
            if recomputed != entry.entry_hash {
                return Err(PrefixPilotError::new(
                    ErrorCode::IntegrityViolation,
                    format!("privacy audit entry hash mismatch at seq {}", entry.seq),
                ));
            }
            expected_prev = entry.entry_hash.clone();
        }
        Ok(())
    }

    pub fn entries(&self) -> &[PrivacyAuditEntry] {
        &self.entries
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, serde_json::to_vec_pretty(self)?)?;
        Ok(())
    }
}
