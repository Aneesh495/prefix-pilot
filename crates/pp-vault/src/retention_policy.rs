use crate::vault::PersonalVault;
use pp_types::{sha256_hex, Result};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeletionCertificate {
    pub schema_version: String,
    pub target_scope: Option<String>,
    pub target_term: Option<String>,
    pub entries_removed: usize,
    pub entries_remaining: usize,
    pub pre_purge_vault_sha256: String,
    pub post_purge_vault_sha256: String,
    pub verified_absent: bool,
    pub certificate_sha256: String,
}

/// Executes verifiable retention policies and issues cryptographically hashed
/// `DeletionCertificate` artifacts proving target terms/scopes were removed.
pub struct RetentionAuditor;

impl RetentionAuditor {
    pub fn purge_with_certificate(
        vault: &mut PersonalVault,
        origin_scope: Option<&str>,
        term: Option<&str>,
        purge_all: bool,
    ) -> DeletionCertificate {
        let pre_sha = vault.snapshot_sha256();
        let report = vault.purge(origin_scope, term, purge_all);
        let verified_absent = match (origin_scope, term, purge_all) {
            (_, _, true) => vault.total_entries() == 0,
            (Some(scope), None, false) => vault.scope_entries(scope).is_empty(),
            (Some(scope), Some(t), false) => !vault
                .scope_entries(scope)
                .iter()
                .any(|e| e.term.eq_ignore_ascii_case(t)),
            (None, Some(t), false) => !vault.contains_term_anywhere(t),
            (None, None, false) => true,
        };

        let cert_body = format!(
            "{}|{}|{}|{}|{}",
            pre_sha,
            report.vault_sha256,
            report.entries_removed,
            report.entries_remaining,
            verified_absent
        );

        DeletionCertificate {
            schema_version: "prefix-pilot.deletion_cert.v1".to_string(),
            target_scope: origin_scope.map(str::to_string),
            target_term: term.map(str::to_string),
            entries_removed: report.entries_removed,
            entries_remaining: report.entries_remaining,
            pre_purge_vault_sha256: pre_sha,
            post_purge_vault_sha256: report.vault_sha256,
            verified_absent,
            certificate_sha256: sha256_hex(cert_body.as_bytes()),
        }
    }

    pub fn save_certificate(cert: &DeletionCertificate, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, serde_json::to_vec_pretty(cert)?)?;
        Ok(())
    }
}
