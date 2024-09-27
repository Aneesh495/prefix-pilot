#![allow(unknown_lints, clippy::needless_range_loop, clippy::too_many_arguments, clippy::manual_is_multiple_of)]

pub mod audit_log;
pub mod corpus;
pub mod corpus_dedup;
pub mod corpus_sharding;
pub mod domain_lexicons;
pub mod encrypted_export;
pub mod merge_reconciler;
pub mod privacy;
pub mod profile;
pub mod retention_policy;
pub mod retention_scheduler;
pub mod scrubber;
pub mod vault;
pub mod vault_compactor;
pub mod wal;

pub use audit_log::{PrivacyAuditAction, PrivacyAuditEntry, PrivacyAuditLedger};
pub use corpus::{CorpusDocument, CorpusRetrievalHit, SafeCorpusRetriever};
pub use corpus_dedup::NearDuplicateFilter;
pub use corpus_sharding::{ShardedCorpusReader, ShardedIngestStats};
pub use domain_lexicons::{DomainLexiconCatalog, DomainLexiconItem};
pub use encrypted_export::{EncryptedVaultEnvelope, VaultExportCodec, VAULT_EXPORT_SCHEMA};
pub use merge_reconciler::{
    DeletionTombstone, VaultMergeReconciler, VaultMergeReport, VaultReplicaState,
};
pub use privacy::PrivacyGuard;
pub use profile::PersonalizationProfile;
pub use retention_policy::{DeletionCertificate, RetentionAuditor};
pub use retention_scheduler::{MaintenanceRecommendation, RetentionPlanner, VaultHealthReport};
pub use scrubber::{CorpusScrubber, ScrubFinding, ScrubOutcome};
pub use vault::{PersonalVault, PurgeReport, VaultEntry, VaultHit, VAULT_SCHEMA_VERSION};
pub use vault_compactor::{VaultCompactionPolicy, VaultCompactionReport, VaultCompactor};
pub use wal::{VaultWal, WalOp, WalRecord, WalRecoveryReport};

#[cfg(test)]
mod tests {
    use super::*;
    use pp_types::{CasePolicy, ErrorCode, FieldContext, InputMode, LanguageTag, PrivacyPolicy};

    #[test]
    fn vault_scope_isolation_aging_and_selective_purge() {
        let policy = PrivacyPolicy::default();
        let mut vault = PersonalVault::new(policy.clone());

        let work_ctx = FieldContext {
            origin_scope: "work.notes".to_string(),
            ..Default::default()
        };
        let personal_ctx = FieldContext {
            origin_scope: "personal.journal".to_string(),
            ..Default::default()
        };
        let secret_ctx = FieldContext {
            origin_scope: "bank.login".to_string(),
            is_password: true,
            ..Default::default()
        };

        assert!(vault.learn_term(&work_ctx, "kubernetes", None, 1000, 3.0).unwrap());
        assert!(vault.learn_term(&work_ctx, "kustomize", None, 1000, 2.0).unwrap());
        assert!(vault.learn_term(&personal_ctx, "kayaking", None, 1000, 2.5).unwrap());
        assert!(!vault.learn_term(&secret_ctx, "hunter2", None, 1000, 5.0).unwrap());
        assert!(!vault.contains_term_anywhere("hunter2"));

        // Work scope must not return personal scope terms
        let hits = vault.query_scope(&work_ctx, "k", None, 1010, CasePolicy::SmartCase, 10);
        assert_eq!(hits.len(), 2);
        assert!(hits.iter().all(|h| h.entry.origin_scope == "work.notes"));

        // Selective purge removes only "kubernetes" from work.notes, preserving kustomize & kayaking
        let rep = vault.purge(Some("work.notes"), Some("kubernetes"), false);
        assert_eq!(rep.entries_removed, 1);
        assert!(!vault.contains_term_anywhere("kubernetes"));
        assert!(vault.contains_term_anywhere("kustomize"));
        assert!(vault.contains_term_anywhere("kayaking"));

        // Aging decays weights and prunes stale entries
        let pruned = vault.age_entries(2000.0);
        assert!(pruned >= 1);
    }

    #[test]
    fn vault_atomic_save_and_tamper_detection() {
        let dir = std::env::temp_dir().join("pp_vault_test_tamper");
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("vault.json");

        let policy = PrivacyPolicy::default();
        let mut vault = PersonalVault::new(policy.clone());
        let ctx = FieldContext::default();
        vault.learn_term(&ctx, "telemetry", None, 500, 2.0).unwrap();
        vault.save_atomic(&path).unwrap();

        let loaded = PersonalVault::load_verified(&path, policy.clone()).unwrap();
        assert_eq!(loaded.total_entries(), 1);

        // Tamper file without updating checksum
        let content = std::fs::read_to_string(&path).unwrap().replace("telemetry", "tampered!");
        std::fs::write(&path, content).unwrap();
        let err = PersonalVault::load_verified(&path, policy).unwrap_err();
        assert_eq!(err.code, ErrorCode::VaultCorrupted);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn privacy_guard_blocks_private_and_hidden_fields() {
        let mut guard = PrivacyGuard::new(PrivacyPolicy::default());
        let mut ctx = FieldContext::default();
        assert!(guard.check_prediction_allowed(&ctx).is_ok());
        ctx.private_mode = true;
        assert_eq!(
            guard.check_prediction_allowed(&ctx).unwrap_err().code,
            ErrorCode::PrivateFieldBlocked
        );
        ctx.private_mode = false;
        ctx.is_password = true;
        assert_eq!(
            guard.check_prediction_allowed(&ctx).unwrap_err().code,
            ErrorCode::HiddenInputBlocked
        );
    }

    #[test]
    fn corpus_retriever_rejects_uncleared_corpus() {
        let mut ret = SafeCorpusRetriever::new();
        let err = ret
            .ingest_document(CorpusDocument {
                doc_id: "d1".into(),
                author_id: "a1".into(),
                license: "proprietary".into(),
                permission_cleared: false,
                mode: InputMode::Prose,
                language: LanguageTag::English,
                timestamp_epoch_sec: 100,
                split: "train".into(),
                text: "secret text".into(),
            })
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::CorpusUnauthorized);
    }

    #[test]
    fn wal_crash_recovery_scrubber_and_profile() {
        let dir = std::env::temp_dir().join("pp_vault_wal_test");
        let _ = std::fs::remove_dir_all(&dir);
        let wal_path = dir.join("vault.wal");

        let mut wal = VaultWal::open(&wal_path).unwrap();
        wal.append(WalOp::Learn {
            ctx: FieldContext::default(),
            term: "incremental".into(),
            prev_token: None,
            ts_sec: 1000,
            weight_delta: 2.0,
        })
        .unwrap();
        // Simulate mid-write crash appending truncated JSON line without trailing newline
        use std::io::Write;
        let mut f = std::fs::OpenOptions::new().append(true).open(&wal_path).unwrap();
        write!(f, "{{\"seq\":2,\"op\":{{\"op\":\"learn\"").unwrap();
        drop(f);

        let (vault, rec) = VaultWal::recover_into(&wal_path, PrivacyPolicy::default(), None).unwrap();
        assert_eq!(rec.records_replayed, 1);
        assert!(rec.truncated_partial_tail_bytes > 0);
        assert!(vault.contains_term_anywhere("incremental"));

        let scrub = CorpusScrubber::scrub("contact user@example.com with key sk-1234567890abcdef1234");
        assert!(scrub.had_secrets_or_pii);
        assert!(!scrub.sanitized_text.contains("user@example.com"));
        assert!(!scrub.sanitized_text.contains("sk-1234567890abcdef1234"));

        let mut prof = PersonalizationProfile::new(pp_types::KeyboardLayout::Qwerty);
        prof.record_acceptance(InputMode::Code, 2);
        assert!(prof.acceptance_rate(InputMode::Code) > 0.5);

        let mut v2 = PersonalVault::new(PrivacyPolicy::default());
        v2.learn_term(&FieldContext::default(), "ephemeral_key", None, 100, 1.0).unwrap();
        let cert = RetentionAuditor::purge_with_certificate(&mut v2, None, Some("ephemeral_key"), false);
        assert!(cert.verified_absent);
        assert_eq!(cert.entries_removed, 1);

        let mut v3 = PersonalVault::new(PrivacyPolicy::default());
        v3.learn_term(&FieldContext::default(), "telemetry", None, 200, 2.0).unwrap();
        let env = VaultExportCodec::seal(&v3, "strong_pass_123", 77).unwrap();
        let reopened = VaultExportCodec::open(&env, "strong_pass_123", PrivacyPolicy::default()).unwrap();
        assert!(reopened.contains_term_anywhere("telemetry"));
        assert!(VaultExportCodec::open(&env, "wrong_pass", PrivacyPolicy::default()).is_err());

        let mut dedup = NearDuplicateFilter::new(3);
        assert!(dedup.check_and_register("d1", "incremental prefix kv cache").is_none());
        assert_eq!(dedup.check_and_register("d2", "incremental prefix kv cache").as_deref(), Some("d1"));

        let mut ledger = PrivacyAuditLedger::default();
        ledger.record(100, PrivacyAuditAction::PrivacyEnabled { origin_scope: "notes".into() });
        ledger.record(105, PrivacyAuditAction::SelectivePurge { origin_scope: Some("notes".into()), term: None, removed: 2 });
        assert_eq!(ledger.len(), 2);
        assert!(ledger.verify_chain().is_ok());

        let tech_hits = DomainLexiconCatalog::prefix_lookup("incr", InputMode::Technical);
        assert_eq!(tech_hits[0].term, "incremental");
        assert!(DomainLexiconCatalog::count_for_mode(InputMode::Multilingual) >= 15);

        let comp_wal_path = dir.join("comp_vault.wal");
        let snap_path = dir.join("compacted_vault.json");
        let backup_path = dir.join("backup_vault.seal.json");
        let mut comp_wal = VaultWal::open(&comp_wal_path).unwrap();
        comp_wal.append(WalOp::Learn {
            ctx: FieldContext::default(),
            term: "checkpoint".into(),
            prev_token: None,
            ts_sec: 1010,
            weight_delta: 2.0,
        }).unwrap();
        let (comp_v, comp_rep) = VaultCompactor::compact_wal_and_rotate(
            &comp_wal_path,
            &snap_path,
            Some(&backup_path),
            Some("seal_pass_42"),
            PrivacyPolicy::default(),
            &VaultCompactionPolicy {
                create_encrypted_backup: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(comp_v.contains_term_anywhere("checkpoint"));
        assert!(comp_rep.encrypted_backup_bytes > 50);

        let mut va = PersonalVault::new(PrivacyPolicy::default());
        let mut vb = PersonalVault::new(PrivacyPolicy::default());
        let ctx = FieldContext::default();
        va.learn_term(&ctx, "secret_purged", None, 100, 1.0).unwrap();
        vb.learn_term(&ctx, "kept_term", None, 120, 2.0).unwrap();
        let rep_a = VaultReplicaState {
            replica_id: "laptop".into(),
            lamport_clock: 2,
            tombstones: vec![DeletionTombstone {
                origin_scope: Some(ctx.origin_scope.clone()),
                term: Some("secret_purged".into()),
                purge_all: false,
                deleted_at_ts_sec: 150,
                reason: "user_purge".into(),
            }],
            vault: va,
        };
        let rep_b = VaultReplicaState {
            replica_id: "desktop".into(),
            lamport_clock: 3,
            tombstones: vec![],
            vault: vb,
        };
        let (merged, mrep) = VaultMergeReconciler::reconcile(&rep_a, &rep_b, PrivacyPolicy::default()).unwrap();
        assert!(!merged.vault.contains_term_anywhere("secret_purged"));
        assert!(merged.vault.contains_term_anywhere("kept_term"));
        assert_eq!(mrep.suppressed_by_tombstone, 1);

        let hr = RetentionPlanner::evaluate_health(&merged.vault, 1_000_000, 500_000);
        assert!(hr.recommendations.iter().any(|r| matches!(r, MaintenanceRecommendation::CompactWal { .. })));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
