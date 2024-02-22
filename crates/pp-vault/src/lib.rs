pub mod corpus;
pub mod privacy;
pub mod vault;

pub use corpus::{CorpusDocument, CorpusRetrievalHit, SafeCorpusRetriever};
pub use privacy::PrivacyGuard;
pub use vault::{PersonalVault, PurgeReport, VaultEntry, VaultHit, VAULT_SCHEMA_VERSION};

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
}
