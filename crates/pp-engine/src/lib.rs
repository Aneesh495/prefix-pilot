pub mod cancel;
pub mod pipeline;
pub mod postprocess;
pub mod replay;
pub mod simulator;

pub use cancel::{CancellationRegistry, CancellationToken};
pub use pipeline::{EngineTelemetry, PrefixPilotEngine};
pub use postprocess::{
    apply_case_policy, apply_suffix_agreement, calibrate_confidences, deduplicate_candidates,
    slice_partial_tokens,
};
pub use replay::{ReplayVerificationOutcome, TraceReplayer};
pub use simulator::{simulate_document_entry, SimulationSummary};

#[cfg(test)]
mod tests {
    use super::*;
    use pp_types::{
        EngineConfig, FieldContext, InputMode, LanguageTag, TraceSourceKind, WaitBudgetStatus,
    };

    #[test]
    fn engine_midword_ime_reject_accept_undo_and_purge_replay() {
        let cfg = EngineConfig::default();
        let ctx = FieldContext::default();
        let mut engine =
            PrefixPilotEngine::new(cfg.clone(), ctx, "test_demo", TraceSourceKind::LiveCliOperator)
                .unwrap();

        engine
            .trie
            .insert("configuration", 50, 1000, InputMode::Prose, LanguageTag::English);
        engine
            .trie
            .insert("confiscate", 2, 1000, InputMode::Prose, LanguageTag::English);

        engine.apply_insert("config").unwrap();
        let batch = engine.predict().unwrap();
        assert!(!batch.candidates.is_empty());
        let top = batch
            .candidates
            .iter()
            .find(|c| c.display_text == "configuration")
            .expect("configuration candidate present")
            .clone();
        engine.accept_candidate(&batch.batch_id, &top.candidate_id, None).unwrap();
        assert_eq!(engine.buffer.text(), "configuration");

        // Undo revokes credit cleanly
        engine.undo().unwrap();
        assert_eq!(engine.buffer.text(), "config");
        assert_eq!(engine.credit_report().credited_graphemes_saved, 0);

        // Re-accept and verify credit is granted
        let batch2 = engine.predict().unwrap();
        let top2 = batch2
            .candidates
            .iter()
            .find(|c| c.display_text == "configuration")
            .unwrap()
            .clone();
        engine.accept_candidate(&batch2.batch_id, &top2.candidate_id, None).unwrap();
        assert!(engine.credit_report().credited_graphemes_saved > 0);

        // Privacy mode suppresses predictions and blocks learning
        engine.toggle_privacy(true, false, false);
        engine.apply_insert(" secret_token ").unwrap();
        let priv_batch = engine.predict().unwrap();
        assert_eq!(
            priv_batch.budget_status,
            WaitBudgetStatus::SuppressedPrivateOrHidden
        );
        assert!(priv_batch.candidates.is_empty());
        assert!(!engine.vault.contains_term_anywhere("secret_token"));

        // Export trace and replay independently
        let trace = engine.export_trace();
        let verified =
            TraceReplayer::replay_and_verify(&trace, cfg.budget.max_document_bytes).unwrap();
        assert!(verified.valid, "replay errors: {:?}", verified.failure_reasons);
        assert_eq!(
            verified.recomputed_report.credited_graphemes_saved,
            trace.reported_summary.unwrap().credited_graphemes_saved
        );
    }

    #[test]
    fn cancellation_rejects_superseded_batch_after_cursor_jump() {
        let mut engine = PrefixPilotEngine::new(
            EngineConfig::default(),
            FieldContext::default(),
            "cancel_test",
            TraceSourceKind::LiveCliOperator,
        )
        .unwrap();
        engine
            .trie
            .insert("telemetry", 40, 1000, InputMode::Prose, LanguageTag::English);
        engine.apply_insert("tel").unwrap();
        let batch = engine.predict().unwrap();
        // Move cursor before accepting -> batch must be rejected as superseded!
        engine.cursor_jump(1).unwrap();
        let err = engine
            .accept_candidate(&batch.batch_id, &batch.candidates[0].candidate_id, None)
            .unwrap_err();
        assert_eq!(err.code, pp_types::ErrorCode::SupersededGeneration);
    }
}
