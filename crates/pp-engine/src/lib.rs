#![allow(unknown_lints, clippy::needless_range_loop, clippy::too_many_arguments, clippy::manual_is_multiple_of)]

pub mod cancel;
pub mod code_context;
pub mod completion_ranker_ext;
pub mod context_filter;
pub mod edit_macro_recorder;
pub mod form_context;
pub mod ghost_text_diff;
pub mod fuzzy_fusion;
pub mod governor;
pub mod hotkey_keymap;
pub mod interactive_session;
pub mod keystroke_model;
pub mod multi_token;
pub mod multilingual_policy;
pub mod pipeline;
pub mod postprocess;
pub mod predictive_prefetch;
pub mod recovery;
pub mod replay;
pub mod session_analytics;
pub mod simulator;
pub mod snippet_engine;
pub mod snippet_variables;
pub mod suggestion_explainer;
pub mod triggers;
pub mod undo_tree;
pub mod workspace_analytics;

pub use cancel::{CancellationRegistry, CancellationToken};
pub use code_context::{analyze_code_cursor, CodeCursorAnalysis, CodeLexicalZone};
pub use completion_ranker_ext::{CompletionRankerExt, RankingAuditRow};
pub use context_filter::CandidateContextFilter;
pub use edit_macro_recorder::{EditMacro, EditMacroRecorder, MacroReplayStats, MacroStep};
pub use form_context::{match_form_slot, FormSlotMatch};
pub use ghost_text_diff::{GhostOverlayRenderer, GhostTextOverlay, InlineDiffSpan, InlineSpanKind};
pub use fuzzy_fusion::AuxiliarySignalFusion;
pub use governor::{LatencyGovernor, NeuralExecutionPlan};
pub use hotkey_keymap::{EditorCommand, HotkeyRouter, KeyChord, KeymapProfile};
pub use interactive_session::{TabSummary, WorkspaceSessionManager};
pub use keystroke_model::{KeystrokeEffortModel, MotorCostReport};
pub use multi_token::{MultiTokenPlanner, MultiTokenStepState};
pub use multilingual_policy::MultilingualPolicy;
pub use pipeline::{EngineTelemetry, PrefixPilotEngine};
pub use postprocess::{
    apply_case_policy, apply_suffix_agreement, calibrate_confidences, deduplicate_candidates,
    slice_partial_tokens,
};
pub use predictive_prefetch::{PredictivePrefetcher, PrefetchEntry, PrefetchStats};
pub use recovery::{RecoveryLoadSummary, SessionCheckpoint, SessionRecoveryStore};
pub use replay::{ReplayVerificationOutcome, TraceReplayer};
pub use session_analytics::{summarize_trace_analytics, ModeAnalytics, SessionAnalyticsReport};
pub use simulator::{simulate_document_entry, SimulationSummary};
pub use snippet_engine::{SnippetCatalog, SnippetTemplate};
pub use snippet_variables::{ExpandedSnippet, SnippetTabStop, SnippetVariableExpander};
pub use suggestion_explainer::{
    BatchExplanationReport, CandidateExplanation, FeatureContribution, PairwiseMarginComparison,
    SuggestionExplainer,
};
pub use triggers::{TriggerDecision, TriggerPolicyEngine, TriggerState};
pub use undo_tree::{BranchDiffSummary, UndoActionKind, UndoNode, UndoTree};
pub use workspace_analytics::{TabEfficiencyRow, WorkspaceAnalytics, WorkspaceAnalyticsReport};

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

    #[test]
    fn governor_multitoken_triggers_and_crash_recovery() {
        let mut gov = LatencyGovernor::default();
        for _ in 0..8 {
            gov.observe(400, 15_000);
        }
        let budget = pp_types::BudgetConfig::default();
        let (plan, _) = gov.plan(12_000, &budget, true);
        assert_eq!(plan, NeuralExecutionPlan::SkipNeuralUseFastPath);

        let mt0 = MultiTokenPlanner::initial_state("validate config before saving", 1);
        assert_eq!(mt0.preview_text, "validate ");
        let mt1 = MultiTokenPlanner::expand_one_token(&mt0);
        assert_eq!(mt1.selected_tokens, 2);
        let mt2 = MultiTokenPlanner::shrink_one_token(&mt1);
        assert_eq!(mt2.selected_tokens, 1);

        let trig = TriggerPolicyEngine::evaluate(
            &TriggerState {
                consecutive_deletes: 3,
                last_event_ts_ms: 1000,
                last_delete_ts_ms: 980,
            },
            1000,
            3,
            pp_types::BoundaryTag::WordStart,
            InputMode::Prose,
            &budget,
        );
        assert_eq!(trig, TriggerDecision::SuppressBackspaceHysteresis);

        let dir = std::env::temp_dir().join("pp_engine_recovery_test");
        let _ = std::fs::remove_dir_all(&dir);
        let cp_path = dir.join("checkpoint.json");
        SessionRecoveryStore::save_checkpoint_atomic(
            &cp_path,
            "s1",
            "hello",
            5,
            3,
            &FieldContext::default(),
            10,
            2,
        )
        .unwrap();
        let loaded = SessionRecoveryStore::load_verified_checkpoint(&cp_path).unwrap();
        assert_eq!(loaded.buffer_text, "hello");
        let _ = std::fs::remove_dir_all(&dir);

        let code_a = analyze_code_cursor("fn test() { let x = engine.apply_");
        assert_eq!(code_a.zone, CodeLexicalZone::MemberAccess);
        assert_eq!(code_a.brace_depth, 1);

        let slot = match_form_slot("Status: ver").unwrap();
        assert_eq!(slot.slot_name, "status");
        assert_eq!(slot.suggestions[0], "verified");

        assert!(MultilingualPolicy::should_insert_space_after_accept(
            InputMode::Prose,
            LanguageTag::English,
            "hello",
            "world"
        ));
        assert!(!MultilingualPolicy::should_insert_space_after_accept(
            InputMode::Prose,
            LanguageTag::Japanese,
            "日本語",
            "テスト"
        ));

        let mut pt = pp_trie::PhraseContinuationTrie::default();
        pt.observe_document("validate config before saving", InputMode::Technical);
        let aux = AuxiliarySignalFusion::collect_auxiliary_candidates(
            "dont",
            None,
            None,
            None,
            InputMode::Prose,
            &pp_trie::CompactRadixTrie::default(),
            &pt,
            &pp_trie::ModifiedKneserNey::default(),
            &pp_trie::CodeSymbolIndex::new(),
            &pp_trie::SpellRuleEngine::new(),
            0,
        );
        assert_eq!(aux[0].display_text, "don't");
        let filtered = CandidateContextFilter::filter(aux, InputMode::Code, 0.5);
        assert!(filtered.is_empty());

        let snips = SnippetCatalog::new();
        assert_eq!(snips.match_prefix("fn_", InputMode::Code).len(), 1);

        let mut ws = WorkspaceSessionManager::new(EngineConfig::default()).unwrap();
        ws.open_tab("tab_code", FieldContext { mode: InputMode::Code, origin_scope: "code.rs".into(), ..Default::default() }, TraceSourceKind::LiveBrowserUi).unwrap();
        assert_eq!(ws.list_tabs().len(), 2);
        ws.switch_tab("tab_main").unwrap();

        let mut ut = UndoTree::new("con", 3, 1, 100);
        let n1 = ut.push_state("config", 6, 2, 110, UndoActionKind::AcceptCompletion, "accept:config", 3);
        let _ = ut.step_undo();
        let n2 = ut.push_state("confirm", 7, 3, 120, UndoActionKind::AcceptCompletion, "accept:confirm", 4);
        assert_eq!(ut.fork_nodes().len(), 1);
        assert_eq!(ut.active_branch_credited_savings(), 4);
        let diff = ut.diff_nodes(n1, n2).unwrap();
        assert_eq!(diff.common_ancestor, 0);
        assert!(ut.export_mermaid().contains("flowchart LR"));

        let mut rec = EditMacroRecorder::start("macro_01");
        rec.record_insert("user@example.com config");
        rec.record_step(MacroStep::Delete { left_graphemes: 6, right_graphemes: 0 });
        rec.record_insert("conf");
        let mac = rec.finish("redact pii and type prefix");
        assert_eq!(mac.scrubbed_secrets_count, 1);

        let mut mac_eng = PrefixPilotEngine::new(
            EngineConfig::default(),
            FieldContext::default(),
            "macro_replay",
            TraceSourceKind::LiveCliOperator,
        )
        .unwrap();
        mac_eng.trie.insert("configuration", 40, 1000, InputMode::Prose, LanguageTag::English);
        let mstats = EditMacroRecorder::replay_on_engine(&mac, &mut mac_eng).unwrap();
        assert!(mstats.steps_executed == 3);
        mac_eng.trie.insert("confirm", 20, 1000, InputMode::Prose, LanguageTag::English);
        let b_exp = mac_eng.predict().unwrap();
        let exp = SuggestionExplainer::explain_batch(&b_exp);
        assert!(!exp.candidate_explanations.is_empty());

        let w_sum = WorkspaceAnalytics::summarize(&mut ws);
        assert_eq!(w_sum.tab_count, 2);

        let dummy_cand = pp_types::Candidate {
            candidate_id: "c_1".into(),
            kind: pp_types::CandidateKind::WordCompletion,
            primary_source: pp_types::CandidateSource::CompactTrie,
            replace_left_bytes: 0,
            insert_text: "uration".into(),
            display_text: "configuration".into(),
            confidence: 0.9,
            net_grapheme_gain: 7,
            breakdown: pp_types::ScoreBreakdown::default(),
        };
        let ov = GhostOverlayRenderer::render("config", 6, 6, &dummy_cand);
        assert_eq!(ov.ghost_suffix, "uration");
        assert!(ov.ansi_terminal_preview.contains("uration"));

        let router = HotkeyRouter::for_profile(KeymapProfile::Standard);
        assert_eq!(router.resolve(&KeyChord::plain("Tab"), false, true), EditorCommand::AcceptTopCandidate);
        assert_eq!(router.resolve(&KeyChord::plain("Tab"), true, true), EditorCommand::PassThroughToHost);

        let mut env = std::collections::HashMap::new();
        env.insert("TM_FILENAME", "engine.rs");
        let snip = SnippetVariableExpander::expand("// $TM_FILENAME\nfn ${1:run}(x: ${2:i32}) {$0}", &env);
        assert!(snip.rendered_text.contains("engine.rs"));
        assert_eq!(snip.tab_stops.len(), 3);
        assert_eq!(snip.tab_stops[0].default_value, "run");
    }
}
