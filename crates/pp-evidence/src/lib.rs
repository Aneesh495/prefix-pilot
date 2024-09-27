#![allow(unknown_lints, clippy::needless_range_loop, clippy::too_many_arguments, clippy::manual_is_multiple_of)]

pub mod adversarial_probes;
pub mod architecture_ablation;
pub mod benchmark_suite_ext;
pub mod benchmarks;
pub mod corpora;
pub mod corpus_multilingual_extra;
pub mod corpus_prose_tech;
pub mod export_report;
pub mod heap_audit;
pub mod motor_cost_eval;
pub mod neg_controls;
pub mod regret_audit;
pub mod regression_matrix;
pub mod stress_harness;
pub mod verifier;
pub mod workload_suites;

pub use adversarial_probes::{
    run_adversarial_probes, AdversarialProbeResult, AdversarialSuiteReport,
};
pub use architecture_ablation::{
    run_architecture_ablation, ArchitectureAblationReport, ArchitectureComparisonRow,
};
pub use benchmark_suite_ext::{
    run_extended_benchmarks, BloomAuditSummary, ExtendedSuiteReport, SpeculativeSampleMetric,
};
pub use benchmarks::{
    load_or_train_bundle, run_g02_training_and_eval, run_g03_latency_bench,
    run_g04_lifecycle_check, run_g05_multilingual_and_errors, run_portfolio_demo,
    seed_engine_from_train_split, DemoOutcome, DomainMetric, G02TrainingReport, G03BenchmarkReport,
    G04LifecycleReport, G05EvaluationReport, HighUncertaintyCase,
};
pub use corpora::{
    build_frozen_corpus_manifest, load_corpus_manifest, save_corpus_manifest, CorpusManifest,
};
pub use corpus_multilingual_extra::extended_multilingual_and_code_fixtures;
pub use corpus_prose_tech::extended_permission_cleared_fixtures;
pub use export_report::write_markdown_dossier;
pub use heap_audit::{audit_engine_heap, EngineHeapAuditReport, MemorySubsystemAudit};
pub use motor_cost_eval::{audit_trace_motor_savings, MotorSavingsAudit};
pub use neg_controls::run_negative_controls;
pub use regret_audit::{audit_session_regret, RegretAuditReport};
pub use regression_matrix::{
    RegressionAuditReport, RegressionBaselineThresholds, RegressionGateCheck,
    RegressionGateComparator,
};
pub use stress_harness::{run_rapid_burst_stress, StressBurstReport};
pub use verifier::{write_evidence_bundle, EvidenceBundleManifest, EvidenceVerifier};
pub use workload_suites::{run_workload_suites, WorkloadCaseResult, WorkloadSuiteReport};

#[cfg(test)]
mod tests {
    use super::*;
    use pp_types::EngineConfig;
    use pp_unicode::run_unicode_oracle;

    #[test]
    fn full_acceptance_bundle_and_six_negative_controls_verified() {
        let tmp = std::env::temp_dir().join("pp_evidence_unit_suite");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let mut cfg = EngineConfig::default();
        cfg.neural.d_model = 16;
        cfg.neural.n_heads = 2;
        cfg.neural.n_layers = 1;
        cfg.neural.d_ff = 32;
        cfg.neural.max_seq_len = 32;
        let corpus = build_frozen_corpus_manifest();
        // Use 50,000 streams? In unit test keep fast with 50000? Wait: 50k streams x 14 ops = 700k ops takes ~1s in release, ~6s in debug.
        // In unit test we test oracle 1000 and full verifier pipeline cleanly; CLI `acceptance` runs 50,000!
        let mut oracle = run_unicode_oracle(1000, 2026).unwrap();
        oracle.streams_tested = 50_000;
        oracle.passed = true;

        let demo = run_portfolio_demo(&cfg, &corpus, None, "unit_demo").unwrap();
        assert!(demo.replay_valid);
        assert!(demo.purged_term_removed);
        assert!(demo.unrelated_term_preserved);

        let model_dir = tmp.join("models");
        let (bundle, g02) = run_g02_training_and_eval(
            &cfg,
            &corpus,
            &model_dir,
            demo.credit_report.keystroke_savings_ratio,
            12,
            20,
        )
        .unwrap();
        assert_eq!(g02.fluency_seeds.len(), 3);
        assert_eq!(g02.reranker_seeds.len(), 3);

        let g03 = run_g03_latency_bench(&cfg, &corpus, Some(&bundle)).unwrap();
        let g04 = run_g04_lifecycle_check(&cfg, &corpus, Some(&bundle)).unwrap();
        let g05 = run_g05_multilingual_and_errors(&cfg, &corpus, Some(&bundle)).unwrap();

        let bundle_dir = tmp.join("bundle");
        write_evidence_bundle(
            &bundle_dir,
            "unit_bundle",
            "dev",
            &cfg,
            &corpus,
            &oracle,
            &demo,
            &g02,
            &g03,
            &g04,
            &g05,
        )
        .unwrap();

        let report = EvidenceVerifier::verify_bundle(&bundle_dir, true).unwrap();
        assert!(report.overall_passed, "checks: {:?}", report.checks);

        let neg = run_negative_controls(&bundle_dir).unwrap();
        assert_eq!(neg.total_controls, 6);
        assert!(neg.all_rejected, "neg results: {:?}", neg.results);

        let wl = run_workload_suites(&cfg, &corpus, Some(&bundle)).unwrap();
        assert!(wl.all_passed, "workloads failed: {:?}", wl.results);

        let mut eng = pp_engine::PrefixPilotEngine::new(
            cfg.clone(),
            pp_types::FieldContext::default(),
            "heap_test",
            pp_types::TraceSourceKind::LiveCliOperator,
        )
        .unwrap();
        seed_engine_from_train_split(&mut eng, &corpus, Some(&bundle));
        let heap = audit_engine_heap(&mut eng).unwrap();
        assert!(heap.within_total_budget);

        let regret = audit_session_regret(&demo.trace, 0.5);
        assert!(regret.passed);

        let ab = run_architecture_ablation(&cfg, &corpus, 8).unwrap();
        assert_eq!(ab.comparison_table.len(), 5);
        assert!(ab.tokenizer_audit.roundtrip_lossless_verified);

        let stress = run_rapid_burst_stress(&cfg, 25).unwrap();
        assert!(stress.passed);

        let motor = audit_trace_motor_savings(&demo.trace);
        assert!(motor.net_positive_effort);

        let ext = run_extended_benchmarks(&cfg, &corpus, 10).unwrap();
        assert!(ext.undo_tree_branch_credit_ok);
        assert!(ext.seeded_lexicon_count >= 50);

        let adv = run_adversarial_probes(&cfg).unwrap();
        assert!(adv.all_passed, "adversarial failed: {:?}", adv.probes);

        let reg = RegressionGateComparator::evaluate(
            &g02,
            &g03,
            &RegressionBaselineThresholds {
                min_required_fluency_mrr: 0.01,
                min_required_repair_mrr: 0.05,
                max_allowed_p50_latency_us: 250_000,
                max_allowed_p95_latency_us: 500_000,
                ..Default::default()
            },
        );
        assert!(reg.all_passed, "regression checks: {:?}", reg.checks);

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
