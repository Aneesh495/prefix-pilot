#![allow(unknown_lints, clippy::needless_range_loop, clippy::too_many_arguments, clippy::manual_is_multiple_of)]

pub mod candidate;
pub mod config;
pub mod error;
pub mod evidence;
pub mod keyboard;
pub mod metrics_types;
pub mod mode;
pub mod protocol_schema;
pub mod schema_validator;
pub mod trace;

pub use candidate::{
    Candidate, CandidateKind, CandidateSource, PredictionBatch, ScoreBreakdown, WaitBudgetStatus,
};
pub use config::{
    BudgetConfig, EngineConfig, ModePolicy, NeuralModelConfig, PrivacyPolicy,
    CONFIG_SCHEMA_VERSION,
};
pub use error::{ErrorCode, PrefixPilotError, Result, StatusPayload};
pub use evidence::{
    sha256_hex, ArtifactHashEntry, GateId, GateResult, HardwareProfile, NegativeControlResult,
    NegativeControlSuiteReport, ReleaseManifest, SeedRunSummary, VerificationCheck,
    VerificationReport,
};
pub use keyboard::{KeyPosition, KeyboardGeometry, KeyboardLayout};
pub use metrics_types::{ndcg_at_k, HistogramBucket, LatencyDistribution};
pub use mode::{BoundaryTag, CasePolicy, FieldContext, InputMode, LanguageTag};
pub use protocol_schema::{EndpointContractSpec, ProtocolSchemaCatalog, API_PROTOCOL_VERSION};
pub use schema_validator::{SchemaAuditResult, SchemaAuditor};
pub use trace::{
    AttributionRecord, KeystrokeCreditReport, SimulatedPolicyConfig, TraceEvent, TraceEventPayload,
    TraceSession, TraceSourceKind, TRACE_SCHEMA_VERSION,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_validation_rejects_bad_version_and_budgets() {
        let mut cfg = EngineConfig::default();
        assert!(cfg.validate().is_ok());

        cfg.schema_version = "wrong.v0".to_string();
        let err = cfg.validate().unwrap_err();
        assert_eq!(err.code, ErrorCode::ConfigVersionUnsupported);

        let mut cfg2 = EngineConfig::default();
        cfg2.budget.neural_budget_us = cfg2.budget.total_wait_budget_us + 100;
        assert_eq!(cfg2.validate().unwrap_err().code, ErrorCode::ConfigInvalid);

        let mut cfg3 = EngineConfig::default();
        cfg3.neural.d_model = 65;
        cfg3.neural.n_heads = 4;
        assert_eq!(cfg3.validate().unwrap_err().code, ErrorCode::ConfigInvalid);
    }

    #[test]
    fn keyboard_geometry_spatial_and_personal_calibration() {
        let mut geom = KeyboardGeometry::new(KeyboardLayout::Qwerty);
        let adj = geom.substitution_cost('e', 'r');
        let far = geom.substitution_cost('q', 'p');
        assert!(adj < far, "adjacent key cost {adj} should be < far {far}");
        assert!(geom.is_cross_hand('a', 'k'));
        assert!(!geom.is_cross_hand('a', 's'));

        let before = geom.substitution_cost('t', 'y');
        for _ in 0..5 {
            geom.record_confusion('t', 'y');
        }
        let after = geom.substitution_cost('t', 'y');
        assert!(after < before);
        assert_eq!(geom.confusion_count('t', 'y'), 5);
    }

    #[test]
    fn field_context_blocks_private_and_hidden() {
        let mut ctx = FieldContext::default();
        assert!(!ctx.is_prediction_blocked());
        assert!(ctx.is_learning_allowed());

        ctx.is_password = true;
        assert!(ctx.is_prediction_blocked());
        assert!(!ctx.is_learning_allowed());

        ctx.is_password = false;
        ctx.private_mode = true;
        assert!(ctx.is_prediction_blocked());
        assert!(!ctx.is_learning_allowed());
    }

    #[test]
    fn latency_distribution_ndcg_and_schema_auditor() {
        let dist = LatencyDistribution::from_samples(&[200, 900, 3_500, 7_000, 14_000]);
        assert_eq!(dist.count, 5);
        assert_eq!(dist.p50_us, 3_500);
        assert!(ndcg_at_k(&[3.0, 2.0, 1.0], 3) > 0.99);
        let raw_cfg = serde_json::to_string(&EngineConfig::default()).unwrap();
        assert!(SchemaAuditor::audit_config_json(&raw_cfg).is_ok());

        let cat = ProtocolSchemaCatalog::built_in();
        assert!(cat.validate_endpoint_registered("GET", "/api/undo-tree").is_ok());
        assert!(cat.validate_endpoint_registered("POST", "/api/replay/verify").is_ok());
    }
}
