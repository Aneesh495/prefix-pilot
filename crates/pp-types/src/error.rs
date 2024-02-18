use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Machine-readable error taxonomy surfaced in CLI output, HTTP API responses,
/// desktop bridge messages, and verification artifacts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorCode {
    ConfigInvalid,
    ConfigVersionUnsupported,
    InvalidOffset,
    InvalidSpan,
    SupersededGeneration,
    PrivateFieldBlocked,
    HiddenInputBlocked,
    ImeActiveSuppressed,
    OperationCancelled,
    WaitBudgetExhausted,
    VaultCorrupted,
    VaultScopeMissing,
    CorpusUnauthorized,
    ModelLoadFailed,
    ModelGradientInvalid,
    TraceInvalid,
    AttributionMismatch,
    LeakageDetected,
    IntegrityViolation,
    OracleMismatch,
    ResourceLimitExceeded,
    IoFailure,
}

impl ErrorCode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ConfigInvalid => "config_invalid",
            Self::ConfigVersionUnsupported => "config_version_unsupported",
            Self::InvalidOffset => "invalid_offset",
            Self::InvalidSpan => "invalid_span",
            Self::SupersededGeneration => "superseded_generation",
            Self::PrivateFieldBlocked => "private_field_blocked",
            Self::HiddenInputBlocked => "hidden_input_blocked",
            Self::ImeActiveSuppressed => "ime_active_suppressed",
            Self::OperationCancelled => "operation_cancelled",
            Self::WaitBudgetExhausted => "wait_budget_exhausted",
            Self::VaultCorrupted => "vault_corrupted",
            Self::VaultScopeMissing => "vault_scope_missing",
            Self::CorpusUnauthorized => "corpus_unauthorized",
            Self::ModelLoadFailed => "model_load_failed",
            Self::ModelGradientInvalid => "model_gradient_invalid",
            Self::TraceInvalid => "trace_invalid",
            Self::AttributionMismatch => "attribution_mismatch",
            Self::LeakageDetected => "leakage_detected",
            Self::IntegrityViolation => "integrity_violation",
            Self::OracleMismatch => "oracle_mismatch",
            Self::ResourceLimitExceeded => "resource_limit_exceeded",
            Self::IoFailure => "io_failure",
        }
    }

    pub fn is_recoverable(self) -> bool {
        matches!(
            self,
            Self::SupersededGeneration
                | Self::PrivateFieldBlocked
                | Self::HiddenInputBlocked
                | Self::ImeActiveSuppressed
                | Self::OperationCancelled
                | Self::WaitBudgetExhausted
        )
    }
}

/// Typed error shared across all Prefix Pilot crates.
#[derive(Debug, Error)]
#[error("[{code:?}] {message}")]
pub struct PrefixPilotError {
    pub code: ErrorCode,
    pub message: String,
    pub context: Option<String>,
}

impl PrefixPilotError {
    pub fn new(code: ErrorCode, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            context: None,
        }
    }

    pub fn with_context(mut self, context: impl Into<String>) -> Self {
        self.context = Some(context.into());
        self
    }

    pub fn to_status_payload(&self) -> StatusPayload {
        StatusPayload {
            ok: false,
            code: Some(self.code),
            degraded: self.code == ErrorCode::WaitBudgetExhausted,
            message: self.message.clone(),
            detail: self.context.clone(),
        }
    }
}

impl From<std::io::Error> for PrefixPilotError {
    fn from(err: std::io::Error) -> Self {
        Self::new(ErrorCode::IoFailure, err.to_string())
    }
}

impl From<serde_json::Error> for PrefixPilotError {
    fn from(err: serde_json::Error) -> Self {
        Self::new(ErrorCode::TraceInvalid, err.to_string())
    }
}

pub type Result<T> = std::result::Result<T, PrefixPilotError>;

/// Structured operational status included in CLI JSON output, HTTP responses,
/// and verification summaries.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StatusPayload {
    pub ok: bool,
    pub code: Option<ErrorCode>,
    pub degraded: bool,
    pub message: String,
    pub detail: Option<String>,
}

impl StatusPayload {
    pub fn healthy(message: impl Into<String>) -> Self {
        Self {
            ok: true,
            code: None,
            degraded: false,
            message: message.into(),
            detail: None,
        }
    }

    pub fn degraded(code: ErrorCode, message: impl Into<String>, detail: impl Into<String>) -> Self {
        Self {
            ok: true,
            code: Some(code),
            degraded: true,
            message: message.into(),
            detail: Some(detail.into()),
        }
    }
}
