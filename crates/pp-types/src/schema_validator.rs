use crate::config::{EngineConfig, CONFIG_SCHEMA_VERSION};
use crate::error::{ErrorCode, PrefixPilotError, Result};
use crate::trace::{TraceSession, TRACE_SCHEMA_VERSION};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SchemaAuditResult {
    pub schema_version: String,
    pub valid: bool,
    pub warnings: Vec<String>,
    pub errors: Vec<String>,
}

/// Validates and audits configuration and trace documents before ingestion or
/// replay, rejecting unknown schema versions and structural anomalies.
pub struct SchemaAuditor;

impl SchemaAuditor {
    pub fn audit_config_json(raw: &str) -> Result<EngineConfig> {
        let val: serde_json::Value = serde_json::from_str(raw)?;
        let version = val
            .get("schema_version")
            .and_then(|v| v.as_str())
            .unwrap_or("<missing>");
        if version != CONFIG_SCHEMA_VERSION {
            return Err(PrefixPilotError::new(
                ErrorCode::ConfigVersionUnsupported,
                format!(
                    "config schema_version '{}' does not match '{}'",
                    version, CONFIG_SCHEMA_VERSION
                ),
            ));
        }
        let cfg: EngineConfig = serde_json::from_value(val)?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn audit_trace_session(session: &TraceSession) -> SchemaAuditResult {
        let mut errors = Vec::new();
        let mut warnings = Vec::new();

        if session.schema_version != TRACE_SCHEMA_VERSION {
            errors.push(format!(
                "unsupported trace schema '{}', expected '{}'",
                session.schema_version, TRACE_SCHEMA_VERSION
            ));
        }
        if session.session_id.trim().is_empty() {
            errors.push("session_id must not be empty".to_string());
        }
        if session.events.is_empty() {
            warnings.push("trace contains zero events".to_string());
        }

        let mut prev_seq = 0u64;
        let mut prev_ts = 0u64;
        for (idx, ev) in session.events.iter().enumerate() {
            if ev.seq <= prev_seq {
                errors.push(format!(
                    "non-increasing seq {} after {} at index {}",
                    ev.seq, prev_seq, idx
                ));
            }
            if ev.timestamp_ms < prev_ts {
                errors.push(format!(
                    "regressing timestamp {} < {} at seq {}",
                    ev.timestamp_ms, prev_ts, ev.seq
                ));
            }
            prev_seq = ev.seq;
            prev_ts = ev.timestamp_ms;
        }

        SchemaAuditResult {
            schema_version: session.schema_version.clone(),
            valid: errors.is_empty(),
            warnings,
            errors,
        }
    }
}
