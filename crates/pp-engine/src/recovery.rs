use pp_types::{sha256_hex, ErrorCode, FieldContext, PrefixPilotError, Result, TraceEvent};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs;
use std::path::Path;

pub const RECOVERY_SCHEMA_VERSION: &str = "prefix-pilot.recovery.v1";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionCheckpoint {
    pub schema_version: String,
    pub session_id: String,
    pub buffer_text: String,
    pub cursor_grapheme: usize,
    pub version_id: u64,
    pub context: FieldContext,
    pub last_applied_seq: u64,
    pub credited_graphemes_saved: usize,
    pub checkpoint_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecoveryLoadSummary {
    pub checkpoint_restored: bool,
    pub duplicate_events_skipped: usize,
    pub events_replayed_after_checkpoint: usize,
}

/// Crash-safe session checkpointing and idempotent event-replay recovery store.
/// Handles interrupted checkpoint writes via `.tmp` + atomic rename and deduplicates
/// re-submitted events by monotonic sequence ID on restart.
pub struct SessionRecoveryStore;

impl SessionRecoveryStore {
    pub fn save_checkpoint_atomic(
        path: &Path,
        session_id: &str,
        buffer_text: &str,
        cursor_grapheme: usize,
        version_id: u64,
        context: &FieldContext,
        last_applied_seq: u64,
        credited_graphemes_saved: usize,
    ) -> Result<SessionCheckpoint> {
        let digest_input = format!(
            "{}|{}|{}|{}|{}",
            session_id,
            sha256_hex(buffer_text.as_bytes()),
            cursor_grapheme,
            version_id,
            last_applied_seq
        );
        let checkpoint = SessionCheckpoint {
            schema_version: RECOVERY_SCHEMA_VERSION.to_string(),
            session_id: session_id.to_string(),
            buffer_text: buffer_text.to_string(),
            cursor_grapheme,
            version_id,
            context: context.clone(),
            last_applied_seq,
            credited_graphemes_saved,
            checkpoint_sha256: sha256_hex(digest_input.as_bytes()),
        };
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let tmp = path.with_extension("tmp");
        fs::write(&tmp, serde_json::to_vec_pretty(&checkpoint)?)?;
        fs::rename(&tmp, path)?;
        Ok(checkpoint)
    }

    pub fn load_verified_checkpoint(path: &Path) -> Result<SessionCheckpoint> {
        let bytes = fs::read(path)?;
        let cp: SessionCheckpoint = serde_json::from_slice(&bytes)?;
        if cp.schema_version != RECOVERY_SCHEMA_VERSION {
            return Err(PrefixPilotError::new(
                ErrorCode::IntegrityViolation,
                format!("unsupported recovery schema '{}'", cp.schema_version),
            ));
        }
        let expected_input = format!(
            "{}|{}|{}|{}|{}",
            cp.session_id,
            sha256_hex(cp.buffer_text.as_bytes()),
            cp.cursor_grapheme,
            cp.version_id,
            cp.last_applied_seq
        );
        let expected = sha256_hex(expected_input.as_bytes());
        if expected != cp.checkpoint_sha256 {
            return Err(PrefixPilotError::new(
                ErrorCode::IntegrityViolation,
                "session checkpoint checksum mismatch",
            ));
        }
        Ok(cp)
    }

    /// Filters a tail event stream against `last_applied_seq` and removes duplicate
    /// event sequence numbers so restart recovery is strictly idempotent.
    pub fn deduplicate_tail_events(
        last_applied_seq: u64,
        tail_events: &[TraceEvent],
    ) -> (Vec<TraceEvent>, usize) {
        let mut seen = HashSet::new();
        let mut filtered = Vec::new();
        let mut skipped = 0usize;
        for ev in tail_events {
            if ev.seq <= last_applied_seq || !seen.insert(ev.seq) {
                skipped += 1;
                continue;
            }
            filtered.push(ev.clone());
        }
        (filtered, skipped)
    }
}
