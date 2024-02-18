use crate::candidate::Candidate;
use crate::mode::{FieldContext, InputMode, LanguageTag};
use serde::{Deserialize, Serialize};

pub const TRACE_SCHEMA_VERSION: &str = "prefix-pilot.trace.v1";

/// Represents an explicit editing, IME, prediction, acceptance, rejection,
/// privacy, or vault purge action in an independently replayable trace.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TraceEventPayload {
    Insert {
        text: String,
    },
    Delete {
        left_graphemes: usize,
        right_graphemes: usize,
    },
    Replace {
        start_grapheme: usize,
        end_grapheme: usize,
        text: String,
    },
    CursorJump {
        target_grapheme: usize,
    },
    SelectionChange {
        anchor_grapheme: usize,
        focus_grapheme: usize,
    },
    ImeStart {
        preedit: String,
    },
    ImeUpdate {
        preedit: String,
        active_clause_idx: usize,
    },
    ImeCommit {
        committed_text: String,
        delayed_ms: u64,
    },
    ImeCancel,
    PredictShown {
        batch_id: String,
        generation_id: u64,
        text_version: u64,
        cursor_grapheme: usize,
        candidates: Vec<Candidate>,
        latency_us: u64,
        cancelled_prior: bool,
    },
    PredictCancelled {
        generation_id: u64,
        reason: String,
    },
    Accept {
        batch_id: String,
        candidate_id: String,
        /// Exact span written in graphemes (for full or multi-token partial accept).
        accepted_graphemes: usize,
        /// Actual text inserted (excluding any replaced suffix/prefix repair overlap).
        accepted_text: String,
    },
    Reject {
        batch_id: String,
        reason: String,
    },
    Undo,
    Redo,
    ModeSwitch {
        mode: InputMode,
        language: LanguageTag,
    },
    PrivacyToggle {
        private_mode: bool,
        is_password: bool,
        is_hidden: bool,
    },
    VaultPurge {
        origin_scope: Option<String>,
        term: Option<String>,
        purge_all: bool,
    },
    VaultAge {
        hours_elapsed: f64,
    },
}

/// Timestamped trace event with expected post-event state checksum metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TraceEvent {
    pub seq: u64,
    pub timestamp_ms: u64,
    pub payload: TraceEventPayload,
    /// Optional observed buffer SHA-256 hex recorded during live UI/CLI capture.
    pub observed_text_sha256: Option<String>,
    /// Optional observed cursor grapheme index recorded during live capture.
    pub observed_cursor_grapheme: Option<usize>,
}

/// Complete replayable trace session capturing editor, IME, predictions, and vault events.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TraceSession {
    pub schema_version: String,
    pub session_id: String,
    pub source_kind: TraceSourceKind,
    pub initial_text: String,
    pub initial_context: FieldContext,
    pub events: Vec<TraceEvent>,
    /// Optional self-reported summary to cross-check against independent replay.
    pub reported_summary: Option<KeystrokeCreditReport>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TraceSourceKind {
    LiveBrowserUi,
    LiveCliOperator,
    DesktopBridge,
    SimulatedEvaluation,
    SyntheticFixture,
}

/// Per-acceptance attribution record enforced by both replay and verifier.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AttributionRecord {
    pub seq: u64,
    pub batch_id: String,
    pub candidate_id: String,
    pub text_version: u64,
    pub cursor_grapheme: usize,
    pub net_graphemes_saved: usize,
    pub undone: bool,
}

/// Exact keystroke credit report separated into observed vs simulated totals.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KeystrokeCreditReport {
    pub session_id: String,
    pub source_kind: TraceSourceKind,
    pub is_simulated: bool,
    pub total_events: usize,
    pub manual_graphemes_typed: usize,
    pub accepted_completions: usize,
    pub undone_completions: usize,
    pub rejected_batches: usize,
    pub cancelled_batches: usize,
    pub credited_graphemes_saved: usize,
    pub final_document_graphemes: usize,
    pub final_document_sha256: String,
    pub keystroke_savings_ratio: f64,
    pub attributions: Vec<AttributionRecord>,
}

/// Explicit simulated user policy parameters (kept separate from observed real savings).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SimulatedPolicyConfig {
    pub min_confidence_to_accept: f32,
    pub accept_top_k: usize,
    pub reject_autocorrect_false_positives: bool,
    pub max_accepted_fraction: f64,
}

impl Default for SimulatedPolicyConfig {
    fn default() -> Self {
        Self {
            min_confidence_to_accept: 0.42,
            accept_top_k: 1,
            reject_autocorrect_false_positives: true,
            max_accepted_fraction: 1.0,
        }
    }
}
