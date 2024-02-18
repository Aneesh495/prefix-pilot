use crate::mode::{BoundaryTag, InputMode, LanguageTag};
use serde::{Deserialize, Serialize};

/// Category of prediction offered to the editor or CLI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CandidateKind {
    NextGrapheme,
    WordCompletion,
    PhraseCompletion,
    MultiToken,
    Autocorrect,
    SpellingHint,
}

impl CandidateKind {
    pub fn is_repair(self) -> bool {
        matches!(self, Self::Autocorrect | Self::SpellingHint)
    }
}

/// Originating subsystem for candidate provenance and scoring diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CandidateSource {
    CompactTrie,
    ErrorModel,
    PersonalVault,
    SafeCorpus,
    NgramBaseline,
    CharSubwordLm,
    ListwiseReranker,
}

/// Detailed multi-source score components used by the listwise neural reranker
/// and displayed in telemetry/replay inspection.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct ScoreBreakdown {
    pub trie_prior: f32,
    pub vault_recency_score: f32,
    pub corpus_bm25_score: f32,
    pub lm_log_prob: f32,
    pub ngram_log_prob: f32,
    pub edit_distance_cost: f32,
    pub keyboard_proximity_score: f32,
    pub suffix_agreement_score: f32,
    pub domain_match_score: f32,
    pub reranker_logit: f32,
}

/// A single ranked autocomplete, autocorrect, or spelling-hint suggestion.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Candidate {
    pub candidate_id: String,
    pub kind: CandidateKind,
    pub primary_source: CandidateSource,
    /// Number of bytes to replace backward from cursor (0 for pure insertion; >0 for repair).
    pub replace_left_bytes: usize,
    /// Exact text to insert at the replacement point.
    pub insert_text: String,
    /// Full resulting token/phrase preview shown in the candidate menu.
    pub display_text: String,
    /// Calibrated confidence in `[0.0, 1.0]`.
    pub confidence: f32,
    /// Number of graphemes in `insert_text` that are genuinely new (for preview & credit bounds).
    pub net_grapheme_gain: usize,
    pub breakdown: ScoreBreakdown,
}

/// Status of the anytime wait budget for a prediction batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WaitBudgetStatus {
    CompletedFullPipeline,
    DegradedNeuralBudgetCutoff,
    CacheHit,
    SuppressedPrivateOrHidden,
    SuppressedImeComposing,
    SuppressedSelectionActive,
    CancelledSuperseded,
}

/// Complete prediction batch emitted for a single `(version_id, generation_id)` state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PredictionBatch {
    pub batch_id: String,
    pub version_id: u64,
    pub generation_id: u64,
    pub cursor_byte: usize,
    pub cursor_grapheme: usize,
    pub mode: InputMode,
    pub language: LanguageTag,
    pub boundary_tag: BoundaryTag,
    pub budget_status: WaitBudgetStatus,
    pub latency_us: u64,
    pub kv_cache_reused_tokens: usize,
    pub kv_cache_recomputed_tokens: usize,
    pub candidates: Vec<Candidate>,
}

impl PredictionBatch {
    pub fn suppressed(
        batch_id: impl Into<String>,
        version_id: u64,
        generation_id: u64,
        cursor_byte: usize,
        cursor_grapheme: usize,
        mode: InputMode,
        language: LanguageTag,
        boundary_tag: BoundaryTag,
        budget_status: WaitBudgetStatus,
        latency_us: u64,
    ) -> Self {
        Self {
            batch_id: batch_id.into(),
            version_id,
            generation_id,
            cursor_byte,
            cursor_grapheme,
            mode,
            language,
            boundary_tag,
            budget_status,
            latency_us,
            kv_cache_reused_tokens: 0,
            kv_cache_recomputed_tokens: 0,
            candidates: Vec::new(),
        }
    }
}
