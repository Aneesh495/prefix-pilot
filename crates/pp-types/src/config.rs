use crate::error::{ErrorCode, PrefixPilotError, Result};
use crate::keyboard::KeyboardLayout;
use crate::mode::{CasePolicy, InputMode};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const CONFIG_SCHEMA_VERSION: &str = "prefix-pilot.config.v1";

/// Wait-budget and resource bounds governing anytime online prediction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BudgetConfig {
    /// Maximum wall-clock wait budget for the full neural + reranker pipeline in microseconds.
    pub total_wait_budget_us: u64,
    /// Soft cutoff after which neural decoding falls back to fast trie/n-gram candidates.
    pub neural_budget_us: u64,
    /// Maximum context tokens kept in the incremental KV cache.
    pub max_kv_tokens: usize,
    /// Maximum memory budget for the bounded prediction cache in bytes.
    pub prediction_cache_bytes: usize,
    /// Maximum document buffer bytes accepted without rejection.
    pub max_document_bytes: usize,
    /// Maximum number of suggestions returned per prediction batch.
    pub max_candidates: usize,
    /// Minimum prefix graphemes required before offering inline completions unless at phrase boundary.
    pub min_prefix_graphemes: usize,
    /// Debounce/pause threshold in milliseconds before proactive phrase completion runs.
    pub pause_threshold_ms: u64,
}

impl Default for BudgetConfig {
    fn default() -> Self {
        Self {
            total_wait_budget_us: 18_000,
            neural_budget_us: 12_000,
            max_kv_tokens: 256,
            prediction_cache_bytes: 8 * 1024 * 1024,
            max_document_bytes: 16 * 1024 * 1024,
            max_candidates: 6,
            min_prefix_graphemes: 1,
            pause_threshold_ms: 85,
        }
    }
}

/// Per-mode override policies.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModePolicy {
    pub case_policy: CasePolicy,
    pub enable_autocorrect: bool,
    pub enable_spelling_hints: bool,
    pub enable_multi_token: bool,
    pub max_completion_tokens: usize,
    pub suffix_agreement_required: bool,
}

impl ModePolicy {
    pub fn for_mode(mode: InputMode) -> Self {
        Self {
            case_policy: mode.default_case_policy(),
            enable_autocorrect: mode.allow_autocorrect(),
            enable_spelling_hints: true,
            enable_multi_token: mode.allows_multi_token(),
            max_completion_tokens: if matches!(mode, InputMode::Prose | InputMode::EmailForm) {
                4
            } else {
                2
            },
            suffix_agreement_required: true,
        }
    }
}

/// Privacy, hidden-field, and personal lexicon retention settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PrivacyPolicy {
    /// Suppress predictions on password/hidden/autocomplete=off fields unconditionally.
    pub enforce_field_suppression: bool,
    /// Default half-life in hours for exponential recency aging of personal vault entries.
    pub vault_half_life_hours: f64,
    /// Minimum frequency weight before aged entries are pruned during maintenance.
    pub vault_prune_threshold: f64,
    /// Maximum entries permitted per origin scope in the local vault.
    pub max_entries_per_scope: usize,
    /// Maximum bytes allowed for the personal vault snapshot on disk.
    pub max_vault_bytes: usize,
    /// Whether personal learning requires explicit opt-in on the FieldContext.
    pub require_explicit_opt_in: bool,
}

impl Default for PrivacyPolicy {
    fn default() -> Self {
        Self {
            enforce_field_suppression: true,
            vault_half_life_hours: 168.0,
            vault_prune_threshold: 0.05,
            max_entries_per_scope: 25_000,
            max_vault_bytes: 32 * 1024 * 1024,
            require_explicit_opt_in: true,
        }
    }
}

/// Hyperparameters for the from-scratch character/subword Transformer LM and listwise reranker.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NeuralModelConfig {
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub n_layers: usize,
    pub d_ff: usize,
    pub max_seq_len: usize,
    pub reranker_feature_dim: usize,
    pub reranker_hidden_dim: usize,
    pub learning_rate: f32,
    pub weight_decay: f32,
    pub grad_clip_norm: f32,
    pub dropout: f32,
}

impl Default for NeuralModelConfig {
    fn default() -> Self {
        Self {
            vocab_size: 512,
            d_model: 64,
            n_heads: 4,
            n_layers: 2,
            d_ff: 128,
            max_seq_len: 128,
            reranker_feature_dim: 18,
            reranker_hidden_dim: 32,
            learning_rate: 3e-3,
            weight_decay: 1e-4,
            grad_clip_norm: 1.0,
            dropout: 0.0,
        }
    }
}

/// Top-level versioned configuration for Prefix Pilot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EngineConfig {
    pub schema_version: String,
    pub keyboard_layout: KeyboardLayout,
    pub default_mode: InputMode,
    pub budget: BudgetConfig,
    pub privacy: PrivacyPolicy,
    pub neural: NeuralModelConfig,
    pub mode_policies: BTreeMap<String, ModePolicy>,
    pub allow_approximate_budget_fallback: bool,
    pub max_edit_distance_repair: usize,
}

impl Default for EngineConfig {
    fn default() -> Self {
        let mut mode_policies = BTreeMap::new();
        for m in InputMode::all() {
            mode_policies.insert(m.as_str().to_string(), ModePolicy::for_mode(m));
        }
        Self {
            schema_version: CONFIG_SCHEMA_VERSION.to_string(),
            keyboard_layout: KeyboardLayout::Qwerty,
            default_mode: InputMode::Prose,
            budget: BudgetConfig::default(),
            privacy: PrivacyPolicy::default(),
            neural: NeuralModelConfig::default(),
            mode_policies,
            allow_approximate_budget_fallback: true,
            max_edit_distance_repair: 2,
        }
    }
}

impl EngineConfig {
    /// Strictly validates version, invariants, and resource bounds before any state mutation.
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != CONFIG_SCHEMA_VERSION {
            return Err(PrefixPilotError::new(
                ErrorCode::ConfigVersionUnsupported,
                format!(
                    "unsupported config schema_version '{}', expected '{}'",
                    self.schema_version, CONFIG_SCHEMA_VERSION
                ),
            ));
        }
        if self.budget.total_wait_budget_us == 0
            || self.budget.neural_budget_us > self.budget.total_wait_budget_us
        {
            return Err(PrefixPilotError::new(
                ErrorCode::ConfigInvalid,
                "neural_budget_us must be <= total_wait_budget_us and total_wait_budget_us > 0",
            ));
        }
        if self.budget.max_candidates == 0 || self.budget.max_candidates > 32 {
            return Err(PrefixPilotError::new(
                ErrorCode::ConfigInvalid,
                "max_candidates must be in 1..=32",
            ));
        }
        if self.budget.max_kv_tokens == 0 || self.budget.max_document_bytes == 0 {
            return Err(PrefixPilotError::new(
                ErrorCode::ConfigInvalid,
                "max_kv_tokens and max_document_bytes must be > 0",
            ));
        }
        if self.privacy.vault_half_life_hours <= 0.0 || !self.privacy.vault_half_life_hours.is_finite() {
            return Err(PrefixPilotError::new(
                ErrorCode::ConfigInvalid,
                "vault_half_life_hours must be finite and > 0",
            ));
        }
        if !(0.0..1.0).contains(&self.privacy.vault_prune_threshold) {
            return Err(PrefixPilotError::new(
                ErrorCode::ConfigInvalid,
                "vault_prune_threshold must be in [0.0, 1.0)",
            ));
        }
        if self.neural.d_model == 0
            || self.neural.n_heads == 0
            || self.neural.d_model % self.neural.n_heads != 0
        {
            return Err(PrefixPilotError::new(
                ErrorCode::ConfigInvalid,
                "d_model must be nonzero and divisible by n_heads",
            ));
        }
        if self.neural.n_layers == 0 || self.neural.vocab_size < 256 || self.neural.max_seq_len < 16 {
            return Err(PrefixPilotError::new(
                ErrorCode::ConfigInvalid,
                "n_layers >= 1, vocab_size >= 256 (byte fallback), max_seq_len >= 16 required",
            ));
        }
        if self.neural.learning_rate <= 0.0 || self.neural.grad_clip_norm <= 0.0 {
            return Err(PrefixPilotError::new(
                ErrorCode::ConfigInvalid,
                "learning_rate and grad_clip_norm must be > 0",
            ));
        }
        if self.max_edit_distance_repair > 3 {
            return Err(PrefixPilotError::new(
                ErrorCode::ConfigInvalid,
                "max_edit_distance_repair must be <= 3 to keep fuzzy search bounded",
            ));
        }
        for (mode_name, policy) in &self.mode_policies {
            if policy.max_completion_tokens == 0 || policy.max_completion_tokens > 16 {
                return Err(PrefixPilotError::new(
                    ErrorCode::ConfigInvalid,
                    format!("mode '{}' max_completion_tokens must be in 1..=16", mode_name),
                ));
            }
        }
        Ok(())
    }

    pub fn policy_for(&self, mode: InputMode) -> ModePolicy {
        self.mode_policies
            .get(mode.as_str())
            .cloned()
            .unwrap_or_else(|| ModePolicy::for_mode(mode))
    }
}
