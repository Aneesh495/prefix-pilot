use pp_types::{InputMode, LanguageTag};
use serde::{Deserialize, Serialize};

/// Cleanly structured built-in seed vocabulary item permitted for out-of-the-box
/// local initialization without external downloads or private-data contamination.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DomainLexiconItem {
    pub term: &'static str,
    pub mode: InputMode,
    pub language: LanguageTag,
    pub frequency: u64,
}

/// Collection of safe, verified domain-specific seed lexicons covering:
/// - Technical / CLI / Systems engineering flags and terms
/// - Code syntax identifiers & standard error/result patterns
/// - Enterprise email & form fill vocabulary
/// - Multilingual diacritic and multi-script baseline terms (ES, FR, DE, JA, KO, AR)
/// - General high-frequency prose connectors
pub struct DomainLexiconCatalog;

impl DomainLexiconCatalog {
    pub fn entries() -> &'static [DomainLexiconItem] {
        SEED_ITEMS
    }

    pub fn items_for_mode(mode: InputMode) -> Vec<&'static DomainLexiconItem> {
        SEED_ITEMS.iter().filter(|i| i.mode == mode).collect()
    }

    pub fn items_for_language(language: LanguageTag) -> Vec<&'static DomainLexiconItem> {
        SEED_ITEMS.iter().filter(|i| i.language == language).collect()
    }

    pub fn prefix_lookup(prefix: &str, mode: InputMode) -> Vec<&'static DomainLexiconItem> {
        let lp = prefix.to_lowercase();
        let mut hits: Vec<&'static DomainLexiconItem> = SEED_ITEMS
            .iter()
            .filter(|i| i.mode == mode && i.term.to_lowercase().starts_with(&lp))
            .collect();
        hits.sort_by(|a, b| b.frequency.cmp(&a.frequency));
        hits
    }

    pub fn count_for_mode(mode: InputMode) -> usize {
        SEED_ITEMS.iter().filter(|i| i.mode == mode).count()
    }
}

const SEED_ITEMS: &[DomainLexiconItem] = &[
    // Technical & Systems CLI vocabulary
    DomainLexiconItem { term: "incremental", mode: InputMode::Technical, language: LanguageTag::English, frequency: 42 },
    DomainLexiconItem { term: "implementation", mode: InputMode::Technical, language: LanguageTag::English, frequency: 38 },
    DomainLexiconItem { term: "instrumentation", mode: InputMode::Technical, language: LanguageTag::English, frequency: 30 },
    DomainLexiconItem { term: "configuration", mode: InputMode::Technical, language: LanguageTag::English, frequency: 52 },
    DomainLexiconItem { term: "verification", mode: InputMode::Technical, language: LanguageTag::English, frequency: 48 },
    DomainLexiconItem { term: "serialization", mode: InputMode::Technical, language: LanguageTag::English, frequency: 34 },
    DomainLexiconItem { term: "deserialization", mode: InputMode::Technical, language: LanguageTag::English, frequency: 28 },
    DomainLexiconItem { term: "synchronization", mode: InputMode::Technical, language: LanguageTag::English, frequency: 31 },
    DomainLexiconItem { term: "checkpoint", mode: InputMode::Technical, language: LanguageTag::English, frequency: 39 },
    DomainLexiconItem { term: "throughput", mode: InputMode::Technical, language: LanguageTag::English, frequency: 33 },
    DomainLexiconItem { term: "latency", mode: InputMode::Technical, language: LanguageTag::English, frequency: 45 },
    DomainLexiconItem { term: "percentile", mode: InputMode::Technical, language: LanguageTag::English, frequency: 29 },
    DomainLexiconItem { term: "deterministic", mode: InputMode::Technical, language: LanguageTag::English, frequency: 36 },
    DomainLexiconItem { term: "idempotent", mode: InputMode::Technical, language: LanguageTag::English, frequency: 26 },
    DomainLexiconItem { term: "kubernetes", mode: InputMode::Technical, language: LanguageTag::English, frequency: 32 },
    DomainLexiconItem { term: "kustomize", mode: InputMode::Technical, language: LanguageTag::English, frequency: 22 },
    DomainLexiconItem { term: "telemetry", mode: InputMode::Technical, language: LanguageTag::English, frequency: 44 },
    DomainLexiconItem { term: "reconciliation", mode: InputMode::Technical, language: LanguageTag::English, frequency: 24 },
    DomainLexiconItem { term: "observability", mode: InputMode::Technical, language: LanguageTag::English, frequency: 27 },
    DomainLexiconItem { term: "quantization", mode: InputMode::Technical, language: LanguageTag::English, frequency: 25 },
    DomainLexiconItem { term: "--release", mode: InputMode::Technical, language: LanguageTag::English, frequency: 40 },
    DomainLexiconItem { term: "--workspace", mode: InputMode::Technical, language: LanguageTag::English, frequency: 37 },
    DomainLexiconItem { term: "--non-interactive", mode: InputMode::Technical, language: LanguageTag::English, frequency: 26 },
    DomainLexiconItem { term: "--all-targets", mode: InputMode::Technical, language: LanguageTag::English, frequency: 25 },
    // Code symbols & idioms
    DomainLexiconItem { term: "unwrap_or_default", mode: InputMode::Code, language: LanguageTag::English, frequency: 35 },
    DomainLexiconItem { term: "unwrap_or_else", mode: InputMode::Code, language: LanguageTag::English, frequency: 33 },
    DomainLexiconItem { term: "saturating_sub", mode: InputMode::Code, language: LanguageTag::English, frequency: 31 },
    DomainLexiconItem { term: "saturating_add", mode: InputMode::Code, language: LanguageTag::English, frequency: 29 },
    DomainLexiconItem { term: "with_capacity", mode: InputMode::Code, language: LanguageTag::English, frequency: 41 },
    DomainLexiconItem { term: "into_iter", mode: InputMode::Code, language: LanguageTag::English, frequency: 39 },
    DomainLexiconItem { term: "filter_map", mode: InputMode::Code, language: LanguageTag::English, frequency: 32 },
    DomainLexiconItem { term: "HashMap", mode: InputMode::Code, language: LanguageTag::English, frequency: 44 },
    DomainLexiconItem { term: "BTreeMap", mode: InputMode::Code, language: LanguageTag::English, frequency: 28 },
    DomainLexiconItem { term: "VecDeque", mode: InputMode::Code, language: LanguageTag::English, frequency: 24 },
    DomainLexiconItem { term: "Deserialize", mode: InputMode::Code, language: LanguageTag::English, frequency: 46 },
    DomainLexiconItem { term: "Serialize", mode: InputMode::Code, language: LanguageTag::English, frequency: 46 },
    DomainLexiconItem { term: "async_trait", mode: InputMode::Code, language: LanguageTag::English, frequency: 21 },
    DomainLexiconItem { term: "Result<Self>", mode: InputMode::Code, language: LanguageTag::English, frequency: 27 },
    DomainLexiconItem { term: "PartialEq", mode: InputMode::Code, language: LanguageTag::English, frequency: 34 },
    DomainLexiconItem { term: "serde_json", mode: InputMode::Code, language: LanguageTag::English, frequency: 36 },
    // Prose vocabulary
    DomainLexiconItem { term: "architecture", mode: InputMode::Prose, language: LanguageTag::English, frequency: 40 },
    DomainLexiconItem { term: "collaborate", mode: InputMode::Prose, language: LanguageTag::English, frequency: 25 },
    DomainLexiconItem { term: "documentation", mode: InputMode::Prose, language: LanguageTag::English, frequency: 38 },
    DomainLexiconItem { term: "environment", mode: InputMode::Prose, language: LanguageTag::English, frequency: 36 },
    DomainLexiconItem { term: "immediately", mode: InputMode::Prose, language: LanguageTag::English, frequency: 32 },
    DomainLexiconItem { term: "performance", mode: InputMode::Prose, language: LanguageTag::English, frequency: 41 },
    DomainLexiconItem { term: "recommendation", mode: InputMode::Prose, language: LanguageTag::English, frequency: 29 },
    DomainLexiconItem { term: "responsibility", mode: InputMode::Prose, language: LanguageTag::English, frequency: 24 },
    DomainLexiconItem { term: "transparently", mode: InputMode::Prose, language: LanguageTag::English, frequency: 22 },
    DomainLexiconItem { term: "understanding", mode: InputMode::Prose, language: LanguageTag::English, frequency: 30 },
    // Email / Form vocabulary
    DomainLexiconItem { term: "acknowledgment", mode: InputMode::EmailForm, language: LanguageTag::English, frequency: 26 },
    DomainLexiconItem { term: "attachments", mode: InputMode::EmailForm, language: LanguageTag::English, frequency: 31 },
    DomainLexiconItem { term: "authorization", mode: InputMode::EmailForm, language: LanguageTag::English, frequency: 34 },
    DomainLexiconItem { term: "availability", mode: InputMode::EmailForm, language: LanguageTag::English, frequency: 33 },
    DomainLexiconItem { term: "confirmation", mode: InputMode::EmailForm, language: LanguageTag::English, frequency: 42 },
    DomainLexiconItem { term: "coordinates", mode: InputMode::EmailForm, language: LanguageTag::English, frequency: 24 },
    DomainLexiconItem { term: "correspondence", mode: InputMode::EmailForm, language: LanguageTag::English, frequency: 23 },
    DomainLexiconItem { term: "representative", mode: InputMode::EmailForm, language: LanguageTag::English, frequency: 25 },
    DomainLexiconItem { term: "subscription", mode: InputMode::EmailForm, language: LanguageTag::English, frequency: 28 },
    DomainLexiconItem { term: "verification", mode: InputMode::EmailForm, language: LanguageTag::English, frequency: 37 },
    // Multilingual terms (Spanish, French, German, Japanese, Korean, Arabic)
    DomainLexiconItem { term: "configuración", mode: InputMode::Multilingual, language: LanguageTag::Spanish, frequency: 32 },
    DomainLexiconItem { term: "documentación", mode: InputMode::Multilingual, language: LanguageTag::Spanish, frequency: 28 },
    DomainLexiconItem { term: "información", mode: InputMode::Multilingual, language: LanguageTag::Spanish, frequency: 35 },
    DomainLexiconItem { term: "verificación", mode: InputMode::Multilingual, language: LanguageTag::Spanish, frequency: 30 },
    DomainLexiconItem { term: "amélioration", mode: InputMode::Multilingual, language: LanguageTag::French, frequency: 27 },
    DomainLexiconItem { term: "café", mode: InputMode::Multilingual, language: LanguageTag::French, frequency: 36 },
    DomainLexiconItem { term: "développement", mode: InputMode::Multilingual, language: LanguageTag::French, frequency: 31 },
    DomainLexiconItem { term: "vérification", mode: InputMode::Multilingual, language: LanguageTag::French, frequency: 29 },
    DomainLexiconItem { term: "Architektur", mode: InputMode::Multilingual, language: LanguageTag::German, frequency: 28 },
    DomainLexiconItem { term: "Konfiguration", mode: InputMode::Multilingual, language: LanguageTag::German, frequency: 33 },
    DomainLexiconItem { term: "Straße", mode: InputMode::Multilingual, language: LanguageTag::German, frequency: 30 },
    DomainLexiconItem { term: "Überprüfung", mode: InputMode::Multilingual, language: LanguageTag::German, frequency: 26 },
    DomainLexiconItem { term: "日本語入力", mode: InputMode::Multilingual, language: LanguageTag::Japanese, frequency: 32 },
    DomainLexiconItem { term: "確認済み", mode: InputMode::Multilingual, language: LanguageTag::Japanese, frequency: 29 },
    DomainLexiconItem { term: "자동완성", mode: InputMode::Multilingual, language: LanguageTag::Korean, frequency: 31 },
    DomainLexiconItem { term: "검증완료", mode: InputMode::Multilingual, language: LanguageTag::Korean, frequency: 27 },
    DomainLexiconItem { term: "التحقق", mode: InputMode::Multilingual, language: LanguageTag::Arabic, frequency: 28 },
    DomainLexiconItem { term: "الإعدادات", mode: InputMode::Multilingual, language: LanguageTag::Arabic, frequency: 26 },
];
