use serde::{Deserialize, Serialize};

/// Active domain mode controlling tokenization hints, candidate filtering,
/// case policy, and context window interpretation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InputMode {
    Prose,
    Code,
    EmailForm,
    Multilingual,
    Technical,
}

impl InputMode {
    pub fn all() -> [Self; 5] {
        [
            Self::Prose,
            Self::Code,
            Self::EmailForm,
            Self::Multilingual,
            Self::Technical,
        ]
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Prose => "prose",
            Self::Code => "code",
            Self::EmailForm => "email_form",
            Self::Multilingual => "multilingual",
            Self::Technical => "technical",
        }
    }

    pub fn default_case_policy(self) -> CasePolicy {
        match self {
            Self::Prose | Self::EmailForm => CasePolicy::SmartCase,
            Self::Code | Self::Technical => CasePolicy::CaseSensitive,
            Self::Multilingual => CasePolicy::CaseInsensitive,
        }
    }

    pub fn allows_multi_token(self) -> bool {
        matches!(self, Self::Prose | Self::EmailForm | Self::Technical | Self::Code)
    }

    pub fn allow_autocorrect(self) -> bool {
        // Code identifiers should offer spelling hints rather than aggressive
        // inline replacement so deliberate symbols are not corrupted.
        !matches!(self, Self::Code)
    }
}

/// Case handling policy per mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CasePolicy {
    CaseSensitive,
    CaseInsensitive,
    SmartCase,
}

/// Language script or locale tag for multilingual evaluation and routing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LanguageTag {
    English,
    Spanish,
    French,
    German,
    Japanese,
    Korean,
    Arabic,
    Mixed,
}

impl LanguageTag {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::English => "en",
            Self::Spanish => "es",
            Self::French => "fr",
            Self::German => "de",
            Self::Japanese => "ja",
            Self::Korean => "ko",
            Self::Arabic => "ar",
            Self::Mixed => "mixed",
        }
    }
}

/// Syntactic and cursor-boundary classification derived around the active caret.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BoundaryTag {
    DocumentStart,
    Whitespace,
    WordStart,
    MidWord,
    WordEnd,
    SentenceStart,
    ClauseBreak,
    CodeIdentifier,
    CodeMemberAccess,
    CodeComment,
    FormFieldStart,
    FormFieldValue,
    ImePreedit,
    MidSelection,
}

impl BoundaryTag {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::DocumentStart => "document_start",
            Self::Whitespace => "whitespace",
            Self::WordStart => "word_start",
            Self::MidWord => "mid_word",
            Self::WordEnd => "word_end",
            Self::SentenceStart => "sentence_start",
            Self::ClauseBreak => "clause_break",
            Self::CodeIdentifier => "code_identifier",
            Self::CodeMemberAccess => "code_member_access",
            Self::CodeComment => "code_comment",
            Self::FormFieldStart => "form_field_start",
            Self::FormFieldValue => "form_field_value",
            Self::ImePreedit => "ime_preedit",
            Self::MidSelection => "mid_selection",
        }
    }

    pub fn suppresses_inline_ghost(self) -> bool {
        matches!(self, Self::MidSelection | Self::ImePreedit)
    }
}

/// Describes the host field context so private, hidden, or password inputs
/// never emit suggestions or mutate the personal vault.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FieldContext {
    pub origin_scope: String,
    pub field_id: String,
    pub is_password: bool,
    pub is_hidden: bool,
    pub autocomplete_off: bool,
    pub private_mode: bool,
    pub allow_personal_learning: bool,
    pub mode: InputMode,
    pub language: LanguageTag,
}

impl Default for FieldContext {
    fn default() -> Self {
        Self {
            origin_scope: "local.editor.default".to_string(),
            field_id: "main_buffer".to_string(),
            is_password: false,
            is_hidden: false,
            autocomplete_off: false,
            private_mode: false,
            allow_personal_learning: true,
            mode: InputMode::Prose,
            language: LanguageTag::English,
        }
    }
}

impl FieldContext {
    pub fn is_prediction_blocked(&self) -> bool {
        self.is_password || self.is_hidden || self.autocomplete_off || self.private_mode
    }

    pub fn is_learning_allowed(&self) -> bool {
        !self.is_prediction_blocked() && self.allow_personal_learning
    }
}
