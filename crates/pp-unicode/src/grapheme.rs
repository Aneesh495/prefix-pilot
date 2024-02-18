use pp_types::{BoundaryTag, InputMode, LanguageTag};
use serde::{Deserialize, Serialize};
use unicode_segmentation::UnicodeSegmentation;

/// Coarse Unicode script classification for multilingual routing and tokenization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScriptClass {
    Latin,
    Cjk,
    Hangul,
    Arabic,
    Cyrillic,
    Emoji,
    Numeric,
    Punctuation,
    Whitespace,
    Other,
}

pub fn classify_grapheme(cluster: &str) -> ScriptClass {
    if cluster.chars().all(|c| c.is_whitespace()) {
        return ScriptClass::Whitespace;
    }
    let has_zwj_or_vs = cluster.contains('\u{200D}') || cluster.contains('\u{FE0F}');
    let first = cluster.chars().next().unwrap_or('\0');
    let cp = first as u32;
    if has_zwj_or_vs || (0x1F300..=0x1FAFF).contains(&cp) || (0x2600..=0x27BF).contains(&cp) {
        return ScriptClass::Emoji;
    }
    if first.is_ascii_digit() {
        return ScriptClass::Numeric;
    }
    if (0x4E00..=0x9FFF).contains(&cp)
        || (0x3040..=0x30FF).contains(&cp)
        || (0x3400..=0x4DBF).contains(&cp)
    {
        return ScriptClass::Cjk;
    }
    if (0xAC00..=0xD7AF).contains(&cp) || (0x1100..=0x11FF).contains(&cp) {
        return ScriptClass::Hangul;
    }
    if (0x0600..=0x06FF).contains(&cp) || (0x0750..=0x077F).contains(&cp) {
        return ScriptClass::Arabic;
    }
    if (0x0400..=0x04FF).contains(&cp) {
        return ScriptClass::Cyrillic;
    }
    if first.is_alphabetic() {
        return ScriptClass::Latin;
    }
    if first.is_ascii_punctuation() || !first.is_alphanumeric() {
        return ScriptClass::Punctuation;
    }
    ScriptClass::Other
}

/// Checks if a grapheme cluster acts as an identifier/word character in a given mode.
pub fn is_word_grapheme(cluster: &str, mode: InputMode) -> bool {
    let first = match cluster.chars().next() {
        Some(c) => c,
        None => return false,
    };
    if first.is_alphanumeric() {
        return true;
    }
    match mode {
        InputMode::Code | InputMode::Technical => first == '_' || first == '$',
        InputMode::Prose | InputMode::EmailForm | InputMode::Multilingual => {
            first == '\'' || first == '-' || first == '\u{2019}'
        }
    }
}

/// Extracts the active prefix token immediately to the left of `cursor_byte`,
/// plus any contiguous word suffix immediately to the right (for midword detection).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CursorTokenContext {
    pub left_prefix: String,
    pub left_prefix_start_byte: usize,
    pub right_suffix: String,
    pub right_suffix_end_byte: usize,
    pub is_midword: bool,
    pub boundary_tag: BoundaryTag,
    pub inferred_language: LanguageTag,
}

pub fn analyze_cursor_context(
    text: &str,
    cursor_byte: usize,
    has_selection: bool,
    ime_composing: bool,
    mode: InputMode,
    fallback_lang: LanguageTag,
) -> CursorTokenContext {
    let safe_cursor = cursor_byte.min(text.len());
    let left_slice = &text[..safe_cursor];
    let right_slice = &text[safe_cursor..];

    let mut left_start = safe_cursor;
    for (rel_idx, cluster) in left_slice.grapheme_indices(true).rev() {
        if is_word_grapheme(cluster, mode) {
            left_start = rel_idx;
        } else {
            break;
        }
    }
    let left_prefix = left_slice[left_start..].to_string();

    let mut right_end_rel = 0usize;
    for (rel_idx, cluster) in right_slice.grapheme_indices(true) {
        if is_word_grapheme(cluster, mode) {
            right_end_rel = rel_idx + cluster.len();
        } else {
            break;
        }
    }
    let right_suffix = right_slice[..right_end_rel].to_string();
    let is_midword = !left_prefix.is_empty() && !right_suffix.is_empty();

    let boundary_tag = derive_boundary_tag(
        left_slice,
        &left_prefix,
        is_midword,
        has_selection,
        ime_composing,
        mode,
    );

    let inferred_language = infer_language_from_window(left_slice, fallback_lang);

    CursorTokenContext {
        left_prefix,
        left_prefix_start_byte: left_start,
        right_suffix,
        right_suffix_end_byte: safe_cursor + right_end_rel,
        is_midword,
        boundary_tag,
        inferred_language,
    }
}

fn derive_boundary_tag(
    left_slice: &str,
    left_prefix: &str,
    is_midword: bool,
    has_selection: bool,
    ime_composing: bool,
    mode: InputMode,
) -> BoundaryTag {
    if ime_composing {
        return BoundaryTag::ImePreedit;
    }
    if has_selection {
        return BoundaryTag::MidSelection;
    }
    if left_slice.is_empty() {
        return BoundaryTag::DocumentStart;
    }
    if is_midword {
        return BoundaryTag::MidWord;
    }

    if mode == InputMode::Code {
        let current_line = left_slice.rsplit('\n').next().unwrap_or(left_slice);
        let trimmed = current_line.trim_start();
        if trimmed.starts_with("//") || trimmed.starts_with('#') || trimmed.starts_with("/*") {
            return BoundaryTag::CodeComment;
        }
        let before_prefix = &left_slice[..left_slice.len() - left_prefix.len()];
        if before_prefix.ends_with('.') || before_prefix.ends_with("::") || before_prefix.ends_with("->") {
            return BoundaryTag::CodeMemberAccess;
        }
        if !left_prefix.is_empty() {
            return BoundaryTag::CodeIdentifier;
        }
    }

    if mode == InputMode::EmailForm {
        let current_line = left_slice.rsplit('\n').next().unwrap_or(left_slice);
        if current_line.ends_with(':') || current_line.ends_with(": ") {
            return BoundaryTag::FormFieldStart;
        }
        if current_line.contains(':') && !left_prefix.is_empty() {
            return BoundaryTag::FormFieldValue;
        }
    }

    if !left_prefix.is_empty() {
        return BoundaryTag::WordStart;
    }

    let trimmed_end = left_slice.trim_end_matches([' ', '\t']);
    if trimmed_end.is_empty() {
        return BoundaryTag::DocumentStart;
    }
    if trimmed_end.ends_with('.')
        || trimmed_end.ends_with('!')
        || trimmed_end.ends_with('?')
        || trimmed_end.ends_with('\n')
    {
        return BoundaryTag::SentenceStart;
    }
    if trimmed_end.ends_with(',') || trimmed_end.ends_with(';') || trimmed_end.ends_with(':') {
        return BoundaryTag::ClauseBreak;
    }

    if left_slice.ends_with(char::is_whitespace) {
        BoundaryTag::Whitespace
    } else {
        BoundaryTag::WordEnd
    }
}

pub fn infer_language_from_window(left_slice: &str, fallback: LanguageTag) -> LanguageTag {
    let tail: String = left_slice.chars().rev().take(64).collect();
    let mut cjk = 0usize;
    let mut hangul = 0usize;
    let mut arabic = 0usize;
    let mut accented_latin = 0usize;
    for ch in tail.chars() {
        let cp = ch as u32;
        if (0x3040..=0x30FF).contains(&cp) || (0x4E00..=0x9FFF).contains(&cp) {
            cjk += 1;
        } else if (0xAC00..=0xD7AF).contains(&cp) || (0x1100..=0x11FF).contains(&cp) {
            hangul += 1;
        } else if (0x0600..=0x06FF).contains(&cp) {
            arabic += 1;
        } else if ch.is_alphabetic() && !ch.is_ascii() {
            accented_latin += 1;
        }
    }
    if hangul >= 2 {
        LanguageTag::Korean
    } else if cjk >= 2 {
        LanguageTag::Japanese
    } else if arabic >= 2 {
        LanguageTag::Arabic
    } else if accented_latin >= 2 && fallback == LanguageTag::English {
        LanguageTag::Mixed
    } else {
        fallback
    }
}
