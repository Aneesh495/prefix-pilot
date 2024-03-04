use pp_types::InputMode;
use serde::{Deserialize, Serialize};
use unicode_segmentation::UnicodeSegmentation;

/// Fine-grained token span produced by UAX #29 word/sentence segmentation
/// augmented with code-identifier (`camelCase` / `snake_case`) splitting.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WordSpan {
    pub text: String,
    pub start_byte: usize,
    pub end_byte: usize,
    pub is_word_like: bool,
    pub subtokens: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SentenceSpan {
    pub text: String,
    pub start_byte: usize,
    pub end_byte: usize,
}

/// Segments `text` using UAX #29 word boundaries and decomposes code identifiers
/// when `mode` is `InputMode::Code` or `InputMode::Technical`.
pub fn segment_words_with_subtokens(text: &str, mode: InputMode) -> Vec<WordSpan> {
    let mut spans = Vec::new();
    for (start_byte, word) in text.split_word_bound_indices() {
        let end_byte = start_byte + word.len();
        let is_word_like = word.chars().any(|c| c.is_alphanumeric() || c == '_');
        let subtokens = if is_word_like && matches!(mode, InputMode::Code | InputMode::Technical) {
            split_identifier_subtokens(word)
        } else if is_word_like {
            vec![word.to_string()]
        } else {
            Vec::new()
        };
        spans.push(WordSpan {
            text: word.to_string(),
            start_byte,
            end_byte,
            is_word_like,
            subtokens,
        });
    }
    spans
}

/// Splits `camelCase`, `PascalCase`, `snake_case`, and `kebab-case` tokens
/// into subtokens for code identifier completion and suffix matching.
pub fn split_identifier_subtokens(ident: &str) -> Vec<String> {
    let mut out = Vec::new();
    for part in ident.split(['_', '-', '.']) {
        if part.is_empty() {
            continue;
        }
        let mut curr = String::new();
        let chars: Vec<char> = part.chars().collect();
        for i in 0..chars.len() {
            let ch = chars[i];
            let is_boundary = if i > 0 {
                let prev = chars[i - 1];
                let next_lower = chars.get(i + 1).is_some_and(|c| c.is_lowercase());
                (prev.is_lowercase() && ch.is_uppercase())
                    || (prev.is_uppercase() && ch.is_uppercase() && next_lower)
                    || (prev.is_alphabetic() && ch.is_ascii_digit())
                    || (prev.is_ascii_digit() && ch.is_alphabetic())
            } else {
                false
            };
            if is_boundary && !curr.is_empty() {
                out.push(curr.clone());
                curr.clear();
            }
            curr.push(ch);
        }
        if !curr.is_empty() {
            out.push(curr);
        }
    }
    out
}

/// Segments sentences using UAX #29 sentence boundary rules.
pub fn segment_sentences(text: &str) -> Vec<SentenceSpan> {
    text.split_sentence_bound_indices()
        .map(|(start_byte, s)| SentenceSpan {
            text: s.to_string(),
            start_byte,
            end_byte: start_byte + s.len(),
        })
        .collect()
}

/// Returns `(prev_sentence, current_sentence_prefix)` immediately preceding `cursor_byte`.
pub fn sentence_context_around(text: &str, cursor_byte: usize) -> (Option<String>, String) {
    let safe = cursor_byte.min(text.len());
    let prefix = &text[..safe];
    let sentences = segment_sentences(prefix);
    if sentences.is_empty() {
        return (None, String::new());
    }
    let current = sentences.last().map(|s| s.text.clone()).unwrap_or_default();
    let prev = if sentences.len() >= 2 {
        Some(sentences[sentences.len() - 2].text.trim().to_string())
    } else {
        None
    };
    (prev, current)
}
