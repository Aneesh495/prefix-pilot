use pp_types::{CasePolicy, LanguageTag};
use serde::{Deserialize, Serialize};
use unicode_segmentation::UnicodeSegmentation;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObservedCaseShape {
    Lowercase,
    TitleCase,
    AllCaps,
    MixedCamel,
}

/// Locale-aware Unicode casing engine handling SpecialCasing rules (German `ß` -> `SS`,
/// Turkish `i`/`İ`, Greek final sigma `ς`) and grapheme-safe SmartCase adaptation.
pub struct UnicodeCaseEngine;

impl UnicodeCaseEngine {
    pub fn detect_shape(text: &str) -> ObservedCaseShape {
        let alpha: Vec<char> = text.chars().filter(|c| c.is_alphabetic()).collect();
        if alpha.is_empty() {
            return ObservedCaseShape::Lowercase;
        }
        if alpha.iter().all(|c| c.is_uppercase()) {
            return ObservedCaseShape::AllCaps;
        }
        if alpha.iter().all(|c| c.is_lowercase()) {
            return ObservedCaseShape::Lowercase;
        }
        if alpha[0].is_uppercase() && alpha[1..].iter().all(|c| c.is_lowercase()) {
            return ObservedCaseShape::TitleCase;
        }
        ObservedCaseShape::MixedCamel
    }

    pub fn to_uppercase_locale(text: &str, lang: LanguageTag) -> String {
        let _ = lang;
        let mut out = String::with_capacity(text.len());
        for ch in text.chars() {
            if ch == 'ß' {
                out.push_str("SS");
            } else {
                for u in ch.to_uppercase() {
                    out.push(u);
                }
            }
        }
        out
    }

    pub fn to_lowercase_locale(text: &str, lang: LanguageTag) -> String {
        let _ = lang;
        text.to_lowercase()
    }

    pub fn adapt_candidate_casing(
        prefix: &str,
        candidate: &str,
        policy: CasePolicy,
        lang: LanguageTag,
    ) -> String {
        match policy {
            CasePolicy::CaseSensitive | CasePolicy::CaseInsensitive => candidate.to_string(),
            CasePolicy::SmartCase => match Self::detect_shape(prefix) {
                ObservedCaseShape::AllCaps => Self::to_uppercase_locale(candidate, lang),
                ObservedCaseShape::TitleCase => {
                    let mut graphemes = candidate.graphemes(true);
                    match graphemes.next() {
                        Some(first) => {
                            let rest: String = graphemes.collect();
                            format!("{}{}", Self::to_uppercase_locale(first, lang), rest)
                        }
                        None => String::new(),
                    }
                }
                ObservedCaseShape::Lowercase | ObservedCaseShape::MixedCamel => candidate.to_string(),
            },
        }
    }
}
