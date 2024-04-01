use pp_types::LanguageTag;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InflectionCandidate {
    pub surface: String,
    pub stem: String,
    pub rule_tag: String,
}

/// Lightweight multilingual morphological stemmer and inflection expander for
/// English, French, Spanish, and German suffixes to improve completion recall
/// on unseen inflected forms.
pub struct MorphologyExpander;

impl MorphologyExpander {
    pub fn stem(word: &str, lang: LanguageTag) -> String {
        let lower = word.to_lowercase();
        if lower.chars().count() < 5 {
            return lower;
        }
        let suffixes: &[&str] = match lang {
            LanguageTag::English => &["ations", "ation", "ments", "ment", "ingly", "edly", "ing", "ies", "ied", "ers", "ed", "es", "ly", "s"],
            LanguageTag::French => &["ations", "ation", "ement", "ments", "euse", "eurs", "aient", "ions", "es", "er", "ir", "s"],
            LanguageTag::Spanish => &["aciones", "acion", "miento", "ando", "iendo", "ados", "adas", "es", "ar", "er", "ir", "s"],
            LanguageTag::German => &["ungen", "ung", "keiten", "heit", "lich", "isch", "ern", "en", "er", "es", "e", "n"],
            _ => &["s"],
        };
        for suf in suffixes {
            if lower.ends_with(suf) && lower.len() > suf.len() + 3 {
                return lower[..lower.len() - suf.len()].to_string();
            }
        }
        lower
    }

    pub fn expand_inflections(stem: &str, lang: LanguageTag) -> Vec<InflectionCandidate> {
        if stem.chars().count() < 3 {
            return Vec::new();
        }
        let rules: &[(&str, &str)] = match lang {
            LanguageTag::English => &[
                ("s", "plural_3sg"),
                ("ed", "past"),
                ("ing", "progressive"),
                ("er", "agentive"),
                ("tion", "nominal"),
            ],
            LanguageTag::French => &[
                ("s", "plural"),
                ("e", "feminine"),
                ("er", "infinitive"),
                ("tion", "nominal"),
            ],
            LanguageTag::Spanish => &[
                ("s", "plural"),
                ("es", "plural_es"),
                ("ar", "infinitive"),
                ("ando", "gerund"),
            ],
            LanguageTag::German => &[
                ("en", "plural_inf"),
                ("ung", "nominal"),
                ("lich", "adj"),
            ],
            _ => &[],
        };
        rules
            .iter()
            .map(|(suf, tag)| InflectionCandidate {
                surface: format!("{}{}", stem, suf),
                stem: stem.to_string(),
                rule_tag: (*tag).to_string(),
            })
            .collect()
    }
}
