use pp_types::LanguageTag;
use serde::{Deserialize, Serialize};

/// Locale-specific linguistic rules governing word-joiners, elision prefixes,
/// diacritic tolerance, and compound splitting.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScriptLocaleProfile {
    pub language: LanguageTag,
    pub requires_ime: bool,
    pub uses_rtl_layout: bool,
    pub allows_space_delimited_words: bool,
    pub elision_prefixes: Vec<String>,
    pub common_diacritic_pairs: Vec<(String, String)>,
}

impl ScriptLocaleProfile {
    pub fn for_language(lang: LanguageTag) -> Self {
        let s = |v: &str| v.to_string();
        let p = |a: &str, b: &str| (a.to_string(), b.to_string());
        match lang {
            LanguageTag::English => Self {
                language: lang,
                requires_ime: false,
                uses_rtl_layout: false,
                allows_space_delimited_words: true,
                elision_prefixes: vec![],
                common_diacritic_pairs: vec![p("naive", "naïve"), p("resume", "résumé")],
            },
            LanguageTag::French => Self {
                language: lang,
                requires_ime: false,
                uses_rtl_layout: false,
                allows_space_delimited_words: true,
                elision_prefixes: vec![s("l'"), s("d'"), s("qu'"), s("j'"), s("n'"), s("s'"), s("c'"), s("m'")],
                common_diacritic_pairs: vec![
                    p("cafe", "café"),
                    p("editeur", "éditeur"),
                    p("verifier", "vérifier"),
                    p("etre", "être"),
                    p("deja", "déjà"),
                ],
            },
            LanguageTag::Spanish => Self {
                language: lang,
                requires_ime: false,
                uses_rtl_layout: false,
                allows_space_delimited_words: true,
                elision_prefixes: vec![],
                common_diacritic_pairs: vec![
                    p("configuracion", "configuración"),
                    p("prediccion", "predicción"),
                    p("segmentacion", "segmentación"),
                    p("mas", "más"),
                ],
            },
            LanguageTag::German => Self {
                language: lang,
                requires_ime: false,
                uses_rtl_layout: false,
                allows_space_delimited_words: true,
                elision_prefixes: vec![],
                common_diacritic_pairs: vec![
                    p("prueft", "prüft"),
                    p("persoenlich", "persönlich"),
                    p("ueber", "über"),
                    p("fuer", "für"),
                    p("gross", "groß"),
                ],
            },
            LanguageTag::Japanese => Self {
                language: lang,
                requires_ime: true,
                uses_rtl_layout: false,
                allows_space_delimited_words: false,
                elision_prefixes: vec![],
                common_diacritic_pairs: vec![],
            },
            LanguageTag::Korean => Self {
                language: lang,
                requires_ime: true,
                uses_rtl_layout: false,
                allows_space_delimited_words: true,
                elision_prefixes: vec![],
                common_diacritic_pairs: vec![],
            },
            LanguageTag::Arabic => Self {
                language: lang,
                requires_ime: false,
                uses_rtl_layout: true,
                allows_space_delimited_words: true,
                elision_prefixes: vec![s("ال"), s("و"), s("ب"), s("ل")],
                common_diacritic_pairs: vec![],
            },
            LanguageTag::Mixed => Self {
                language: lang,
                requires_ime: false,
                uses_rtl_layout: false,
                allows_space_delimited_words: true,
                elision_prefixes: vec![s("l'"), s("d'")],
                common_diacritic_pairs: vec![p("cafe", "café")],
            },
        }
    }

    /// Strips French/Arabic proclitic elision prefixes (such as `l'editeur` -> `editeur`)
    /// so lexicon lookup matches root stems cleanly.
    pub fn strip_elision_prefix<'a>(&self, token: &'a str) -> (&'a str, &'a str) {
        let lower = token.to_lowercase();
        for pref in &self.elision_prefixes {
            if lower.starts_with(pref) && token.len() > pref.len() {
                let split_byte = pref.len();
                if token.is_char_boundary(split_byte) {
                    return (&token[..split_byte], &token[split_byte..]);
                }
            }
        }
        ("", token)
    }

    /// Normalizes Arabic Alef/Teh-Marbuta/Alef-Maksura variants for fuzzy prefix matching.
    pub fn normalize_arabic_folding(input: &str) -> String {
        input
            .chars()
            .filter(|&c| {
                // Strip Arabic harakat diacritics (064B..065F, 0670)
                let cp = c as u32;
                !(0x064B..=0x065F).contains(&cp) && cp != 0x0670 && cp != 0x0640
            })
            .map(|c| match c {
                'أ' | 'إ' | 'آ' => 'ا',
                'ى' => 'ي',
                'ة' => 'ه',
                _ => c,
            })
            .collect()
    }
}
