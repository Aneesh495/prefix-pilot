use pp_types::LanguageTag;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Breakdown of Unicode writing scripts detected in a context window.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScriptDistribution {
    pub total_alpha_chars: usize,
    pub script_ratios: BTreeMap<String, f64>,
    pub detected_language: LanguageTag,
    pub is_mixed_script: bool,
    pub confidence: f64,
}

/// Fast multi-script + diacritic + European stopword Bayes language classifier
/// used when user cursor switches seamlessly across multilingual snippets.
pub struct MultiScriptDetector;

impl MultiScriptDetector {
    pub fn classify(text: &str) -> ScriptDistribution {
        let mut counts: BTreeMap<&'static str, usize> = BTreeMap::new();
        let mut total = 0usize;

        for ch in text.chars() {
            if !ch.is_alphabetic() {
                continue;
            }
            total += 1;
            let s = classify_script(ch);
            *counts.entry(s).or_insert(0) += 1;
        }

        let mut ratios = BTreeMap::new();
        let mut active_scripts = 0usize;
        for (name, &c) in &counts {
            let r = c as f64 / total.max(1) as f64;
            ratios.insert((*name).to_string(), r);
            if r > 0.12 {
                active_scripts += 1;
            }
        }

        let is_mixed_script = active_scripts >= 2;
        if total == 0 {
            return ScriptDistribution {
                total_alpha_chars: 0,
                script_ratios: ratios,
                detected_language: LanguageTag::English,
                is_mixed_script: false,
                confidence: 0.25,
            };
        }

        let ja_share = ratios.get("hiragana_katakana").copied().unwrap_or(0.0)
            + ratios.get("cjk").copied().unwrap_or(0.0);
        let ko_share = ratios.get("hangul").copied().unwrap_or(0.0);
        let ar_share = ratios.get("arabic").copied().unwrap_or(0.0);
        let lat_share = ratios.get("latin").copied().unwrap_or(0.0);

        let (lang, conf) = if is_mixed_script && ja_share < 0.7 && ko_share < 0.7 && ar_share < 0.7 {
            (LanguageTag::Mixed, 0.78)
        } else if ja_share >= 0.35 && ko_share < 0.1 {
            (LanguageTag::Japanese, ja_share.clamp(0.5, 0.99))
        } else if ko_share >= 0.35 {
            (LanguageTag::Korean, ko_share.clamp(0.5, 0.99))
        } else if ar_share >= 0.35 {
            (LanguageTag::Arabic, ar_share.clamp(0.5, 0.99))
        } else if lat_share > 0.3 {
            classify_latin_language(text)
        } else {
            (LanguageTag::Mixed, 0.55)
        };

        ScriptDistribution {
            total_alpha_chars: total,
            script_ratios: ratios,
            detected_language: lang,
            is_mixed_script,
            confidence: conf,
        }
    }
}

fn classify_script(ch: char) -> &'static str {
    let cp = ch as u32;
    if matches!(cp, 0x3040..=0x30FF) {
        "hiragana_katakana"
    } else if matches!(cp, 0x4E00..=0x9FFF | 0x3400..=0x4DBF) {
        "cjk"
    } else if matches!(cp, 0xAC00..=0xD7AF | 0x1100..=0x11FF) {
        "hangul"
    } else if matches!(cp, 0x0600..=0x06FF | 0x0750..=0x077F) {
        "arabic"
    } else {
        "latin"
    }
}

fn classify_latin_language(text: &str) -> (LanguageTag, f64) {
    let lower = text.to_lowercase();
    let mut scores = [
        (LanguageTag::English, 0.5_f64),
        (LanguageTag::Spanish, 0.0_f64),
        (LanguageTag::French, 0.0_f64),
        (LanguageTag::German, 0.0_f64),
    ];

    for ch in lower.chars() {
        match ch {
            'ñ' | 'á' | 'í' | 'ó' | 'ú' | '¿' | '¡' => scores[1].1 += 2.0,
            'ç' | 'è' | 'ê' | 'à' | 'ù' | 'ô' | 'î' => scores[2].1 += 2.0,
            'ß' | 'ä' | 'ö' | 'ü' => scores[3].1 += 2.2,
            _ => {}
        }
    }

    let words: Vec<&str> = lower.split(|c: char| !c.is_alphabetic()).collect();
    for w in words {
        match w {
            "the" | "and" | "with" | "for" | "this" | "from" => scores[0].1 += 1.0,
            "el" | "la" | "los" | "las" | "para" | "con" | "una" => scores[1].1 += 1.2,
            "le" | "les" | "des" | "pour" | "avec" | "dans" | "une" => scores[2].1 += 1.2,
            "der" | "die" | "das" | "und" | "mit" | "für" | "ein" => scores[3].1 += 1.2,
            _ => {}
        }
    }

    scores.sort_by(|a, b| b.1.total_cmp(&a.1));
    let total: f64 = scores.iter().map(|s| s.1).sum::<f64>().max(1e-6);
    (scores[0].0, (scores[0].1 / total).clamp(0.4, 0.98))
}
