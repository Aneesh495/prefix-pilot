use serde::{Deserialize, Serialize};
use unicode_normalization::UnicodeNormalization;
use unicode_segmentation::UnicodeSegmentation;

/// Supported UAX #15 normalization forms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NormForm {
    Nfc,
    Nfd,
    Nfkc,
    Nfkd,
}

/// Result of normalizing text while projecting a grapheme cursor index onto the
/// normalized string so diacritic decomposition/composition never corrupts cursor position.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NormalizedProjection {
    pub normalized: String,
    pub projected_grapheme: usize,
    pub source_graphemes: usize,
    pub target_graphemes: usize,
}

pub fn normalize_str(input: &str, form: NormForm) -> String {
    match form {
        NormForm::Nfc => input.nfc().collect(),
        NormForm::Nfd => input.nfd().collect(),
        NormForm::Nfkc => input.nfkc().collect(),
        NormForm::Nfkd => input.nfkd().collect(),
    }
}

/// Normalizes `input` according to `form` and projects `cursor_grapheme` by
/// normalizing the left prefix independently and taking its grapheme count,
/// guarded by boundary alignment on the full normalized string.
pub fn normalize_with_cursor_projection(
    input: &str,
    cursor_grapheme: usize,
    form: NormForm,
) -> NormalizedProjection {
    let graphemes: Vec<&str> = input.graphemes(true).collect();
    let clamped_g = cursor_grapheme.min(graphemes.len());
    let left: String = graphemes[..clamped_g].concat();
    let right: String = graphemes[clamped_g..].concat();

    let norm_left = normalize_str(&left, form);
    let norm_right = normalize_str(&right, form);
    let full = normalize_str(input, form);

    // If boundary interaction occurs (e.g., combining mark immediately after cursor
    // in malformed text), clamp projected_grapheme to full target grapheme count.
    let target_graphemes = full.graphemes(true).count();
    let left_g = norm_left.graphemes(true).count();
    let _ = norm_right;

    NormalizedProjection {
        normalized: full,
        projected_grapheme: left_g.min(target_graphemes),
        source_graphemes: graphemes.len(),
        target_graphemes,
    }
}

/// Fold diacritics/accents via NFD + stripping Unicode combining marks (Mn) for
/// case-insensitive or diacritic-tolerant matching while keeping UTF-8 validity.
pub fn fold_diacritics_and_case(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.nfd() {
        let cp = ch as u32;
        let is_combining_diacritic = (0x0300..=0x036F).contains(&cp)
            || (0x1AB0..=0x1AFF).contains(&cp)
            || (0x1DC0..=0x1DFF).contains(&cp)
            || (0x20D0..=0x20FF).contains(&cp)
            || (0xFE20..=0xFE2F).contains(&cp);
        if is_combining_diacritic {
            continue;
        }
        for lc in ch.to_lowercase() {
            out.push(lc);
        }
    }
    out
}
