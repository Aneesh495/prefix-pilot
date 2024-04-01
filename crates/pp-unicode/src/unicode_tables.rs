use serde::{Deserialize, Serialize};

/// UAX #29 Grapheme_Cluster_Break property categories.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GcbProperty {
    Cr,
    Lf,
    Control,
    Extend,
    Zwj,
    RegionalIndicator,
    Prepend,
    SpacingMark,
    HangulL,
    HangulV,
    HangulT,
    HangulLv,
    HangulLvt,
    ExtendedPictographic,
    Other,
}

/// Classifies a Unicode scalar value into its UAX #29 Grapheme_Cluster_Break property.
pub fn gcb_property(ch: char) -> GcbProperty {
    let cp = ch as u32;
    if ch == '\r' {
        return GcbProperty::Cr;
    }
    if ch == '\n' {
        return GcbProperty::Lf;
    }
    if cp == 0x200D {
        return GcbProperty::Zwj;
    }
    if (0x1F1E6..=0x1F1FF).contains(&cp) {
        return GcbProperty::RegionalIndicator;
    }
    if ch.is_control() || matches!(cp, 0x00AD | 0x0600..=0x0605 | 0x06DD | 0x070F | 0x200B | 0x200E | 0x200F | 0x2028..=0x202E | 0x2060..=0x206F | 0xFEFF) {
        return GcbProperty::Control;
    }
    // Hangul Jamo & Precomposed syllables
    if (0x1100..=0x115F).contains(&cp) || (0xA960..=0xA97C).contains(&cp) {
        return GcbProperty::HangulL;
    }
    if (0x1160..=0x11A7).contains(&cp) || (0xD7B0..=0xD7C6).contains(&cp) {
        return GcbProperty::HangulV;
    }
    if (0x11A8..=0x11FF).contains(&cp) || (0xD7CB..=0xD7FB).contains(&cp) {
        return GcbProperty::HangulT;
    }
    if (0xAC00..=0xD7A3).contains(&cp) {
        let s_index = cp - 0xAC00;
        return if s_index % 28 == 0 {
            GcbProperty::HangulLv
        } else {
            GcbProperty::HangulLvt
        };
    }
    // Common Combining Diacritics, Variation Selectors, Emoji Modifiers, Kana Voicing Marks
    if (0x0300..=0x036F).contains(&cp)
        || (0x0483..=0x0489).contains(&cp)
        || (0x0591..=0x05BD).contains(&cp)
        || (0x064B..=0x065F).contains(&cp)
        || (0x0670..=0x0670).contains(&cp)
        || (0x1AB0..=0x1AFF).contains(&cp)
        || (0x1DC0..=0x1DFF).contains(&cp)
        || (0x20D0..=0x20FF).contains(&cp)
        || (0x3099..=0x309A).contains(&cp)
        || (0xFE00..=0xFE0F).contains(&cp)
        || (0xFE20..=0xFE2F).contains(&cp)
        || (0x1F3FB..=0x1F3FF).contains(&cp)
        || (0xE0100..=0xE01EF).contains(&cp)
    {
        return GcbProperty::Extend;
    }
    // SpacingMarks (indic/devanagari/etc. common ranges)
    if matches!(
        cp,
        0x0903 | 0x093B | 0x093E..=0x0940 | 0x0949..=0x094C | 0x094E..=0x094F
    ) {
        return GcbProperty::SpacingMark;
    }
    // Prepend ranges
    if matches!(cp, 0x0600..=0x0605 | 0x06DD | 0x070F | 0x0890..=0x0891 | 0x08E2 | 0x110BD | 0x110CD) {
        return GcbProperty::Prepend;
    }
    // Extended Pictographic
    if (0x1F300..=0x1FAFF).contains(&cp)
        || (0x2600..=0x27BF).contains(&cp)
        || (0x231A..=0x231B).contains(&cp)
        || (0x23E9..=0x23F3).contains(&cp)
        || (0x23F8..=0x23FA).contains(&cp)
        || (0x25AA..=0x25FE).contains(&cp)
        || matches!(cp, 0x00A9 | 0x00AE | 0x203C | 0x2049 | 0x2122 | 0x2139 | 0x2B50 | 0x2B55)
    {
        return GcbProperty::ExtendedPictographic;
    }
    GcbProperty::Other
}

/// First-party UAX #29 extended grapheme cluster state machine implemented from scratch.
/// Used for structural property inspection and cross-verification against `unicode-segmentation`.
pub fn segment_uax29_clusters(text: &str) -> Vec<&str> {
    if text.is_empty() {
        return Vec::new();
    }
    let indices: Vec<(usize, char, GcbProperty)> = text
        .char_indices()
        .map(|(b, c)| (b, c, gcb_property(c)))
        .collect();
    let n = indices.len();
    let mut out = Vec::new();
    let mut start_char_idx = 0usize;

    while start_char_idx < n {
        let mut end_char_idx = start_char_idx + 1;
        let mut ri_run = usize::from(indices[start_char_idx].2 == GcbProperty::RegionalIndicator);
        let mut in_ext_pict_zwj_chain =
            indices[start_char_idx].2 == GcbProperty::ExtendedPictographic;

        while end_char_idx < n {
            let prev = indices[end_char_idx - 1].2;
            let curr = indices[end_char_idx].2;

            // GB3: CR x LF
            if prev == GcbProperty::Cr && curr == GcbProperty::Lf {
                end_char_idx += 1;
                continue;
            }
            // GB4 & GB5: Control / CR / LF always break
            if matches!(prev, GcbProperty::Control | GcbProperty::Cr | GcbProperty::Lf)
                || matches!(curr, GcbProperty::Control | GcbProperty::Cr | GcbProperty::Lf)
            {
                break;
            }
            // GB6..GB8: Hangul syllable sequences
            if (prev == GcbProperty::HangulL
                && matches!(
                    curr,
                    GcbProperty::HangulL | GcbProperty::HangulV | GcbProperty::HangulLv | GcbProperty::HangulLvt
                ))
                || (matches!(prev, GcbProperty::HangulLv | GcbProperty::HangulV)
                    && matches!(curr, GcbProperty::HangulV | GcbProperty::HangulT))
                || (matches!(prev, GcbProperty::HangulLvt | GcbProperty::HangulT)
                    && curr == GcbProperty::HangulT)
            {
                end_char_idx += 1;
                continue;
            }
            // GB9 / GB9a: x (Extend | ZWJ | SpacingMark)
            if matches!(curr, GcbProperty::Extend | GcbProperty::Zwj | GcbProperty::SpacingMark) {
                if curr == GcbProperty::Extend && in_ext_pict_zwj_chain {
                    // Preserve Extended_Pictographic Extend* ZWJ chain
                } else if curr != GcbProperty::Zwj {
                    in_ext_pict_zwj_chain = false;
                }
                end_char_idx += 1;
                continue;
            }
            // GB9b: Prepend x
            if prev == GcbProperty::Prepend {
                end_char_idx += 1;
                continue;
            }
            // GB11: Extended_Pictographic Extend* ZWJ x Extended_Pictographic
            if prev == GcbProperty::Zwj && curr == GcbProperty::ExtendedPictographic && in_ext_pict_zwj_chain {
                end_char_idx += 1;
                continue;
            }
            // GB12 & GB13: Pair Regional Indicators
            if prev == GcbProperty::RegionalIndicator
                && curr == GcbProperty::RegionalIndicator
                && ri_run % 2 == 1
            {
                ri_run += 1;
                end_char_idx += 1;
                continue;
            }
            break;
        }

        let b_start = indices[start_char_idx].0;
        let b_end = if end_char_idx < n {
            indices[end_char_idx].0
        } else {
            text.len()
        };
        out.push(&text[b_start..b_end]);
        start_char_idx = end_char_idx;
    }

    out
}

/// Checks whether a string contains any non-NFC decomposed sequences or
/// multi-scalar grapheme clusters requiring special cursor care.
pub fn count_complex_clusters(text: &str) -> usize {
    segment_uax29_clusters(text)
        .into_iter()
        .filter(|c| c.chars().count() > 1)
        .count()
}
