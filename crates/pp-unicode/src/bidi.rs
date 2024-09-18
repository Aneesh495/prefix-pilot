use serde::{Deserialize, Serialize};
use unicode_segmentation::UnicodeSegmentation;

/// Bidirectional character category following UAX #9 directional classes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BidiClass {
    StrongLtr,
    StrongRtl,
    WeakNumber,
    Neutral,
    Whitespace,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BaseDirection {
    Ltr,
    Rtl,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BidiRun {
    pub start_byte: usize,
    pub end_byte: usize,
    pub start_grapheme: usize,
    pub end_grapheme: usize,
    pub direction: BaseDirection,
    pub level: u8,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BidiLineLayout {
    pub base_direction: BaseDirection,
    pub runs: Vec<BidiRun>,
    pub has_mixed_scripts: bool,
}

pub fn classify_char_bidi(ch: char) -> BidiClass {
    let cp = ch as u32;
    if ch.is_whitespace() {
        return BidiClass::Whitespace;
    }
    if ch.is_ascii_digit() || (0x0660..=0x0669).contains(&cp) || (0x06F0..=0x06F9).contains(&cp) {
        return BidiClass::WeakNumber;
    }
    // Hebrew, Arabic, Syriac, Thaana, NKo, Arabic Presentation Forms, plus explicit RLM/RLE/RLO/RLI
    if (0x0590..=0x05FF).contains(&cp)
        || (0x0600..=0x06FF).contains(&cp)
        || (0x0750..=0x077F).contains(&cp)
        || (0x08A0..=0x08FF).contains(&cp)
        || (0xFB50..=0xFDFF).contains(&cp)
        || (0xFE70..=0xFEFF).contains(&cp)
        || matches!(cp, 0x200F | 0x202B | 0x202E | 0x2067)
    {
        return BidiClass::StrongRtl;
    }
    if ch.is_alphabetic() {
        return BidiClass::StrongLtr;
    }
    BidiClass::Neutral
}

pub fn classify_grapheme_bidi(cluster: &str) -> BidiClass {
    for ch in cluster.chars() {
        let cls = classify_char_bidi(ch);
        if matches!(cls, BidiClass::StrongLtr | BidiClass::StrongRtl) {
            return cls;
        }
    }
    cluster
        .chars()
        .next()
        .map(classify_char_bidi)
        .unwrap_or(BidiClass::Neutral)
}

/// Resolves paragraph base direction (first-strong heuristic per UAX #9 P2/P3)
/// and segments a line into contiguous directional runs for safe visual/logical
/// caret navigation in mixed LTR/RTL buffers.
pub fn analyze_bidi_line(line: &str) -> BidiLineLayout {
    let mut base_direction = BaseDirection::Ltr;
    for g in line.graphemes(true) {
        match classify_grapheme_bidi(g) {
            BidiClass::StrongRtl => {
                base_direction = BaseDirection::Rtl;
                break;
            }
            BidiClass::StrongLtr => {
                base_direction = BaseDirection::Ltr;
                break;
            }
            _ => {}
        }
    }

    let base_level = match base_direction {
        BaseDirection::Ltr => 0u8,
        BaseDirection::Rtl => 1u8,
    };

    let mut runs: Vec<BidiRun> = Vec::new();
    let mut saw_ltr = false;
    let mut saw_rtl = false;

    for (g_idx, (b_start, cluster)) in line.grapheme_indices(true).enumerate() {
        let b_end = b_start + cluster.len();
        let cls = classify_grapheme_bidi(cluster);
        let (dir, level) = match cls {
            BidiClass::StrongLtr => {
                saw_ltr = true;
                let lvl = if base_direction == BaseDirection::Rtl { 2 } else { 0 };
                (BaseDirection::Ltr, lvl)
            }
            BidiClass::StrongRtl => {
                saw_rtl = true;
                (BaseDirection::Rtl, 1)
            }
            BidiClass::WeakNumber => {
                let lvl = if base_direction == BaseDirection::Rtl { 2 } else { 0 };
                (BaseDirection::Ltr, lvl)
            }
            BidiClass::Neutral | BidiClass::Whitespace => {
                if let Some(prev) = runs.last() {
                    (prev.direction, prev.level)
                } else {
                    (base_direction, base_level)
                }
            }
        };

        if let Some(last) = runs.last_mut() {
            if last.direction == dir && last.level == level {
                last.end_byte = b_end;
                last.end_grapheme = g_idx + 1;
                continue;
            }
        }
        runs.push(BidiRun {
            start_byte: b_start,
            end_byte: b_end,
            start_grapheme: g_idx,
            end_grapheme: g_idx + 1,
            direction: dir,
            level,
        });
    }

    BidiLineLayout {
        base_direction,
        runs,
        has_mixed_scripts: saw_ltr && saw_rtl,
    }
}

/// Maps a logical grapheme index within `line` to its visual display column
/// (0-indexed) using UAX #9 run reordering.
pub fn logical_to_visual_grapheme(line: &str, logical_g: usize) -> usize {
    let layout = analyze_bidi_line(line);
    if layout.runs.is_empty() {
        return 0;
    }
    let mut visual_order: Vec<&BidiRun> = layout.runs.iter().collect();
    if layout.base_direction == BaseDirection::Rtl {
        visual_order.reverse();
    }
    let mut visual_col = 0usize;
    for run in visual_order {
        let run_len = run.end_grapheme - run.start_grapheme;
        if logical_g >= run.start_grapheme && logical_g < run.end_grapheme {
            let offset_in_run = logical_g - run.start_grapheme;
            return if run.direction == BaseDirection::Rtl {
                visual_col + (run_len - 1 - offset_in_run)
            } else {
                visual_col + offset_in_run
            };
        }
        visual_col += run_len;
    }
    visual_col
}

/// Determines whether inline ghost text should render to the visual left (RTL)
/// or visual right (LTR) of the caret at `cursor_byte`.
pub fn caret_inline_direction(line: &str, cursor_byte: usize) -> BaseDirection {
    let layout = analyze_bidi_line(line);
    for run in &layout.runs {
        if cursor_byte >= run.start_byte && cursor_byte <= run.end_byte {
            return run.direction;
        }
    }
    layout.base_direction
}
