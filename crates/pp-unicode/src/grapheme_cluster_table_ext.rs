use serde::{Deserialize, Serialize};
use unicode_segmentation::UnicodeSegmentation;

/// Terminal display width classification for a Unicode grapheme cluster.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClusterWidthClass {
    ZeroWidth,
    Narrow,
    Wide,
}

/// Maps logical grapheme indices to rendered monospace terminal column positions
/// accurately accounting for East Asian Wide characters, Emoji presentation, and zero-width marks.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TerminalWidthProjector {
    pub grapheme_to_col: Vec<usize>,
    pub total_columns: usize,
}

impl TerminalWidthProjector {
    pub fn build(text: &str) -> Self {
        let mut grapheme_to_col = Vec::new();
        let mut col = 0usize;
        for g in text.graphemes(true) {
            grapheme_to_col.push(col);
            col += grapheme_display_width(g);
        }
        grapheme_to_col.push(col);
        Self {
            grapheme_to_col,
            total_columns: col,
        }
    }

    pub fn column_at_grapheme(&self, g_idx: usize) -> usize {
        let clamped = g_idx.min(self.grapheme_to_col.len().saturating_sub(1));
        self.grapheme_to_col[clamped]
    }
}

pub fn grapheme_display_width(grapheme: &str) -> usize {
    if grapheme.is_empty() {
        return 0;
    }
    if grapheme == "\r\n" {
        return 0;
    }
    // ZWJ / emoji sequences occupy 2 monospace cells
    if grapheme.contains('\u{200D}') || grapheme.chars().any(is_emoji_presentation_base) {
        return 2;
    }
    let mut best = 0usize;
    for ch in grapheme.chars() {
        match classify_char_width(ch) {
            ClusterWidthClass::ZeroWidth => {}
            ClusterWidthClass::Narrow => best = best.max(1),
            ClusterWidthClass::Wide => best = best.max(2),
        }
    }
    best
}

pub fn classify_char_width(ch: char) -> ClusterWidthClass {
    let cp = ch as u32;
    if ch.is_control()
        || cp == 0x200B
        || cp == 0x200C
        || cp == 0x200D
        || cp == 0xFEFF
        || matches!(
            cp,
            0x0300..=0x036F
                | 0x0591..=0x05BD
                | 0x064B..=0x065F
                | 0xFE00..=0xFE0F
                | 0xE0100..=0xE01EF
        )
    {
        return ClusterWidthClass::ZeroWidth;
    }
    if is_east_asian_wide(cp) || is_emoji_presentation_base(ch) {
        return ClusterWidthClass::Wide;
    }
    ClusterWidthClass::Narrow
}

fn is_emoji_presentation_base(ch: char) -> bool {
    let cp = ch as u32;
    matches!(
        cp,
        0x1F1E6..=0x1F1FF
            | 0x1F300..=0x1F5FF
            | 0x1F600..=0x1F64F
            | 0x1F680..=0x1F6FF
            | 0x1F900..=0x1F9FF
            | 0x1FA70..=0x1FAFF
    )
}

fn is_east_asian_wide(cp: u32) -> bool {
    matches!(
        cp,
        0x1100..=0x115F
            | 0x2E80..=0x303E
            | 0x3041..=0x33FF
            | 0x3400..=0x4DBF
            | 0x4E00..=0x9FFF
            | 0xAC00..=0xD7A3
            | 0xF900..=0xFAFF
            | 0xFE10..=0xFE6F
            | 0xFF01..=0xFF60
            | 0xFFE0..=0xFFE6
            | 0x20000..=0x2FFFD
    )
}
