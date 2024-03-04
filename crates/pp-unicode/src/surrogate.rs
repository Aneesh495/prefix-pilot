use crate::offsets::OffsetIndex;
use pp_types::{ErrorCode, PrefixPilotError, Result};
use serde::{Deserialize, Serialize};
use unicode_segmentation::UnicodeSegmentation;
use unicode_width::UnicodeWidthStr;

/// Line and column coordinate in grapheme and terminal display columns.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct LineColumnCoord {
    pub line: usize,
    pub column_grapheme: usize,
    pub column_display_width: usize,
    pub line_start_grapheme: usize,
}

/// Maintains newline offsets so editors can render line/column numbers and
/// validate surrogate-safe UTF-16 selections across large multi-line files.
#[derive(Debug, Clone, Default)]
pub struct LineColumnIndex {
    line_start_bytes: Vec<usize>,
    line_start_graphemes: Vec<usize>,
}

impl LineColumnIndex {
    pub fn build(text: &str, offsets: &OffsetIndex) -> Self {
        let mut line_start_bytes = vec![0usize];
        let mut line_start_graphemes = vec![0usize];
        for (g_idx, (b_idx, cluster)) in text.grapheme_indices(true).enumerate() {
            if cluster == "\n" || cluster == "\r\n" {
                line_start_bytes.push(b_idx + cluster.len());
                line_start_graphemes.push(g_idx + 1);
            }
        }
        let _ = offsets;
        Self {
            line_start_bytes,
            line_start_graphemes,
        }
    }

    pub fn line_count(&self) -> usize {
        self.line_start_bytes.len()
    }

    pub fn coord_for_grapheme(&self, text: &str, offsets: &OffsetIndex, grapheme_idx: usize) -> LineColumnCoord {
        let clamped_g = grapheme_idx.min(offsets.grapheme_len());
        let line_idx = match self.line_start_graphemes.binary_search(&clamped_g) {
            Ok(i) => i,
            Err(ins) => ins.saturating_sub(1),
        };
        let line_start_g = self.line_start_graphemes[line_idx];
        let line_start_b = self.line_start_bytes[line_idx];
        let cursor_b = offsets
            .coord_at_grapheme(clamped_g)
            .map(|c| c.byte)
            .unwrap_or(text.len());
        let slice = if line_start_b <= cursor_b && cursor_b <= text.len() {
            &text[line_start_b..cursor_b]
        } else {
            ""
        };
        LineColumnCoord {
            line: line_idx,
            column_grapheme: clamped_g.saturating_sub(line_start_g),
            column_display_width: slice.width(),
            line_start_grapheme: line_start_g,
        }
    }
}

/// Validates and repairs an external UTF-16 selection range `(start_u16, end_u16)`
/// from a browser DOM or native text view, snapping surrogate splits and
/// combining-mark splits safely onto legal UAX #29 grapheme boundaries.
pub fn sanitize_utf16_selection(
    offsets: &OffsetIndex,
    start_u16: usize,
    end_u16: usize,
) -> Result<(usize, usize)> {
    let total_u16 = offsets.utf16_len();
    if start_u16 > total_u16 + 1024 || end_u16 > total_u16 + 1024 {
        return Err(PrefixPilotError::new(
            ErrorCode::InvalidSpan,
            format!(
                "UTF-16 selection ({}, {}) far out of range (max {})",
                start_u16, end_u16, total_u16
            ),
        ));
    }
    let a = offsets.snap_utf16_floor(start_u16.min(end_u16)).grapheme;
    let b = offsets.snap_utf16_floor(start_u16.max(end_u16)).grapheme;
    Ok((a, b))
}
