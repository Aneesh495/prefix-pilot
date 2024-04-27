use crate::buffer::IncrementalBuffer;
use crate::grapheme::is_word_grapheme;
use pp_types::{InputMode, Result};
use unicode_segmentation::UnicodeSegmentation;

/// Higher-level grapheme-safe editor navigation and manipulation primitives
/// (word jumps, word deletions, grapheme transposition, and line-ending normalization).
pub struct GraphemeEditOps;

impl GraphemeEditOps {
    /// Finds the grapheme index of the start of the word immediately left of cursor.
    pub fn word_left_boundary(buf: &mut IncrementalBuffer, mode: InputMode) -> usize {
        let cur = buf.cursor_grapheme();
        if cur == 0 {
            return 0;
        }
        let text = buf.text().to_string();
        let clusters: Vec<&str> = text.graphemes(true).collect();
        let mut idx = cur.min(clusters.len());
        // Skip whitespace/punctuation first
        while idx > 0 && !is_word_grapheme(clusters[idx - 1], mode) {
            idx -= 1;
        }
        // Skip word graphemes
        while idx > 0 && is_word_grapheme(clusters[idx - 1], mode) {
            idx -= 1;
        }
        idx
    }

    /// Finds the grapheme index of the end of the word immediately right of cursor.
    pub fn word_right_boundary(buf: &mut IncrementalBuffer, mode: InputMode) -> usize {
        let cur = buf.cursor_grapheme();
        let text = buf.text().to_string();
        let clusters: Vec<&str> = text.graphemes(true).collect();
        let mut idx = cur.min(clusters.len());
        while idx < clusters.len() && !is_word_grapheme(clusters[idx], mode) {
            idx += 1;
        }
        while idx < clusters.len() && is_word_grapheme(clusters[idx], mode) {
            idx += 1;
        }
        idx
    }

    pub fn delete_word_left(buf: &mut IncrementalBuffer, mode: InputMode) -> Result<usize> {
        let cur = buf.cursor_grapheme();
        let target = Self::word_left_boundary(buf, mode);
        let count = cur.saturating_sub(target);
        if count > 0 {
            buf.delete(count, 0)?;
        }
        Ok(count)
    }

    pub fn delete_word_right(buf: &mut IncrementalBuffer, mode: InputMode) -> Result<usize> {
        let cur = buf.cursor_grapheme();
        let target = Self::word_right_boundary(buf, mode);
        let count = target.saturating_sub(cur);
        if count > 0 {
            buf.delete(0, count)?;
        }
        Ok(count)
    }

    /// Transposes the two complete grapheme clusters immediately preceding the
    /// cursor (preserving combining marks and ZWJ sequences intact).
    pub fn transpose_two_graphemes_left(buf: &mut IncrementalBuffer) -> Result<bool> {
        let cur = buf.cursor_grapheme();
        if cur < 2 {
            return Ok(false);
        }
        let text = buf.text().to_string();
        let clusters: Vec<&str> = text.graphemes(true).collect();
        let g1 = clusters[cur - 2];
        let g2 = clusters[cur - 1];
        let swapped = format!("{}{}", g2, g1);
        buf.replace_grapheme_span(cur - 2, cur, &swapped)?;
        Ok(true)
    }

    pub fn normalize_crlf_to_lf(input: &str) -> String {
        input.replace("\r\n", "\n")
    }
}
