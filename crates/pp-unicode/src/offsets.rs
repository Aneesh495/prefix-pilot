use pp_types::{ErrorCode, PrefixPilotError, Result};
use serde::{Deserialize, Serialize};
use unicode_segmentation::{GraphemeCursor, UnicodeSegmentation};

/// Coordinate representation for a single cursor or boundary point.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct TextCoordinate {
    pub byte: usize,
    pub utf16: usize,
    pub scalar: usize,
    pub grapheme: usize,
}

/// Dense multi-coordinate index for a UTF-8 buffer, ensuring every cursor
/// or selection boundary lands strictly on valid UAX #29 grapheme boundaries.
#[derive(Debug, Clone, Default)]
pub struct OffsetIndex {
    /// Byte offset of each grapheme boundary, length = `grapheme_count + 1`.
    grapheme_to_byte: Vec<usize>,
    /// UTF-16 code unit offset of each grapheme boundary.
    grapheme_to_utf16: Vec<usize>,
    /// Unicode scalar count at each grapheme boundary.
    grapheme_to_scalar: Vec<usize>,
}

fn shifted(value: usize, removed: usize, inserted: usize) -> Option<usize> {
    value.checked_sub(removed)?.checked_add(inserted)
}

fn shift_and_splice(
    values: &mut Vec<usize>,
    left: usize,
    right: usize,
    middle: Vec<usize>,
    removed: usize,
    inserted: usize,
) -> bool {
    // Shift retained entries in-place, then replace the affected window.
    // This avoids allocating a second copy of the entire tail for each axis.
    for value in &mut values[right + 1..] {
        let Some(next) = shifted(*value, removed, inserted) else {
            return false;
        };
        *value = next;
    }
    drop(values.splice(left + 1..right + 1, middle));
    true
}

fn full_boundary(text: &str, byte: usize) -> bool {
    byte <= text.len()
        && text.is_char_boundary(byte)
        && matches!(GraphemeCursor::new(byte, text.len(), true).is_boundary(text, 0), Ok(true))
}

impl OffsetIndex {
    pub fn build(text: &str) -> Self {
        let mut grapheme_to_byte = Vec::with_capacity(text.len() / 2 + 2);
        let mut grapheme_to_utf16 = Vec::with_capacity(text.len() / 2 + 2);
        let mut grapheme_to_scalar = Vec::with_capacity(text.len() / 2 + 2);

        grapheme_to_byte.push(0);
        grapheme_to_utf16.push(0);
        grapheme_to_scalar.push(0);

        let mut utf16_acc = 0usize;
        let mut scalar_acc = 0usize;

        for (byte_start, cluster) in text.grapheme_indices(true) {
            let byte_end = byte_start + cluster.len();
            for ch in cluster.chars() {
                utf16_acc += ch.len_utf16();
                scalar_acc += 1;
            }
            grapheme_to_byte.push(byte_end);
            grapheme_to_utf16.push(utf16_acc);
            grapheme_to_scalar.push(scalar_acc);
        }

        Self {
            grapheme_to_byte,
            grapheme_to_utf16,
            grapheme_to_scalar,
        }
    }

    pub fn grapheme_len(&self) -> usize {
        self.grapheme_to_byte.len().saturating_sub(1)
    }

    pub fn byte_len(&self) -> usize {
        *self.grapheme_to_byte.last().unwrap_or(&0)
    }

    pub fn utf16_len(&self) -> usize {
        *self.grapheme_to_utf16.last().unwrap_or(&0)
    }

    pub fn scalar_len(&self) -> usize {
        *self.grapheme_to_scalar.last().unwrap_or(&0)
    }

    pub fn coord_at_grapheme(&self, grapheme_idx: usize) -> Result<TextCoordinate> {
        let max_g = self.grapheme_len();
        if grapheme_idx > max_g {
            return Err(PrefixPilotError::new(
                ErrorCode::InvalidOffset,
                format!("grapheme index {grapheme_idx} out of bounds (max {max_g})"),
            ));
        }
        Ok(TextCoordinate {
            byte: self.grapheme_to_byte[grapheme_idx],
            utf16: self.grapheme_to_utf16[grapheme_idx],
            scalar: self.grapheme_to_scalar[grapheme_idx],
            grapheme: grapheme_idx,
        })
    }

    pub fn clamp_grapheme(&self, grapheme_idx: usize) -> TextCoordinate {
        let g = grapheme_idx.min(self.grapheme_len());
        TextCoordinate {
            byte: self.grapheme_to_byte[g],
            utf16: self.grapheme_to_utf16[g],
            scalar: self.grapheme_to_scalar[g],
            grapheme: g,
        }
    }

    /// Snaps any byte offset backward/nearest to a legal grapheme boundary.
    pub fn snap_byte_floor(&self, byte_offset: usize) -> TextCoordinate {
        let clamped = byte_offset.min(self.byte_len());
        let idx = match self.grapheme_to_byte.binary_search(&clamped) {
            Ok(i) => i,
            Err(ins) => ins.saturating_sub(1),
        };
        self.clamp_grapheme(idx)
    }

    /// Snaps any UTF-16 code-unit offset backward to a legal grapheme boundary,
    /// ensuring surrogate pairs and combining clusters are never split.
    pub fn snap_utf16_floor(&self, utf16_offset: usize) -> TextCoordinate {
        let clamped = utf16_offset.min(self.utf16_len());
        let idx = match self.grapheme_to_utf16.binary_search(&clamped) {
            Ok(i) => i,
            Err(ins) => ins.saturating_sub(1),
        };
        self.clamp_grapheme(idx)
    }

    /// Returns true if `byte_offset` falls strictly on an extended grapheme boundary.
    pub fn is_grapheme_boundary_byte(&self, byte_offset: usize) -> bool {
        self.grapheme_to_byte.binary_search(&byte_offset).is_ok()
    }

    pub fn grapheme_byte_range(&self, start_g: usize, end_g: usize) -> Result<(usize, usize)> {
        if start_g > end_g || end_g > self.grapheme_len() {
            return Err(PrefixPilotError::new(
                ErrorCode::InvalidSpan,
                format!(
                    "invalid grapheme span [{}..{}) for len {}",
                    start_g,
                    end_g,
                    self.grapheme_len()
                ),
            ));
        }
        Ok((self.grapheme_to_byte[start_g], self.grapheme_to_byte[end_g]))
    }

    pub fn grapheme_boundaries(&self) -> &[usize] {
        &self.grapheme_to_byte
    }

    /// Incrementally updates `OffsetIndex` after replacing `[start_byte..start_byte+removed_bytes]`
    /// with `inserted_bytes`, producing `new_text`. Falls back to full rebuild on small buffers
    /// and uses a safe ASCII-whitespace/newline anchor window on large buffers so UAX #29
    /// boundaries stay exact in O(edit + tail_shift) instead of re-segmenting 100k+ graphemes.
    pub fn patch_after_replace(
        &mut self,
        new_text: &str,
        start_byte: usize,
        removed_bytes: usize,
        inserted_bytes: usize,
    ) {
        if self.grapheme_len() < 4096 {
            *self = Self::build(new_text);
            return;
        }
        let (Some(old_end_byte), Some(new_end_byte)) = (
            start_byte.checked_add(removed_bytes),
            start_byte.checked_add(inserted_bytes),
        ) else {
            *self = Self::build(new_text);
            return;
        };
        // Undo can remove a byte span that now lies inside a fused grapheme
        // (e.g. CR inserted before LF). Metadata not describing a complete
        // old-grapheme replacement must take the exact whole-text path.
        if old_end_byte > self.byte_len()
            || !self.is_grapheme_boundary_byte(start_byte)
            || !self.is_grapheme_boundary_byte(old_end_byte)
            || shifted(self.byte_len(), removed_bytes, inserted_bytes) != Some(new_text.len())
            || !new_text.is_char_boundary(start_byte)
            || !new_text.is_char_boundary(new_end_byte)
        {
            *self = Self::build(new_text);
            return;
        }

        // Find a candidate ASCII whitespace/newline reset before `start_byte`; verify the full-text boundary below
        let left_g_guess = self.snap_byte_floor(start_byte).grapheme.saturating_sub(4);
        let mut left_g = left_g_guess;
        while left_g > 0 {
            let b = self.grapheme_to_byte[left_g];
            if b > 0 && b <= new_text.len() && matches!(new_text.as_bytes()[b - 1], b' ' | b'\n' | b'\t') {
                break;
            }
            left_g -= 1;
            if left_g_guess - left_g > 64 {
                // Without a proven reset anchor, use beginning of text.
                left_g = 0;
                break;
            }
        }
        let anchor_left_byte = self.grapheme_to_byte[left_g];

        // Anchor right on an ASCII whitespace/newline boundary after `old_end_byte`
        let max_g = self.grapheme_len();
        let mut right_g = self.snap_byte_floor(old_end_byte).grapheme.saturating_add(4).min(max_g);
        while right_g < max_g {
            let old_b = self.grapheme_to_byte[right_g];
            let Some(new_b) = shifted(old_b, removed_bytes, inserted_bytes) else {
                *self = Self::build(new_text);
                return;
            };
            if new_b >= new_end_byte
                && new_b <= new_text.len()
                && new_b > 0
                && matches!(new_text.as_bytes()[new_b - 1], b' ' | b'\n' | b'\t')
            {
                break;
            }
            right_g += 1;
            if right_g == max_g {
                break;
            }
        }
        let anchor_right_old_byte = self.grapheme_to_byte[right_g];
        let Some(anchor_right_new_byte) = shifted(anchor_right_old_byte, removed_bytes, inserted_bytes) else {
            *self = Self::build(new_text);
            return;
        };

        if anchor_left_byte > anchor_right_new_byte
            || !full_boundary(new_text, anchor_left_byte)
            || !full_boundary(new_text, anchor_right_new_byte)
        {
            *self = Self::build(new_text);
            return;
        }

        let base_byte = self.grapheme_to_byte[left_g];
        let base_u16 = self.grapheme_to_utf16[left_g];
        let base_sc = self.grapheme_to_scalar[left_g];

        let old_span_u16 = self.grapheme_to_utf16[right_g] - base_u16;
        let old_span_sc = self.grapheme_to_scalar[right_g] - base_sc;

        let slice = &new_text[anchor_left_byte..anchor_right_new_byte];
        let mut mid_bytes = Vec::new();
        let mut mid_u16 = Vec::new();
        let mut mid_sc = Vec::new();
        let mut u16_acc = base_u16;
        let mut sc_acc = base_sc;

        for (rel_start, cluster) in slice.grapheme_indices(true) {
            let b_end = base_byte + rel_start + cluster.len();
            for ch in cluster.chars() {
                u16_acc += ch.len_utf16();
                sc_acc += 1;
            }
            mid_bytes.push(b_end);
            mid_u16.push(u16_acc);
            mid_sc.push(sc_acc);
        }

        let new_span_u16 = u16_acc - base_u16;
        let new_span_sc = sc_acc - base_sc;
        if !shift_and_splice(&mut self.grapheme_to_byte, left_g, right_g, mid_bytes, removed_bytes, inserted_bytes)
            || !shift_and_splice(&mut self.grapheme_to_utf16, left_g, right_g, mid_u16, old_span_u16, new_span_u16)
            || !shift_and_splice(&mut self.grapheme_to_scalar, left_g, right_g, mid_sc, old_span_sc, new_span_sc)
        {
            *self = Self::build(new_text);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::IncrementalBuffer;

    fn exact_index(actual: &OffsetIndex, text: &str) {
        let expected = OffsetIndex::build(text);
        assert_eq!(actual.grapheme_to_byte, expected.grapheme_to_byte);
        assert_eq!(actual.grapheme_to_utf16, expected.grapheme_to_utf16);
        assert_eq!(actual.grapheme_to_scalar, expected.grapheme_to_scalar);
    }

    #[test]
    fn incremental_offset_rebuilds_inconsistent_edit_metadata() {
        let mut text = "a ".repeat(3000);
        let mut index = OffsetIndex::build(&text);
        text.push_str("suffix");
        index.patch_after_replace(&text, 10, 0, 0);
        exact_index(&index, &text);
    }

    #[test]
    fn incremental_buffer_long_edit_undo_redo_matches_whole_text() {
        let initial = "alpha e\u{0301} 👩\u{200d}🔬 🇦🇧\r\n".repeat(9000);
        let mut buffer = IncrementalBuffer::new(initial.clone(), initial.len() + 4096).unwrap();
        assert!(buffer.grapheme_len() > 100_000);
        let replacements = ["x", "", "\r\n", "\u{0301}", "👨\u{200d}", "🇨", " abc ", "🧩"];
        let mut state = 9u64;
        for step in 0..48 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let len = buffer.grapheme_len();
            let start = (state as usize) % (len + 1);
            let end = (start + (step % 4)).min(len);
            buffer.replace_grapheme_span(start, end, replacements[step % replacements.len()]).unwrap();
            let edited = buffer.text().to_owned();
            exact_index(buffer.offset_index(), &edited);
            if step % 4 == 0 {
                buffer.undo().unwrap();
                let undone = buffer.text().to_owned();
                exact_index(buffer.offset_index(), &undone);
                buffer.redo().unwrap();
                assert_eq!(buffer.text(), edited);
                exact_index(buffer.offset_index(), &edited);
            }
        }
    }

    #[test]
    fn incremental_buffer_undo_inside_fused_crlf_and_zwj_graphemes() {
        let initial = "a ".repeat(3000) + "\n👩" + &"b".repeat(3000);
        let mut buffer = IncrementalBuffer::new(initial.clone(), initial.len() + 100).unwrap();
        buffer.cursor_jump(6000).unwrap();
        buffer.insert("\r").unwrap();
        let edited = buffer.text().to_owned();
        exact_index(buffer.offset_index(), &edited);
        buffer.undo().unwrap();
        assert_eq!(buffer.text(), initial);
        exact_index(buffer.offset_index(), &initial);
        buffer.redo().unwrap();
        assert_eq!(buffer.text(), edited);
        exact_index(buffer.offset_index(), &edited);

        buffer.cursor_jump(6001).unwrap();
        buffer.insert("👨\u{200d}").unwrap();
        let joined = buffer.text().to_owned();
        exact_index(buffer.offset_index(), &joined);
        buffer.undo().unwrap();
        assert_eq!(buffer.text(), edited);
        exact_index(buffer.offset_index(), &edited);
        buffer.redo().unwrap();
        assert_eq!(buffer.text(), joined);
        exact_index(buffer.offset_index(), &joined);
    }

    #[test]
    fn incremental_offsets_handle_unanchored_regional_indicator_runs() {
        let mut text = "🇦".repeat(12_000) + "!";
        let mut index = OffsetIndex::build(&text);
        let (start, _) = index.grapheme_byte_range(3000, 3000).unwrap();
        text.insert_str(start, "🇨");
        index.patch_after_replace(&text, start, 0, "🇨".len());
        exact_index(&index, &text);
    }
}
