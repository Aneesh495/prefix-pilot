use crate::offsets::{OffsetIndex, TextCoordinate};
use pp_types::{sha256_hex, ErrorCode, PrefixPilotError, Result};
use serde::{Deserialize, Serialize};
use unicode_segmentation::UnicodeSegmentation;

/// Reversible single-step edit delta for deterministic undo and redo.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EditDelta {
    pub start_byte: usize,
    pub removed_text: String,
    pub inserted_text: String,
    pub prev_cursor_grapheme: usize,
    pub prev_anchor_grapheme: Option<usize>,
    pub next_cursor_grapheme: usize,
    pub next_anchor_grapheme: Option<usize>,
    pub was_completion_accept: bool,
    pub batch_id: Option<String>,
}

/// Incremental UTF-8 text buffer with cached UAX #29 grapheme/UTF-16/scalar
/// offsets, monotonic version & generation counters, selection tracking,
/// and reversible undo/redo history.
#[derive(Debug, Clone)]
pub struct IncrementalBuffer {
    text: String,
    index: OffsetIndex,
    cursor_grapheme: usize,
    selection_anchor_grapheme: Option<usize>,
    version_id: u64,
    generation_id: u64,
    max_bytes: usize,
    undo_stack: Vec<EditDelta>,
    redo_stack: Vec<EditDelta>,
    dirty_index: bool,
}

impl IncrementalBuffer {
    pub fn new(initial: impl Into<String>, max_bytes: usize) -> Result<Self> {
        let text = initial.into();
        if text.len() > max_bytes {
            return Err(PrefixPilotError::new(
                ErrorCode::ResourceLimitExceeded,
                format!("initial buffer bytes {} > max_bytes {}", text.len(), max_bytes),
            ));
        }
        let index = OffsetIndex::build(&text);
        let end_g = index.grapheme_len();
        Ok(Self {
            text,
            index,
            cursor_grapheme: end_g,
            selection_anchor_grapheme: None,
            version_id: 0,
            generation_id: 1,
            max_bytes,
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            dirty_index: false,
        })
    }

    fn ensure_index(&mut self) {
        if self.dirty_index {
            self.index = OffsetIndex::build(&self.text);
            self.dirty_index = false;
        }
    }

    pub fn text(&self) -> &str {
        &self.text
    }

    pub fn version_id(&self) -> u64 {
        self.version_id
    }

    pub fn generation_id(&self) -> u64 {
        self.generation_id
    }

    pub fn text_sha256(&self) -> String {
        sha256_hex(self.text.as_bytes())
    }

    pub fn grapheme_len(&mut self) -> usize {
        self.ensure_index();
        self.index.grapheme_len()
    }

    pub fn byte_len(&self) -> usize {
        self.text.len()
    }

    pub fn cursor_coord(&mut self) -> TextCoordinate {
        self.ensure_index();
        self.index.clamp_grapheme(self.cursor_grapheme)
    }

    pub fn cursor_grapheme(&self) -> usize {
        self.cursor_grapheme
    }

    pub fn has_selection(&self) -> bool {
        matches!(self.selection_anchor_grapheme, Some(a) if a != self.cursor_grapheme)
    }

    pub fn selection_grapheme_span(&self) -> Option<(usize, usize)> {
        self.selection_anchor_grapheme.and_then(|a| {
            if a == self.cursor_grapheme {
                None
            } else if a < self.cursor_grapheme {
                Some((a, self.cursor_grapheme))
            } else {
                Some((self.cursor_grapheme, a))
            }
        })
    }

    pub fn offset_index(&mut self) -> &OffsetIndex {
        self.ensure_index();
        &self.index
    }

    /// Inserts `inserted` at the current cursor (or replaces active selection).
    pub fn insert(&mut self, inserted: &str) -> Result<EditDelta> {
        self.insert_attributed(inserted, false, None)
    }

    pub fn insert_attributed(
        &mut self,
        inserted: &str,
        was_completion_accept: bool,
        batch_id: Option<String>,
    ) -> Result<EditDelta> {
        self.ensure_index();
        let (start_g, end_g) = self
            .selection_grapheme_span()
            .unwrap_or((self.cursor_grapheme, self.cursor_grapheme));
        self.replace_grapheme_span_internal(
            start_g,
            end_g,
            inserted,
            was_completion_accept,
            batch_id,
        )
    }

    /// Deletes `left_graphemes` before cursor and `right_graphemes` after cursor
    /// (or deletes the active selection when one is present).
    pub fn delete(&mut self, left_graphemes: usize, right_graphemes: usize) -> Result<EditDelta> {
        self.ensure_index();
        if let Some((s, e)) = self.selection_grapheme_span() {
            return self.replace_grapheme_span_internal(s, e, "", false, None);
        }
        let max_g = self.index.grapheme_len();
        let start_g = self.cursor_grapheme.saturating_sub(left_graphemes);
        let end_g = (self.cursor_grapheme + right_graphemes).min(max_g);
        self.replace_grapheme_span_internal(start_g, end_g, "", false, None)
    }

    /// Replaces grapheme span `[start_g, end_g)` with `replacement`.
    pub fn replace_grapheme_span(
        &mut self,
        start_g: usize,
        end_g: usize,
        replacement: &str,
    ) -> Result<EditDelta> {
        self.replace_grapheme_span_internal(start_g, end_g, replacement, false, None)
    }

    /// Replaces `replace_left_bytes` immediately before cursor with `replacement`,
    /// used by autocorrect and repair candidates.
    pub fn replace_left_bytes_attributed(
        &mut self,
        replace_left_bytes: usize,
        replacement: &str,
        batch_id: Option<String>,
    ) -> Result<EditDelta> {
        self.ensure_index();
        let cursor = self.index.clamp_grapheme(self.cursor_grapheme);
        let target_byte = cursor.byte.saturating_sub(replace_left_bytes);
        let start_coord = self.index.snap_byte_floor(target_byte);
        self.replace_grapheme_span_internal(
            start_coord.grapheme,
            cursor.grapheme,
            replacement,
            true,
            batch_id,
        )
    }

    fn replace_grapheme_span_internal(
        &mut self,
        start_g: usize,
        end_g: usize,
        replacement: &str,
        was_completion_accept: bool,
        batch_id: Option<String>,
    ) -> Result<EditDelta> {
        self.ensure_index();
        let (start_byte, end_byte) = self.index.grapheme_byte_range(start_g, end_g)?;
        let removed_len = end_byte - start_byte;
        let projected_bytes = self.text.len() - removed_len + replacement.len();
        if projected_bytes > self.max_bytes {
            return Err(PrefixPilotError::new(
                ErrorCode::ResourceLimitExceeded,
                format!(
                    "edit would exceed max_document_bytes ({} > {})",
                    projected_bytes, self.max_bytes
                ),
            ));
        }

        let prev_cursor = self.cursor_grapheme;
        let prev_anchor = self.selection_anchor_grapheme;
        let removed_text = self.text[start_byte..end_byte].to_string();

        self.text.replace_range(start_byte..end_byte, replacement);
        self.index
            .patch_after_replace(&self.text, start_byte, removed_len, replacement.len());
        self.dirty_index = false;

        let inserted_end_byte = start_byte + replacement.len();
        let next_coord = self.index.snap_byte_floor(inserted_end_byte);
        self.cursor_grapheme = next_coord.grapheme;
        self.selection_anchor_grapheme = None;
        self.version_id += 1;
        self.generation_id += 1;

        let delta = EditDelta {
            start_byte,
            removed_text,
            inserted_text: replacement.to_string(),
            prev_cursor_grapheme: prev_cursor,
            prev_anchor_grapheme: prev_anchor,
            next_cursor_grapheme: self.cursor_grapheme,
            next_anchor_grapheme: None,
            was_completion_accept,
            batch_id,
        };
        self.undo_stack.push(delta.clone());
        self.redo_stack.clear();
        Ok(delta)
    }

    /// Moves cursor to `target_grapheme` (clearing selection) and increments
    /// `generation_id` so any in-flight predictions for the previous cursor are superseded.
    pub fn cursor_jump(&mut self, target_grapheme: usize) -> Result<TextCoordinate> {
        self.ensure_index();
        let max_g = self.index.grapheme_len();
        if target_grapheme > max_g {
            return Err(PrefixPilotError::new(
                ErrorCode::InvalidOffset,
                format!("cursor_jump {} out of bounds (max {})", target_grapheme, max_g),
            ));
        }
        self.cursor_grapheme = target_grapheme;
        self.selection_anchor_grapheme = None;
        self.generation_id += 1;
        Ok(self.index.clamp_grapheme(target_grapheme))
    }

    /// Sets selection `[anchor_grapheme, focus_grapheme]` and bumps `generation_id`.
    pub fn set_selection(
        &mut self,
        anchor_grapheme: usize,
        focus_grapheme: usize,
    ) -> Result<()> {
        self.ensure_index();
        let max_g = self.index.grapheme_len();
        if anchor_grapheme > max_g || focus_grapheme > max_g {
            return Err(PrefixPilotError::new(
                ErrorCode::InvalidSpan,
                format!(
                    "selection ({}, {}) out of bounds (max {})",
                    anchor_grapheme, focus_grapheme, max_g
                ),
            ));
        }
        self.selection_anchor_grapheme = if anchor_grapheme == focus_grapheme {
            None
        } else {
            Some(anchor_grapheme)
        };
        self.cursor_grapheme = focus_grapheme;
        self.generation_id += 1;
        Ok(())
    }

    /// Reverts the most recent edit and returns its delta (including whether it
    /// was an accepted completion so keystroke credit can be rolled back).
    pub fn undo(&mut self) -> Option<EditDelta> {
        let delta = self.undo_stack.pop()?;
        let end_byte = delta.start_byte + delta.inserted_text.len();
        if end_byte <= self.text.len() {
            let removed_len = delta.inserted_text.len();
            self.text
                .replace_range(delta.start_byte..end_byte, &delta.removed_text);
            self.index.patch_after_replace(
                &self.text,
                delta.start_byte,
                removed_len,
                delta.removed_text.len(),
            );
        } else {
            self.index = OffsetIndex::build(&self.text);
        }
        self.dirty_index = false;
        self.cursor_grapheme = delta.prev_cursor_grapheme.min(self.index.grapheme_len());
        self.selection_anchor_grapheme = delta
            .prev_anchor_grapheme
            .map(|a| a.min(self.index.grapheme_len()));
        self.version_id += 1;
        self.generation_id += 1;
        self.redo_stack.push(delta.clone());
        Some(delta)
    }

    pub fn redo(&mut self) -> Option<EditDelta> {
        let delta = self.redo_stack.pop()?;
        let end_byte = delta.start_byte + delta.removed_text.len();
        if end_byte <= self.text.len() {
            let removed_len = delta.removed_text.len();
            self.text
                .replace_range(delta.start_byte..end_byte, &delta.inserted_text);
            self.index.patch_after_replace(
                &self.text,
                delta.start_byte,
                removed_len,
                delta.inserted_text.len(),
            );
        } else {
            self.index = OffsetIndex::build(&self.text);
        }
        self.dirty_index = false;
        self.cursor_grapheme = delta.next_cursor_grapheme.min(self.index.grapheme_len());
        self.selection_anchor_grapheme = delta
            .next_anchor_grapheme
            .map(|a| a.min(self.index.grapheme_len()));
        self.version_id += 1;
        self.generation_id += 1;
        self.undo_stack.push(delta.clone());
        Some(delta)
    }

    /// Returns a bounded context window around the cursor in graphemes without copying the whole 1MB+ buffer.
    pub fn left_context_window(&mut self, max_graphemes: usize) -> String {
        self.ensure_index();
        let start_g = self.cursor_grapheme.saturating_sub(max_graphemes);
        let (start_b, end_b) = self
            .index
            .grapheme_byte_range(start_g, self.cursor_grapheme)
            .unwrap_or((0, 0));
        self.text[start_b..end_b].to_string()
    }

    pub fn right_context_window(&mut self, max_graphemes: usize) -> String {
        self.ensure_index();
        let end_g = (self.cursor_grapheme + max_graphemes).min(self.index.grapheme_len());
        let (start_b, end_b) = self
            .index
            .grapheme_byte_range(self.cursor_grapheme, end_g)
            .unwrap_or((0, 0));
        self.text[start_b..end_b].to_string()
    }

    pub fn count_graphemes(s: &str) -> usize {
        s.graphemes(true).count()
    }
}
