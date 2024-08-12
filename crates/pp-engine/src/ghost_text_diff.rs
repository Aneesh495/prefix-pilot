use pp_types::Candidate;
use serde::{Deserialize, Serialize};
use unicode_segmentation::UnicodeSegmentation;

/// Kind of inline span produced for rich terminal or UI ghost-text rendering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InlineSpanKind {
    UnchangedPrefix,
    DeletedRepairTarget,
    GhostInsertion,
    UnchangedSuffix,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InlineDiffSpan {
    pub kind: InlineSpanKind,
    pub text: String,
}

/// Complete visual overlay pairing an anchored prefix, an optional autocorrect strikethrough,
/// phantom ghost continuation, and trailing right-context suffix.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GhostTextOverlay {
    pub candidate_id: String,
    pub cursor_grapheme: usize,
    pub ghost_suffix: String,
    pub deleted_left_text: String,
    pub ansi_terminal_preview: String,
    pub spans: Vec<InlineDiffSpan>,
}

/// Renders minimal grapheme-safe inline ghost overlays and ANSI terminal previews
/// for completions and autocorrect replacements without splitting multi-byte clusters.
pub struct GhostOverlayRenderer;

impl GhostOverlayRenderer {
    pub fn render(
        full_text: &str,
        cursor_byte: usize,
        cursor_grapheme: usize,
        candidate: &Candidate,
    ) -> GhostTextOverlay {
        let split = cursor_byte.min(full_text.len());
        let left = &full_text[..split];
        let right = &full_text[split..];

        let del_bytes = candidate.replace_left_bytes.min(left.len());
        let cut = snap_to_char_boundary(left, left.len() - del_bytes);
        let unchanged_left = &left[..cut];
        let deleted_left_text = &left[cut..];

        let left_tail: String = unchanged_left
            .graphemes(true)
            .rev()
            .take(18)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        let right_head: String = right.graphemes(true).take(12).collect();

        let mut spans = Vec::new();
        if !left_tail.is_empty() {
            spans.push(InlineDiffSpan {
                kind: InlineSpanKind::UnchangedPrefix,
                text: left_tail.clone(),
            });
        }
        if !deleted_left_text.is_empty() {
            spans.push(InlineDiffSpan {
                kind: InlineSpanKind::DeletedRepairTarget,
                text: deleted_left_text.to_string(),
            });
        }
        if !candidate.insert_text.is_empty() {
            spans.push(InlineDiffSpan {
                kind: InlineSpanKind::GhostInsertion,
                text: candidate.insert_text.clone(),
            });
        }
        if !right_head.is_empty() {
            spans.push(InlineDiffSpan {
                kind: InlineSpanKind::UnchangedSuffix,
                text: right_head.clone(),
            });
        }

        // Compose clean ANSI preview: normal left, red strikethrough replaced part, dim cyan ghost, normal right
        let mut ansi = String::new();
        ansi.push_str(&left_tail);
        if !deleted_left_text.is_empty() {
            ansi.push_str(&format!("\x1b[9;31m{}\x1b[0m", deleted_left_text));
        }
        if !candidate.insert_text.is_empty() {
            ansi.push_str(&format!("\x1b[2;36m{}\x1b[0m", candidate.insert_text));
        }
        ansi.push_str(&right_head);

        GhostTextOverlay {
            candidate_id: candidate.candidate_id.clone(),
            cursor_grapheme,
            ghost_suffix: candidate.insert_text.clone(),
            deleted_left_text: deleted_left_text.to_string(),
            ansi_terminal_preview: ansi,
            spans,
        }
    }
}

fn snap_to_char_boundary(s: &str, mut byte_idx: usize) -> usize {
    if byte_idx >= s.len() {
        return s.len();
    }
    while byte_idx > 0 && !s.is_char_boundary(byte_idx) {
        byte_idx -= 1;
    }
    byte_idx
}
