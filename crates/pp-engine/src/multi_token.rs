use crate::postprocess::slice_partial_tokens;
use serde::{Deserialize, Serialize};
use unicode_segmentation::UnicodeSegmentation;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MultiTokenStepState {
    pub full_insert_text: String,
    pub total_tokens: usize,
    pub selected_tokens: usize,
    pub preview_text: String,
    pub preview_graphemes: usize,
}

/// Manages incremental multi-token adjustment (`+1 word`, `-1 word`, `clause`, `full`)
/// on an active multi-token completion candidate before committing.
pub struct MultiTokenPlanner;

impl MultiTokenPlanner {
    pub fn count_tokens(text: &str) -> usize {
        text.split_whitespace().count().max(usize::from(!text.is_empty()))
    }

    pub fn initial_state(insert_text: &str, preferred_tokens: usize) -> MultiTokenStepState {
        let total = Self::count_tokens(insert_text);
        let selected = preferred_tokens.clamp(1, total.max(1));
        let preview = if selected >= total {
            insert_text.to_string()
        } else {
            slice_partial_tokens(insert_text, selected)
        };
        let preview_graphemes = preview.graphemes(true).count();
        MultiTokenStepState {
            full_insert_text: insert_text.to_string(),
            total_tokens: total,
            selected_tokens: selected,
            preview_text: preview,
            preview_graphemes,
        }
    }

    pub fn expand_one_token(state: &MultiTokenStepState) -> MultiTokenStepState {
        let next = (state.selected_tokens + 1).min(state.total_tokens.max(1));
        let preview = if next >= state.total_tokens {
            state.full_insert_text.clone()
        } else {
            slice_partial_tokens(&state.full_insert_text, next)
        };
        MultiTokenStepState {
            full_insert_text: state.full_insert_text.clone(),
            total_tokens: state.total_tokens,
            selected_tokens: next,
            preview_graphemes: preview.graphemes(true).count(),
            preview_text: preview,
        }
    }

    pub fn shrink_one_token(state: &MultiTokenStepState) -> MultiTokenStepState {
        let next = state.selected_tokens.saturating_sub(1).max(1);
        let preview = slice_partial_tokens(&state.full_insert_text, next);
        MultiTokenStepState {
            full_insert_text: state.full_insert_text.clone(),
            total_tokens: state.total_tokens,
            selected_tokens: next,
            preview_graphemes: preview.graphemes(true).count(),
            preview_text: preview,
        }
    }

    /// Trims completion cleanly at the first punctuation clause boundary (`,`, `;`, `.`, `\n`)
    /// so phrase completions stay concise.
    pub fn clamp_to_clause(insert_text: &str) -> String {
        for (idx, g) in insert_text.grapheme_indices(true) {
            if idx > 0 && matches!(g, "." | "," | ";" | "\n" | "!" | "?") {
                return insert_text[..idx + g.len()].to_string();
            }
        }
        insert_text.to_string()
    }
}
