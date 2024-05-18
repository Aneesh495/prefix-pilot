use serde::{Deserialize, Serialize};
use unicode_segmentation::UnicodeSegmentation;
use unicode_width::UnicodeWidthStr;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisualLine {
    pub line_idx: usize,
    pub start_grapheme: usize,
    pub end_grapheme: usize,
    pub display_width: usize,
    pub text: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisualCursorPos {
    pub visual_line: usize,
    pub visual_col: usize,
}

/// Grapheme-aware soft line wrapper respecting East Asian Wide characters (width 2),
/// emoji clusters (width 2), combining marks (width 0), and explicit hard newlines.
pub fn wrap_graphemes_to_width(text: &str, max_cols: usize) -> Vec<VisualLine> {
    let cap = max_cols.max(4);
    let mut lines = Vec::new();
    let mut curr_text = String::new();
    let mut curr_width = 0usize;
    let mut start_g = 0usize;
    let mut curr_g = 0usize;

    for g in text.graphemes(true) {
        if g == "\n" || g == "\r\n" {
            lines.push(VisualLine {
                line_idx: lines.len(),
                start_grapheme: start_g,
                end_grapheme: curr_g,
                display_width: curr_width,
                text: std::mem::take(&mut curr_text),
            });
            curr_g += 1;
            start_g = curr_g;
            curr_width = 0;
            continue;
        }
        let gw = if g == "\t" { 4 } else { g.width().max(usize::from(!g.is_empty() && g.chars().all(|c| !c.is_control()))) };
        if curr_width > 0 && curr_width + gw > cap {
            lines.push(VisualLine {
                line_idx: lines.len(),
                start_grapheme: start_g,
                end_grapheme: curr_g,
                display_width: curr_width,
                text: std::mem::take(&mut curr_text),
            });
            start_g = curr_g;
            curr_width = 0;
        }
        curr_text.push_str(g);
        curr_width += gw;
        curr_g += 1;
    }

    lines.push(VisualLine {
        line_idx: lines.len(),
        start_grapheme: start_g,
        end_grapheme: curr_g,
        display_width: curr_width,
        text: curr_text,
    });
    lines
}

pub fn locate_visual_cursor(lines: &[VisualLine], cursor_grapheme: usize) -> VisualCursorPos {
    for line in lines {
        if cursor_grapheme >= line.start_grapheme && cursor_grapheme <= line.end_grapheme {
            let local_g = cursor_grapheme - line.start_grapheme;
            let col: usize = line
                .text
                .graphemes(true)
                .take(local_g)
                .map(|g| if g == "\t" { 4 } else { g.width() })
                .sum();
            return VisualCursorPos {
                visual_line: line.line_idx,
                visual_col: col,
            };
        }
    }
    let last = lines.last();
    VisualCursorPos {
        visual_line: last.map(|l| l.line_idx).unwrap_or(0),
        visual_col: last.map(|l| l.display_width).unwrap_or(0),
    }
}
