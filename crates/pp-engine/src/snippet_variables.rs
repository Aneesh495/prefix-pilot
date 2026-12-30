use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use unicode_segmentation::UnicodeSegmentation;

/// Single parsed tab-stop placeholder inside an expanded multi-token snippet.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnippetTabStop {
    pub index: u32,
    pub default_value: String,
    pub start_grapheme: usize,
    pub end_grapheme: usize,
}

/// Rendered snippet text along with sorted cursor tab-stops (`$0` is final exit cursor).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExpandedSnippet {
    pub rendered_text: String,
    pub tab_stops: Vec<SnippetTabStop>,
    pub total_graphemes: usize,
    pub initial_cursor_grapheme: usize,
}

/// Parses and expands LSP-style variable & tab-stop templates (`$1`, `${2:arg}`, `${TM_FILENAME}`, `$0`)
/// while tracking exact UAX #29 grapheme boundaries for cursor placement.
pub struct SnippetVariableExpander;

impl SnippetVariableExpander {
    pub fn expand(template: &str, env: &HashMap<&str, &str>) -> ExpandedSnippet {
        let chars: Vec<char> = template.chars().collect();
        let mut i = 0usize;
        let mut out = String::new();
        let mut byte_stops = Vec::new();

        while i < chars.len() {
            if chars[i] == '\\' && i + 1 < chars.len() && chars[i + 1] == '$' {
                out.push('$');
                i += 2;
                continue;
            }
            if chars[i] == '$' && i + 1 < chars.len() {
                if chars[i + 1] == '{' {
                    if let Some(close) = find_matching_brace(&chars, i + 2) {
                        let inner: String = chars[i + 2..close].iter().collect();
                        if let Some((tab_idx, default_text)) = parse_braced_placeholder(&inner) {
                            let val = default_text.to_string();
                            let start = out.len();
                            out.push_str(&val);
                            byte_stops.push((tab_idx, val, start, out.len()));
                            i = close + 1;
                            continue;
                        } else if let Some(&bound) = env.get(inner.as_str()) {
                            out.push_str(bound);
                            i = close + 1;
                            continue;
                        }
                    }
                } else if chars[i + 1].is_ascii_digit() {
                    let start_d = i + 1;
                    let mut end_d = start_d;
                    while end_d < chars.len() && chars[end_d].is_ascii_digit() {
                        end_d += 1;
                    }
                    let idx_str: String = chars[start_d..end_d].iter().collect();
                    if let Ok(tab_idx) = idx_str.parse::<u32>() {
                        byte_stops.push((tab_idx, String::new(), out.len(), out.len()));
                        i = end_d;
                        continue;
                    }
                } else if chars[i + 1].is_ascii_alphabetic() || chars[i + 1] == '_' {
                    let start_v = i + 1;
                    let mut end_v = start_v;
                    while end_v < chars.len()
                        && (chars[end_v].is_ascii_alphanumeric() || chars[end_v] == '_')
                    {
                        end_v += 1;
                    }
                    let var_name: String = chars[start_v..end_v].iter().collect();
                    if let Some(&bound) = env.get(var_name.as_str()) {
                        out.push_str(bound);
                        i = end_v;
                        continue;
                    }
                }
            }
            out.push(chars[i]);
            i += 1;
        }

        // Graphemes may cross the boundary between two separately expanded
        // pieces. Derive all cursor positions from the final rendered text.
        // Nonempty placeholders select complete intersecting clusters; an
        // empty stop inside a cluster advances to its next valid boundary.
        let mut boundaries: Vec<_> = out.grapheme_indices(true).map(|(byte, _)| byte).collect();
        boundaries.push(out.len());
        let cur_g = boundaries.len() - 1;
        let mut stops: Vec<_> = byte_stops.into_iter().map(|(index, default_value, start, end)| {
            let end_grapheme = boundaries.partition_point(|&byte| byte < end);
            let start_grapheme = if start == end {
                end_grapheme
            } else {
                boundaries.partition_point(|&byte| byte <= start).saturating_sub(1)
            };
            SnippetTabStop { index, default_value, start_grapheme, end_grapheme }
        }).collect();

        stops.sort_by(|a, b| {
            let ka = if a.index == 0 { u32::MAX } else { a.index };
            let kb = if b.index == 0 { u32::MAX } else { b.index };
            ka.cmp(&kb).then_with(|| a.start_grapheme.cmp(&b.start_grapheme))
        });

        let initial_cursor_grapheme = stops
            .first()
            .map(|s| s.start_grapheme)
            .unwrap_or(cur_g);

        ExpandedSnippet {
            rendered_text: out,
            tab_stops: stops,
            total_graphemes: cur_g,
            initial_cursor_grapheme,
        }
    }
}

fn find_matching_brace(chars: &[char], from: usize) -> Option<usize> {
    let mut j = from;
    while j < chars.len() {
        if chars[j] == '}' {
            return Some(j);
        }
        j += 1;
    }
    None
}

fn parse_braced_placeholder(inner: &str) -> Option<(u32, &str)> {
    if let Some((left, right)) = inner.split_once(':') {
        let idx = left.parse::<u32>().ok()?;
        Some((idx, right))
    } else if inner.chars().all(|c| c.is_ascii_digit()) {
        let idx = inner.parse::<u32>().ok()?;
        Some((idx, ""))
    } else {
        None
    }
}

#[cfg(test)]
mod grapheme_boundary_tests {
    use super::*;

    #[test]
    fn variables_and_placeholders_share_rendered_grapheme_boundaries() {
        let env = HashMap::from([("MARK", "\u{301}"), ("JOIN", "\u{200d}👩")]);
        let out = SnippetVariableExpander::expand("e${MARK}$0", &env);
        assert_eq!(out.rendered_text, "e\u{301}");
        assert_eq!(out.total_graphemes, 1);
        assert_eq!(out.initial_cursor_grapheme, 1);
        assert_eq!(out.tab_stops[0].start_grapheme, 1);
        let out = SnippetVariableExpander::expand("e${1:\u{301}}$0", &env);
        assert_eq!(out.total_graphemes, 1);
        assert_eq!((out.tab_stops[0].start_grapheme, out.tab_stops[0].end_grapheme), (0, 1));
        assert_eq!(out.initial_cursor_grapheme, 0);
        assert_eq!(out.tab_stops[1].start_grapheme, 1);
        let out = SnippetVariableExpander::expand("👩${JOIN}$0", &env);
        assert_eq!(out.total_graphemes, 1);
        assert_eq!(out.initial_cursor_grapheme, 1);
        let out = SnippetVariableExpander::expand("e$1\u{301}$0", &env);
        assert_eq!(out.tab_stops[0].start_grapheme, 1);
        assert_eq!(out.tab_stops[0].end_grapheme, 1);
    }
}
