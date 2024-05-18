use pp_types::TraceEventPayload;
use serde::{Deserialize, Serialize};
use unicode_segmentation::UnicodeSegmentation;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraphemeDiffOp {
    pub kind: DiffOpKind,
    pub old_start_g: usize,
    pub old_end_g: usize,
    pub new_start_g: usize,
    pub new_end_g: usize,
    pub text: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiffOpKind {
    Equal,
    Insert,
    Delete,
    Replace,
}

/// Computes minimal grapheme-cluster diff operations between `old_text` and
/// `new_text` (trimming common prefix/suffix first, then running LCS DP over
/// the middle window) and emits replayable `TraceEventPayload` edits.
pub fn diff_grapheme_texts(old_text: &str, new_text: &str) -> Vec<GraphemeDiffOp> {
    let a: Vec<&str> = old_text.graphemes(true).collect();
    let b: Vec<&str> = new_text.graphemes(true).collect();

    let mut prefix = 0usize;
    while prefix < a.len() && prefix < b.len() && a[prefix] == b[prefix] {
        prefix += 1;
    }

    let mut suffix = 0usize;
    while suffix + prefix < a.len()
        && suffix + prefix < b.len()
        && a[a.len() - 1 - suffix] == b[b.len() - 1 - suffix]
    {
        suffix += 1;
    }

    let mut ops = Vec::new();
    if prefix > 0 {
        ops.push(GraphemeDiffOp {
            kind: DiffOpKind::Equal,
            old_start_g: 0,
            old_end_g: prefix,
            new_start_g: 0,
            new_end_g: prefix,
            text: a[..prefix].concat(),
        });
    }

    let mid_a = &a[prefix..a.len() - suffix];
    let mid_b = &b[prefix..b.len() - suffix];

    if mid_a.is_empty() && !mid_b.is_empty() {
        ops.push(GraphemeDiffOp {
            kind: DiffOpKind::Insert,
            old_start_g: prefix,
            old_end_g: prefix,
            new_start_g: prefix,
            new_end_g: prefix + mid_b.len(),
            text: mid_b.concat(),
        });
    } else if !mid_a.is_empty() && mid_b.is_empty() {
        ops.push(GraphemeDiffOp {
            kind: DiffOpKind::Delete,
            old_start_g: prefix,
            old_end_g: prefix + mid_a.len(),
            new_start_g: prefix,
            new_end_g: prefix,
            text: String::new(),
        });
    } else if !mid_a.is_empty() && !mid_b.is_empty() {
        // If middle window is bounded, compute LCS-aligned sub-ops; else single Replace
        if mid_a.len() * mid_b.len() <= 16_384 {
            let m = mid_a.len();
            let n = mid_b.len();
            let mut dp = vec![vec![0usize; n + 1]; m + 1];
            for i in (0..m).rev() {
                for j in (0..n).rev() {
                    dp[i][j] = if mid_a[i] == mid_b[j] {
                        dp[i + 1][j + 1] + 1
                    } else {
                        dp[i + 1][j].max(dp[i][j + 1])
                    };
                }
            }
            let mut i = 0usize;
            let mut j = 0usize;
            while i < m || j < n {
                if i < m && j < n && mid_a[i] == mid_b[j] {
                    let s_i = i;
                    let s_j = j;
                    while i < m && j < n && mid_a[i] == mid_b[j] {
                        i += 1;
                        j += 1;
                    }
                    ops.push(GraphemeDiffOp {
                        kind: DiffOpKind::Equal,
                        old_start_g: prefix + s_i,
                        old_end_g: prefix + i,
                        new_start_g: prefix + s_j,
                        new_end_g: prefix + j,
                        text: mid_a[s_i..i].concat(),
                    });
                } else {
                    let s_i = i;
                    let s_j = j;
                    while (i < m || j < n) && !(i < m && j < n && mid_a[i] == mid_b[j]) {
                        if i < m && (j == n || dp[i + 1][j] >= dp[i][j + 1]) {
                            i += 1;
                        } else if j < n {
                            j += 1;
                        }
                    }
                    let del_len = i - s_i;
                    let ins_txt = mid_b[s_j..j].concat();
                    let kind = if del_len > 0 && !ins_txt.is_empty() {
                        DiffOpKind::Replace
                    } else if del_len > 0 {
                        DiffOpKind::Delete
                    } else {
                        DiffOpKind::Insert
                    };
                    ops.push(GraphemeDiffOp {
                        kind,
                        old_start_g: prefix + s_i,
                        old_end_g: prefix + i,
                        new_start_g: prefix + s_j,
                        new_end_g: prefix + j,
                        text: ins_txt,
                    });
                }
            }
        } else {
            ops.push(GraphemeDiffOp {
                kind: DiffOpKind::Replace,
                old_start_g: prefix,
                old_end_g: prefix + mid_a.len(),
                new_start_g: prefix,
                new_end_g: prefix + mid_b.len(),
                text: mid_b.concat(),
            });
        }
    }

    if suffix > 0 {
        ops.push(GraphemeDiffOp {
            kind: DiffOpKind::Equal,
            old_start_g: a.len() - suffix,
            old_end_g: a.len(),
            new_start_g: b.len() - suffix,
            new_end_g: b.len(),
            text: a[a.len() - suffix..].concat(),
        });
    }
    ops
}

/// Converts `GraphemeDiffOp` sequence into `TraceEventPayload::Replace` payloads
/// tracking shifting grapheme offsets accurately.
pub fn diff_to_trace_payloads(ops: &[GraphemeDiffOp]) -> Vec<TraceEventPayload> {
    let mut out = Vec::new();
    let mut offset_shift: isize = 0;
    for op in ops {
        match op.kind {
            DiffOpKind::Equal => {}
            DiffOpKind::Insert | DiffOpKind::Delete | DiffOpKind::Replace => {
                let start = (op.old_start_g as isize + offset_shift).max(0) as usize;
                let end = (op.old_end_g as isize + offset_shift).max(0) as usize;
                let old_span = end.saturating_sub(start) as isize;
                let new_span = op.text.graphemes(true).count() as isize;
                offset_shift += new_span - old_span;
                out.push(TraceEventPayload::Replace {
                    start_grapheme: start,
                    end_grapheme: end,
                    text: op.text.clone(),
                });
            }
        }
    }
    out
}
