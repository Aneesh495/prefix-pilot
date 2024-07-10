use crate::unicode_tables::segment_uax29_clusters;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

/// Fixed-capacity grapheme-aware sliding ring buffer for bounded O(1) left/right
/// context maintenance over huge documents without allocating O(N) slices on every keystroke.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphemeRingBuffer {
    capacity: usize,
    left_clusters: VecDeque<String>,
    right_clusters: VecDeque<String>,
    total_pushed_left: u64,
    total_evicted_left: u64,
}

impl GraphemeRingBuffer {
    pub fn with_capacity(capacity_graphemes: usize) -> Self {
        let cap = capacity_graphemes.max(16);
        Self {
            capacity: cap,
            left_clusters: VecDeque::with_capacity(cap),
            right_clusters: VecDeque::with_capacity(cap / 2 + 1),
            total_pushed_left: 0,
            total_evicted_left: 0,
        }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn left_len(&self) -> usize {
        self.left_clusters.len()
    }

    pub fn right_len(&self) -> usize {
        self.right_clusters.len()
    }

    /// Rebuilds the ring buffer around `(left_slice, right_slice)` cleanly along UAX #29
    /// grapheme boundaries without splitting ZWJ emoji or combining marks.
    pub fn load_around_cursor(&mut self, full_text: &str, cursor_byte: usize) {
        self.left_clusters.clear();
        self.right_clusters.clear();
        let split = cursor_byte.min(full_text.len());
        let left_str = &full_text[..split];
        let right_str = &full_text[split..];

        let left_segs = segment_uax29_clusters(left_str);
        let skip_left = left_segs.len().saturating_sub(self.capacity);
        self.total_evicted_left += skip_left as u64;
        for g in left_segs.into_iter().skip(skip_left) {
            self.left_clusters.push_back(g.to_string());
            self.total_pushed_left += 1;
        }

        let right_cap = (self.capacity / 2).max(16);
        for g in segment_uax29_clusters(right_str).into_iter().take(right_cap) {
            self.right_clusters.push_back(g.to_string());
        }
    }

    /// Appends inserted text at the cursor into the left ring window, evicting oldest
    /// left clusters past `self.capacity`.
    pub fn push_insert_at_cursor(&mut self, text: &str) {
        for g in segment_uax29_clusters(text) {
            if self.left_clusters.len() >= self.capacity {
                self.left_clusters.pop_front();
                self.total_evicted_left += 1;
            }
            self.left_clusters.push_back(g.to_string());
            self.total_pushed_left += 1;
        }
    }

    /// Deletes `left_count` clusters before the cursor and `right_count` clusters after it.
    pub fn apply_delete_at_cursor(&mut self, left_count: usize, right_count: usize) {
        for _ in 0..left_count {
            let _ = self.left_clusters.pop_back();
        }
        for _ in 0..right_count {
            let _ = self.right_clusters.pop_front();
        }
    }

    /// Moves cursor `delta` graphemes right (positive) or left (negative) within cached bounds.
    /// Returns `false` if cursor moved beyond the buffered window and requires a `load_around_cursor` sync.
    pub fn shift_cursor(&mut self, delta: isize) -> bool {
        if delta > 0 {
            let steps = delta as usize;
            if steps > self.right_clusters.len() {
                return false;
            }
            for _ in 0..steps {
                if let Some(g) = self.right_clusters.pop_front() {
                    if self.left_clusters.len() >= self.capacity {
                        self.left_clusters.pop_front();
                        self.total_evicted_left += 1;
                    }
                    self.left_clusters.push_back(g);
                }
            }
            true
        } else if delta < 0 {
            let steps = (-delta) as usize;
            if steps > self.left_clusters.len() {
                return false;
            }
            let right_cap = (self.capacity / 2).max(16);
            for _ in 0..steps {
                if let Some(g) = self.left_clusters.pop_back() {
                    if self.right_clusters.len() >= right_cap {
                        self.right_clusters.pop_back();
                    }
                    self.right_clusters.push_front(g);
                }
            }
            true
        } else {
            true
        }
    }

    /// Extracts up to `max_graphemes` trailing characters from the left window in chronological order.
    pub fn left_window(&self, max_graphemes: usize) -> String {
        let len = self.left_clusters.len();
        let start = len.saturating_sub(max_graphemes);
        let mut out = String::with_capacity(max_graphemes * 2);
        for g in self.left_clusters.iter().skip(start) {
            out.push_str(g);
        }
        out
    }

    /// Extracts up to `max_graphemes` leading characters from the right window.
    pub fn right_window(&self, max_graphemes: usize) -> String {
        let mut out = String::with_capacity(max_graphemes * 2);
        for g in self.right_clusters.iter().take(max_graphemes) {
            out.push_str(g);
        }
        out
    }

    pub fn stats(&self) -> (u64, u64) {
        (self.total_pushed_left, self.total_evicted_left)
    }
}
