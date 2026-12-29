use pp_types::{ErrorCode, PrefixPilotError, Result};
use unicode_segmentation::UnicodeSegmentation;

const TARGET_CHUNK_BYTES: usize = 2048;
const MAX_CHUNK_BYTES: usize = 4096;

#[derive(Debug, Clone)]
struct RopeChunk {
    text: String,
    graphemes: usize,
    utf16_units: usize,
}

impl RopeChunk {
    fn new(text: String) -> Self {
        let graphemes = text.graphemes(true).count();
        let utf16_units = text.encode_utf16().count();
        Self {
            text,
            graphemes,
            utf16_units,
        }
    }
}

/// Chunked UTF-8 rope maintaining per-chunk byte, UTF-16, and grapheme counts
/// so very large documents avoid full-string reallocations during mid-file edits.
#[derive(Debug, Clone, Default)]
pub struct ChunkedRope {
    chunks: Vec<RopeChunk>,
    total_bytes: usize,
    total_graphemes: usize,
    total_utf16: usize,
}

impl ChunkedRope {
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(text: &str) -> Self {
        if text.is_empty() {
            return Self::default();
        }
        let mut rope = Self::default();
        let mut start = 0usize;
        // Segment the complete text once. A chunk seam is always a real
        // extended grapheme boundary, including long clusters and RI runs.
        for (byte, cluster) in text.grapheme_indices(true) {
            let end = byte + cluster.len();
            if end - start >= TARGET_CHUNK_BYTES {
                rope.push_chunk(&text[start..end]);
                start = end;
            }
        }
        if start < text.len() {
            rope.push_chunk(&text[start..]);
        }
        rope
    }

    fn push_chunk(&mut self, text: &str) {
        let chunk = RopeChunk::new(text.to_owned());
        self.total_bytes += chunk.text.len();
        self.total_graphemes += chunk.graphemes;
        self.total_utf16 += chunk.utf16_units;
        self.chunks.push(chunk);
    }

    fn rebuild_after_insert(&mut self, chunk: usize, byte: usize, inserted: &str) {
        let absolute = self.chunks[..chunk].iter().map(|c| c.text.len()).sum::<usize>() + byte;
        let mut flat = self.to_flat_string();
        flat.insert_str(absolute, inserted);
        *self = Self::from_str(&flat);
    }

    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }

    pub fn len_bytes(&self) -> usize {
        self.total_bytes
    }

    pub fn len_graphemes(&self) -> usize {
        self.total_graphemes
    }

    pub fn len_utf16(&self) -> usize {
        self.total_utf16
    }

    pub fn to_flat_string(&self) -> String {
        let mut out = String::with_capacity(self.total_bytes);
        for c in &self.chunks {
            out.push_str(&c.text);
        }
        out
    }

    pub fn insert_at_grapheme(&mut self, grapheme_idx: usize, inserted: &str) -> Result<()> {
        if grapheme_idx > self.total_graphemes {
            return Err(PrefixPilotError::new(
                ErrorCode::InvalidOffset,
                format!(
                    "rope grapheme index {} > total {}",
                    grapheme_idx, self.total_graphemes
                ),
            ));
        }
        if inserted.is_empty() {
            return Ok(());
        }
        if self.chunks.is_empty() {
            *self = Self::from_str(inserted);
            return Ok(());
        }
        let mut acc_g = 0usize;
        let mut target_c = self.chunks.len() - 1;
        let mut local_g = self.chunks[target_c].graphemes;
        for (idx, chunk) in self.chunks.iter().enumerate() {
            if grapheme_idx <= acc_g + chunk.graphemes {
                target_c = idx;
                local_g = grapheme_idx - acc_g;
                break;
            }
            acc_g += chunk.graphemes;
        }

        let old_chunk = &self.chunks[target_c];
        let mut byte_off = old_chunk.text.len();
        for (g_i, (b_i, _)) in old_chunk.text.grapheme_indices(true).enumerate() {
            if g_i == local_g {
                byte_off = b_i;
                break;
            }
        }
        // Arbitrary Unicode can link across a seam and regional-indicator
        // parity can change an entire run. A conservative global fallback
        // keeps exact segmentation whenever local context is not provable.
        // Pure ASCII neighboring chunks cannot carry that context; CRLF is
        // their only multi-scalar cluster and both seams are checked below.
        let left = target_c.checked_sub(1).and_then(|i| self.chunks.get(i));
        let right = self.chunks.get(target_c + 1);
        if !inserted.is_ascii()
            || !old_chunk.text.is_ascii()
            || !left.is_none_or(|chunk| chunk.text.is_ascii())
            || !right.is_none_or(|chunk| chunk.text.is_ascii())
        {
            self.rebuild_after_insert(target_c, byte_off, inserted);
            return Ok(());
        }

        let mut next_text = old_chunk.text.clone();
        next_text.insert_str(byte_off, inserted);
        if (left.is_some_and(|chunk| chunk.text.ends_with('\r')) && next_text.starts_with('\n'))
            || (next_text.ends_with('\r') && right.is_some_and(|chunk| chunk.text.starts_with('\n')))
        {
            self.rebuild_after_insert(target_c, byte_off, inserted);
            return Ok(());
        }

        self.total_bytes -= old_chunk.text.len();
        self.total_graphemes -= old_chunk.graphemes;
        self.total_utf16 -= old_chunk.utf16_units;

        if next_text.len() > MAX_CHUNK_BYTES {
            let sub = Self::from_str(&next_text);
            self.total_bytes += sub.total_bytes;
            self.total_graphemes += sub.total_graphemes;
            self.total_utf16 += sub.total_utf16;
            self.chunks.splice(target_c..=target_c, sub.chunks);
        } else {
            let nc = RopeChunk::new(next_text);
            self.total_bytes += nc.text.len();
            self.total_graphemes += nc.graphemes;
            self.total_utf16 += nc.utf16_units;
            self.chunks[target_c] = nc;
        }
        Ok(())
    }

    pub fn slice_grapheme_window(&self, start_g: usize, end_g: usize) -> String {
        if start_g >= end_g || start_g >= self.total_graphemes {
            return String::new();
        }
        let end_clamped = end_g.min(self.total_graphemes);
        let mut acc_g = 0usize;
        let mut out = String::new();
        for chunk in &self.chunks {
            let c_end = acc_g + chunk.graphemes;
            if c_end <= start_g {
                acc_g = c_end;
                continue;
            }
            if acc_g >= end_clamped {
                break;
            }
            let local_start = start_g.saturating_sub(acc_g);
            let local_end = (end_clamped - acc_g).min(chunk.graphemes);
            for (i, g) in chunk.text.graphemes(true).enumerate() {
                if i >= local_start && i < local_end {
                    out.push_str(g);
                }
            }
            acc_g = c_end;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn compare_flat(rope: &ChunkedRope, expected: &str, seam: usize) {
        let graphemes: Vec<&str> = expected.graphemes(true).collect();
        assert_eq!(rope.to_flat_string(), expected);
        assert_eq!(rope.len_bytes(), expected.len());
        assert_eq!(rope.len_utf16(), expected.encode_utf16().count());
        assert_eq!(rope.len_graphemes(), graphemes.len());
        for start in seam.saturating_sub(4)..(seam + 5).min(graphemes.len()) {
            let end = (start + 3).min(graphemes.len());
            assert_eq!(
                rope.slice_grapheme_window(start, end),
                graphemes[start..end].concat()
            );
        }
    }

    fn check_insert(mut text: String, at: usize, inserted: &str) {
        let mut rope = ChunkedRope::from_str(&text);
        let byte = text.grapheme_indices(true).nth(at).map_or(text.len(), |(b, _)| b);
        text.insert_str(byte, inserted);
        rope.insert_at_grapheme(at, inserted).unwrap();
        compare_flat(&rope, &text, at);
    }

    #[test]
    fn rope_preserves_crlf_across_chunk_seams() {
        let text = "a".repeat(2049) + "\n" + &"b".repeat(3000);
        check_insert(text, 2049, "\r");
    }

    #[test]
    fn rope_preserves_combining_zwj_and_regional_indicator_seams() {
        check_insert("a".repeat(2048) + "\n\u{0301}" + &"b".repeat(3000), 2049, "e");
        check_insert("a".repeat(2049) + "👩" + &"b".repeat(3000), 2049, "👨\u{200d}");
        check_insert("a".repeat(2049) + &"🇦".repeat(2048) + "!", 2049, "🇧");
    }

    #[test]
    fn rope_ascii_edits_match_whole_text_across_many_chunks() {
        let mut text = "line abc\n".repeat(16_000);
        let mut rope = ChunkedRope::from_str(&text);
        for (at, inserted) in [(2048, "Q"), (4096, "\r\n"), (50_000, "xy"), (0, "z")] {
            let byte = text.grapheme_indices(true).nth(at).unwrap().0;
            text.insert_str(byte, inserted);
            rope.insert_at_grapheme(at, inserted).unwrap();
            compare_flat(&rope, &text, at);
        }
        assert!(rope.chunk_count() > 40);
    }

    #[test]
    fn rope_insert_keeps_large_clusters_atomic() {
        let text = "a".repeat(2048) + "e" + &"\u{0301}".repeat(3000) + "!";
        let mut rope = ChunkedRope::from_str(&text);
        compare_flat(&rope, &text, 2048);
        rope.insert_at_grapheme(2049, "x").unwrap();
        let mut expected = text;
        let end = expected.grapheme_indices(true).nth(2049).unwrap().0;
        expected.insert(end, 'x');
        compare_flat(&rope, &expected, 2049);
    }
}
