use crate::kv_cache::IncrementalKvCache;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactionOutcome {
    pub original_len: usize,
    pub compacted_len: usize,
    pub sink_tokens_preserved: usize,
    pub dropped_middle_tokens: usize,
}

/// Attention-sink sliding-window KV cache compactor. When long-document context
/// approaches `max_seq_len`, preserves `[0..sink_len]` (e.g., `<bos>`, `<mode>`,
/// `<lang>` control anchors) plus the most recent `tail_len` tokens, keeping cache
/// memory and attention compute strictly bounded.
pub struct KvWindowCompactor;

impl KvWindowCompactor {
    pub fn compact_if_needed(
        kv: &mut IncrementalKvCache,
        sink_len: usize,
        target_len: usize,
    ) -> Option<CompactionOutcome> {
        let orig_len = kv.cached_tokens.len();
        if orig_len <= target_len || target_len <= sink_len + 2 {
            return None;
        }
        let sink = sink_len.min(orig_len);
        let tail_keep = target_len.saturating_sub(sink);
        let drop_end = orig_len.saturating_sub(tail_keep);
        if drop_end <= sink {
            return None;
        }

        let mut next_tokens = Vec::with_capacity(sink + tail_keep);
        next_tokens.extend_from_slice(&kv.cached_tokens[..sink]);
        next_tokens.extend_from_slice(&kv.cached_tokens[drop_end..]);

        for layer in &mut kv.layers {
            let d = layer.d_model;
            let mut next_k = Vec::with_capacity((sink + tail_keep) * d);
            let mut next_v = Vec::with_capacity((sink + tail_keep) * d);
            next_k.extend_from_slice(&layer.keys[..sink * d]);
            next_k.extend_from_slice(&layer.keys[drop_end * d..orig_len * d]);
            next_v.extend_from_slice(&layer.values[..sink * d]);
            next_v.extend_from_slice(&layer.values[drop_end * d..orig_len * d]);
            layer.keys = next_k;
            layer.values = next_v;
            layer.len = sink + tail_keep;
        }

        kv.cached_tokens = next_tokens;
        kv.stats.current_seq_len = kv.cached_tokens.len();
        kv.stats.allocated_bytes = kv.layers.iter().map(|l| l.byte_size()).sum();

        Some(CompactionOutcome {
            original_len: orig_len,
            compacted_len: kv.cached_tokens.len(),
            sink_tokens_preserved: sink,
            dropped_middle_tokens: drop_end - sink,
        })
    }
}
