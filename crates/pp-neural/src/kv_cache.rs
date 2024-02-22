use serde::{Deserialize, Serialize};

/// Per-layer Key and Value cache rows (`seq_len` entries of width `d_model`).
#[derive(Debug, Clone)]
pub struct LayerKv {
    pub keys: Vec<f32>,
    pub values: Vec<f32>,
    pub d_model: usize,
    pub len: usize,
}

impl LayerKv {
    pub fn new(d_model: usize, max_seq_len: usize) -> Self {
        Self {
            keys: Vec::with_capacity(max_seq_len * d_model),
            values: Vec::with_capacity(max_seq_len * d_model),
            d_model,
            len: 0,
        }
    }

    pub fn truncate(&mut self, new_len: usize) {
        if new_len < self.len {
            let cut = new_len * self.d_model;
            self.keys.truncate(cut);
            self.values.truncate(cut);
            self.len = new_len;
        }
    }

    pub fn push_row(&mut self, k_row: &[f32], v_row: &[f32]) {
        debug_assert_eq!(k_row.len(), self.d_model);
        debug_assert_eq!(v_row.len(), self.d_model);
        self.keys.extend_from_slice(k_row);
        self.values.extend_from_slice(v_row);
        self.len += 1;
    }

    #[inline]
    pub fn key_at(&self, pos: usize) -> &[f32] {
        let s = pos * self.d_model;
        &self.keys[s..s + self.d_model]
    }

    #[inline]
    pub fn value_at(&self, pos: usize) -> &[f32] {
        let s = pos * self.d_model;
        &self.values[s..s + self.d_model]
    }

    pub fn byte_size(&self) -> usize {
        (self.keys.capacity() + self.values.capacity()) * std::mem::size_of::<f32>()
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct KvCacheStats {
    pub cache_queries: u64,
    pub prefix_hits: u64,
    pub full_invalidations: u64,
    pub total_reused_tokens: u64,
    pub total_recomputed_tokens: u64,
    pub current_seq_len: usize,
    pub allocated_bytes: usize,
}

/// Stable incremental prefix KV cache. On each edit or cursor move, compares
/// the new prompt token sequence against the cached sequence, reuses the exact
/// longest matching prefix (`0..lcp_len`), and recomputes only `lcp_len..`.
#[derive(Debug, Clone)]
pub struct IncrementalKvCache {
    pub max_seq_len: usize,
    pub n_layers: usize,
    pub d_model: usize,
    pub cached_tokens: Vec<usize>,
    pub layers: Vec<LayerKv>,
    pub stats: KvCacheStats,
}

impl IncrementalKvCache {
    pub fn new(n_layers: usize, d_model: usize, max_seq_len: usize) -> Self {
        let layers = (0..n_layers)
            .map(|_| LayerKv::new(d_model, max_seq_len))
            .collect();
        Self {
            max_seq_len,
            n_layers,
            d_model,
            cached_tokens: Vec::new(),
            layers,
            stats: KvCacheStats::default(),
        }
    }

    /// Aligns the KV cache to the longest common prefix of `new_tokens` and returns
    /// `(reused_prefix_len, suffix_tokens_to_compute)`.
    pub fn prepare_prefix<'a>(&mut self, new_tokens: &'a [usize]) -> (usize, &'a [usize]) {
        self.stats.cache_queries += 1;
        let capped = if new_tokens.len() > self.max_seq_len {
            &new_tokens[new_tokens.len() - self.max_seq_len..]
        } else {
            new_tokens
        };

        // Keep at least 1 token to recompute at the tail if identical so we get logits cleanly,
        // unless we only care about reusing prefix up to len - 1.
        let max_cmp = self.cached_tokens.len().min(capped.len());
        let mut lcp = 0usize;
        while lcp < max_cmp && self.cached_tokens[lcp] == capped[lcp] {
            lcp += 1;
        }
        // If completely identical, rewind 1 token so the final step yields fresh logits
        if lcp == capped.len() && lcp > 0 {
            lcp -= 1;
        }

        if lcp > 0 {
            self.stats.prefix_hits += 1;
        } else if !self.cached_tokens.is_empty() {
            self.stats.full_invalidations += 1;
        }

        self.truncate_to(lcp);
        let suffix = &capped[lcp..];
        self.stats.total_reused_tokens += lcp as u64;
        self.stats.total_recomputed_tokens += suffix.len() as u64;
        (lcp, suffix)
    }

    pub fn truncate_to(&mut self, len: usize) {
        self.cached_tokens.truncate(len);
        for layer in &mut self.layers {
            layer.truncate(len);
        }
        self.stats.current_seq_len = len;
        self.stats.allocated_bytes = self.layers.iter().map(|l| l.byte_size()).sum();
    }

    pub fn commit_token(&mut self, token_id: usize) {
        self.cached_tokens.push(token_id);
        self.stats.current_seq_len = self.cached_tokens.len();
        self.stats.allocated_bytes = self.layers.iter().map(|l| l.byte_size()).sum();
    }

    pub fn reset(&mut self) {
        self.truncate_to(0);
    }
}
