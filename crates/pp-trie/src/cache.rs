use pp_types::{CasePolicy, InputMode, PredictionBatch};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CacheKey {
    pub context_tail: String,
    pub mode: InputMode,
    pub case_policy: CasePolicy,
    pub origin_scope: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CacheTelemetry {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub current_bytes: usize,
    pub max_bytes: usize,
    pub entries: usize,
}

struct CachedEntry {
    batch: PredictionBatch,
    approx_bytes: usize,
}

/// Bounded memory LRU prediction cache. Never stores suppressed or private batches.
pub struct BoundedPredictionCache {
    max_bytes: usize,
    current_bytes: usize,
    map: HashMap<CacheKey, CachedEntry>,
    lru_order: VecDeque<CacheKey>,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl BoundedPredictionCache {
    pub fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes: max_bytes.max(1024),
            current_bytes: 0,
            map: HashMap::new(),
            lru_order: VecDeque::new(),
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    pub fn get(&mut self, key: &CacheKey) -> Option<PredictionBatch> {
        if let Some(entry) = self.map.get(key) {
            self.hits += 1;
            let batch = entry.batch.clone();
            self.touch(key);
            Some(batch)
        } else {
            self.misses += 1;
            None
        }
    }

    pub fn insert(&mut self, key: CacheKey, batch: PredictionBatch) {
        if batch.candidates.is_empty() {
            return;
        }
        let approx_bytes = Self::estimate_bytes(&key, &batch);
        if approx_bytes > self.max_bytes {
            return;
        }
        if let Some(old) = self.map.remove(&key) {
            self.current_bytes = self.current_bytes.saturating_sub(old.approx_bytes);
            self.lru_order.retain(|k| k != &key);
        }
        while self.current_bytes + approx_bytes > self.max_bytes {
            if let Some(evict_key) = self.lru_order.pop_front() {
                if let Some(evicted) = self.map.remove(&evict_key) {
                    self.current_bytes = self.current_bytes.saturating_sub(evicted.approx_bytes);
                    self.evictions += 1;
                }
            } else {
                break;
            }
        }
        self.current_bytes += approx_bytes;
        self.lru_order.push_back(key.clone());
        self.map.insert(
            key,
            CachedEntry {
                batch,
                approx_bytes,
            },
        );
    }

    /// Invalidates all cached predictions for `origin_scope` (called on vault purge).
    pub fn invalidate_scope(&mut self, origin_scope: &str) {
        let keys_to_remove: Vec<CacheKey> = self
            .map
            .keys()
            .filter(|k| k.origin_scope == origin_scope)
            .cloned()
            .collect();
        for k in keys_to_remove {
            if let Some(removed) = self.map.remove(&k) {
                self.current_bytes = self.current_bytes.saturating_sub(removed.approx_bytes);
            }
            self.lru_order.retain(|item| item != &k);
        }
    }

    pub fn clear(&mut self) {
        self.map.clear();
        self.lru_order.clear();
        self.current_bytes = 0;
    }

    pub fn telemetry(&self) -> CacheTelemetry {
        CacheTelemetry {
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
            current_bytes: self.current_bytes,
            max_bytes: self.max_bytes,
            entries: self.map.len(),
        }
    }

    fn touch(&mut self, key: &CacheKey) {
        self.lru_order.retain(|k| k != key);
        self.lru_order.push_back(key.clone());
    }

    fn estimate_bytes(key: &CacheKey, batch: &PredictionBatch) -> usize {
        let mut size = key.context_tail.len() + key.origin_scope.len() + 128;
        for c in &batch.candidates {
            size += c.candidate_id.len() + c.insert_text.len() + c.display_text.len() + 96;
        }
        size
    }
}
