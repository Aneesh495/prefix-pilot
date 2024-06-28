use pp_trie::{BoundedPredictionCache, CacheKey, CompactRadixTrie};
use pp_types::{CasePolicy, FieldContext, InputMode, LanguageTag, PredictionBatch};
use pp_unicode::analyze_cursor_context;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};

/// One speculatively warmed next-keystroke prefix prediction entry.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PrefetchEntry {
    pub predicted_next_char: String,
    pub extended_prefix: String,
    pub cache_key_hash: String,
    pub source_confidence: f64,
    pub timestamp_ms: u64,
}

/// Telemetry counters quantifying speculative lookahead hit rates vs wasted warms.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PrefetchStats {
    pub plans_generated: u64,
    pub cache_slots_warmed: u64,
    pub prefetch_hits: u64,
    pub prefetch_misses: u64,
    pub invalidated_on_jump: u64,
}

impl PrefetchStats {
    pub fn hit_rate(&self) -> f64 {
        let total = self.prefetch_hits + self.prefetch_misses;
        if total == 0 {
            0.0
        } else {
            self.prefetch_hits as f64 / total as f64
        }
    }
}

/// Speculative next-keystroke cache warmer that inspects the top emitted candidates
/// and active partial prefix, predicts up to `max_fanout` likely next graphemes,
/// and records warmed hypotheses so consecutive typing strikes precomputed slots.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PredictivePrefetcher {
    pub max_fanout: usize,
    pub max_ring_entries: usize,
    recent_slots: VecDeque<PrefetchEntry>,
    warmed_by_text_key: HashMap<String, Vec<PrefetchEntry>>,
    pub stats: PrefetchStats,
}

impl Default for PredictivePrefetcher {
    fn default() -> Self {
        Self {
            max_fanout: 3,
            max_ring_entries: 64,
            recent_slots: VecDeque::new(),
            warmed_by_text_key: HashMap::new(),
            stats: PrefetchStats::default(),
        }
    }
}

impl PredictivePrefetcher {
    pub fn new(max_fanout: usize, max_ring_entries: usize) -> Self {
        Self {
            max_fanout: max_fanout.clamp(1, 8),
            max_ring_entries: max_ring_entries.max(8),
            recent_slots: VecDeque::new(),
            warmed_by_text_key: HashMap::new(),
            stats: PrefetchStats::default(),
        }
    }

    /// Generates speculative lookahead entries after `batch` was shown at cursor state
    /// `(left_context, right_context)`, warming derived sub-prefix cache keys inside `cache`.
    pub fn warm_from_batch(
        &mut self,
        left_context: &str,
        right_context: &str,
        context: &FieldContext,
        case_policy: CasePolicy,
        trie: &CompactRadixTrie,
        batch: &PredictionBatch,
        cache: &mut BoundedPredictionCache,
        now_ts_ms: u64,
    ) -> Vec<PrefetchEntry> {
        let _ = right_context;
        if batch.candidates.is_empty() || context.private_mode || context.is_password || context.is_hidden {
            return Vec::new();
        }
        self.stats.plans_generated += 1;

        let cur = analyze_cursor_context(
            left_context,
            left_context.len(),
            false,
            false,
            context.mode,
            context.language,
        );

        let mut next_chars: Vec<(String, f64)> = Vec::new();
        // 1. Derive most likely next characters from top displayed candidates
        for cand in batch.candidates.iter().take(self.max_fanout * 2) {
            if let Some(next_ch) = cand.insert_text.chars().next() {
                if !next_ch.is_control() {
                    let s = next_ch.to_string();
                    if !next_chars.iter().any(|(c, _)| c == &s) {
                        next_chars.push((s, cand.confidence as f64));
                    }
                }
            }
        }
        // 2. Supplement with frequent trie extensions on current prefix if room remains
        if next_chars.len() < self.max_fanout && !cur.left_prefix.is_empty() {
            let hits = trie.query_prefix(
                &cur.left_prefix,
                now_ts_ms / 1000,
                context.mode,
                CasePolicy::SmartCase,
                8,
            );
            for h in hits {
                if h.surface.len() > cur.left_prefix.len() {
                    if let Some(next_ch) = h.surface[cur.left_prefix.len()..].chars().next() {
                        let s = next_ch.to_string();
                        if !next_chars.iter().any(|(c, _)| c == &s) {
                            next_chars.push((s, h.score.clamp(0.05, 0.99)));
                        }
                    }
                }
                if next_chars.len() >= self.max_fanout {
                    break;
                }
            }
        }

        next_chars.truncate(self.max_fanout);
        let mut created = Vec::with_capacity(next_chars.len());
        let mut cache_hit_entries = Vec::new();

        for (ch, conf) in next_chars {
            let mut next_left = String::with_capacity(left_context.len() + ch.len());
            next_left.push_str(left_context);
            next_left.push_str(&ch);

            let key = CacheKey {
                context_tail: suffix_window(&next_left, 48),
                mode: context.mode,
                case_policy,
                origin_scope: context.origin_scope.clone(),
            };

            // Filter current batch down to candidates consistent with typing `ch`
            let mut shifted_cands = Vec::new();
            for c in &batch.candidates {
                if let Some(rest) = c.insert_text.strip_prefix(&ch) {
                    if !rest.is_empty() && c.replace_left_bytes == 0 {
                        let mut nc = c.clone();
                        nc.insert_text = rest.to_string();
                        nc.net_grapheme_gain = rest.chars().count();
                        shifted_cands.push(nc);
                    }
                }
            }
            if !shifted_cands.is_empty() {
                let mut shifted_batch = batch.clone();
                shifted_batch.batch_id = format!("{}_pf_{}", batch.batch_id, created.len() + 1);
                shifted_batch.cursor_byte += ch.len();
                shifted_batch.cursor_grapheme += 1;
                shifted_batch.candidates = shifted_cands;
                cache.insert(key, shifted_batch);
                self.stats.cache_slots_warmed += 1;
            }

            let extended_prefix = format!("{}{}", cur.left_prefix, ch);
            let entry = PrefetchEntry {
                predicted_next_char: ch,
                extended_prefix,
                cache_key_hash: format!("{:016x}", fnv_hash(&next_left)),
                source_confidence: conf,
                timestamp_ms: now_ts_ms,
            };
            while self.recent_slots.len() >= self.max_ring_entries {
                self.recent_slots.pop_front();
            }
            self.recent_slots.push_back(entry.clone());
            created.push(entry.clone());
            cache_hit_entries.push(entry);
        }

        if !cache_hit_entries.is_empty() {
            let parent_key = format!("{:016x}", fnv_hash(left_context));
            self.warmed_by_text_key.insert(parent_key, cache_hit_entries);
            if self.warmed_by_text_key.len() > 128 {
                if let Some(k) = self.warmed_by_text_key.keys().next().cloned() {
                    self.warmed_by_text_key.remove(&k);
                }
            }
        }
        created
    }

    /// Evaluates whether the newly arrived `(left_context)` matches a previously warmed slot.
    pub fn observe_step(&mut self, prev_left: &str, current_left: &str, mode: InputMode, lang: LanguageTag) -> bool {
        let _ = (mode, lang);
        if current_left.len() == prev_left.len() + 1 && current_left.starts_with(prev_left) {
            let typed = &current_left[prev_left.len()..];
            let key = format!("{:016x}", fnv_hash(prev_left));
            if let Some(entries) = self.warmed_by_text_key.get(&key) {
                if entries.iter().any(|e| e.predicted_next_char == typed) {
                    self.stats.prefetch_hits += 1;
                    return true;
                }
            }
            self.stats.prefetch_misses += 1;
        }
        false
    }

    pub fn invalidate_on_cursor_jump(&mut self) {
        self.warmed_by_text_key.clear();
        self.stats.invalidated_on_jump += 1;
    }

    pub fn recent_slots(&self) -> Vec<PrefetchEntry> {
        self.recent_slots.iter().cloned().collect()
    }
}

fn suffix_window(s: &str, max_chars: usize) -> String {
    let chars: Vec<char> = s.chars().collect();
    if chars.len() <= max_chars {
        s.to_string()
    } else {
        chars[chars.len() - max_chars..].iter().collect()
    }
}

fn fnv_hash(s: &str) -> u64 {
    let mut h = 0xcbf29ce484222325_u64;
    for &b in s.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}
