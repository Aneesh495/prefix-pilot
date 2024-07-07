use crate::radix_trie::{CompactRadixTrie, TrieEntry};
use pp_types::{InputMode, LanguageTag};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

/// Policy governing memory-bounded pruning and tail-folding of a `CompactRadixTrie`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompactionPolicy {
    pub max_retained_entries: usize,
    pub min_decayed_weight: f64,
    pub half_life_sec: f64,
    pub preserve_top_per_mode: usize,
}

impl Default for CompactionPolicy {
    fn default() -> Self {
        Self {
            max_retained_entries: 50_000,
            min_decayed_weight: 0.05,
            half_life_sec: 168.0 * 3600.0,
            preserve_top_per_mode: 256,
        }
    }
}

/// Summary comparing trie size and node count before and after compaction.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrieCompactionReport {
    pub entries_before: usize,
    pub entries_after: usize,
    pub nodes_before: usize,
    pub nodes_after: usize,
    pub pruned_entries: usize,
    pub preserved_by_mode_quota: usize,
    pub estimated_bytes_saved: usize,
}

/// Incremental synchronization patch between an older and newer `CompactRadixTrie` snapshot.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrieDeltaPatch {
    pub upserted: Vec<TrieEntry>,
    pub removed_surfaces: Vec<String>,
}

/// Compact radix trie memory manager supporting decayed frequency pruning,
/// quota-guaranteed per-mode retention, and delta patch generation.
pub struct TrieCompactor;

impl TrieCompactor {
    pub fn compact(
        trie: &CompactRadixTrie,
        policy: &CompactionPolicy,
        now_ts_sec: u64,
    ) -> (CompactRadixTrie, TrieCompactionReport) {
        let raw_entries = trie.entries();
        let entries_before = raw_entries.len();
        let nodes_before = trie.node_count();

        let mut scored: Vec<(&TrieEntry, f64)> = raw_entries
            .into_iter()
            .map(|e| {
                let elapsed = now_ts_sec.saturating_sub(e.last_seen_ts_sec) as f64;
                let decay = 0.5_f64.powf(elapsed / policy.half_life_sec.max(60.0));
                let eff = (e.frequency as f64 * 0.35 + e.recency_weight) * decay;
                (e, eff)
            })
            .collect();

        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.surface.cmp(&b.0.surface)));

        // Guarantee at least `preserve_top_per_mode` high-value entries in each InputMode bucket
        let mut protected: HashSet<String> = HashSet::new();
        let mut preserved_by_mode_quota = 0usize;
        if policy.preserve_top_per_mode > 0 {
            for bit in 0..5 {
                let mask = 1u8 << bit;
                let mut mode_count = 0usize;
                for (e, _) in &scored {
                    if (e.mode_mask & mask) != 0 {
                        if protected.insert(e.surface.clone()) {
                            preserved_by_mode_quota += 1;
                        }
                        mode_count += 1;
                        if mode_count >= policy.preserve_top_per_mode {
                            break;
                        }
                    }
                }
            }
        }

        let mut retained: Vec<(&TrieEntry, f64)> = Vec::new();
        for (e, score) in scored {
            if retained.len() >= policy.max_retained_entries {
                break;
            }
            if score >= policy.min_decayed_weight || protected.contains(&e.surface) {
                retained.push((e, score));
            }
        }

        let mut rebuilt = CompactRadixTrie::new(policy.half_life_sec);
        for (e, _) in &retained {
            for mode in decode_modes(e.mode_mask) {
                rebuilt.insert(&e.surface, e.frequency, e.last_seen_ts_sec, mode, e.language);
            }
        }

        let entries_after = rebuilt.len();
        let nodes_after = rebuilt.node_count();
        let pruned_entries = entries_before.saturating_sub(entries_after);
        let avg_entry_bytes = 96usize;
        let bytes_per_node = 48usize;
        let estimated_bytes_saved = pruned_entries * avg_entry_bytes
            + nodes_before.saturating_sub(nodes_after) * bytes_per_node;

        (
            rebuilt,
            TrieCompactionReport {
                entries_before,
                entries_after,
                nodes_before,
                nodes_after,
                pruned_entries,
                preserved_by_mode_quota,
                estimated_bytes_saved,
            },
        )
    }

    /// Computes minimal surface-level delta needed to synchronize `old` to `new`.
    pub fn diff_snapshots(old: &CompactRadixTrie, new: &CompactRadixTrie) -> TrieDeltaPatch {
        let old_map: HashMap<String, TrieEntry> = old
            .entries()
            .into_iter()
            .map(|e| (e.surface.clone(), e.clone()))
            .collect();
        let new_entries = new.entries();
        let new_surfaces: HashSet<String> = new_entries.iter().map(|e| e.surface.clone()).collect();

        let mut upserted = Vec::new();
        for ne in new_entries {
            match old_map.get(&ne.surface) {
                Some(oe) if oe.frequency == ne.frequency && oe.mode_mask == ne.mode_mask => {}
                _ => upserted.push(ne.clone()),
            }
        }
        let mut removed_surfaces: Vec<String> = old_map
            .keys()
            .filter(|k| !new_surfaces.contains(*k))
            .cloned()
            .collect();
        removed_surfaces.sort();

        TrieDeltaPatch {
            upserted,
            removed_surfaces,
        }
    }

    /// Estimates heap footprint of all radix nodes and stored lexemes in bytes.
    pub fn estimate_heap_bytes(trie: &CompactRadixTrie) -> usize {
        let mut total = std::mem::size_of::<CompactRadixTrie>();
        for idx in 0..trie.node_count() {
            let n = trie.node(idx);
            total += std::mem::size_of::<crate::radix_trie::TrieNode>()
                + n.edge.capacity()
                + n.children.capacity() * std::mem::size_of::<usize>();
            if let Some(ref t) = n.terminal {
                total += t.surface.capacity() + t.folded.capacity();
            }
        }
        total
    }

    /// Re-indexes only entries matching `language`, useful for scoped multilingual export.
    pub fn filter_by_language(trie: &CompactRadixTrie, language: LanguageTag) -> CompactRadixTrie {
        let mut sub = CompactRadixTrie::default();
        for e in trie.entries() {
            if e.language == language {
                for m in decode_modes(e.mode_mask) {
                    sub.insert(&e.surface, e.frequency, e.last_seen_ts_sec, m, e.language);
                }
            }
        }
        sub
    }
}

fn decode_modes(mask: u8) -> Vec<InputMode> {
    let all = [
        (1 << 0, InputMode::Prose),
        (1 << 1, InputMode::Code),
        (1 << 2, InputMode::EmailForm),
        (1 << 3, InputMode::Multilingual),
        (1 << 4, InputMode::Technical),
    ];
    let mut out = Vec::new();
    for (bit, mode) in all {
        if (mask & bit) != 0 {
            out.push(mode);
        }
    }
    if out.is_empty() {
        out.push(InputMode::Prose);
    }
    out
}
