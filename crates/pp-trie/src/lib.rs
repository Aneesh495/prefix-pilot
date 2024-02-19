pub mod cache;
pub mod error_model;
pub mod ngram;
pub mod radix_trie;

pub use cache::{BoundedPredictionCache, CacheKey, CacheTelemetry};
pub use error_model::{FuzzyErrorModel, RepairCandidate};
pub use ngram::{FrequencyBaseline, NgramBaseline};
pub use radix_trie::{CompactRadixTrie, TrieEntry, TrieMatch};

#[cfg(test)]
mod tests {
    use super::*;
    use pp_types::{CasePolicy, InputMode, KeyboardGeometry, KeyboardLayout, LanguageTag};

    #[test]
    fn radix_trie_prefix_and_case_policies() {
        let mut trie = CompactRadixTrie::default();
        trie.insert("authentication", 12, 1000, InputMode::Code, LanguageTag::English);
        trie.insert("Authorize", 8, 1000, InputMode::Code, LanguageTag::English);
        trie.insert("caf\u{00E9}", 5, 1000, InputMode::Multilingual, LanguageTag::French);

        let hits = trie.query_prefix("au", 1010, InputMode::Code, CasePolicy::CaseInsensitive, 5);
        assert_eq!(hits.len(), 2);

        let strict_hits = trie.query_prefix("Au", 1010, InputMode::Code, CasePolicy::CaseSensitive, 5);
        assert_eq!(strict_hits.len(), 1);
        assert_eq!(strict_hits[0].surface, "Authorize");

        // Diacritic-tolerant query finds café from "cafe"
        let dia = trie.query_prefix("cafe", 1010, InputMode::Multilingual, CasePolicy::CaseInsensitive, 5);
        assert_eq!(dia.len(), 1);
        assert_eq!(dia[0].surface, "caf\u{00E9}");
    }

    #[test]
    fn fuzzy_error_model_catches_transposition_and_adjacent_keys() {
        let mut trie = CompactRadixTrie::default();
        trie.insert("receive", 20, 100, InputMode::Prose, LanguageTag::English);
        trie.insert("architecture", 15, 100, InputMode::Technical, LanguageTag::English);

        let geom = KeyboardGeometry::new(KeyboardLayout::Qwerty);
        let repairs = FuzzyErrorModel::suggest_repairs("recieve", &trie, &geom, 2, 3);
        assert!(!repairs.is_empty());
        assert_eq!(repairs[0].replacement, "receive");
        assert_eq!(repairs[0].raw_damerau_distance, 1);
    }
}
