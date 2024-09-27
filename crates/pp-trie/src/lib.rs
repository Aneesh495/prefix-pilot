#![allow(unknown_lints, clippy::needless_range_loop, clippy::too_many_arguments, clippy::manual_is_multiple_of)]

pub mod ahocorasick_filter;
pub mod bloom_filter;
pub mod cache;
pub mod contextual_bias;
pub mod dawg;
pub mod error_model;
pub mod fst_index;
pub mod fuzzy_automaton;
pub mod fuzzy_nfa;
pub mod kneser_ney;
pub mod morphology;
pub mod ngram;
pub mod packed_trie;
pub mod phonetic;
pub mod phrase_trie;
pub mod radix_trie;
pub mod spell_rules;
pub mod suffix_array;
pub mod symbol_trie;
pub mod trie_compactor;

pub use ahocorasick_filter::{AhoCorasickScanner, PatternMatch};
pub use bloom_filter::LexiconMembershipFilter;
pub use cache::{BoundedPredictionCache, CacheKey, CacheTelemetry};
pub use contextual_bias::ContextualTopicBias;
pub use dawg::{CompactDawg, DawgNode, DawgStats};
pub use error_model::{FuzzyErrorModel, RepairCandidate};
pub use fst_index::{FstIndexStats, IndexedLexicon, LexiconEntry, TermBlock};
pub use fuzzy_automaton::{AutomatonHit, FuzzyTrieAutomaton};
pub use fuzzy_nfa::BitVecLevenshteinAutomaton;
pub use kneser_ney::ModifiedKneserNey;
pub use morphology::{InflectionCandidate, MorphologyExpander};
pub use ngram::{FrequencyBaseline, NgramBaseline};
pub use packed_trie::{PackedTrieCodec, TrieMemoryAudit, PACKED_TRIE_MAGIC};
pub use phonetic::{phonetic_similarity, phonetic_skeleton, PhoneticHint};
pub use phrase_trie::{PhraseContinuationTrie, PhraseMatch};
pub use radix_trie::{CompactRadixTrie, TrieEntry, TrieMatch};
pub use spell_rules::{SpellRuleEngine, SpellRuleMatch};
pub use suffix_array::{SubstringMatch, SuffixArrayCorpus};
pub use symbol_trie::{CodeSymbolIndex, SymbolEntry, SymbolMatch};
pub use trie_compactor::{CompactionPolicy, TrieCompactionReport, TrieCompactor, TrieDeltaPatch};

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

    #[test]
    fn phonetic_packed_trie_kneser_ney_and_symbol_index() {
        let (sim, exact) = phonetic_similarity("fone", "phone");
        assert!(exact && sim == 1.0);

        let mut trie = CompactRadixTrie::default();
        trie.insert("incremental", 10, 100, InputMode::Technical, LanguageTag::English);
        let (bytes, audit) = PackedTrieCodec::encode(&trie).unwrap();
        assert_eq!(audit.entry_count, 1);
        let decoded = PackedTrieCodec::decode(&bytes).unwrap();
        assert_eq!(decoded.len(), 1);

        let mut kn = ModifiedKneserNey::default();
        kn.train(&["validate config before mutating state", "validate schema before commit"]);
        assert!(kn.prob_trigram(Some("validate"), Some("config"), "before") > 0.01);

        let mut syms = CodeSymbolIndex::new();
        syms.ingest_code_snippet("engine.apply_insert(&text); engine.apply_delete(1, 0);");
        let hits = syms.query_symbols("apply_", Some("engine"), 4);
        assert_eq!(hits.len(), 2);

        let dawg = CompactDawg::from_sorted_terms(&[
            ("validation", 10),
            ("validations", 5),
            ("verification", 10),
            ("verifications", 5),
        ]);
        assert!(dawg.contains("verification"));
        assert!(dawg.stats().compression_ratio > 1.0);

        let stem = MorphologyExpander::stem("configurations", LanguageTag::English);
        assert_eq!(stem, "configur");

        let mut trie2 = CompactRadixTrie::default();
        trie2.insert("configuration", 30, 100, InputMode::Prose, LanguageTag::English);
        trie2.insert("confirmation", 15, 100, InputMode::Prose, LanguageTag::English);
        let auto_hits = FuzzyTrieAutomaton::search(&trie2, "configuraton", 2, 3);
        assert_eq!(auto_hits[0].surface, "configuration");

        let mut pt = PhraseContinuationTrie::default();
        pt.observe_document("validate config before mutating state", InputMode::Technical);
        let ph = pt.predict_phrase_continuations(Some("validate"), "con", InputMode::Technical, 3);
        assert!(!ph.is_empty());

        let rules = SpellRuleEngine::new();
        assert_eq!(rules.check_token("dont", InputMode::Prose).unwrap().replacement, "don't");
        assert!(rules.check_token("dont", InputMode::Code).is_none());

        let sa = SuffixArrayCorpus::build("incremental prefix kv cache and trie");
        let hits = sa.search_continuations("prefix", 18, 3);
        assert_eq!(hits.len(), 1);
        assert!(hits[0].snippet.starts_with("prefix kv"));

        let mut bias = ContextualTopicBias::default();
        bias.observe_context_window("incremental prefix caching verification");
        assert!(bias.score_term("incremental") > 0.0);

        let mut bloom = LexiconMembershipFilter::with_capacity(256, 12);
        bloom.insert("incremental");
        bloom.insert("telemetry");
        assert!(bloom.probably_contains("incremental"));
        assert!(bloom.probably_contains("telemetry"));
        assert!(!bloom.probably_contains("zzzz_not_inserted_xyz"));

        let mut big = CompactRadixTrie::new(3600.0);
        big.insert("persistent", 50, 35_000, InputMode::Technical, LanguageTag::English);
        big.insert("ephemeral_old", 1, 1, InputMode::Prose, LanguageTag::English);
        let pol = CompactionPolicy {
            max_retained_entries: 16,
            min_decayed_weight: 0.2,
            half_life_sec: 3600.0,
            preserve_top_per_mode: 0,
        };
        let (compacted, rep) = TrieCompactor::compact(&big, &pol, 36_000);
        assert_eq!(rep.entries_after, 1);
        assert!(TrieCompactor::estimate_heap_bytes(&compacted) > 0);
        let patch = TrieCompactor::diff_snapshots(&big, &compacted);
        assert_eq!(patch.removed_surfaces, vec!["ephemeral_old".to_string()]);

        let nfa = BitVecLevenshteinAutomaton::new("configuraton", 2);
        assert_eq!(nfa.match_within_distance("configuration"), Some(1));
        assert!(nfa.match_within_distance("verification").is_none());
        let matches = nfa.filter_candidates(&[("configuration", 50), ("confirm", 20)], 2);
        assert_eq!(matches[0].0, "configuration");

        let scanner = AhoCorasickScanner::build(&["sk-", "AKIA", "ghp_"]);
        let hits = scanner.find_all("token ghp_abc123 and key sk-999");
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].pattern, "ghp_");

        let idx_lex = IndexedLexicon::build(
            vec![
                LexiconEntry { term: "incremental".into(), payload_score: 9.0, frequency: 40 },
                LexiconEntry { term: "indexed".into(), payload_score: 6.0, frequency: 20 },
                LexiconEntry { term: "telemetry".into(), payload_score: 8.0, frequency: 30 },
            ],
            4,
        );
        assert!(idx_lex.contains_exact("incremental"));
        assert_eq!(idx_lex.prefix_range("in", 4).len(), 2);
    }
}
