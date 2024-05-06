use pp_trie::{
    phonetic_similarity, CodeSymbolIndex, CompactRadixTrie, FuzzyTrieAutomaton, ModifiedKneserNey,
    PhraseContinuationTrie, SpellRuleEngine,
};
use pp_types::{Candidate, CandidateKind, CandidateSource, InputMode, ScoreBreakdown};
use unicode_segmentation::UnicodeSegmentation;

/// Multi-signal candidate generator fusing Kneser-Ney continuations, PMI phrase
/// collocations, phonetic spelling hints, code symbol subtokens, and deterministic
/// prose spelling rules into `Candidate` records.
pub struct AuxiliarySignalFusion;

impl AuxiliarySignalFusion {
    pub fn collect_auxiliary_candidates(
        prefix: &str,
        prev1: Option<&str>,
        prev2: Option<&str>,
        receiver_hint: Option<&str>,
        mode: InputMode,
        trie: &CompactRadixTrie,
        phrase_trie: &PhraseContinuationTrie,
        kn: &ModifiedKneserNey,
        symbols: &CodeSymbolIndex,
        spell_rules: &SpellRuleEngine,
        start_id: usize,
    ) -> Vec<Candidate> {
        let mut out = Vec::new();
        let mut next_id = start_id;

        if mode == InputMode::Code {
            for sm in symbols.query_symbols(prefix, receiver_hint, 3) {
                if sm.symbol.len() > prefix.len()
                    && sm.symbol.to_lowercase().starts_with(&prefix.to_lowercase())
                {
                    let ins = sm.symbol[prefix.len()..].to_string();
                    next_id += 1;
                    out.push(Candidate {
                        candidate_id: format!("aux_{}", next_id),
                        kind: CandidateKind::WordCompletion,
                        primary_source: CandidateSource::CompactTrie,
                        replace_left_bytes: 0,
                        net_grapheme_gain: ins.graphemes(true).count(),
                        insert_text: ins,
                        display_text: sm.symbol,
                        confidence: 0.65,
                        breakdown: ScoreBreakdown {
                            trie_prior: sm.match_score as f32,
                            domain_match_score: 1.0,
                            suffix_agreement_score: 1.0,
                            lm_log_prob: -4.0,
                            ngram_log_prob: -4.0,
                            ..Default::default()
                        },
                    });
                }
            }
        }

        if let Some(rule) = spell_rules.check_token(prefix, mode) {
            next_id += 1;
            out.push(Candidate {
                candidate_id: format!("aux_{}", next_id),
                kind: CandidateKind::Autocorrect,
                primary_source: CandidateSource::ErrorModel,
                replace_left_bytes: prefix.len(),
                net_grapheme_gain: rule.replacement.graphemes(true).count(),
                insert_text: rule.replacement.clone(),
                display_text: rule.replacement,
                confidence: 0.72,
                breakdown: ScoreBreakdown {
                    edit_distance_cost: 0.35,
                    keyboard_proximity_score: 0.92,
                    domain_match_score: 1.0,
                    suffix_agreement_score: 1.0,
                    lm_log_prob: -3.5,
                    ngram_log_prob: -3.5,
                    ..Default::default()
                },
            });
        }

        for pm in phrase_trie.predict_phrase_continuations(prev1, prefix, mode, 2) {
            if pm.phrase.len() > prefix.len()
                && pm.phrase.to_lowercase().starts_with(&prefix.to_lowercase())
            {
                let ins = pm.phrase[prefix.len()..].to_string();
                let kn_lp = kn.log_prob(prev2, prev1, pm.phrase.split_whitespace().next().unwrap_or(&pm.phrase)) as f32;
                next_id += 1;
                out.push(Candidate {
                    candidate_id: format!("aux_{}", next_id),
                    kind: CandidateKind::PhraseCompletion,
                    primary_source: CandidateSource::SafeCorpus,
                    replace_left_bytes: 0,
                    net_grapheme_gain: ins.graphemes(true).count(),
                    insert_text: ins,
                    display_text: pm.phrase,
                    confidence: 0.58,
                    breakdown: ScoreBreakdown {
                        corpus_bm25_score: pm.pmi_score as f32,
                        ngram_log_prob: kn_lp,
                        lm_log_prob: -4.0,
                        suffix_agreement_score: 1.0,
                        domain_match_score: 0.95,
                        ..Default::default()
                    },
                });
            }
        }

        if prefix.chars().count() >= 4 && out.is_empty() {
            for hit in FuzzyTrieAutomaton::search(trie, prefix, 2, 2) {
                if !hit.surface.eq_ignore_ascii_case(prefix) {
                    let (psim, _) = phonetic_similarity(prefix, &hit.surface);
                    if psim >= 0.6 {
                        next_id += 1;
                        out.push(Candidate {
                            candidate_id: format!("aux_{}", next_id),
                            kind: CandidateKind::SpellingHint,
                            primary_source: CandidateSource::ErrorModel,
                            replace_left_bytes: prefix.len(),
                            net_grapheme_gain: hit.surface.graphemes(true).count(),
                            insert_text: hit.surface.clone(),
                            display_text: hit.surface,
                            confidence: 0.45,
                            breakdown: ScoreBreakdown {
                                edit_distance_cost: hit.edit_distance as f32,
                                keyboard_proximity_score: psim,
                                suffix_agreement_score: 1.0,
                                lm_log_prob: -6.0,
                                ngram_log_prob: -6.0,
                                ..Default::default()
                            },
                        });
                    }
                }
            }
        }

        out
    }
}
