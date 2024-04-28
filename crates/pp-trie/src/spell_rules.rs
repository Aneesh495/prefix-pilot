use pp_types::InputMode;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpellRuleMatch {
    pub typed: String,
    pub replacement: String,
    pub rule_kind: String,
}

/// Deterministic spelling, contraction apostrophe, and missing-space repair rules
/// gated by `InputMode` so prose contractions (`dont` -> `don't`) never fire inside code.
#[derive(Debug, Clone)]
pub struct SpellRuleEngine {
    prose_repairs: HashMap<&'static str, (&'static str, &'static str)>,
}

impl Default for SpellRuleEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl SpellRuleEngine {
    pub fn new() -> Self {
        let pairs: &[(&str, &str, &str)] = &[
            ("dont", "don't", "missing_apostrophe"),
            ("cant", "can't", "missing_apostrophe"),
            ("wont", "won't", "missing_apostrophe"),
            ("didnt", "didn't", "missing_apostrophe"),
            ("isnt", "isn't", "missing_apostrophe"),
            ("wasnt", "wasn't", "missing_apostrophe"),
            ("shouldnt", "shouldn't", "missing_apostrophe"),
            ("couldnt", "couldn't", "missing_apostrophe"),
            ("wouldnt", "wouldn't", "missing_apostrophe"),
            ("youre", "you're", "missing_apostrophe"),
            ("theyre", "they're", "missing_apostrophe"),
            ("alot", "a lot", "split_missing_space"),
            ("inthe", "in the", "split_missing_space"),
            ("ofthe", "of the", "split_missing_space"),
            ("tothe", "to the", "split_missing_space"),
            ("teh", "the", "transposition"),
            ("adn", "and", "transposition"),
            ("taht", "that", "transposition"),
            ("wiht", "with", "transposition"),
            ("recieve", "receive", "ie_ei_inversion"),
            ("seperate", "separate", "vowel_confusion"),
            ("occured", "occurred", "consonant_doubling"),
            ("accomodate", "accommodate", "consonant_doubling"),
        ];
        let mut map = HashMap::new();
        for &(k, rep, kind) in pairs {
            map.insert(k, (rep, kind));
        }
        Self { prose_repairs: map }
    }

    pub fn check_token(&self, token: &str, mode: InputMode) -> Option<SpellRuleMatch> {
        if !mode.allow_autocorrect() {
            return None;
        }
        let lower = token.to_lowercase();
        let &(rep, kind) = self.prose_repairs.get(lower.as_str())?;
        let adapted = if token.chars().next().is_some_and(|c| c.is_uppercase()) {
            let mut chs = rep.chars();
            match chs.next() {
                Some(f) => f.to_uppercase().collect::<String>() + chs.as_str(),
                None => rep.to_string(),
            }
        } else {
            rep.to_string()
        };
        Some(SpellRuleMatch {
            typed: token.to_string(),
            replacement: adapted,
            rule_kind: kind.to_string(),
        })
    }
}
