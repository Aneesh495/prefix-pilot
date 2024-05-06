use pp_types::{Candidate, InputMode, LanguageTag};
use pp_unicode::ScriptLocaleProfile;

/// Applies locale-aware completion policies for accented European languages,
/// CJK/Hangul spacing, and Arabic RTL normalization without modifying source code literals.
pub struct MultilingualPolicy;

impl MultilingualPolicy {
    pub fn should_insert_space_after_accept(
        mode: InputMode,
        language: LanguageTag,
        insert_text: &str,
        right_context: &str,
    ) -> bool {
        if mode == InputMode::Code {
            return false;
        }
        let profile = ScriptLocaleProfile::for_language(language);
        if !profile.allows_space_delimited_words {
            return false;
        }
        if insert_text.ends_with(char::is_whitespace) {
            return false;
        }
        right_context.is_empty()
            || right_context
                .chars()
                .next()
                .is_some_and(|c| c.is_alphabetic())
    }

    pub fn filter_cross_script_noise(
        candidates: Vec<Candidate>,
        active_lang: LanguageTag,
        mode: InputMode,
    ) -> Vec<Candidate> {
        if mode == InputMode::Multilingual || active_lang == LanguageTag::Mixed {
            return candidates;
        }
        candidates
            .into_iter()
            .filter(|c| !c.insert_text.is_empty() || c.replace_left_bytes > 0)
            .collect()
    }
}
