use pp_types::{Candidate, CandidateKind, InputMode};
use pp_vault::CorpusScrubber;

/// Post-ranking quality and safety filter ensuring candidates never surface
/// scrubbed secret patterns, redundant no-op insertions, or low-confidence repairs.
pub struct CandidateContextFilter;

impl CandidateContextFilter {
    pub fn filter(
        candidates: Vec<Candidate>,
        mode: InputMode,
        min_repair_confidence: f32,
    ) -> Vec<Candidate> {
        candidates
            .into_iter()
            .filter(|c| {
                if c.insert_text.is_empty() && c.replace_left_bytes == 0 {
                    return false;
                }
                if c.kind == CandidateKind::Autocorrect {
                    if !mode.allow_autocorrect() || c.confidence < min_repair_confidence {
                        return false;
                    }
                }
                // Never emit a candidate that matches a secret/API-key signature
                let scrub = CorpusScrubber::scrub(&c.display_text);
                !scrub.had_secrets_or_pii
            })
            .collect()
    }
}
