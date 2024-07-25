use crate::pipeline::PrefixPilotEngine;
use pp_types::{InputMode, LanguageTag, Result};
use pp_vault::CorpusScrubber;
use serde::{Deserialize, Serialize};

/// Single deterministic atomic edit operation inside a replayable user macro.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum MacroStep {
    Insert { text: String },
    Delete { left_graphemes: usize, right_graphemes: usize },
    CursorJump { target_grapheme: usize },
    SwitchMode { mode: InputMode, language: LanguageTag },
    PredictAndAcceptTop,
    PredictAndReject { reason: String },
    Undo,
    Redo,
    TogglePrivacy { private_mode: bool, is_password: bool, is_hidden: bool },
}

/// Portable macro recording with automated PII/secret redaction before persistence.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EditMacro {
    pub macro_id: String,
    pub description: String,
    pub steps: Vec<MacroStep>,
    pub scrubbed_secrets_count: usize,
}

/// Outcome metrics observed when playing back an `EditMacro` against an engine.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MacroReplayStats {
    pub macro_id: String,
    pub steps_executed: usize,
    pub completions_accepted: usize,
    pub batches_rejected: usize,
    pub undo_invocations: usize,
    pub final_text: String,
    pub credited_graphemes_saved: usize,
}

/// Records clean user edit sequences, redacts accidental secrets or emails via
/// `CorpusScrubber` prior to export, and replays them deterministically onto `PrefixPilotEngine`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EditMacroRecorder {
    recording_id: String,
    steps: Vec<MacroStep>,
    scrubbed_secrets_count: usize,
}

impl EditMacroRecorder {
    pub fn start(recording_id: impl Into<String>) -> Self {
        Self {
            recording_id: recording_id.into(),
            steps: Vec::new(),
            scrubbed_secrets_count: 0,
        }
    }

    pub fn record_insert(&mut self, raw_text: &str) {
        let scrub = CorpusScrubber::scrub(raw_text);
        if scrub.had_secrets_or_pii {
            self.scrubbed_secrets_count += scrub.findings.len().max(1);
        }
        self.steps.push(MacroStep::Insert {
            text: scrub.sanitized_text,
        });
    }

    pub fn record_step(&mut self, step: MacroStep) {
        if let MacroStep::Insert { ref text } = step {
            let scrub = CorpusScrubber::scrub(text);
            if scrub.had_secrets_or_pii {
                self.scrubbed_secrets_count += scrub.findings.len().max(1);
                self.steps.push(MacroStep::Insert {
                    text: scrub.sanitized_text,
                });
                return;
            }
        }
        self.steps.push(step);
    }

    pub fn step_count(&self) -> usize {
        self.steps.len()
    }

    pub fn finish(&self, description: impl Into<String>) -> EditMacro {
        EditMacro {
            macro_id: self.recording_id.clone(),
            description: description.into(),
            steps: self.steps.clone(),
            scrubbed_secrets_count: self.scrubbed_secrets_count,
        }
    }

    /// Replays all steps in `edit_macro` synchronously on `engine`, collecting outcome stats.
    pub fn replay_on_engine(
        edit_macro: &EditMacro,
        engine: &mut PrefixPilotEngine,
    ) -> Result<MacroReplayStats> {
        let mut accepted = 0usize;
        let mut rejected = 0usize;
        let mut undos = 0usize;

        for step in &edit_macro.steps {
            match step {
                MacroStep::Insert { text } => {
                    engine.apply_insert(text)?;
                }
                MacroStep::Delete {
                    left_graphemes,
                    right_graphemes,
                } => {
                    engine.apply_delete(*left_graphemes, *right_graphemes)?;
                }
                MacroStep::CursorJump { target_grapheme } => {
                    engine.cursor_jump(*target_grapheme)?;
                }
                MacroStep::SwitchMode { mode, language } => {
                    engine.switch_mode(*mode, *language);
                }
                MacroStep::PredictAndAcceptTop => {
                    let batch = engine.predict()?;
                    if let Some(top) = batch.candidates.first() {
                        engine.accept_candidate(&batch.batch_id, &top.candidate_id, None)?;
                        accepted += 1;
                    }
                }
                MacroStep::PredictAndReject { reason } => {
                    let batch = engine.predict()?;
                    engine.reject_batch(&batch.batch_id, reason);
                    rejected += 1;
                }
                MacroStep::Undo => {
                    if engine.undo()? {
                        undos += 1;
                    }
                }
                MacroStep::Redo => {
                    let _ = engine.redo()?;
                }
                MacroStep::TogglePrivacy {
                    private_mode,
                    is_password,
                    is_hidden,
                } => {
                    engine.toggle_privacy(*private_mode, *is_password, *is_hidden);
                }
            }
        }

        let report = engine.credit_report();
        Ok(MacroReplayStats {
            macro_id: edit_macro.macro_id.clone(),
            steps_executed: edit_macro.steps.len(),
            completions_accepted: accepted,
            batches_rejected: rejected,
            undo_invocations: undos,
            final_text: engine.buffer.text().to_string(),
            credited_graphemes_saved: report.credited_graphemes_saved,
        })
    }
}
