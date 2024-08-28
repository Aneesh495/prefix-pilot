use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KeymapProfile {
    Standard,
    IdeCode,
    EmacsFriendly,
    MinimalNoTab,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct KeyChord {
    pub key: String,
    pub ctrl: bool,
    pub alt: bool,
    pub shift: bool,
}

impl KeyChord {
    pub fn plain(key: impl Into<String>) -> Self {
        Self {
            key: key.into(),
            ctrl: false,
            alt: false,
            shift: false,
        }
    }

    pub fn ctrl_key(key: impl Into<String>) -> Self {
        Self {
            key: key.into(),
            ctrl: true,
            alt: false,
            shift: false,
        }
    }

    pub fn alt_key(key: impl Into<String>) -> Self {
        Self {
            key: key.into(),
            ctrl: false,
            alt: true,
            shift: false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EditorCommand {
    AcceptTopCandidate,
    AcceptNextSingleToken,
    SelectNextCandidate,
    SelectPrevCandidate,
    DismissBatch,
    TriggerManualPredict,
    ExpandMultiToken,
    ShrinkMultiToken,
    Undo,
    Redo,
    TogglePrivateMode,
    PassThroughToHost,
}

/// IME-safe editor keymap router resolving keyboard shortcuts across multiple profiles
/// while yielding cleanly during active IME composition preedit phases.
#[derive(Debug, Clone)]
pub struct HotkeyRouter {
    pub profile: KeymapProfile,
    bindings: HashMap<KeyChord, EditorCommand>,
}

impl HotkeyRouter {
    pub fn for_profile(profile: KeymapProfile) -> Self {
        let mut b = HashMap::new();
        match profile {
            KeymapProfile::Standard | KeymapProfile::IdeCode => {
                b.insert(KeyChord::plain("Tab"), EditorCommand::AcceptTopCandidate);
                b.insert(KeyChord::ctrl_key("Right"), EditorCommand::AcceptNextSingleToken);
                b.insert(KeyChord::plain("ArrowDown"), EditorCommand::SelectNextCandidate);
                b.insert(KeyChord::plain("ArrowUp"), EditorCommand::SelectPrevCandidate);
                b.insert(KeyChord::plain("Escape"), EditorCommand::DismissBatch);
                b.insert(KeyChord::ctrl_key("Space"), EditorCommand::TriggerManualPredict);
                b.insert(KeyChord::alt_key("Right"), EditorCommand::ExpandMultiToken);
                b.insert(KeyChord::alt_key("Left"), EditorCommand::ShrinkMultiToken);
                b.insert(KeyChord::ctrl_key("z"), EditorCommand::Undo);
                b.insert(KeyChord::ctrl_key("y"), EditorCommand::Redo);
                b.insert(KeyChord::ctrl_key("p"), EditorCommand::TogglePrivateMode);
                if profile == KeymapProfile::IdeCode {
                    b.insert(KeyChord::plain("Enter"), EditorCommand::AcceptTopCandidate);
                }
            }
            KeymapProfile::EmacsFriendly => {
                b.insert(KeyChord::ctrl_key("i"), EditorCommand::AcceptTopCandidate);
                b.insert(KeyChord::alt_key("f"), EditorCommand::AcceptNextSingleToken);
                b.insert(KeyChord::ctrl_key("n"), EditorCommand::SelectNextCandidate);
                b.insert(KeyChord::ctrl_key("p"), EditorCommand::SelectPrevCandidate);
                b.insert(KeyChord::ctrl_key("g"), EditorCommand::DismissBatch);
                b.insert(KeyChord::alt_key("/"), EditorCommand::TriggerManualPredict);
                b.insert(KeyChord::ctrl_key("_"), EditorCommand::Undo);
            }
            KeymapProfile::MinimalNoTab => {
                b.insert(KeyChord::alt_key("Enter"), EditorCommand::AcceptTopCandidate);
                b.insert(KeyChord::plain("Escape"), EditorCommand::DismissBatch);
                b.insert(KeyChord::ctrl_key("Space"), EditorCommand::TriggerManualPredict);
                b.insert(KeyChord::ctrl_key("z"), EditorCommand::Undo);
            }
        }
        Self {
            profile,
            bindings: b,
        }
    }

    /// Resolves a key chord taking into account IME composition state and menu visibility:
    /// while IME preedit is active, navigation/Tab/Enter must pass directly to the OS IME!
    pub fn resolve(
        &self,
        chord: &KeyChord,
        ime_composing: bool,
        has_visible_candidates: bool,
    ) -> EditorCommand {
        if ime_composing {
            return EditorCommand::PassThroughToHost;
        }
        match self.bindings.get(chord).copied() {
            Some(cmd) => {
                let needs_menu = matches!(
                    cmd,
                    EditorCommand::AcceptTopCandidate
                        | EditorCommand::AcceptNextSingleToken
                        | EditorCommand::SelectNextCandidate
                        | EditorCommand::SelectPrevCandidate
                        | EditorCommand::DismissBatch
                        | EditorCommand::ExpandMultiToken
                        | EditorCommand::ShrinkMultiToken
                );
                if needs_menu && !has_visible_candidates {
                    EditorCommand::PassThroughToHost
                } else {
                    cmd
                }
            }
            None => EditorCommand::PassThroughToHost,
        }
    }

    pub fn list_bindings(&self) -> Vec<(KeyChord, EditorCommand)> {
        let mut out: Vec<(KeyChord, EditorCommand)> = self
            .bindings
            .iter()
            .map(|(k, &v)| (k.clone(), v))
            .collect();
        out.sort_by(|a, b| a.0.key.cmp(&b.0.key));
        out
    }
}
