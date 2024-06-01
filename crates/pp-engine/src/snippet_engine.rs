use pp_types::InputMode;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnippetTemplate {
    pub trigger: String,
    pub mode: InputMode,
    pub expanded_text: String,
    pub cursor_placeholder_grapheme: usize,
    pub description: String,
}

/// Parametric snippet & template expander for code blocks, email forms, and
/// technical documentation, suppressed inside string literals and comments.
#[derive(Debug, Clone)]
pub struct SnippetCatalog {
    templates: Vec<SnippetTemplate>,
}

impl Default for SnippetCatalog {
    fn default() -> Self {
        Self::new()
    }
}

impl SnippetCatalog {
    pub fn new() -> Self {
        let templates = vec![
            SnippetTemplate {
                trigger: "fn_res".into(),
                mode: InputMode::Code,
                expanded_text: "pub fn () -> Result<()> {\n    Ok(())\n}".into(),
                cursor_placeholder_grapheme: 7,
                description: "Rust fallible function signature".into(),
            },
            SnippetTemplate {
                trigger: "cfg_test".into(),
                mode: InputMode::Code,
                expanded_text: "#[cfg(test)]\nmod tests {\n    use super::*;\n}".into(),
                cursor_placeholder_grapheme: 38,
                description: "Rust unit test module".into(),
            },
            SnippetTemplate {
                trigger: "rel_note".into(),
                mode: InputMode::EmailForm,
                expanded_text: "Subject: Release Verification Summary\nStatus: verified\nNotes: ".into(),
                cursor_placeholder_grapheme: 62,
                description: "Release checklist form template".into(),
            },
            SnippetTemplate {
                trigger: "adr_hdr".into(),
                mode: InputMode::Technical,
                expanded_text: "# ADR-: \n\n- Status: Proposed\n- Context\n- Decision\n".into(),
                cursor_placeholder_grapheme: 6,
                description: "Architecture decision record skeleton".into(),
            },
        ];
        Self { templates }
    }

    pub fn match_prefix(&self, prefix: &str, mode: InputMode) -> Vec<SnippetTemplate> {
        if prefix.len() < 2 {
            return Vec::new();
        }
        let pl = prefix.to_lowercase();
        self.templates
            .iter()
            .filter(|t| t.mode == mode && t.trigger.starts_with(&pl))
            .cloned()
            .collect()
    }

    pub fn all_for_mode(&self, mode: InputMode) -> Vec<SnippetTemplate> {
        self.templates
            .iter()
            .filter(|t| t.mode == mode)
            .cloned()
            .collect()
    }
}
