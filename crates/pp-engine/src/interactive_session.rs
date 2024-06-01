use crate::pipeline::PrefixPilotEngine;
use pp_types::{EngineConfig, ErrorCode, FieldContext, InputMode, LanguageTag, PrefixPilotError, Result, TraceSourceKind};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TabSummary {
    pub tab_id: String,
    pub origin_scope: String,
    pub mode: InputMode,
    pub language: LanguageTag,
    pub grapheme_len: usize,
    pub version_id: u64,
    pub is_active: bool,
}

/// Manages multiple independent editor tabs/buffers, each isolated by its own
/// `origin_scope` and `FieldContext`, ensuring tab switches cancel stale
/// generations cleanly without cross-contaminating text or personal vaults.
pub struct WorkspaceSessionManager {
    config: EngineConfig,
    tabs: BTreeMap<String, PrefixPilotEngine>,
    active_tab_id: String,
}

impl WorkspaceSessionManager {
    pub fn new(config: EngineConfig) -> Result<Self> {
        let mut mgr = Self {
            config,
            tabs: BTreeMap::new(),
            active_tab_id: "tab_main".to_string(),
        };
        mgr.open_tab(
            "tab_main",
            FieldContext::default(),
            TraceSourceKind::LiveBrowserUi,
        )?;
        Ok(mgr)
    }

    pub fn open_tab(
        &mut self,
        tab_id: &str,
        context: FieldContext,
        source_kind: TraceSourceKind,
    ) -> Result<()> {
        if self.tabs.contains_key(tab_id) {
            return Err(PrefixPilotError::new(
                ErrorCode::ConfigInvalid,
                format!("tab '{}' already exists", tab_id),
            ));
        }
        let engine = PrefixPilotEngine::new(
            self.config.clone(),
            context,
            format!("ws_{}", tab_id),
            source_kind,
        )?;
        self.tabs.insert(tab_id.to_string(), engine);
        self.active_tab_id = tab_id.to_string();
        Ok(())
    }

    pub fn switch_tab(&mut self, tab_id: &str) -> Result<()> {
        if !self.tabs.contains_key(tab_id) {
            return Err(PrefixPilotError::new(
                ErrorCode::VaultScopeMissing,
                format!("tab '{}' not found", tab_id),
            ));
        }
        // Supersede pending generations on the outgoing tab before switching focus
        if let Some(prev) = self.tabs.get_mut(&self.active_tab_id) {
            let next_g = prev.buffer.generation_id() + 1;
            prev.cancel_registry.mark_superseded(next_g);
        }
        self.active_tab_id = tab_id.to_string();
        Ok(())
    }

    pub fn close_tab(&mut self, tab_id: &str) -> Result<()> {
        if self.tabs.len() <= 1 {
            return Err(PrefixPilotError::new(
                ErrorCode::ConfigInvalid,
                "cannot close the last remaining workspace tab",
            ));
        }
        if self.tabs.remove(tab_id).is_none() {
            return Err(PrefixPilotError::new(
                ErrorCode::VaultScopeMissing,
                format!("tab '{}' not found", tab_id),
            ));
        }
        if self.active_tab_id == tab_id {
            self.active_tab_id = self.tabs.keys().next().cloned().unwrap();
        }
        Ok(())
    }

    pub fn active_engine(&self) -> &PrefixPilotEngine {
        self.tabs.get(&self.active_tab_id).unwrap()
    }

    pub fn active_engine_mut(&mut self) -> &mut PrefixPilotEngine {
        self.tabs.get_mut(&self.active_tab_id).unwrap()
    }

    pub fn list_tabs(&mut self) -> Vec<TabSummary> {
        let active = self.active_tab_id.clone();
        self.tabs
            .iter_mut()
            .map(|(id, eng)| TabSummary {
                tab_id: id.clone(),
                origin_scope: eng.context.origin_scope.clone(),
                mode: eng.context.mode,
                language: eng.context.language,
                grapheme_len: eng.buffer.grapheme_len(),
                version_id: eng.buffer.version_id(),
                is_active: *id == active,
            })
            .collect()
    }
}
