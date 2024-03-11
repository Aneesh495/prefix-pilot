use pp_types::{InputMode, KeyboardGeometry, KeyboardLayout, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

/// Tracks user personalization statistics (acceptance rates by mode, preferred
/// completion span length, and calibrated keyboard substitution priors).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersonalizationProfile {
    pub schema_version: String,
    pub layout: KeyboardLayout,
    pub keyboard: KeyboardGeometry,
    pub mode_accepts: BTreeMap<String, u64>,
    pub mode_rejects: BTreeMap<String, u64>,
    pub preferred_multi_token_span: f64,
    pub total_accepted_completions: u64,
}

impl PersonalizationProfile {
    pub fn new(layout: KeyboardLayout) -> Self {
        Self {
            schema_version: "prefix-pilot.profile.v1".to_string(),
            layout,
            keyboard: KeyboardGeometry::new(layout),
            mode_accepts: BTreeMap::new(),
            mode_rejects: BTreeMap::new(),
            preferred_multi_token_span: 1.5,
            total_accepted_completions: 0,
        }
    }

    pub fn record_acceptance(&mut self, mode: InputMode, token_span: usize) {
        *self
            .mode_accepts
            .entry(mode.as_str().to_string())
            .or_insert(0) += 1;
        self.total_accepted_completions += 1;
        let alpha = 0.15;
        self.preferred_multi_token_span =
            (1.0 - alpha) * self.preferred_multi_token_span + alpha * (token_span.max(1) as f64);
    }

    pub fn record_rejection(&mut self, mode: InputMode) {
        *self
            .mode_rejects
            .entry(mode.as_str().to_string())
            .or_insert(0) += 1;
    }

    pub fn acceptance_rate(&self, mode: InputMode) -> f64 {
        let a = self.mode_accepts.get(mode.as_str()).copied().unwrap_or(0) as f64;
        let r = self.mode_rejects.get(mode.as_str()).copied().unwrap_or(0) as f64;
        if a + r == 0.0 {
            0.5
        } else {
            a / (a + r)
        }
    }

    pub fn save_atomic(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let tmp = path.with_extension("tmp");
        fs::write(&tmp, serde_json::to_vec_pretty(self)?)?;
        fs::rename(&tmp, path)?;
        Ok(())
    }

    pub fn load(path: &Path) -> Result<Self> {
        let bytes = fs::read(path)?;
        Ok(serde_json::from_slice(&bytes)?)
    }
}
