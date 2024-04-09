use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FormSlotMatch {
    pub slot_name: String,
    pub typed_value_prefix: String,
    pub suggestions: Vec<String>,
}

/// Detects structured form, configuration, and email template fields (`Subject:`,
/// `Status:`, `Environment:`, `Reviewer:`, `ReleaseTag:`, `Notes:`) and suggests
/// domain-consistent continuations without polluting unrelated prose.
pub fn match_form_slot(left_text: &str) -> Option<FormSlotMatch> {
    let line = left_text.rsplit('\n').next().unwrap_or(left_text).trim_start();
    let (raw_key, raw_val) = line.split_once(':')?;
    let key = raw_key.trim().to_lowercase();
    let val_prefix = raw_val.trim_start();

    let candidates: &[&str] = match key.as_str() {
        "status" => &["verified", "approved", "resolved", "pending_review", "blocked"],
        "environment" | "env" => &["local-mac-aarch64", "staging-cluster-west", "production-eu"],
        "subject" => &[
            "Weekly Release Verification Summary",
            "Deployment Readiness Checklist",
            "Monthly Incident Postmortem",
        ],
        "notes" => &[
            "Please confirm the SHA-256 manifest before publishing the release tag.",
            "Please confirm the configuration migration and rollback procedure before Friday.",
            "Please confirm the rollback checklist and telemetry summary.",
        ],
        "license" => &["MIT", "Apache-2.0", "CC0-1.0"],
        _ => return None,
    };

    let lower_val = val_prefix.to_lowercase();
    let suggestions: Vec<String> = candidates
        .iter()
        .filter(|c| lower_val.is_empty() || c.to_lowercase().starts_with(&lower_val))
        .map(|s| (*s).to_string())
        .collect();

    if suggestions.is_empty() {
        return None;
    }

    Some(FormSlotMatch {
        slot_name: key,
        typed_value_prefix: val_prefix.to_string(),
        suggestions,
    })
}
