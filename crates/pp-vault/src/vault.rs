use pp_types::{
    sha256_hex, CasePolicy, ErrorCode, FieldContext, InputMode, LanguageTag, PrefixPilotError,
    PrivacyPolicy, Result,
};
use pp_unicode::fold_diacritics_and_case;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;

pub const VAULT_SCHEMA_VERSION: &str = "prefix-pilot.vault.v1";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VaultEntry {
    pub term: String,
    pub folded: String,
    pub origin_scope: String,
    pub mode: InputMode,
    pub language: LanguageTag,
    pub frequency: u64,
    pub decayed_weight: f64,
    pub created_ts_sec: u64,
    pub last_seen_ts_sec: u64,
    /// Optional prior-term context for personalized 2-gram boost.
    pub prev_token_hint: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VaultHit {
    pub entry: VaultEntry,
    pub effective_score: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PurgeReport {
    pub entries_removed: usize,
    pub entries_remaining: usize,
    pub affected_scopes: Vec<String>,
    pub vault_sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct VaultSnapshotDisk {
    schema_version: String,
    payload_sha256: String,
    scopes: BTreeMap<String, Vec<VaultEntry>>,
}

/// Scoped personal lexicon vault with strict origin isolation, exponential
/// time-decay aging, undo-learning rollback, selective purge, and SHA-256
/// atomic disk persistence.
#[derive(Debug, Clone)]
pub struct PersonalVault {
    policy: PrivacyPolicy,
    /// Keyed strictly by `origin_scope` -> `(folded_term, prev_token_hint)` -> `VaultEntry`.
    scopes: BTreeMap<String, HashMap<(String, Option<String>), VaultEntry>>,
    total_entries: usize,
}

impl PersonalVault {
    pub fn new(policy: PrivacyPolicy) -> Self {
        Self {
            policy,
            scopes: BTreeMap::new(),
            total_entries: 0,
        }
    }

    pub fn total_entries(&self) -> usize {
        self.total_entries
    }

    pub fn scope_count(&self) -> usize {
        self.scopes.len()
    }

    pub fn scope_names(&self) -> Vec<String> {
        let mut out: Vec<String> = self.scopes.keys().cloned().collect();
        out.sort();
        out
    }

    pub fn scope_entries(&self, origin_scope: &str) -> Vec<VaultEntry> {
        self.scopes
            .get(origin_scope)
            .map(|m| m.values().cloned().collect())
            .unwrap_or_default()
    }

    /// Learns a term/phrase ONLY if `ctx` passes learning checks. Isolates data under `ctx.origin_scope`.
    pub fn learn_term(
        &mut self,
        ctx: &FieldContext,
        term: &str,
        prev_token: Option<&str>,
        ts_sec: u64,
        weight_delta: f64,
    ) -> Result<bool> {
        if !ctx.is_learning_allowed() {
            return Ok(false);
        }
        let cleaned = term.trim();
        if cleaned.is_empty() || cleaned.len() > 256 {
            return Ok(false);
        }
        let folded = fold_diacritics_and_case(cleaned);
        let prev_hint = prev_token
            .map(|p| fold_diacritics_and_case(p.trim()))
            .filter(|p| !p.is_empty());

        let scope_map = self
            .scopes
            .entry(ctx.origin_scope.clone())
            .or_default();

        let key = (folded.clone(), prev_hint.clone());
        if !scope_map.contains_key(&key) && scope_map.len() >= self.policy.max_entries_per_scope {
            // Evict lowest decayed_weight entry in this scope before inserting
            if let Some(evict_k) = scope_map
                .iter()
                .min_by(|a, b| {
                    a.1.decayed_weight
                        .partial_cmp(&b.1.decayed_weight)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .map(|(k, _)| k.clone())
            {
                scope_map.remove(&evict_k);
                self.total_entries = self.total_entries.saturating_sub(1);
            }
        }

        match scope_map.get_mut(&key) {
            Some(entry) => {
                entry.frequency += 1;
                entry.decayed_weight = (entry.decayed_weight + weight_delta.max(0.1)).min(1e5);
                entry.last_seen_ts_sec = entry.last_seen_ts_sec.max(ts_sec);
                entry.term = cleaned.to_string();
            }
            None => {
                scope_map.insert(
                    key,
                    VaultEntry {
                        term: cleaned.to_string(),
                        folded,
                        origin_scope: ctx.origin_scope.clone(),
                        mode: ctx.mode,
                        language: ctx.language,
                        frequency: 1,
                        decayed_weight: weight_delta.max(0.1),
                        created_ts_sec: ts_sec,
                        last_seen_ts_sec: ts_sec,
                        prev_token_hint: prev_hint,
                    },
                );
                self.total_entries += 1;
            }
        }
        Ok(true)
    }

    /// Decrements or removes a learned entry when the user immediately undoes an accepted completion.
    pub fn rollback_term(
        &mut self,
        origin_scope: &str,
        term: &str,
        prev_token: Option<&str>,
        weight_delta: f64,
    ) {
        let folded = fold_diacritics_and_case(term.trim());
        let prev_hint = prev_token
            .map(|p| fold_diacritics_and_case(p.trim()))
            .filter(|p| !p.is_empty());
        let key = (folded, prev_hint);
        if let Some(scope_map) = self.scopes.get_mut(origin_scope) {
            if let Some(entry) = scope_map.get_mut(&key) {
                entry.frequency = entry.frequency.saturating_sub(1);
                entry.decayed_weight = (entry.decayed_weight - weight_delta).max(0.0);
                if entry.frequency == 0 || entry.decayed_weight < self.policy.vault_prune_threshold {
                    scope_map.remove(&key);
                    self.total_entries = self.total_entries.saturating_sub(1);
                }
            }
            if scope_map.is_empty() {
                self.scopes.remove(origin_scope);
            }
        }
    }

    /// Queries only the caller's `origin_scope` (preventing cross-origin data leakage).
    pub fn query_scope(
        &self,
        ctx: &FieldContext,
        prefix: &str,
        prev_token: Option<&str>,
        now_ts_sec: u64,
        case_policy: CasePolicy,
        top_k: usize,
    ) -> Vec<VaultHit> {
        if ctx.is_prediction_blocked() || prefix.is_empty() || top_k == 0 {
            return Vec::new();
        }
        let Some(scope_map) = self.scopes.get(&ctx.origin_scope) else {
            return Vec::new();
        };
        let folded_prefix = fold_diacritics_and_case(prefix);
        let folded_prev = prev_token.map(|p| fold_diacritics_and_case(p.trim()));
        let half_life_sec = self.policy.vault_half_life_hours * 3600.0;

        let mut hits: Vec<VaultHit> = scope_map
            .values()
            .filter(|e| e.folded.starts_with(&folded_prefix))
            .filter(|e| match case_policy {
                CasePolicy::CaseSensitive => e.term.starts_with(prefix),
                CasePolicy::CaseInsensitive | CasePolicy::SmartCase => true,
            })
            .map(|e| {
                let age_sec = now_ts_sec.saturating_sub(e.last_seen_ts_sec) as f64;
                let decay = (-age_sec * std::f64::consts::LN_2 / half_life_sec).exp();
                let ctx_bonus = match (&e.prev_token_hint, &folded_prev) {
                    (Some(h), Some(p)) if h == p => 1.65,
                    _ => 1.0,
                };
                let mode_bonus = if e.mode == ctx.mode { 1.25 } else { 0.9 };
                let score = (e.decayed_weight * decay).ln_1p() * ctx_bonus * mode_bonus;
                VaultHit {
                    entry: e.clone(),
                    effective_score: score,
                }
            })
            .collect();

        hits.sort_by(|a, b| {
            b.effective_score
                .partial_cmp(&a.effective_score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.entry.term.cmp(&b.entry.term))
        });
        hits.truncate(top_k);
        hits
    }

    /// Applies exponential half-life aging across all entries and prunes below threshold.
    pub fn age_entries(&mut self, hours_elapsed: f64) -> usize {
        if hours_elapsed <= 0.0 || !hours_elapsed.is_finite() {
            return 0;
        }
        let factor = (-hours_elapsed * std::f64::consts::LN_2 / self.policy.vault_half_life_hours).exp();
        let mut pruned = 0usize;
        let threshold = self.policy.vault_prune_threshold;

        let scope_keys: Vec<String> = self.scopes.keys().cloned().collect();
        for sk in scope_keys {
            if let Some(map) = self.scopes.get_mut(&sk) {
                let before = map.len();
                map.retain(|_, entry| {
                    entry.decayed_weight *= factor;
                    entry.decayed_weight >= threshold
                });
                pruned += before - map.len();
                if map.is_empty() {
                    self.scopes.remove(&sk);
                }
            }
        }
        self.total_entries = self.total_entries.saturating_sub(pruned);
        pruned
    }

    /// Selective purge by origin scope, term (or folded substring), or full wipe,
    /// leaving all unrelated scopes/terms strictly untouched.
    pub fn purge(
        &mut self,
        origin_scope: Option<&str>,
        term: Option<&str>,
        purge_all: bool,
    ) -> PurgeReport {
        let mut removed = 0usize;
        let mut affected = Vec::new();

        if purge_all {
            removed = self.total_entries;
            affected = self.scopes.keys().cloned().collect();
            self.scopes.clear();
            self.total_entries = 0;
            return PurgeReport {
                entries_removed: removed,
                entries_remaining: 0,
                affected_scopes: affected,
                vault_sha256: self.snapshot_sha256(),
            };
        }

        let target_term_folded = term.map(|t| fold_diacritics_and_case(t.trim()));
        let scope_keys: Vec<String> = match origin_scope {
            Some(s) => vec![s.to_string()],
            None => self.scopes.keys().cloned().collect(),
        };

        for sk in scope_keys {
            if let Some(map) = self.scopes.get_mut(&sk) {
                let before = map.len();
                match &target_term_folded {
                    Some(tf) => {
                        map.retain(|_, entry| entry.folded != *tf && entry.term != term.unwrap_or(""));
                    }
                    None => {
                        map.clear();
                    }
                }
                let diff = before - map.len();
                if diff > 0 {
                    removed += diff;
                    affected.push(sk.clone());
                }
                if map.is_empty() {
                    self.scopes.remove(&sk);
                }
            }
        }
        self.total_entries = self.total_entries.saturating_sub(removed);

        PurgeReport {
            entries_removed: removed,
            entries_remaining: self.total_entries,
            affected_scopes: affected,
            vault_sha256: self.snapshot_sha256(),
        }
    }

    pub fn contains_term_anywhere(&self, term: &str) -> bool {
        let folded = fold_diacritics_and_case(term.trim());
        self.scopes
            .values()
            .any(|m| m.values().any(|e| e.folded == folded || e.term == term))
    }

    pub fn snapshot_sha256(&self) -> String {
        let ordered = self.to_ordered_scopes();
        let bytes = serde_json::to_vec(&ordered).unwrap_or_default();
        sha256_hex(&bytes)
    }

    fn to_ordered_scopes(&self) -> BTreeMap<String, Vec<VaultEntry>> {
        let mut ordered = BTreeMap::new();
        for (scope, map) in &self.scopes {
            let mut entries: Vec<VaultEntry> = map.values().cloned().collect();
            entries.sort_by(|a, b| {
                a.folded
                    .cmp(&b.folded)
                    .then_with(|| a.prev_token_hint.cmp(&b.prev_token_hint))
            });
            ordered.insert(scope.clone(), entries);
        }
        ordered
    }

    /// Writes vault atomically via temporary sibling file + rename, enforcing byte bounds.
    pub fn save_atomic(&self, path: &Path) -> Result<String> {
        let scopes = self.to_ordered_scopes();
        let payload_bytes = serde_json::to_vec(&scopes)?;
        let payload_sha256 = sha256_hex(&payload_bytes);
        let disk = VaultSnapshotDisk {
            schema_version: VAULT_SCHEMA_VERSION.to_string(),
            payload_sha256: payload_sha256.clone(),
            scopes,
        };
        let encoded = serde_json::to_vec_pretty(&disk)?;
        if encoded.len() > self.policy.max_vault_bytes {
            return Err(PrefixPilotError::new(
                ErrorCode::ResourceLimitExceeded,
                format!(
                    "vault size {} exceeds max_vault_bytes {}",
                    encoded.len(),
                    self.policy.max_vault_bytes
                ),
            ));
        }
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let tmp_path = path.with_extension("tmp");
        fs::write(&tmp_path, &encoded)?;
        fs::rename(&tmp_path, path)?;
        Ok(payload_sha256)
    }

    /// Loads and verifies integrity SHA-256 of a persisted vault snapshot.
    pub fn load_verified(path: &Path, policy: PrivacyPolicy) -> Result<Self> {
        let bytes = fs::read(path)?;
        let disk: VaultSnapshotDisk = serde_json::from_slice(&bytes)?;
        if disk.schema_version != VAULT_SCHEMA_VERSION {
            return Err(PrefixPilotError::new(
                ErrorCode::VaultCorrupted,
                format!("unsupported vault schema '{}'", disk.schema_version),
            ));
        }
        let payload_bytes = serde_json::to_vec(&disk.scopes)?;
        let actual_sha = sha256_hex(&payload_bytes);
        if actual_sha != disk.payload_sha256 {
            return Err(PrefixPilotError::new(
                ErrorCode::VaultCorrupted,
                format!(
                    "vault checksum mismatch: expected {}, got {}",
                    disk.payload_sha256, actual_sha
                ),
            ));
        }
        let mut vault = Self::new(policy);
        for (scope, entries) in disk.scopes {
            let mut map = HashMap::new();
            for entry in entries {
                vault.total_entries += 1;
                map.insert((entry.folded.clone(), entry.prev_token_hint.clone()), entry);
            }
            if !map.is_empty() {
                vault.scopes.insert(scope, map);
            }
        }
        Ok(vault)
    }
}
