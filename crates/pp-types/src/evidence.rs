use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GateId {
    G01,
    G02,
    G03,
    G04,
    G05,
    G06,
}

impl GateId {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::G01 => "G01",
            Self::G02 => "G02",
            Self::G03 => "G03",
            Self::G04 => "G04",
            Self::G05 => "G05",
            Self::G06 => "G06",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GateResult {
    pub gate: GateId,
    pub title: String,
    pub passed: bool,
    pub metrics: serde_json::Value,
    pub notes: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HardwareProfile {
    pub os: String,
    pub arch: String,
    pub logical_cores: usize,
    pub p50_budget_us: u64,
    pub p95_budget_us: u64,
    pub max_heap_bytes: usize,
}

impl HardwareProfile {
    pub fn detect_current() -> Self {
        let cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        Self {
            os: std::env::consts::OS.to_string(),
            arch: std::env::consts::ARCH.to_string(),
            logical_cores: cores,
            p50_budget_us: 6_000,
            p95_budget_us: 18_000,
            max_heap_bytes: 128 * 1024 * 1024,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SeedRunSummary {
    pub seed: u64,
    pub model_kind: String,
    pub optimizer_steps: usize,
    pub final_train_loss: f64,
    pub dev_mrr: f64,
    pub test_mrr: f64,
    pub precision_at_1: f64,
    pub precision_at_3: f64,
    pub mean_arrival_us: f64,
    pub weights_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VerificationCheck {
    pub check_id: String,
    pub passed: bool,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VerificationReport {
    pub schema_version: String,
    pub bundle_id: String,
    pub source_revision: String,
    pub config_sha256: String,
    pub overall_passed: bool,
    pub checks: Vec<VerificationCheck>,
    pub gates: Vec<GateResult>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NegativeControlResult {
    pub control_id: String,
    pub description: String,
    pub tampered_manifest_recomputed: bool,
    pub verifier_rejected: bool,
    pub rejection_reason: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NegativeControlSuiteReport {
    pub schema_version: String,
    pub total_controls: usize,
    pub all_rejected: bool,
    pub results: Vec<NegativeControlResult>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReleaseManifest {
    pub schema_version: String,
    pub tag: String,
    pub source_revision: String,
    pub generated_at_utc: String,
    pub hardware: HardwareProfile,
    pub open_gates: Vec<String>,
    pub artifact_hashes: Vec<ArtifactHashEntry>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactHashEntry {
    pub relative_path: String,
    pub bytes: u64,
    pub sha256: String,
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}
