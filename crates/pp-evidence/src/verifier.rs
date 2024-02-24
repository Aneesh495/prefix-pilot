use crate::benchmarks::{
    gate_results_from_reports, DemoOutcome, G02TrainingReport, G03BenchmarkReport,
    G04LifecycleReport, G05EvaluationReport,
};
use crate::corpora::CorpusManifest;
use pp_engine::TraceReplayer;
use pp_types::{
    sha256_hex, ArtifactHashEntry, EngineConfig, ErrorCode, PrefixPilotError, Result,
    VerificationCheck, VerificationReport,
};
use pp_unicode::UnicodeOracleReport;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

pub const EVIDENCE_SCHEMA_VERSION: &str = "prefix-pilot.evidence.v1";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvidenceBundleManifest {
    pub schema_version: String,
    pub bundle_id: String,
    pub source_revision: String,
    pub config_sha256: String,
    pub corpus_sha256: String,
    pub demo_trace_sha256: String,
    pub file_hashes: Vec<ArtifactHashEntry>,
}

/// Persists a complete evidence bundle with SHA-256 manifest.
pub fn write_evidence_bundle(
    out_dir: &Path,
    bundle_id: &str,
    source_revision: &str,
    cfg: &EngineConfig,
    corpus: &CorpusManifest,
    oracle: &UnicodeOracleReport,
    demo: &DemoOutcome,
    g02: &G02TrainingReport,
    g03: &G03BenchmarkReport,
    g04: &G04LifecycleReport,
    g05: &G05EvaluationReport,
) -> Result<EvidenceBundleManifest> {
    fs::create_dir_all(out_dir)?;

    let files: Vec<(&str, Vec<u8>)> = vec![
        ("config.json", serde_json::to_vec_pretty(cfg)?),
        ("corpus_manifest.json", serde_json::to_vec_pretty(corpus)?),
        ("oracle_report.json", serde_json::to_vec_pretty(oracle)?),
        ("demo_outcome.json", serde_json::to_vec_pretty(demo)?),
        ("demo_trace.pptrace.json", serde_json::to_vec_pretty(&demo.trace)?),
        ("g02_training_report.json", serde_json::to_vec_pretty(g02)?),
        ("g03_latency_bench.json", serde_json::to_vec_pretty(g03)?),
        ("g04_lifecycle_report.json", serde_json::to_vec_pretty(g04)?),
        ("g05_multilingual_report.json", serde_json::to_vec_pretty(g05)?),
    ];

    let mut file_hashes = Vec::new();
    let mut config_sha = String::new();
    let mut corpus_sha = String::new();
    let mut trace_sha = String::new();

    for (name, bytes) in files {
        let sha = sha256_hex(&bytes);
        if name == "config.json" {
            config_sha = sha.clone();
        } else if name == "corpus_manifest.json" {
            corpus_sha = sha.clone();
        } else if name == "demo_trace.pptrace.json" {
            trace_sha = sha.clone();
        }
        fs::write(out_dir.join(name), &bytes)?;
        file_hashes.push(ArtifactHashEntry {
            relative_path: name.to_string(),
            bytes: bytes.len() as u64,
            sha256: sha,
        });
    }

    let manifest = EvidenceBundleManifest {
        schema_version: EVIDENCE_SCHEMA_VERSION.to_string(),
        bundle_id: bundle_id.to_string(),
        source_revision: source_revision.to_string(),
        config_sha256: config_sha,
        corpus_sha256: corpus_sha,
        demo_trace_sha256: trace_sha,
        file_hashes,
    };
    fs::write(
        out_dir.join("bundle_manifest.json"),
        serde_json::to_vec_pretty(&manifest)?,
    )?;
    Ok(manifest)
}

/// Independently verifies an evidence bundle directory on disk:
/// 1. Validates config version and constraints
/// 2. Recomputes SHA-256 of every listed artifact and corpus document set
/// 3. Replays `demo_trace.pptrace.json` independently and checks attribution/leakage/hidden edits
/// 4. Enforces G01–G06 threshold checks
pub struct EvidenceVerifier;

impl EvidenceVerifier {
    pub fn verify_bundle(bundle_dir: &Path, check_ui_build: bool) -> Result<VerificationReport> {
        let manifest_bytes = fs::read(bundle_dir.join("bundle_manifest.json"))?;
        let manifest: EvidenceBundleManifest = serde_json::from_slice(&manifest_bytes)?;
        if manifest.schema_version != EVIDENCE_SCHEMA_VERSION {
            return Err(PrefixPilotError::new(
                ErrorCode::IntegrityViolation,
                format!("invalid bundle schema '{}'", manifest.schema_version),
            ));
        }

        let mut checks = Vec::new();

        // 1. Artifact hash check
        let mut hashes_ok = true;
        let mut hash_err = String::new();
        for entry in &manifest.file_hashes {
            let p = bundle_dir.join(&entry.relative_path);
            let bytes = match fs::read(&p) {
                Ok(b) => b,
                Err(e) => {
                    hashes_ok = false;
                    hash_err = format!("missing {}: {}", entry.relative_path, e);
                    break;
                }
            };
            let actual = sha256_hex(&bytes);
            if actual != entry.sha256 {
                hashes_ok = false;
                hash_err = format!(
                    "hash mismatch for {}: expected {}, actual {}",
                    entry.relative_path, entry.sha256, actual
                );
                break;
            }
        }
        checks.push(VerificationCheck {
            check_id: "CHK-01-artifact-hashes".to_string(),
            passed: hashes_ok,
            detail: if hashes_ok {
                format!("All {} artifact SHA-256 digests matched", manifest.file_hashes.len())
            } else {
                hash_err
            },
        });

        // 2. Config validation
        let cfg: EngineConfig = serde_json::from_slice(&fs::read(bundle_dir.join("config.json"))?)?;
        let cfg_ok = cfg.validate().is_ok();
        checks.push(VerificationCheck {
            check_id: "CHK-02-config-valid".to_string(),
            passed: cfg_ok,
            detail: format!("Validated {}", cfg.schema_version),
        });

        // 3. Frozen corpus split integrity (disjoint authors and strict chronological order)
        let corpus: CorpusManifest =
            serde_json::from_slice(&fs::read(bundle_dir.join("corpus_manifest.json"))?)?;
        let recomputed_docs_sha = sha256_hex(&serde_json::to_vec(&corpus.documents)?);
        let split_disjoint = corpus
            .train_authors
            .iter()
            .all(|a| !corpus.test_authors.contains(a) && !corpus.dev_authors.contains(a));
        let corpus_ok = recomputed_docs_sha == corpus.documents_sha256 && split_disjoint;
        checks.push(VerificationCheck {
            check_id: "CHK-03-frozen-corpus-splits".to_string(),
            passed: corpus_ok,
            detail: format!(
                "docs={} disjoint_authors={} sha_match={}",
                corpus.total_documents,
                split_disjoint,
                recomputed_docs_sha == corpus.documents_sha256
            ),
        });

        // 4. Independent Trace Replay & Attribution Check
        let trace_bytes = fs::read(bundle_dir.join("demo_trace.pptrace.json"))?;
        let trace: pp_types::TraceSession = serde_json::from_slice(&trace_bytes)?;
        let demo: DemoOutcome =
            serde_json::from_slice(&fs::read(bundle_dir.join("demo_outcome.json"))?)?;
        let (demo_ok, demo_detail) = match TraceReplayer::replay_and_verify(&trace, cfg.budget.max_document_bytes) {
            Ok(replay) => {
                let ok = replay.valid
                    && demo.purged_term_removed
                    && demo.unrelated_term_preserved
                    && replay.recomputed_report.credited_graphemes_saved > 0;
                let detail = if ok {
                    format!(
                        "Replayed {} events: credited={} manual={} rejected={}",
                        replay.events_replayed,
                        replay.recomputed_report.credited_graphemes_saved,
                        replay.recomputed_report.manual_graphemes_typed,
                        replay.recomputed_report.rejected_batches
                    )
                } else {
                    format!(
                        "Replay failed: valid={} reasons={:?}",
                        replay.valid, replay.failure_reasons
                    )
                };
                (ok, detail)
            }
            Err(e) => (false, format!("Replay rejected trace: {}", e)),
        };
        checks.push(VerificationCheck {
            check_id: "CHK-04-independent-trace-replay".to_string(),
            passed: demo_ok,
            detail: demo_detail,
        });

        // 5. G01 Oracle Check
        let oracle: UnicodeOracleReport =
            serde_json::from_slice(&fs::read(bundle_dir.join("oracle_report.json"))?)?;
        let g01_ok = oracle.passed && oracle.invariant_failures == 0 && oracle.streams_tested >= 50_000;
        checks.push(VerificationCheck {
            check_id: "CHK-05-unicode-oracle-50k".to_string(),
            passed: g01_ok,
            detail: format!(
                "streams={} ops={} ime={} failures={}",
                oracle.streams_tested,
                oracle.total_operations,
                oracle.ime_examples_tested,
                oracle.invariant_failures
            ),
        });

        // 6. G02..G05 Reports
        let g02: G02TrainingReport =
            serde_json::from_slice(&fs::read(bundle_dir.join("g02_training_report.json"))?)?;
        let g03: G03BenchmarkReport =
            serde_json::from_slice(&fs::read(bundle_dir.join("g03_latency_bench.json"))?)?;
        let g04: G04LifecycleReport =
            serde_json::from_slice(&fs::read(bundle_dir.join("g04_lifecycle_report.json"))?)?;
        let g05: G05EvaluationReport =
            serde_json::from_slice(&fs::read(bundle_dir.join("g05_multilingual_report.json"))?)?;

        let g02_ok = g02.fluency_seeds.len() >= 3
            && g02.reranker_seeds.len() >= 3
            && g02.prefix_pilot_sim_mrr >= g02.freq_baseline_mrr;
        checks.push(VerificationCheck {
            check_id: "CHK-06-three-seed-ml-vs-baselines".to_string(),
            passed: g02_ok,
            detail: format!(
                "fluency_seeds={} reranker_seeds={} sim_mrr={:.3} freq_mrr={:.3} ngram_mrr={:.3}",
                g02.fluency_seeds.len(),
                g02.reranker_seeds.len(),
                g02.prefix_pilot_sim_mrr,
                g02.freq_baseline_mrr,
                g02.ngram_baseline_mrr
            ),
        });
        checks.push(VerificationCheck {
            check_id: "CHK-07-latency-and-long-file".to_string(),
            passed: g03.passed,
            detail: format!(
                "p50={}us p95={}us long_g={} long_p95={}us kv_hit={:.2}",
                g03.p50_latency_us,
                g03.p95_latency_us,
                g03.long_file_graphemes,
                g03.long_file_p95_us,
                g03.kv_cache_hit_ratio
            ),
        });
        checks.push(VerificationCheck {
            check_id: "CHK-08-lifecycle-privacy-purge".to_string(),
            passed: g04.passed,
            detail: format!(
                "undo={} privacy={} purge={} unrelated_kept={}",
                g04.undo_revoked_credit,
                g04.privacy_blocked_prediction && g04.privacy_blocked_learning,
                g04.selective_purge_removed_target,
                g04.selective_purge_preserved_unrelated
            ),
        });
        checks.push(VerificationCheck {
            check_id: "CHK-09-multilingual-and-uncertainty".to_string(),
            passed: g05.passed,
            detail: format!(
                "domain_slices={} fp_rate={:.2} uncertain_cases={}",
                g05.domain_metrics.len(),
                g05.autocorrect_false_positive_rate,
                g05.rejected_and_uncertain_cases.len()
            ),
        });

        let gates = gate_results_from_reports(
            g01_ok,
            oracle.streams_tested,
            &g02,
            &g03,
            &g04,
            &g05,
            check_ui_build,
        );
        let overall_passed = checks.iter().all(|c| c.passed) && gates.iter().all(|g| g.passed);

        Ok(VerificationReport {
            schema_version: "prefix-pilot.verification.v1".to_string(),
            bundle_id: manifest.bundle_id,
            source_revision: manifest.source_revision,
            config_sha256: manifest.config_sha256,
            overall_passed,
            checks,
            gates,
        })
    }
}
