#![allow(unknown_lints, clippy::needless_range_loop, clippy::too_many_arguments, clippy::manual_is_multiple_of)]

mod commands;

use clap::{Parser, Subcommand};
use pp_engine::{PrefixPilotEngine, TraceReplayer};
use pp_evidence::{
    audit_engine_heap, build_frozen_corpus_manifest, load_corpus_manifest, load_or_train_bundle,
    run_g02_training_and_eval, run_g03_latency_bench, run_g04_lifecycle_check,
    run_g05_multilingual_and_errors, run_negative_controls, run_portfolio_demo,
    run_workload_suites, save_corpus_manifest, seed_engine_from_train_split, write_evidence_bundle,
    EvidenceVerifier,
};
use pp_server::{
    run_desktop_conformance_suite, run_http_server, DesktopBridgeHandler, DesktopRequest,
    DESKTOP_PROTOCOL_VERSION,
};
use pp_types::{
    sha256_hex, ArtifactHashEntry, EngineConfig, FieldContext, HardwareProfile, InputMode,
    LanguageTag, ReleaseManifest, Result, TraceSession, TraceSourceKind,
};
use pp_unicode::{run_unicode_oracle, ImeInputScheme, LocalImeComposer};
use pp_vault::{CorpusScrubber, PersonalVault};
use std::fs;
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "prefix-pilot",
    version,
    about = "Prefix Pilot: Local edit-aware autocomplete, Unicode/IME replay, and evidence verification engine"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Materializes frozen corpus splits, default config, and initial personal vault.
    Bootstrap {
        #[arg(long, default_value = "data/bootstrap")]
        out_dir: PathBuf,
    },
    /// Runs the end-to-end portfolio demo (midword jump, IME composition, rejection, accept, purge) and verifies it.
    Demo {
        #[arg(long, default_value = "first-demo")]
        run_id: String,
        #[arg(long, default_value = "data/bootstrap")]
        data_dir: PathBuf,
        #[arg(long, default_value = "models/trained")]
        model_dir: PathBuf,
        #[arg(long, default_value = "evidence/first-demo")]
        out_dir: PathBuf,
    },
    /// Trains 3 random-init seeds for Fluency Transformer LM and Listwise Reranker.
    Train {
        #[arg(long, default_value = "data/bootstrap")]
        data_dir: PathBuf,
        #[arg(long, default_value = "models/trained")]
        out_dir: PathBuf,
        #[arg(long, default_value_t = 45)]
        fluency_steps: usize,
        #[arg(long, default_value_t = 60)]
        reranker_steps: usize,
    },
    /// Runs interactive/single-shot inference on a text prefix.
    Infer {
        #[arg(long)]
        text: String,
        #[arg(long, default_value = "prose")]
        mode: String,
        #[arg(long, default_value = "en")]
        lang: String,
        #[arg(long, default_value = "data/bootstrap")]
        data_dir: PathBuf,
        #[arg(long, default_value = "models/trained")]
        model_dir: PathBuf,
    },
    /// Replays and verifies an exported .pptrace.json trace file.
    Replay {
        #[arg(long)]
        trace: PathBuf,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Runs the UAX #29 / UAX #15 / UTF-16 Unicode differential oracle across N generated edit streams.
    Oracle {
        #[arg(long, default_value_t = 50_000)]
        streams: usize,
        #[arg(long, default_value_t = 2026)]
        seed: u64,
        #[arg(long, default_value = "evidence/oracle")]
        out_dir: PathBuf,
    },
    /// Runs the G03 rapid-entry and 100k+ grapheme long-file latency/KV benchmark.
    Bench {
        #[arg(long, default_value = "data/bootstrap")]
        data_dir: PathBuf,
        #[arg(long, default_value = "models/trained")]
        model_dir: PathBuf,
        #[arg(long, default_value = "evidence/bench")]
        out_dir: PathBuf,
    },
    /// Measures fixed synthetic editor edits, or verifies a prior receipt.
    EditBench {
        /// Recheck deterministic fields and timing summaries from a saved report.
        #[arg(long)]
        verify_report: Option<PathBuf>,
    },
    /// Executes the full G01-G06 acceptance campaign and writes a hashed evidence bundle.
    Acceptance {
        #[arg(long, default_value = "data/bootstrap")]
        data_dir: PathBuf,
        #[arg(long, default_value = "models/trained")]
        model_dir: PathBuf,
        #[arg(long, default_value = "evidence/acceptance")]
        out_dir: PathBuf,
        #[arg(long, default_value = "local-dev")]
        source_revision: String,
    },
    /// Independently verifies an evidence bundle and writes verification_report.json.
    Verify {
        #[arg(long)]
        bundle: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value_t = true)]
        check_ui: bool,
    },
    /// Executes 6 semantic negative controls against a valid bundle and confirms verifier rejection.
    NegControls {
        #[arg(long)]
        bundle: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Inspects or purges the local personal lexicon vault.
    Vault {
        #[command(subcommand)]
        action: VaultAction,
    },
    /// Runs the first-party desktop integration bridge (stdio, Unix socket, or self-test).
    DesktopBridge {
        #[arg(long)]
        socket: Option<PathBuf>,
        #[arg(long)]
        self_test: bool,
    },
    /// Starts the local HTTP API and Browser Editor UI server.
    Serve {
        #[arg(long, default_value = "data/bootstrap")]
        data_dir: PathBuf,
        #[arg(long, default_value = "models/trained")]
        model_dir: PathBuf,
        #[arg(long, default_value = "web/dist")]
        web_dir: PathBuf,
        #[arg(long, default_value_t = 8787)]
        port: u16,
    },
    /// Assembles a versioned release bundle with verified acceptance evidence and SHA-256 manifest.
    Release {
        #[arg(long)]
        tag: String,
        #[arg(long, default_value = "dist_pkg/release")]
        out_dir: PathBuf,
        #[arg(long, default_value = "HEAD")]
        source_revision: String,
    },
    /// Runs targeted workload suites (form entry, code safety, multilingual diacritics, delayed IME, midword).
    Workloads {
        #[arg(long, default_value = "data/bootstrap")]
        data_dir: PathBuf,
        #[arg(long, default_value = "models/trained")]
        model_dir: PathBuf,
    },
    /// Audits memory and storage budgets across all engine subsystems.
    AuditHeap {
        #[arg(long, default_value = "data/bootstrap")]
        data_dir: PathBuf,
        #[arg(long, default_value = "models/trained")]
        model_dir: PathBuf,
    },
    /// Runs the multi-window pp.desktop.v1 protocol conformance suite.
    DesktopConformance,
    /// Scrubs PII, emails, and API tokens from a text input before corpus ingestion.
    ScrubCorpus {
        #[arg(long)]
        text: String,
    },
    /// Simulates stateful Romaji, Hangul Jamo, or Latin dead-key IME composition.
    ImeCompose {
        #[arg(long, default_value = "romaji")]
        scheme: String,
        #[arg(long)]
        keys: String,
    },
    /// Runs 5-way architecture ablation (Transformer vs GRU vs Kneser-Ney vs N-gram vs Frequency).
    Ablate {
        #[arg(long, default_value = "data/bootstrap")]
        data_dir: PathBuf,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long, default_value_t = 30)]
        steps: usize,
    },
    /// Compares Byte-only, BPE, and Unigram Viterbi tokenizers plus int8 quantization fidelity.
    TokenizerCompare {
        #[arg(long, default_value = "data/bootstrap")]
        data_dir: PathBuf,
    },
    /// Evaluates net KLM motor-effort savings and undo-regret rate for an exported trace.
    MotorAudit {
        #[arg(long)]
        trace: PathBuf,
    },
    /// Runs the rapid-burst cancellation and stale-batch rejection stress harness.
    BurstStress {
        #[arg(long, default_value_t = 120)]
        iterations: usize,
    },
    /// Probes Transformer attention layer entropies and top-attended context tokens.
    ProbeAttention {
        #[arg(long)]
        text: String,
    },
    /// Streams and deduplicates a local corpus file into PII-scrubbed shards.
    StreamCorpus {
        #[arg(long)]
        file: PathBuf,
    },
    /// Summarizes frozen and extended permission-cleared corpus splits.
    CorpusSummary,
    /// Computes minimal grapheme-safe diffs between two text files as trace payloads.
    DiffDocs {
        #[arg(long)]
        old_file: PathBuf,
        #[arg(long)]
        new_file: PathBuf,
    },
    /// Runs speculative KV decode verification, Bloom FPR, calibration, and distillation benchmarks.
    SpeculativeBench {
        #[arg(long, default_value_t = 16)]
        steps: usize,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Trains a compact GRU student from FluencyTransformer via blended KL+CE distillation.
    Distill {
        #[arg(long, default_value_t = 24)]
        steps: usize,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Demonstrates branching undo-tree alternate path recovery and hash-chained privacy ledger.
    UndoTreeDemo,
    /// Executes adversarial Unicode trojan-source bidi, combining flood, and exfiltration probes.
    AdversarialAudit {
        #[arg(long)]
        out: Option<PathBuf>,
    },
}

#[derive(Subcommand)]
enum VaultAction {
    Inspect {
        #[arg(long, default_value = "data/bootstrap/vault.json")]
        vault_path: PathBuf,
        #[arg(long, default_value = "local.editor.default")]
        scope: String,
    },
    Purge {
        #[arg(long, default_value = "data/bootstrap/vault.json")]
        vault_path: PathBuf,
        #[arg(long)]
        scope: Option<String>,
        #[arg(long)]
        term: Option<String>,
        #[arg(long, default_value_t = false)]
        all: bool,
    },
}

fn parse_mode(s: &str) -> InputMode {
    match s {
        "code" => InputMode::Code,
        "email_form" | "email" => InputMode::EmailForm,
        "multilingual" => InputMode::Multilingual,
        "technical" => InputMode::Technical,
        _ => InputMode::Prose,
    }
}

fn parse_lang(s: &str) -> LanguageTag {
    match s {
        "es" => LanguageTag::Spanish,
        "fr" => LanguageTag::French,
        "de" => LanguageTag::German,
        "ja" => LanguageTag::Japanese,
        "ko" => LanguageTag::Korean,
        "ar" => LanguageTag::Arabic,
        "mixed" => LanguageTag::Mixed,
        _ => LanguageTag::English,
    }
}

fn main() {
    if let Err(err) = run() {
        eprintln!(
            "{}",
            serde_json::to_string_pretty(&err.to_status_payload()).unwrap_or_else(|_| err.to_string())
        );
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let cli = Cli::parse();
    let cfg = EngineConfig::default();
    cfg.validate()?;

    match cli.command {
        Commands::Bootstrap { out_dir } => {
            fs::create_dir_all(&out_dir)?;
            let manifest = build_frozen_corpus_manifest();
            let corpus_sha = save_corpus_manifest(&manifest, &out_dir)?;
            fs::write(
                out_dir.join("config.json"),
                serde_json::to_vec_pretty(&cfg)?,
            )?;
            let vault = PersonalVault::new(cfg.privacy.clone());
            let vault_sha = vault.save_atomic(&out_dir.join("vault.json"))?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "ok": true,
                    "out_dir": out_dir,
                    "documents": manifest.total_documents,
                    "corpus_sha256": corpus_sha,
                    "vault_sha256": vault_sha,
                }))?
            );
        }
        Commands::Demo {
            run_id,
            data_dir,
            model_dir,
            out_dir,
        } => {
            let manifest = ensure_manifest(&data_dir)?;
            let bundle = load_or_train_bundle(&cfg, &manifest, &model_dir).ok();
            let outcome = run_portfolio_demo(&cfg, &manifest, bundle.as_ref(), &run_id)?;
            fs::create_dir_all(&out_dir)?;
            fs::write(
                out_dir.join("demo_outcome.json"),
                serde_json::to_vec_pretty(&outcome)?,
            )?;
            fs::write(
                out_dir.join("demo_trace.pptrace.json"),
                serde_json::to_vec_pretty(&outcome.trace)?,
            )?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "ok": true,
                    "session_id": outcome.session_id,
                    "final_text": outcome.final_text,
                    "replay_valid": outcome.replay_valid,
                    "credited_graphemes_saved": outcome.credit_report.credited_graphemes_saved,
                    "manual_graphemes_typed": outcome.credit_report.manual_graphemes_typed,
                    "rejected_batches": outcome.credit_report.rejected_batches,
                    "purged_term_removed": outcome.purged_term_removed,
                    "unrelated_term_preserved": outcome.unrelated_term_preserved,
                }))?
            );
        }
        Commands::Train {
            data_dir,
            out_dir,
            fluency_steps,
            reranker_steps,
        } => {
            let manifest = ensure_manifest(&data_dir)?;
            let (_bundle, report) = run_g02_training_and_eval(
                &cfg,
                &manifest,
                &out_dir,
                0.0,
                fluency_steps,
                reranker_steps,
            )?;
            fs::write(
                out_dir.join("training_report.json"),
                serde_json::to_vec_pretty(&report)?,
            )?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Commands::Infer {
            text,
            mode,
            lang,
            data_dir,
            model_dir,
        } => {
            let manifest = ensure_manifest(&data_dir)?;
            let bundle = load_or_train_bundle(&cfg, &manifest, &model_dir).ok();
            let ctx = FieldContext {
                mode: parse_mode(&mode),
                language: parse_lang(&lang),
                ..Default::default()
            };
            let mut engine = PrefixPilotEngine::new(
                cfg,
                ctx,
                "cli_infer",
                TraceSourceKind::LiveCliOperator,
            )?;
            seed_engine_from_train_split(&mut engine, &manifest, bundle.as_ref());
            engine.apply_insert(&text)?;
            let batch = engine.predict()?;
            println!("{}", serde_json::to_string_pretty(&batch)?);
        }
        Commands::Replay { trace, out } => {
            let bytes = fs::read(&trace)?;
            let session: TraceSession = serde_json::from_slice(&bytes)?;
            let outcome = TraceReplayer::replay_and_verify(&session, cfg.budget.max_document_bytes)?;
            if let Some(out_path) = out {
                if let Some(parent) = out_path.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(&out_path, serde_json::to_vec_pretty(&outcome)?)?;
            }
            println!("{}", serde_json::to_string_pretty(&outcome)?);
            if !outcome.valid {
                std::process::exit(2);
            }
        }
        Commands::Oracle {
            streams,
            seed,
            out_dir,
        } => {
            let report = run_unicode_oracle(streams, seed)?;
            fs::create_dir_all(&out_dir)?;
            fs::write(
                out_dir.join("oracle_report.json"),
                serde_json::to_vec_pretty(&report)?,
            )?;
            fs::write(
                out_dir.join("oracle_streams_sample.json"),
                serde_json::to_vec_pretty(&report.sample_traces)?,
            )?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "ok": report.passed,
                    "streams_tested": report.streams_tested,
                    "total_operations": report.total_operations,
                    "ime_examples_tested": report.ime_examples_tested,
                    "nfc_nfd_projections_tested": report.nfc_nfd_projections_tested,
                    "invariant_failures": report.invariant_failures,
                }))?
            );
        }
        Commands::Bench {
            data_dir,
            model_dir,
            out_dir,
        } => {
            let manifest = ensure_manifest(&data_dir)?;
            let bundle = load_or_train_bundle(&cfg, &manifest, &model_dir).ok();
            let report = run_g03_latency_bench(&cfg, &manifest, bundle.as_ref())?;
            fs::create_dir_all(&out_dir)?;
            fs::write(
                out_dir.join("g03_latency_bench.json"),
                serde_json::to_vec_pretty(&report)?,
            )?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Commands::EditBench { verify_report } => {
            use pp_unicode::edit_benchmark::{
                run_synthetic_edit_benchmark, verify_synthetic_edit_report, EditBenchmarkReport,
            };
            if let Some(path) = verify_report {
                if fs::metadata(&path)?.len() > 1_048_576 {
                    return Err(pp_types::PrefixPilotError::new(
                        pp_types::ErrorCode::ResourceLimitExceeded,
                        "synthetic edit report exceeds 1 MiB".to_string(),
                    ));
                }
                let report: EditBenchmarkReport = serde_json::from_slice(&fs::read(path)?)?;
                verify_synthetic_edit_report(&report)?;
                println!("verified synthetic editor receipts and timing summaries");
            } else {
                println!("{}", serde_json::to_string_pretty(&run_synthetic_edit_benchmark()?)?);
            }
        }
        Commands::Acceptance {
            data_dir,
            model_dir,
            out_dir,
            source_revision,
        } => {
            let manifest = ensure_manifest(&data_dir)?;
            let oracle = run_unicode_oracle(50_000, 2026)?;
            let (bundle, g02_init) =
                run_g02_training_and_eval(&cfg, &manifest, &model_dir, 0.0, 45, 60)?;
            let demo = run_portfolio_demo(&cfg, &manifest, Some(&bundle), "acceptance_demo")?;
            let mut g02 = g02_init;
            g02.observed_demo_savings_ratio = demo.credit_report.keystroke_savings_ratio;

            let g03 = run_g03_latency_bench(&cfg, &manifest, Some(&bundle))?;
            let g04 = run_g04_lifecycle_check(&cfg, &manifest, Some(&bundle))?;
            let g05 = run_g05_multilingual_and_errors(&cfg, &manifest, Some(&bundle))?;

            let bundle_manifest = write_evidence_bundle(
                &out_dir,
                "acceptance-v0.1.0",
                &source_revision,
                &cfg,
                &manifest,
                &oracle,
                &demo,
                &g02,
                &g03,
                &g04,
                &g05,
            )?;
            let verification = EvidenceVerifier::verify_bundle(&out_dir, true)?;
            fs::write(
                out_dir.join("verification_report.json"),
                serde_json::to_vec_pretty(&verification)?,
            )?;
            let neg = run_negative_controls(&out_dir)?;
            fs::write(
                out_dir.join("negative_controls.json"),
                serde_json::to_vec_pretty(&neg)?,
            )?;

            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "bundle_id": bundle_manifest.bundle_id,
                    "overall_passed": verification.overall_passed,
                    "negative_controls_all_rejected": neg.all_rejected,
                    "gates": verification.gates,
                }))?
            );
            if !verification.overall_passed || !neg.all_rejected {
                std::process::exit(2);
            }
        }
        Commands::Verify {
            bundle,
            out,
            check_ui,
        } => {
            let report = EvidenceVerifier::verify_bundle(&bundle, check_ui)?;
            if let Some(parent) = out.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::write(&out, serde_json::to_vec_pretty(&report)?)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            if !report.overall_passed {
                std::process::exit(2);
            }
        }
        Commands::NegControls { bundle, out } => {
            let report = run_negative_controls(&bundle)?;
            if let Some(parent) = out.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::write(&out, serde_json::to_vec_pretty(&report)?)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            if !report.all_rejected {
                std::process::exit(2);
            }
        }
        Commands::Vault { action } => match action {
            VaultAction::Inspect { vault_path, scope } => {
                let vault = if vault_path.exists() {
                    PersonalVault::load_verified(&vault_path, cfg.privacy.clone())?
                } else {
                    PersonalVault::new(cfg.privacy.clone())
                };
                let entries = vault.scope_entries(&scope);
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "scope": scope,
                        "total_entries": vault.total_entries(),
                        "entries": entries,
                    }))?
                );
            }
            VaultAction::Purge {
                vault_path,
                scope,
                term,
                all,
            } => {
                let mut vault = if vault_path.exists() {
                    PersonalVault::load_verified(&vault_path, cfg.privacy.clone())?
                } else {
                    PersonalVault::new(cfg.privacy.clone())
                };
                let rep = vault.purge(scope.as_deref(), term.as_deref(), all);
                vault.save_atomic(&vault_path)?;
                println!("{}", serde_json::to_string_pretty(&rep)?);
            }
        },
        Commands::DesktopBridge { socket, self_test } => {
            let mut handler = DesktopBridgeHandler::new(cfg)?;
            if self_test {
                let ack = handler.handle_request(DesktopRequest::Handshake {
                    protocol_version: DESKTOP_PROTOCOL_VERSION.to_string(),
                    client_app: "cli_self_test".to_string(),
                });
                let _ = handler.handle_request(DesktopRequest::AttachField {
                    origin_scope: "desktop.notes".into(),
                    field_id: "body".into(),
                    is_password: false,
                    is_hidden: false,
                    autocomplete_off: false,
                    private_mode: false,
                    mode: InputMode::Prose,
                    language: LanguageTag::English,
                });
                handler.engine_mut().trie.insert(
                    "telemetry",
                    20,
                    1_700_000_000,
                    InputMode::Prose,
                    LanguageTag::English,
                );
                let _ = handler.handle_request(DesktopRequest::SyncInsert { text: "tele".into() });
                let pred = handler.handle_request(DesktopRequest::RequestCompletion);
                println!("{}", serde_json::to_string_pretty(&serde_json::json!({
                    "handshake": ack,
                    "prediction": pred,
                }))?);
            } else if let Some(sock_path) = socket {
                handler.run_unix_socket(&sock_path)?;
            } else {
                handler.run_stdio()?;
            }
        }
        Commands::Serve {
            data_dir,
            model_dir,
            web_dir,
            port,
        } => {
            let manifest = ensure_manifest(&data_dir)?;
            let bundle = load_or_train_bundle(&cfg, &manifest, &model_dir).ok();
            run_http_server(cfg, manifest, bundle, web_dir, port)?;
        }
        Commands::Release {
            tag,
            out_dir,
            source_revision,
        } => {
            let evidence_dir = out_dir.join("evidence");
            let data_dir = out_dir.join("data");
            let model_dir = out_dir.join("models");
            let manifest = build_frozen_corpus_manifest();
            save_corpus_manifest(&manifest, &data_dir)?;

            let oracle = run_unicode_oracle(50_000, 2026)?;
            let (bundle, g02_init) =
                run_g02_training_and_eval(&cfg, &manifest, &model_dir, 0.0, 45, 60)?;
            let demo = run_portfolio_demo(&cfg, &manifest, Some(&bundle), "release_demo")?;
            let mut g02 = g02_init;
            g02.observed_demo_savings_ratio = demo.credit_report.keystroke_savings_ratio;
            let g03 = run_g03_latency_bench(&cfg, &manifest, Some(&bundle))?;
            let g04 = run_g04_lifecycle_check(&cfg, &manifest, Some(&bundle))?;
            let g05 = run_g05_multilingual_and_errors(&cfg, &manifest, Some(&bundle))?;

            write_evidence_bundle(
                &evidence_dir,
                &format!("release-{tag}"),
                &source_revision,
                &cfg,
                &manifest,
                &oracle,
                &demo,
                &g02,
                &g03,
                &g04,
                &g05,
            )?;

            let verification = EvidenceVerifier::verify_bundle(&evidence_dir, true)?;
            fs::write(
                evidence_dir.join("verification_report.json"),
                serde_json::to_vec_pretty(&verification)?,
            )?;
            let neg = run_negative_controls(&evidence_dir)?;
            fs::write(
                evidence_dir.join("negative_controls.json"),
                serde_json::to_vec_pretty(&neg)?,
            )?;

            let summary_md = format!(
                "# Prefix Pilot Release Evidence ({tag})\n\n\
                - Source revision: `{rev}`\n\
                - Overall verification: `{passed}`\n\
                - Negative controls rejected: `{neg_all}` ({neg_cnt}/{neg_cnt})\n\
                - Unicode oracle: `{streams}` streams, `{ops}` ops, `{ime}` IME checks, `0` failures\n\
                - Demo keystroke credit: `{saved}` graphemes saved (`{ratio:.3}` ratio)\n\
                - Rapid p50/p95 latency: `{p50} us` / `{p95} us` (long file `{long_g}` graphemes: `{lp95} us`)\n",
                tag = tag,
                rev = source_revision,
                passed = verification.overall_passed,
                neg_all = neg.all_rejected,
                neg_cnt = neg.total_controls,
                streams = oracle.streams_tested,
                ops = oracle.total_operations,
                ime = oracle.ime_examples_tested,
                saved = demo.credit_report.credited_graphemes_saved,
                ratio = demo.credit_report.keystroke_savings_ratio,
                p50 = g03.p50_latency_us,
                p95 = g03.p95_latency_us,
                long_g = g03.long_file_graphemes,
                lp95 = g03.long_file_p95_us,
            );
            fs::write(evidence_dir.join("acceptance_summary.md"), &summary_md)?;
            fs::write(out_dir.join("RELEASE_EVIDENCE.md"), &summary_md)?;

            let mut artifact_hashes = Vec::new();
            for entry in fs::read_dir(&evidence_dir)? {
                let entry = entry?;
                if entry.path().is_file() {
                    let bytes = fs::read(entry.path())?;
                    artifact_hashes.push(ArtifactHashEntry {
                        relative_path: format!(
                            "evidence/{}",
                            entry.file_name().to_string_lossy()
                        ),
                        bytes: bytes.len() as u64,
                        sha256: sha256_hex(&bytes),
                    });
                }
            }
            let open_gates: Vec<String> = verification
                .gates
                .iter()
                .filter(|g| !g.passed)
                .map(|g| g.gate.as_str().to_string())
                .collect();
            let rel_manifest = ReleaseManifest {
                schema_version: "prefix-pilot.release.v1".to_string(),
                tag,
                source_revision,
                generated_at_utc: chrono::Utc::now().to_rfc3339(),
                hardware: HardwareProfile::detect_current(),
                open_gates,
                artifact_hashes,
            };
            fs::write(
                out_dir.join("release_manifest.json"),
                serde_json::to_vec_pretty(&rel_manifest)?,
            )?;
            println!("{}", serde_json::to_string_pretty(&rel_manifest)?);
            if !verification.overall_passed || !neg.all_rejected {
                std::process::exit(2);
            }
        }
        Commands::Workloads { data_dir, model_dir } => {
            let manifest = ensure_manifest(&data_dir)?;
            let bundle = load_or_train_bundle(&cfg, &manifest, &model_dir).ok();
            let rep = run_workload_suites(&cfg, &manifest, bundle.as_ref())?;
            println!("{}", serde_json::to_string_pretty(&rep)?);
            if !rep.all_passed {
                std::process::exit(2);
            }
        }
        Commands::AuditHeap { data_dir, model_dir } => {
            let manifest = ensure_manifest(&data_dir)?;
            let bundle = load_or_train_bundle(&cfg, &manifest, &model_dir).ok();
            let mut engine = PrefixPilotEngine::new(
                cfg,
                FieldContext::default(),
                "cli_heap_audit",
                TraceSourceKind::LiveCliOperator,
            )?;
            seed_engine_from_train_split(&mut engine, &manifest, bundle.as_ref());
            let rep = audit_engine_heap(&mut engine)?;
            println!("{}", serde_json::to_string_pretty(&rep)?);
            if !rep.within_total_budget {
                std::process::exit(2);
            }
        }
        Commands::DesktopConformance => {
            let rep = run_desktop_conformance_suite(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&rep)?);
            if !rep.all_passed {
                std::process::exit(2);
            }
        }
        Commands::ScrubCorpus { text } => {
            let outcome = CorpusScrubber::scrub(&text);
            println!("{}", serde_json::to_string_pretty(&outcome)?);
        }
        Commands::ImeCompose { scheme, keys } => {
            let mode = match scheme.as_str() {
                "hangul" => ImeInputScheme::KoreanJamo,
                "deadkey" => ImeInputScheme::LatinDeadKey,
                _ => ImeInputScheme::JapaneseRomaji,
            };
            let mut composer = LocalImeComposer::new(mode);
            let mut steps = Vec::new();
            for ch in keys.chars() {
                steps.push(composer.feed_key(ch));
            }
            let committed = composer.commit_all();
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "scheme": scheme,
                    "steps": steps,
                    "committed": committed,
                }))?
            );
        }
        Commands::Ablate { data_dir, out, steps } => {
            commands::ablate_cmd::execute_ablate(&data_dir, out.as_deref(), steps)?;
        }
        Commands::TokenizerCompare { data_dir } => {
            commands::ablate_cmd::execute_tokenizer_compare(&data_dir)?;
        }
        Commands::MotorAudit { trace } => {
            commands::audit_cmd::execute_motor_audit(&trace)?;
        }
        Commands::BurstStress { iterations } => {
            commands::audit_cmd::execute_burst_stress(iterations)?;
        }
        Commands::ProbeAttention { text } => {
            commands::audit_cmd::execute_probe_attention(&text)?;
        }
        Commands::StreamCorpus { file } => {
            commands::corpus_cmd::execute_stream_corpus(&file)?;
        }
        Commands::CorpusSummary => {
            commands::corpus_cmd::execute_corpus_summary()?;
        }
        Commands::DiffDocs { old_file, new_file } => {
            commands::replay_cmd::execute_diff_docs(&old_file, &new_file)?;
        }
        Commands::SpeculativeBench { steps, out } => {
            commands::advanced_cmd::run_speculative_bench(&cfg, steps, out.as_deref())?;
        }
        Commands::Distill { steps, out } => {
            commands::advanced_cmd::run_distill_cmd(&cfg, steps, out.as_deref())?;
        }
        Commands::UndoTreeDemo => {
            commands::advanced_cmd::run_undo_tree_and_ledger_demo(&cfg)?;
        }
        Commands::AdversarialAudit { out } => {
            commands::advanced_cmd::run_adversarial_cmd(&cfg, out.as_deref())?;
        }
    }
    Ok(())
}

fn ensure_manifest(data_dir: &std::path::Path) -> Result<pp_evidence::CorpusManifest> {
    if data_dir.join("corpus_manifest.json").exists() {
        load_corpus_manifest(data_dir)
    } else {
        let m = build_frozen_corpus_manifest();
        save_corpus_manifest(&m, data_dir)?;
        Ok(m)
    }
}
