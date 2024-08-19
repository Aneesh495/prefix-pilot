use pp_engine::UndoActionKind;
use pp_evidence::benchmarks::run_portfolio_demo;
use pp_evidence::{build_frozen_corpus_manifest, run_extended_benchmarks};
use pp_neural::{
    build_feature_matrix, distill_transformer_to_gru, fit_temperature_and_ece, train_fluency_seed,
    DistillConfig, GruConfig, HybridTokenizer, IncrementalKvCache, SpeculativeDecoder,
};
use pp_types::{EngineConfig, InputMode, LanguageTag, Result};
use pp_vault::DomainLexiconCatalog;
use serde_json::json;
use std::fs;
use std::path::Path;

/// Runs speculative multi-token verification benchmarks and outputs metrics JSON.
pub fn run_speculative_bench(cfg: &EngineConfig, steps: usize, out: Option<&Path>) -> Result<()> {
    let corpus = build_frozen_corpus_manifest();
    let report = run_extended_benchmarks(cfg, &corpus, steps)?;
    let body = serde_json::to_string_pretty(&report)?;
    if let Some(p) = out {
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(p, &body)?;
    }
    println!("{}", body);
    Ok(())
}

/// Trains a compact GRU student from the FluencyTransformer teacher via KL+CE distillation.
pub fn run_distill_cmd(cfg: &EngineConfig, steps: usize, out: Option<&Path>) -> Result<()> {
    let corpus = build_frozen_corpus_manifest();
    let train_docs: Vec<(&str, InputMode, LanguageTag)> = corpus
        .documents
        .iter()
        .filter(|d| d.split == "train" && d.permission_cleared)
        .map(|d| (d.text.as_str(), d.mode, d.language))
        .collect();
    let dev_docs: Vec<(&str, InputMode, LanguageTag)> = corpus
        .documents
        .iter()
        .filter(|d| d.split == "dev" && d.permission_cleared)
        .map(|d| (d.text.as_str(), d.mode, d.language))
        .collect();
    let raw: Vec<&str> = train_docs.iter().map(|(t, _, _)| *t).collect();
    let tok = HybridTokenizer::train_bpe(&raw, cfg.neural.vocab_size);
    let mut m_cfg = cfg.neural.clone();
    m_cfg.vocab_size = tok.vocab_size;

    let (teacher, t_sum) = train_fluency_seed(&m_cfg, &tok, &train_docs, &dev_docs, &dev_docs, 101, steps.max(12))?;
    let gru_cfg = GruConfig {
        vocab_size: tok.vocab_size,
        d_hidden: m_cfg.d_model,
        grad_clip_norm: 1.0,
        learning_rate: 1.5e-2,
        weight_decay: 1e-4,
    };
    let d_cfg = DistillConfig {
        steps: steps.max(12),
        eval_every: (steps.max(12) / 3).max(2),
        ..Default::default()
    };
    let (_student, drep) = distill_transformer_to_gru(&teacher, &tok, &gru_cfg, &d_cfg, &train_docs, &dev_docs, 77)?;
    let payload = serde_json::to_string_pretty(&json!({
        "teacher_summary": t_sum,
        "distillation_report": drep,
    }))?;
    if let Some(p) = out {
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(p, &payload)?;
    }
    println!("{}", payload);
    Ok(())
}

/// Demonstrates branching undo-tree recovery and audits the hash-chained privacy ledger.
pub fn run_undo_tree_and_ledger_demo(cfg: &EngineConfig) -> Result<()> {
    let mut engine = pp_engine::PrefixPilotEngine::new(
        cfg.clone(),
        pp_types::FieldContext::default(),
        "cli_undo_ledger_demo",
        pp_types::TraceSourceKind::LiveCliOperator,
    )?;
    for item in DomainLexiconCatalog::entries() {
        engine.trie.insert(item.term, item.frequency, 1_700_000_000, item.mode, item.language);
        engine.lexicon_bloom.insert(&item.term.to_lowercase());
    }
    engine.apply_insert("conf")?;
    let b1 = engine.predict()?;
    if let Some(first) = b1.candidates.first().cloned() {
        engine.accept_candidate(&b1.batch_id, &first.candidate_id, None)?;
    }
    let _ = engine.undo()?;
    engine.apply_insert("i")?;
    let b2 = engine.predict()?;
    if let Some(alt) = b2.candidates.first().cloned() {
        engine.accept_candidate(&b2.batch_id, &alt.candidate_id, None)?;
    }
    engine.toggle_privacy(true, false, false);
    engine.purge_vault(Some("local.editor.default"), Some("conf"), false);

    let chain_valid = engine.audit_ledger.verify_chain().is_ok();
    let payload = serde_json::to_string_pretty(&json!({
        "undo_tree_nodes": engine.undo_tree.node_count(),
        "undo_tree_forks": engine.undo_tree.fork_nodes().len(),
        "undo_tree_mermaid": engine.undo_tree.export_mermaid(),
        "audit_ledger_entries": engine.audit_ledger.len(),
        "audit_ledger_chain_verified": chain_valid,
        "prefetch_stats": engine.prefetcher.stats,
        "bloom_bytes": engine.lexicon_bloom.byte_size(),
    }))?;
    println!("{}", payload);

    // Also keep symbols referenced cleanly
    let _ = (
        UndoActionKind::ManualInsert,
        std::any::type_name::<SpeculativeDecoder>(),
        std::any::type_name::<IncrementalKvCache>(),
        fit_temperature_and_ece(&[(1.0, true), (-1.0, false)], 2).calibrated_brier,
    );
    let _ = build_feature_matrix;
    let _ = run_portfolio_demo;
    Ok(())
}

/// Runs automated adversarial Unicode, trojan-source bidi, and privacy isolation probes.
pub fn run_adversarial_cmd(cfg: &EngineConfig, out: Option<&Path>) -> Result<()> {
    let report = pp_evidence::run_adversarial_probes(cfg)?;
    let body = serde_json::to_string_pretty(&report)?;
    if let Some(p) = out {
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(p, &body)?;
    }
    println!("{}", body);
    Ok(())
}
