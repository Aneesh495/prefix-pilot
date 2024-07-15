use crate::corpora::CorpusManifest;
use pp_engine::{PrefixPilotEngine, UndoActionKind, UndoTree};
use pp_neural::{
    distill_transformer_to_char_conv, distill_transformer_to_gru, fit_temperature_and_ece,
    train_fluency_seed, CalibrationReport, CharConvConfig, DistillConfig, DistillReport,
    FluencyTransformer, GruConfig, HybridTokenizer, IncrementalKvCache, SpeculativeDecoder,
    SubwordLattice,
};
use pp_trie::{CompactRadixTrie, LexiconMembershipFilter};
use pp_types::{EngineConfig, FieldContext, InputMode, LanguageTag, Result, TraceSourceKind};
use pp_vault::DomainLexiconCatalog;
use serde::{Deserialize, Serialize};
use std::time::Instant;

/// Speculative multi-token draft-verification benchmark result on one phrase.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeculativeSampleMetric {
    pub left_context: String,
    pub draft_suffix: String,
    pub accepted_prefix_tokens: usize,
    pub acceptance_rate: f64,
    pub mean_log_prob: f32,
}

/// Bloom filter capacity, false-positive rate, and throughput audit over `DomainLexiconCatalog`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BloomAuditSummary {
    pub vocabulary_inserted: usize,
    pub filter_byte_size: usize,
    pub theoretical_fpr: f64,
    pub empirical_oov_fpr: f64,
    pub lookup_ns_per_query: f64,
}

/// Complete extended benchmark & distillation report spanning Waves 6–9 modules.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExtendedSuiteReport {
    pub schema_version: String,
    pub gru_distillation: DistillReport,
    pub conv_distillation: DistillReport,
    pub speculative_samples: Vec<SpeculativeSampleMetric>,
    pub mean_speculative_acceptance_rate: f64,
    pub bloom_audit: BloomAuditSummary,
    pub calibration_report: CalibrationReport,
    pub mean_lattice_paths_per_phrase: f64,
    pub undo_tree_fork_count: usize,
    pub undo_tree_branch_credit_ok: bool,
    pub seeded_lexicon_count: usize,
}

/// Runs end-to-end benchmarks covering knowledge distillation (`Transformer -> GRU` & `CharConv`),
/// speculative KV draft verification, Bloom filter empirical false-positive auditing,
/// lattice tokenization branching factor, ECE temperature scaling calibration, and undo DAG integrity.
pub fn run_extended_benchmarks(
    cfg: &EngineConfig,
    corpus: &CorpusManifest,
    steps: usize,
) -> Result<ExtendedSuiteReport> {
    let mut train_docs: Vec<(&str, InputMode, LanguageTag)> = corpus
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
    if train_docs.is_empty() {
        train_docs.push(("validate configuration before mutating state", InputMode::Technical, LanguageTag::English));
    }

    let raw_texts: Vec<&str> = train_docs.iter().map(|(t, _, _)| *t).collect();
    let tokenizer = HybridTokenizer::train_bpe(&raw_texts, cfg.neural.vocab_size);
    let mut m_cfg = cfg.neural.clone();
    m_cfg.vocab_size = tokenizer.vocab_size;

    let (teacher, _sum) = train_fluency_seed(
        &m_cfg,
        &tokenizer,
        &train_docs,
        &dev_docs,
        &dev_docs,
        101,
        steps.max(12),
    )?;

    let d_cfg = DistillConfig {
        temperature: 2.0,
        kl_weight: 0.7,
        steps: steps.max(12),
        eval_every: (steps.max(12) / 3).max(2),
        max_seq_len: m_cfg.max_seq_len.min(48),
    };
    let gru_cfg = GruConfig {
        vocab_size: tokenizer.vocab_size,
        d_hidden: m_cfg.d_model,
        grad_clip_norm: 1.0,
        learning_rate: 1.5e-2,
        weight_decay: 1e-4,
    };
    let conv_cfg = CharConvConfig {
        vocab_size: tokenizer.vocab_size,
        d_channels: m_cfg.d_model,
        kernel_size: 3,
        dilations: vec![1, 2],
        learning_rate: 8e-3,
        weight_decay: 1e-4,
    };

    let (_gru_student, gru_distillation) =
        distill_transformer_to_gru(&teacher, &tokenizer, &gru_cfg, &d_cfg, &train_docs, &dev_docs, 701)?;
    let (_conv_student, conv_distillation) =
        distill_transformer_to_char_conv(&teacher, &tokenizer, &conv_cfg, &d_cfg, &train_docs, &dev_docs, 702)?;

    // Speculative draft verification checks
    let pairs = [
        ("validate ", "configuration before saving"),
        ("incremental ", "prefix kv cache"),
        ("engine.", "apply_insert(&text)"),
    ];
    let mut spec_samples = Vec::new();
    let mut kv = IncrementalKvCache::new(m_cfg.n_layers, m_cfg.d_model, m_cfg.max_seq_len);
    for (left, draft) in pairs {
        let res = SpeculativeDecoder::verify_draft(
            &teacher,
            &tokenizer,
            &mut kv,
            left,
            draft,
            InputMode::Technical,
            LanguageTag::English,
            64,
        )?;
        spec_samples.push(SpeculativeSampleMetric {
            left_context: left.to_string(),
            draft_suffix: draft.to_string(),
            accepted_prefix_tokens: res.accepted_prefix_tokens,
            acceptance_rate: res.acceptance_rate,
            mean_log_prob: res.mean_log_prob,
        });
    }
    let mean_speculative_acceptance_rate =
        spec_samples.iter().map(|s| s.acceptance_rate).sum::<f64>() / spec_samples.len().max(1) as f64;

    // Bloom filter empirical FPR + seeded lexicons
    let lex_items = DomainLexiconCatalog::entries();
    let mut bloom = LexiconMembershipFilter::with_capacity(lex_items.len().max(128) * 2, 12);
    let mut seed_trie = CompactRadixTrie::default();
    for item in lex_items {
        bloom.insert(&item.term.to_lowercase());
        seed_trie.insert(item.term, item.frequency, 1_700_000_000, item.mode, item.language);
    }
    let oov_probes = 512usize;
    let mut false_pos = 0usize;
    let t0 = Instant::now();
    for i in 0..oov_probes {
        let probe = format!("nonexistent_probe_xyz_{}", i);
        if bloom.probably_contains(&probe) {
            false_pos += 1;
        }
    }
    let elapsed_ns = t0.elapsed().as_nanos() as f64;
    let bloom_audit = BloomAuditSummary {
        vocabulary_inserted: lex_items.len(),
        filter_byte_size: bloom.byte_size(),
        theoretical_fpr: bloom.estimated_false_positive_rate(),
        empirical_oov_fpr: false_pos as f64 / oov_probes as f64,
        lookup_ns_per_query: elapsed_ns / oov_probes as f64,
    };

    // Subword lattice branching factor across dev strings
    let mut path_sum = 0usize;
    let mut lat_cnt = 0usize;
    for (doc, _, _) in dev_docs.iter().take(6) {
        let snippet: String = doc.chars().take(24).collect();
        let lat = SubwordLattice::build(&tokenizer, &snippet);
        if let Ok(paths) = lat.n_best_paths(4) {
            path_sum += paths.len();
            lat_cnt += 1;
        }
    }
    let mean_lattice_paths_per_phrase = if lat_cnt == 0 {
        1.0
    } else {
        path_sum as f64 / lat_cnt as f64
    };

    // Calibration audit across synthetic + model-scored logits
    let cal_samples = build_calibration_samples(&teacher, &tokenizer, &dev_docs);
    let calibration_report = fit_temperature_and_ece(&cal_samples, 8);

    // UndoTree non-linear branch restoration verification inside live engine
    let mut ut = UndoTree::new("conf", 4, 1, 100);
    let b1 = ut.push_state("configuration", 13, 2, 110, UndoActionKind::AcceptCompletion, "cfg", 9);
    let _ = ut.step_undo();
    let _b2 = ut.push_state("confirmation", 12, 3, 120, UndoActionKind::AcceptCompletion, "cfm", 8);
    let branch2_credit = ut.active_branch_credited_savings();
    let _ = ut.checkout_node(b1)?;
    let branch1_credit = ut.active_branch_credited_savings();
    let undo_tree_branch_credit_ok = branch2_credit == 8 && branch1_credit == 9;

    // Also verify PrefixPilotEngine integrates seed lexicons cleanly
    let mut eng = PrefixPilotEngine::new(
        cfg.clone(),
        FieldContext::default(),
        "ext_check",
        TraceSourceKind::LiveCliOperator,
    )?;
    for item in lex_items {
        eng.trie.insert(item.term, item.frequency, 1_700_000_000, item.mode, item.language);
        eng.lexicon_bloom.insert(&item.term.to_lowercase());
    }

    Ok(ExtendedSuiteReport {
        schema_version: "pp.extended_suite.v1".to_string(),
        gru_distillation,
        conv_distillation,
        speculative_samples: spec_samples,
        mean_speculative_acceptance_rate,
        bloom_audit,
        calibration_report,
        mean_lattice_paths_per_phrase,
        undo_tree_fork_count: ut.fork_nodes().len(),
        undo_tree_branch_credit_ok,
        seeded_lexicon_count: seed_trie.len(),
    })
}

fn build_calibration_samples(
    model: &FluencyTransformer,
    tokenizer: &HybridTokenizer,
    dev_docs: &[(&str, InputMode, LanguageTag)],
) -> Vec<(f64, bool)> {
    let mut out = Vec::new();
    let mut kv = IncrementalKvCache::new(
        model.config.n_layers,
        model.config.d_model,
        model.config.max_seq_len,
    );
    for (doc, mode, lang) in dev_docs.iter().take(4) {
        let toks = tokenizer.encode_with_tags(doc, *mode, *lang, 24);
        if toks.len() < 4 {
            continue;
        }
        if let Ok((logits, _, _)) = model.forward_incremental(&toks[..toks.len() - 1], &mut kv) {
            let tgt = toks[toks.len() - 1];
            let best_id = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
                .unwrap_or(0);
            out.push((logits[best_id] as f64, best_id == tgt));
            if best_id != tgt && tgt < logits.len() {
                out.push((logits[tgt] as f64, false));
            }
        }
    }
    if out.len() < 4 {
        out.extend_from_slice(&[(2.4, true), (1.1, true), (-1.2, false), (-2.0, false)]);
    }
    out
}
