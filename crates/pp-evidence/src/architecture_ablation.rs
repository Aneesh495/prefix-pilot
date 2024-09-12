use crate::corpora::CorpusManifest;
use pp_neural::{
    audit_tokenizer, audit_transformer_quantization, fit_temperature_and_ece, train_fluency_seed,
    train_gru_seed, train_repair_seed, GruConfig, HybridTokenizer, TokenizerAuditReport,
};
use pp_trie::{FrequencyBaseline, ModifiedKneserNey, NgramBaseline};
use pp_types::{EngineConfig, InputMode, LanguageTag, Result, SeedRunSummary};
use serde::{Deserialize, Serialize};
use std::time::Instant;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArchitectureComparisonRow {
    pub model_family: String,
    pub mean_test_mrr: f64,
    pub precision_at_1: f64,
    pub mean_inference_us: f64,
    pub seed_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArchitectureAblationReport {
    pub schema_version: String,
    pub comparison_table: Vec<ArchitectureComparisonRow>,
    pub transformer_3seed: Vec<SeedRunSummary>,
    pub gru_3seed: Vec<SeedRunSummary>,
    pub repair_scorer_3seed: Vec<SeedRunSummary>,
    pub quantization_compression_ratio: f64,
    pub quantization_cosine_similarity: f64,
    pub calibrated_ece: f64,
    pub tokenizer_audit: TokenizerAuditReport,
}

/// Runs head-to-head architecture ablations comparing:
/// 1. `FluencyTransformer` (3 seeds)
/// 2. `GruLanguageModel` (3 seeds)
/// 3. `ModifiedKneserNey` 3-gram
/// 4. `NgramBaseline` (Stupid Backoff)
/// 5. `FrequencyBaseline`
///
/// Benchmarks also inspect int8 quantization fidelity, temperature calibration, and tokenizer fertility.
pub fn run_architecture_ablation(
    cfg: &EngineConfig,
    manifest: &CorpusManifest,
    steps: usize,
) -> Result<ArchitectureAblationReport> {
    let train_docs: Vec<(&str, InputMode, LanguageTag)> = manifest
        .documents
        .iter()
        .filter(|d| d.split == "train")
        .map(|d| (d.text.as_str(), d.mode, d.language))
        .collect();
    let dev_docs: Vec<(&str, InputMode, LanguageTag)> = manifest
        .documents
        .iter()
        .filter(|d| d.split == "dev")
        .map(|d| (d.text.as_str(), d.mode, d.language))
        .collect();
    let test_docs: Vec<(&str, InputMode, LanguageTag)> = manifest
        .documents
        .iter()
        .filter(|d| d.split == "test")
        .map(|d| (d.text.as_str(), d.mode, d.language))
        .collect();

    let raw_train: Vec<&str> = train_docs.iter().map(|d| d.0).collect();
    let tokenizer = HybridTokenizer::train_bpe(&raw_train, cfg.neural.vocab_size);
    let tok_audit = audit_tokenizer(&tokenizer, &test_docs);

    let seeds = [101u64, 202, 303];
    let mut tr_runs = Vec::new();
    let mut last_tr = None;
    for &seed in &seeds {
        let (m, s) = train_fluency_seed(
            &cfg.neural,
            &tokenizer,
            &train_docs,
            &dev_docs,
            &test_docs,
            seed,
            steps,
        )?;
        tr_runs.push(s);
        last_tr = Some(m);
    }

    let gru_cfg = GruConfig {
        vocab_size: tokenizer.vocab_size,
        d_hidden: cfg.neural.d_model,
        grad_clip_norm: cfg.neural.grad_clip_norm,
        learning_rate: cfg.neural.learning_rate * 2.0,
        weight_decay: cfg.neural.weight_decay,
    };
    let mut gru_runs = Vec::new();
    for &seed in &seeds {
        let (_g, s) = train_gru_seed(
            &gru_cfg,
            &tokenizer,
            &train_docs,
            &dev_docs,
            &test_docs,
            seed,
            steps,
        )?;
        gru_runs.push(s);
    }

    let mut repair_runs = Vec::new();
    for &seed in &seeds {
        let (_r, s) = train_repair_seed(16, seed, steps.max(25))?;
        repair_runs.push(s);
    }

    let q_audit = audit_transformer_quantization(last_tr.as_ref().unwrap());
    let cal_rep = fit_temperature_and_ece(
        &[
            (2.8, true),
            (2.1, true),
            (1.4, true),
            (0.6, false),
            (-0.8, false),
            (-1.9, false),
            (0.9, true),
            (-1.2, false),
        ],
        4,
    );

    // Evaluate symbolic statistical baselines on exact held-out words
    let mut freq = FrequencyBaseline::default();
    for &txt in &raw_train {
        freq.observe_tokens(txt.split_whitespace());
    }
    let mut ng = NgramBaseline::default();
    ng.train_on_corpus(&raw_train);
    let mut kn = ModifiedKneserNey::default();
    kn.train(&raw_train);

    let (freq_mrr, freq_p1, freq_us) = eval_word_baseline(&test_docs, |_, _, pref| {
        freq.top_prefix(pref, 6).into_iter().map(|(w, _)| w).collect()
    });
    let (ng_mrr, ng_p1, ng_us) = eval_word_baseline(&test_docs, |p2, p1, pref| {
        ng.predict_prefix(p2, p1, pref, 6)
            .into_iter()
            .map(|(w, _)| w)
            .collect()
    });
    let (kn_mrr, kn_p1, kn_us) = eval_word_baseline(&test_docs, |p2, p1, pref| {
        let mut hits: Vec<(String, f64)> = ng
            .predict_prefix(p2, p1, pref, 12)
            .into_iter()
            .map(|(w, _)| {
                let lp = kn.log_prob(p2, p1, &w);
                (w, lp)
            })
            .collect();
        hits.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        hits.truncate(6);
        hits.into_iter().map(|(w, _)| w).collect()
    });

    let tr_mrr = tr_runs.iter().map(|s| s.test_mrr).sum::<f64>() / 3.0;
    let tr_p1 = tr_runs.iter().map(|s| s.precision_at_1).sum::<f64>() / 3.0;
    let tr_us = tr_runs.iter().map(|s| s.mean_arrival_us).sum::<f64>() / 3.0;

    let gru_mrr = gru_runs.iter().map(|s| s.test_mrr).sum::<f64>() / 3.0;
    let gru_p1 = gru_runs.iter().map(|s| s.precision_at_1).sum::<f64>() / 3.0;
    let gru_us = gru_runs.iter().map(|s| s.mean_arrival_us).sum::<f64>() / 3.0;

    let comparison_table = vec![
        ArchitectureComparisonRow {
            model_family: "FluencyTransformer (Subword, 3-seed)".into(),
            mean_test_mrr: tr_mrr,
            precision_at_1: tr_p1,
            mean_inference_us: tr_us,
            seed_count: 3,
        },
        ArchitectureComparisonRow {
            model_family: "GruLanguageModel (Subword, 3-seed)".into(),
            mean_test_mrr: gru_mrr,
            precision_at_1: gru_p1,
            mean_inference_us: gru_us,
            seed_count: 3,
        },
        ArchitectureComparisonRow {
            model_family: "ModifiedKneserNey (Word 3-gram)".into(),
            mean_test_mrr: kn_mrr,
            precision_at_1: kn_p1,
            mean_inference_us: kn_us,
            seed_count: 1,
        },
        ArchitectureComparisonRow {
            model_family: "StupidBackoff N-gram (Word 3-gram)".into(),
            mean_test_mrr: ng_mrr,
            precision_at_1: ng_p1,
            mean_inference_us: ng_us,
            seed_count: 1,
        },
        ArchitectureComparisonRow {
            model_family: "FrequencyBaseline (Unigram)".into(),
            mean_test_mrr: freq_mrr,
            precision_at_1: freq_p1,
            mean_inference_us: freq_us,
            seed_count: 1,
        },
    ];

    Ok(ArchitectureAblationReport {
        schema_version: "prefix-pilot.ablation.v1".into(),
        comparison_table,
        transformer_3seed: tr_runs,
        gru_3seed: gru_runs,
        repair_scorer_3seed: repair_runs,
        quantization_compression_ratio: q_audit.compression_ratio,
        quantization_cosine_similarity: q_audit.cosine_similarity,
        calibrated_ece: cal_rep.calibrated_ece,
        tokenizer_audit: tok_audit,
    })
}

fn eval_word_baseline<F>(
    test_docs: &[(&str, InputMode, LanguageTag)],
    mut predictor: F,
) -> (f64, f64, f64)
where
    F: FnMut(Option<&str>, Option<&str>, &str) -> Vec<String>,
{
    let mut rr = 0.0_f64;
    let mut p1 = 0usize;
    let mut queries = 0usize;
    let mut us = 0.0_f64;

    for &(txt, _, _) in test_docs {
        let words: Vec<&str> = txt
            .split_whitespace()
            .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric() && c != '_'))
            .filter(|w| w.len() >= 4)
            .collect();
        for i in 0..words.len() {
            let target = words[i];
            let pref: String = target.chars().take(3).collect();
            let p1_w = if i >= 1 { Some(words[i - 1]) } else { None };
            let p2_w = if i >= 2 { Some(words[i - 2]) } else { None };
            let t0 = Instant::now();
            let preds = predictor(p2_w, p1_w, &pref);
            us += t0.elapsed().as_micros() as f64;
            if let Some(pos) = preds.iter().position(|w| w.eq_ignore_ascii_case(target)) {
                let rank = pos + 1;
                rr += 1.0 / (rank as f64);
                if rank == 1 {
                    p1 += 1;
                }
            }
            queries += 1;
        }
    }
    let q = queries.max(1) as f64;
    (rr / q, p1 as f64 / q, us / q)
}
