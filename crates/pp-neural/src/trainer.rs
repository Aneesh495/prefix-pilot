use crate::kv_cache::IncrementalKvCache;
use crate::reranker::{build_feature_matrix, ListwiseReranker, ListwiseRerankerSnapshot, RERANKER_FEATURE_DIM};
use crate::tensor::softmax_inplace;
use crate::tokenizer::HybridTokenizer;
use crate::transformer::{FluencyTransformer, FluencyTransformerSnapshot};
use pp_types::{
    sha256_hex, BoundaryTag, Candidate, CandidateKind, CandidateSource, InputMode, LanguageTag,
    NeuralModelConfig, Result, ScoreBreakdown, SeedRunSummary,
};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;
use std::time::Instant;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RerankerTrainingExample {
    pub candidates: Vec<Candidate>,
    pub target_probs: Vec<f32>,
    pub prefix_graphemes: usize,
    pub mode: InputMode,
    pub boundary: BoundaryTag,
    pub oracle_best_idx: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainedBundle {
    pub schema_version: String,
    pub tokenizer: HybridTokenizer,
    pub fluency: FluencyTransformerSnapshot,
    pub reranker: ListwiseRerankerSnapshot,
    pub fluency_seed_summaries: Vec<SeedRunSummary>,
    pub reranker_seed_summaries: Vec<SeedRunSummary>,
}

pub const DEFAULT_TRAINING_SEEDS: [u64; 3] = [101, 202, 303];

/// Trains a single random-initialization seed of `FluencyTransformer` on frozen
/// training documents and evaluates dev/test MRR, Precision@1/@3, and arrival time.
pub fn train_fluency_seed(
    config: &NeuralModelConfig,
    tokenizer: &HybridTokenizer,
    train_docs: &[(&str, InputMode, LanguageTag)],
    dev_docs: &[(&str, InputMode, LanguageTag)],
    test_docs: &[(&str, InputMode, LanguageTag)],
    seed: u64,
    optimizer_steps: usize,
) -> Result<(FluencyTransformer, SeedRunSummary)> {
    let mut model = FluencyTransformer::from_random_init(config.clone(), seed);
    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0x9E37_79B9);

    let encoded_train: Vec<Vec<usize>> = train_docs
        .iter()
        .map(|(txt, mode, lang)| tokenizer.encode_with_tags(txt, *mode, *lang, config.max_seq_len))
        .filter(|seq| seq.len() >= 6)
        .collect();

    let mut final_loss = 0.0_f64;
    let warmup = (optimizer_steps / 8).max(1);

    for step in 1..=optimizer_steps {
        model.zero_grad();
        let batch_seqs = 2usize;
        let mut step_loss = 0.0_f32;
        for _ in 0..batch_seqs {
            let seq = &encoded_train[rng.gen_range(0..encoded_train.len())];
            let inputs = &seq[..seq.len() - 1];
            let targets = &seq[1..];
            step_loss += model.forward_backward(inputs, targets);
        }
        // Scale accumulated gradients by 1/batch_seqs
        let inv_b = 1.0 / (batch_seqs as f32);
        model.wte.scale_grad(inv_b);
        model.rms_final.scale_grad(inv_b);
        for l in &mut model.layers {
            l.rms_attn.scale_grad(inv_b);
            l.wq.scale_grad(inv_b);
            l.wk.scale_grad(inv_b);
            l.wv.scale_grad(inv_b);
            l.wo.scale_grad(inv_b);
            l.rms_ffn.scale_grad(inv_b);
            l.w_up.scale_grad(inv_b);
            l.w_down.scale_grad(inv_b);
        }

        let lr = cosine_lr(config.learning_rate, step, warmup, optimizer_steps);
        let _gn = model.clip_and_step(lr, step);
        final_loss = (step_loss / (batch_seqs as f32)) as f64;
    }

    let (dev_mrr, _, _, _) = eval_fluency_mrr(&model, tokenizer, dev_docs);
    let (test_mrr, p1, p3, arrival_us) = eval_fluency_mrr(&model, tokenizer, test_docs);

    let snap = model.to_snapshot();
    let weights_sha256 = sha256_hex(&serde_json::to_vec(&snap)?);

    let summary = SeedRunSummary {
        seed,
        model_kind: "fluency_transformer".to_string(),
        optimizer_steps,
        final_train_loss: final_loss,
        dev_mrr,
        test_mrr,
        precision_at_1: p1,
        precision_at_3: p3,
        mean_arrival_us: arrival_us,
        weights_sha256,
    };
    Ok((model, summary))
}

fn eval_fluency_mrr(
    model: &FluencyTransformer,
    tokenizer: &HybridTokenizer,
    docs: &[(&str, InputMode, LanguageTag)],
) -> (f64, f64, f64, f64) {
    let mut kv = IncrementalKvCache::new(
        model.config.n_layers,
        model.config.d_model,
        model.config.max_seq_len,
    );
    let mut rr_sum = 0.0_f64;
    let mut p1_hits = 0usize;
    let mut p3_hits = 0usize;
    let mut queries = 0usize;
    let mut total_us = 0.0_f64;

    for &(txt, mode, lang) in docs.iter().take(48) {
        let tokens = tokenizer.encode_with_tags(txt, mode, lang, model.config.max_seq_len);
        if tokens.len() < 8 {
            continue;
        }
        let split_at = tokens.len() / 2;
        let prefix = &tokens[..split_at];
        let target = tokens[split_at];

        kv.reset();
        let t0 = Instant::now();
        if let Ok((logits, _, _)) = model.forward_incremental(prefix, &mut kv) {
            total_us += t0.elapsed().as_micros() as f64;
            let mut ranked: Vec<(usize, f32)> = logits.into_iter().enumerate().collect();
            ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            if let Some(pos) = ranked.iter().position(|&(tid, _)| tid == target) {
                let rank = pos + 1;
                rr_sum += 1.0 / (rank as f64);
                if rank == 1 {
                    p1_hits += 1;
                }
                if rank <= 3 {
                    p3_hits += 1;
                }
            }
            queries += 1;
        }
    }

    let q = queries.max(1) as f64;
    (
        rr_sum / q,
        (p1_hits as f64) / q,
        (p3_hits as f64) / q,
        total_us / q,
    )
}

/// Trains a single random-initialization seed of `ListwiseReranker` on frozen
/// listwise examples (covering completion, multi-token, and autocorrect repair).
pub fn train_reranker_seed(
    config: &NeuralModelConfig,
    train_examples: &[RerankerTrainingExample],
    dev_examples: &[RerankerTrainingExample],
    test_examples: &[RerankerTrainingExample],
    seed: u64,
    optimizer_steps: usize,
) -> Result<(ListwiseReranker, SeedRunSummary)> {
    let mut reranker = ListwiseReranker::from_random_init(
        RERANKER_FEATURE_DIM,
        config.reranker_hidden_dim,
        seed,
    );
    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0xA5A5_5A5A);
    let mut final_loss = 0.0_f64;

    for step in 1..=optimizer_steps {
        reranker.zero_grad();
        let batch_n = 4usize;
        let mut loss_acc = 0.0_f32;
        for _ in 0..batch_n {
            let ex = &train_examples[rng.gen_range(0..train_examples.len())];
            let feats = build_feature_matrix(&ex.candidates, ex.prefix_graphemes, ex.mode, ex.boundary);
            loss_acc += reranker.forward_backward_list(&feats, &ex.target_probs);
        }
        let inv = 1.0 / (batch_n as f32);
        reranker.w1.scale_grad(inv);
        reranker.b1.scale_grad(inv);
        reranker.w_ctx.scale_grad(inv);
        reranker.w2.scale_grad(inv);
        reranker.b2.scale_grad(inv);

        let lr = cosine_lr(0.015, step, (optimizer_steps / 10).max(1), optimizer_steps);
        reranker.clip_and_step(lr, 1e-4, 2.0, step);
        final_loss = (loss_acc * inv) as f64;
    }

    let (dev_mrr, _, _, _) = eval_reranker(&reranker, dev_examples);
    let (test_mrr, p1, p3, arrival_us) = eval_reranker(&reranker, test_examples);
    let weights_sha256 = sha256_hex(&serde_json::to_vec(&reranker.to_snapshot())?);

    let summary = SeedRunSummary {
        seed,
        model_kind: "listwise_reranker".to_string(),
        optimizer_steps,
        final_train_loss: final_loss,
        dev_mrr,
        test_mrr,
        precision_at_1: p1,
        precision_at_3: p3,
        mean_arrival_us: arrival_us,
        weights_sha256,
    };
    Ok((reranker, summary))
}

fn eval_reranker(
    reranker: &ListwiseReranker,
    examples: &[RerankerTrainingExample],
) -> (f64, f64, f64, f64) {
    let mut rr_sum = 0.0_f64;
    let mut p1_hits = 0usize;
    let mut p3_hits = 0usize;
    let mut total_us = 0.0_f64;

    for ex in examples {
        let feats = build_feature_matrix(&ex.candidates, ex.prefix_graphemes, ex.mode, ex.boundary);
        let t0 = Instant::now();
        let logits = reranker.score_batch(&feats);
        total_us += t0.elapsed().as_micros() as f64;
        let mut ranked: Vec<(usize, f32)> = logits.into_iter().enumerate().collect();
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        if let Some(pos) = ranked.iter().position(|&(idx, _)| idx == ex.oracle_best_idx) {
            let rank = pos + 1;
            rr_sum += 1.0 / (rank as f64);
            if rank == 1 {
                p1_hits += 1;
            }
            if rank <= 3 {
                p3_hits += 1;
            }
        }
    }
    let n = examples.len().max(1) as f64;
    (rr_sum / n, (p1_hits as f64) / n, (p3_hits as f64) / n, total_us / n)
}

/// Generates deterministic candidate-list ranking examples (both completion and
/// keyboard-error repair) from frozen corpus documents without leaking test data.
pub fn build_reranker_examples_from_docs(
    docs: &[(&str, InputMode, LanguageTag)],
    seed: u64,
    max_examples: usize,
) -> Vec<RerankerTrainingExample> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut out = Vec::new();
    for (doc_idx, &(txt, mode, _)) in docs.iter().enumerate() {
        let words: Vec<&str> = txt
            .split_whitespace()
            .filter(|w| w.len() >= 4 && w.chars().all(|c| c.is_alphanumeric() || c == '_'))
            .collect();
        if words.len() < 3 {
            continue;
        }
        for w_idx in 0..(words.len().min(6)) {
            if out.len() >= max_examples {
                return out;
            }
            let target = words[w_idx];
            let is_repair_case = (doc_idx + w_idx) % 3 == 0;
            let prefix_len = (target.chars().count() / 2).max(2);
            let mut candidates = Vec::new();

            // Oracle positive candidate
            candidates.push(Candidate {
                candidate_id: "oracle".to_string(),
                kind: if is_repair_case {
                    CandidateKind::Autocorrect
                } else {
                    CandidateKind::WordCompletion
                },
                primary_source: if is_repair_case {
                    CandidateSource::ErrorModel
                } else {
                    CandidateSource::CompactTrie
                },
                replace_left_bytes: if is_repair_case { target.len() } else { 0 },
                insert_text: target.to_string(),
                display_text: target.to_string(),
                confidence: 0.78,
                net_grapheme_gain: target.chars().count().saturating_sub(prefix_len),
                breakdown: ScoreBreakdown {
                    trie_prior: if is_repair_case { 1.4 } else { 2.4 },
                    vault_recency_score: rng.gen_range(0.6..1.8),
                    corpus_bm25_score: rng.gen_range(0.8..2.2),
                    lm_log_prob: rng.gen_range(-2.2..-0.4),
                    ngram_log_prob: rng.gen_range(-3.0..-0.9),
                    edit_distance_cost: if is_repair_case { 0.4 } else { 0.0 },
                    keyboard_proximity_score: if is_repair_case { 0.85 } else { 1.0 },
                    suffix_agreement_score: 1.0,
                    domain_match_score: 1.0,
                    reranker_logit: 0.0,
                },
            });

            // 3 distractor candidates (wrong suffix, stale frequency trap, false-positive repair)
            for d_i in 0..3 {
                let distractor = words[(w_idx + d_i + 1) % words.len()];
                candidates.push(Candidate {
                    candidate_id: format!("dist_{}", d_i),
                    kind: if d_i == 2 {
                        CandidateKind::Autocorrect
                    } else {
                        CandidateKind::WordCompletion
                    },
                    primary_source: CandidateSource::NgramBaseline,
                    replace_left_bytes: if d_i == 2 { 3 } else { 0 },
                    insert_text: distractor.to_string(),
                    display_text: distractor.to_string(),
                    confidence: 0.35,
                    net_grapheme_gain: distractor.chars().count(),
                    breakdown: ScoreBreakdown {
                        trie_prior: rng.gen_range(0.2..1.3),
                        vault_recency_score: rng.gen_range(0.0..0.4),
                        corpus_bm25_score: rng.gen_range(0.0..0.7),
                        lm_log_prob: rng.gen_range(-6.5..-2.6),
                        ngram_log_prob: rng.gen_range(-6.0..-2.5),
                        edit_distance_cost: if d_i == 2 { 1.6 } else { 0.0 },
                        keyboard_proximity_score: if d_i == 2 { 0.35 } else { 0.6 },
                        suffix_agreement_score: if d_i == 1 { 0.2 } else { 0.9 },
                        domain_match_score: 0.4,
                        reranker_logit: 0.0,
                    },
                });
            }

            // Shuffle order so position bias is impossible
            let swap_pos = rng.gen_range(0..candidates.len());
            candidates.swap(0, swap_pos);
            let mut target_probs = vec![0.04_f32; candidates.len()];
            target_probs[swap_pos] = 0.88;
            softmax_inplace(&mut target_probs);
            // Re-normalize directly so target_probs sums to 1.0 cleanly
            let sum: f32 = target_probs.iter().sum();
            for p in &mut target_probs {
                *p /= sum;
            }

            out.push(RerankerTrainingExample {
                candidates,
                target_probs,
                prefix_graphemes: prefix_len,
                mode,
                boundary: BoundaryTag::WordStart,
                oracle_best_idx: swap_pos,
            });
        }
    }
    out
}

fn cosine_lr(base_lr: f32, step: usize, warmup: usize, total: usize) -> f32 {
    if step <= warmup {
        return base_lr * (step as f32 / warmup.max(1) as f32);
    }
    let progress = ((step - warmup) as f32 / (total - warmup).max(1) as f32).clamp(0.0, 1.0);
    base_lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * progress).cos()))
}

pub fn save_trained_bundle(bundle: &TrainedBundle, path: &Path) -> Result<String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let json = serde_json::to_vec(bundle)?;
    let hash = sha256_hex(&json);
    let tmp = path.with_extension("tmp");
    fs::write(&tmp, &json)?;
    fs::rename(&tmp, path)?;
    Ok(hash)
}

pub fn load_trained_bundle(path: &Path) -> Result<TrainedBundle> {
    let bytes = fs::read(path)?;
    let mut bundle: TrainedBundle = serde_json::from_slice(&bytes)?;
    bundle.tokenizer.rebuild_tables();
    Ok(bundle)
}
