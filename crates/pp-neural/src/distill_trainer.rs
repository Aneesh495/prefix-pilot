use crate::char_cnn_lm::{CharConvConfig, CharConvLm};
use crate::gru_lm::{GruConfig, GruLanguageModel};
use crate::kv_cache::IncrementalKvCache;
use crate::tensor::softmax_inplace;
use crate::tokenizer::HybridTokenizer;
use crate::transformer::FluencyTransformer;
use pp_types::{sha256_hex, InputMode, LanguageTag, Result};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

/// Hyperparameters for knowledge distillation from a `FluencyTransformer` teacher
/// to an ultra-fast student LM (`CharConvLm` or `GruLanguageModel`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DistillConfig {
    /// Softmax temperature `T >= 1.0` smoothing teacher probability distribution.
    pub temperature: f32,
    /// Weight `alpha in [0, 1]` on KL distillation loss; `(1 - alpha)` is hard-target CE weight.
    pub kl_weight: f32,
    pub steps: usize,
    pub eval_every: usize,
    pub max_seq_len: usize,
}

impl Default for DistillConfig {
    fn default() -> Self {
        Self {
            temperature: 2.0,
            kl_weight: 0.7,
            steps: 80,
            eval_every: 20,
            max_seq_len: 48,
        }
    }
}

/// Telemetry checkpoint captured during distillation training.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DistillStepMetric {
    pub step: usize,
    pub kl_loss: f64,
    pub ce_loss: f64,
    pub total_loss: f64,
    pub dev_top1_agreement_with_teacher: f64,
}

/// Complete report summarizing teacher-student distillation convergence and parameter reduction.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DistillReport {
    pub teacher_model: String,
    pub student_model: String,
    pub seed: u64,
    pub teacher_param_count: usize,
    pub student_param_count: usize,
    pub compression_ratio: f64,
    pub initial_kl: f64,
    pub final_kl: f64,
    pub teacher_dev_mrr: f64,
    pub student_dev_mrr: f64,
    pub telemetry: Vec<DistillStepMetric>,
    pub student_weights_sha256: String,
}

/// Computes softmax at temperature `T` plus exact analytical logit gradients for a blended
/// objective: `L = alpha * T^2 * KL(p_teacher(T) || p_student(T)) + (1 - alpha) * CE(y, p_student(1))`.
///
/// The exact derivative w.r.t. student logit `z_i` is:
/// `dL / dz_i = alpha * T * (p_student_T[i] - p_teacher_T[i]) + (1 - alpha) * (p_student_1[i] - 1_{i == y})`.
pub fn kl_ce_blended_logit_grad(
    teacher_logits: &[f32],
    student_logits: &[f32],
    target_id: usize,
    temperature: f32,
    kl_weight: f32,
) -> (f64, f64, Vec<f32>) {
    let vocab = student_logits.len().min(teacher_logits.len());
    let temp = temperature.max(0.25);

    let mut p_t = vec![0.0_f32; vocab];
    let mut p_s_temp = vec![0.0_f32; vocab];
    let mut p_s_hard = vec![0.0_f32; vocab];
    for v in 0..vocab {
        p_t[v] = teacher_logits[v] / temp;
        p_s_temp[v] = student_logits[v] / temp;
        p_s_hard[v] = student_logits[v];
    }
    softmax_inplace(&mut p_t);
    softmax_inplace(&mut p_s_temp);
    softmax_inplace(&mut p_s_hard);

    let mut kl_sum = 0.0_f64;
    for v in 0..vocab {
        let pt = (p_t[v] as f64).max(1e-9);
        let ps = (p_s_temp[v] as f64).max(1e-9);
        kl_sum += pt * (pt / ps).ln();
    }
    let scaled_kl = kl_sum * (temp as f64) * (temp as f64);

    let hard_ce = -((p_s_hard.get(target_id).copied().unwrap_or(1e-9).max(1e-9)) as f64).ln();

    let alpha = kl_weight.clamp(0.0, 1.0);
    let beta = 1.0 - alpha;
    let mut grad = vec![0.0_f32; vocab];
    for v in 0..vocab {
        let one_hot = if v == target_id { 1.0_f32 } else { 0.0_f32 };
        let g_kl = alpha * temp * (p_s_temp[v] - p_t[v]);
        let g_ce = beta * (p_s_hard[v] - one_hot);
        grad[v] = g_kl + g_ce;
    }

    (scaled_kl, hard_ce, grad)
}

/// Distills a trained `FluencyTransformer` teacher into a compact `GruLanguageModel` student.
///
/// Updates the output projection head `w_out`/`b_out` with exact KL+CE gradients from teacher
/// soft targets while refining recurrent GRU state transitions via standard BPTT passes.
pub fn distill_transformer_to_gru(
    teacher: &FluencyTransformer,
    tokenizer: &HybridTokenizer,
    gru_cfg: &GruConfig,
    distill_cfg: &DistillConfig,
    train_docs: &[(&str, InputMode, LanguageTag)],
    dev_docs: &[(&str, InputMode, LanguageTag)],
    seed: u64,
) -> Result<(GruLanguageModel, DistillReport)> {
    let mut student = GruLanguageModel::from_random_init(gru_cfg.clone(), seed);
    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0xD157);

    let encoded: Vec<Vec<usize>> = train_docs
        .iter()
        .map(|(t, m, l)| tokenizer.encode_with_tags(t, *m, *l, distill_cfg.max_seq_len))
        .filter(|s| s.len() >= 4)
        .collect();

    let dev_encoded: Vec<Vec<usize>> = dev_docs
        .iter()
        .map(|(t, m, l)| tokenizer.encode_with_tags(t, *m, *l, distill_cfg.max_seq_len))
        .filter(|s| s.len() >= 4)
        .collect();

    let mut telemetry = Vec::new();
    let mut initial_kl = 0.0_f64;
    let mut final_kl = 0.0_f64;

    for step in 1..=distill_cfg.steps {
        let seq = &encoded[rng.gen_range(0..encoded.len())];
        let inputs = &seq[..seq.len() - 1];
        let targets = &seq[1..];

        // Compute teacher soft logits using incremental KV cache across sequence
        let teacher_logits = collect_teacher_logits_seq(teacher, inputs)?;

        // Backpropagate student recurrent core first
        student.zero_grad();
        let _hard_loss = student.forward_backward(inputs, targets);

        // Compute student logits step-by-step and inject KL soft-target gradient on readout head
        let mut h = vec![0.0_f32; gru_cfg.d_hidden];
        let mut kl_acc = 0.0_f64;
        let mut ce_acc = 0.0_f64;
        let inv_t = 1.0_f32 / (inputs.len().max(1) as f32);

        for (t, (&tid, &tgt)) in inputs.iter().zip(targets.iter()).enumerate() {
            let (h_next, logits) = student.step_hidden(tid, &h);
            let t_row = &teacher_logits[t];
            let (kl, ce, d_logits) = kl_ce_blended_logit_grad(
                t_row,
                &logits,
                tgt,
                distill_cfg.temperature,
                distill_cfg.kl_weight,
            );
            kl_acc += kl;
            ce_acc += ce;

            // Blend readout gradient with KL derivative (`w_out` shape is [d_hidden x vocab_size])
            for (v, &g_v) in d_logits.iter().enumerate() {
                student.b_out.grad.data[v] += g_v * inv_t * 0.5;
            }
            for (j, &hj) in h_next.iter().enumerate() {
                let row = student.w_out.grad.row_mut(j);
                let h_scaled = hj * inv_t * 0.5;
                for (v, &g_v) in d_logits.iter().enumerate() {
                    if v < row.len() {
                        row[v] += g_v * h_scaled;
                    }
                }
            }
            h = h_next;
        }
        student.clip_and_step(step);

        let mean_kl = kl_acc / inputs.len().max(1) as f64;
        let mean_ce = ce_acc / inputs.len().max(1) as f64;
        if step == 1 {
            initial_kl = mean_kl;
        }
        final_kl = mean_kl;

        if step == 1 || step % distill_cfg.eval_every.max(1) == 0 || step == distill_cfg.steps {
            let agree = compute_top1_agreement(teacher, &student, &dev_encoded);
            let tot = distill_cfg.kl_weight as f64 * mean_kl + (1.0 - distill_cfg.kl_weight as f64) * mean_ce;
            telemetry.push(DistillStepMetric {
                step,
                kl_loss: mean_kl,
                ce_loss: mean_ce,
                total_loss: tot,
                dev_top1_agreement_with_teacher: agree,
            });
        }
    }

    let teacher_params = count_transformer_params(teacher);
    let student_params = count_gru_params(&student);
    let teacher_mrr = eval_teacher_mrr(teacher, &dev_encoded);
    let student_mrr = eval_gru_mrr(&student, &dev_encoded);
    let sha = sha256_hex(&serde_json::to_vec(&student.to_snapshot())?);

    Ok((
        student,
        DistillReport {
            teacher_model: "fluency_transformer".to_string(),
            student_model: "gru_lm".to_string(),
            seed,
            teacher_param_count: teacher_params,
            student_param_count: student_params,
            compression_ratio: teacher_params as f64 / student_params.max(1) as f64,
            initial_kl,
            final_kl,
            teacher_dev_mrr: teacher_mrr,
            student_dev_mrr: student_mrr,
            telemetry,
            student_weights_sha256: sha,
        },
    ))
}

/// Distills a `FluencyTransformer` teacher into a causal dilated `CharConvLm` student.
pub fn distill_transformer_to_char_conv(
    teacher: &FluencyTransformer,
    tokenizer: &HybridTokenizer,
    conv_cfg: &CharConvConfig,
    distill_cfg: &DistillConfig,
    train_docs: &[(&str, InputMode, LanguageTag)],
    dev_docs: &[(&str, InputMode, LanguageTag)],
    seed: u64,
) -> Result<(CharConvLm, DistillReport)> {
    let mut student = CharConvLm::from_random_init(conv_cfg.clone(), seed);
    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0xC04F);

    let encoded: Vec<Vec<usize>> = train_docs
        .iter()
        .map(|(t, m, l)| tokenizer.encode_with_tags(t, *m, *l, distill_cfg.max_seq_len))
        .filter(|s| s.len() >= 6)
        .collect();
    let dev_encoded: Vec<Vec<usize>> = dev_docs
        .iter()
        .map(|(t, m, l)| tokenizer.encode_with_tags(t, *m, *l, distill_cfg.max_seq_len))
        .filter(|s| s.len() >= 6)
        .collect();

    let mut telemetry = Vec::new();
    let mut initial_kl = 0.0_f64;
    let mut final_kl = 0.0_f64;

    for step in 1..=distill_cfg.steps {
        let seq = &encoded[rng.gen_range(0..encoded.len())];
        let inputs = &seq[..seq.len() - 1];
        let targets = &seq[1..];
        let teacher_logits = collect_teacher_logits_seq(teacher, inputs)?;

        student.zero_grad();
        let _ce = student.forward_backward(inputs, targets);
        let s_logits = student.forward_logits(inputs);

        let mut kl_acc = 0.0_f64;
        let mut ce_acc = 0.0_f64;
        let inv_t = 1.0_f32 / inputs.len().max(1) as f32;
        for (t, &tgt) in targets.iter().enumerate() {
            let (kl, ce, d_log) = kl_ce_blended_logit_grad(
                &teacher_logits[t],
                s_logits.row(t),
                tgt,
                distill_cfg.temperature,
                distill_cfg.kl_weight,
            );
            kl_acc += kl;
            ce_acc += ce;
            for (v, &gv) in d_log.iter().enumerate() {
                student.b_out.grad.data[v] += gv * inv_t * 0.25;
            }
        }
        student.step(step);

        let mean_kl = kl_acc / inputs.len().max(1) as f64;
        let mean_ce = ce_acc / inputs.len().max(1) as f64;
        if step == 1 {
            initial_kl = mean_kl;
        }
        final_kl = mean_kl;

        if step == 1 || step % distill_cfg.eval_every.max(1) == 0 || step == distill_cfg.steps {
            let mut match_cnt = 0usize;
            for t in 0..inputs.len() {
                let a = argmax(&teacher_logits[t]);
                let b = argmax(s_logits.row(t));
                if a == b {
                    match_cnt += 1;
                }
            }
            let agree = match_cnt as f64 / inputs.len().max(1) as f64;
            telemetry.push(DistillStepMetric {
                step,
                kl_loss: mean_kl,
                ce_loss: mean_ce,
                total_loss: distill_cfg.kl_weight as f64 * mean_kl + (1.0 - distill_cfg.kl_weight as f64) * mean_ce,
                dev_top1_agreement_with_teacher: agree,
            });
        }
    }

    let teacher_params = count_transformer_params(teacher);
    let student_params = count_conv_params(&student);
    let teacher_dev_mrr = eval_teacher_mrr(teacher, &dev_encoded);
    let student_dev_mrr = eval_conv_mrr(&student, &dev_encoded);
    let sha = sha256_hex(&serde_json::to_vec(&student.to_snapshot())?);

    Ok((
        student,
        DistillReport {
            teacher_model: "fluency_transformer".to_string(),
            student_model: "char_dilated_conv_lm".to_string(),
            seed,
            teacher_param_count: teacher_params,
            student_param_count: student_params,
            compression_ratio: teacher_params as f64 / student_params.max(1) as f64,
            initial_kl,
            final_kl,
            teacher_dev_mrr,
            student_dev_mrr,
            telemetry,
            student_weights_sha256: sha,
        },
    ))
}

fn collect_teacher_logits_seq(teacher: &FluencyTransformer, inputs: &[usize]) -> Result<Vec<Vec<f32>>> {
    let mut kv = IncrementalKvCache::new(
        teacher.config.n_layers,
        teacher.config.d_model,
        teacher.config.max_seq_len.max(inputs.len() + 2),
    );
    let mut out = Vec::with_capacity(inputs.len());
    for end in 1..=inputs.len() {
        let (logits, _, _) = teacher.forward_incremental(&inputs[..end], &mut kv)?;
        out.push(logits);
    }
    Ok(out)
}

fn compute_top1_agreement(
    teacher: &FluencyTransformer,
    student: &GruLanguageModel,
    seqs: &[Vec<usize>],
) -> f64 {
    let mut matches = 0usize;
    let mut total = 0usize;
    for seq in seqs.iter().take(6) {
        if seq.len() < 3 {
            continue;
        }
        let inputs = &seq[..seq.len() - 1];
        if let Ok(tl) = collect_teacher_logits_seq(teacher, inputs) {
            let mut h = vec![0.0_f32; student.config.d_hidden];
            for (t, &tid) in inputs.iter().enumerate() {
                let (h_next, slog) = student.step_hidden(tid, &h);
                if argmax(&tl[t]) == argmax(&slog) {
                    matches += 1;
                }
                total += 1;
                h = h_next;
            }
        }
    }
    matches as f64 / total.max(1) as f64
}

fn eval_teacher_mrr(teacher: &FluencyTransformer, seqs: &[Vec<usize>]) -> f64 {
    let mut rr_sum = 0.0_f64;
    let mut n = 0usize;
    for seq in seqs {
        if seq.len() < 3 {
            continue;
        }
        if let Ok(logits) = collect_teacher_logits_seq(teacher, &seq[..seq.len() - 1]) {
            for (t, &tgt) in seq[1..].iter().enumerate() {
                let rank = rank_of(&logits[t], tgt);
                rr_sum += 1.0 / rank as f64;
                n += 1;
            }
        }
    }
    rr_sum / n.max(1) as f64
}

fn eval_gru_mrr(gru: &GruLanguageModel, seqs: &[Vec<usize>]) -> f64 {
    let mut rr_sum = 0.0_f64;
    let mut n = 0usize;
    for seq in seqs {
        if seq.len() < 3 {
            continue;
        }
        let mut h = vec![0.0_f32; gru.config.d_hidden];
        for (&inp, &tgt) in seq[..seq.len() - 1].iter().zip(seq[1..].iter()) {
            let (h_next, logits) = gru.step_hidden(inp, &h);
            rr_sum += 1.0 / rank_of(&logits, tgt) as f64;
            n += 1;
            h = h_next;
        }
    }
    rr_sum / n.max(1) as f64
}

fn eval_conv_mrr(conv: &CharConvLm, seqs: &[Vec<usize>]) -> f64 {
    let mut rr_sum = 0.0_f64;
    let mut n = 0usize;
    for seq in seqs {
        if seq.len() < 4 {
            continue;
        }
        let logits = conv.forward_logits(&seq[..seq.len() - 1]);
        for (t, &tgt) in seq[1..].iter().enumerate() {
            rr_sum += 1.0 / rank_of(logits.row(t), tgt) as f64;
            n += 1;
        }
    }
    rr_sum / n.max(1) as f64
}

fn rank_of(logits: &[f32], target: usize) -> usize {
    let tv = logits.get(target).copied().unwrap_or(f32::NEG_INFINITY);
    let mut better = 0usize;
    for &v in logits {
        if v > tv {
            better += 1;
        }
    }
    better + 1
}

fn argmax(xs: &[f32]) -> usize {
    xs.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

fn count_transformer_params(m: &FluencyTransformer) -> usize {
    let mut total = m.wte.val.data.len() + m.rms_final.val.data.len();
    for l in &m.layers {
        total += l.wq.val.data.len()
            + l.wk.val.data.len()
            + l.wv.val.data.len()
            + l.wo.val.data.len()
            + l.w_up.val.data.len()
            + l.w_down.val.data.len()
            + l.rms_attn.val.data.len()
            + l.rms_ffn.val.data.len();
    }
    total
}

fn count_gru_params(m: &GruLanguageModel) -> usize {
    m.w_emb.val.data.len()
        + m.w_xz.val.data.len()
        + m.w_hz.val.data.len()
        + m.b_z.val.data.len()
        + m.w_xr.val.data.len()
        + m.w_hr.val.data.len()
        + m.b_r.val.data.len()
        + m.w_xh.val.data.len()
        + m.w_hh.val.data.len()
        + m.b_h.val.data.len()
        + m.w_out.val.data.len()
        + m.b_out.val.data.len()
}

fn count_conv_params(m: &CharConvLm) -> usize {
    let mut total = m.w_emb.val.data.len() + m.w_out.val.data.len() + m.b_out.val.data.len();
    for b in &m.blocks {
        total += b.w_conv.val.data.len() + b.b_conv.val.data.len() + b.w_proj.val.data.len() + b.b_proj.val.data.len();
    }
    total
}
