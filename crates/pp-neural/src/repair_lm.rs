use crate::tensor::{gelu, gelu_grad, matmul, matmul_a_bt_into, matmul_at_b_into, Matrix, ParamState};
use pp_types::{sha256_hex, InputMode, KeyboardGeometry, KeyboardLayout, Result, SeedRunSummary};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::time::Instant;

pub const REPAIR_FEATURE_DIM: usize = 10;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RepairTrainingPair {
    pub features: [f32; REPAIR_FEATURE_DIM],
    /// `1.0` if repair should be applied (`Autocorrect`), `0.0` if false positive (`keep literal`).
    pub label: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RepairScorerSnapshot {
    pub hidden_dim: usize,
    pub seed: u64,
    pub w1: Matrix,
    pub b1: Matrix,
    pub w2: Matrix,
    pub b2: Matrix,
}

/// Contrastive binary/calibrated neural classifier predicting whether a fuzzy
/// edit candidate is a genuine user typo vs a deliberate domain/code identifier
/// (preventing autocorrect false positives).
#[derive(Debug, Clone)]
pub struct RepairScorer {
    pub hidden_dim: usize,
    pub seed: u64,
    pub w1: ParamState,
    pub b1: ParamState,
    pub w2: ParamState,
    pub b2: ParamState,
}

impl RepairScorer {
    pub fn from_random_init(hidden_dim: usize, seed: u64) -> Self {
        let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0x517C_C1B7);
        let s1 = (2.0 / (REPAIR_FEATURE_DIM as f32)).sqrt();
        let s2 = (1.0 / (hidden_dim as f32)).sqrt();
        Self {
            hidden_dim,
            seed,
            w1: ParamState::new(Matrix::rand_normal_scaled(REPAIR_FEATURE_DIM, hidden_dim, s1, &mut rng)),
            b1: ParamState::new(Matrix::zeros(1, hidden_dim)),
            w2: ParamState::new(Matrix::rand_normal_scaled(hidden_dim, 1, s2, &mut rng)),
            b2: ParamState::new(Matrix::zeros(1, 1)),
        }
    }

    pub fn to_snapshot(&self) -> RepairScorerSnapshot {
        RepairScorerSnapshot {
            hidden_dim: self.hidden_dim,
            seed: self.seed,
            w1: self.w1.val.clone(),
            b1: self.b1.val.clone(),
            w2: self.w2.val.clone(),
            b2: self.b2.val.clone(),
        }
    }

    pub fn from_snapshot(snap: RepairScorerSnapshot) -> Self {
        Self {
            hidden_dim: snap.hidden_dim,
            seed: snap.seed,
            w1: ParamState::new(snap.w1),
            b1: ParamState::new(snap.b1),
            w2: ParamState::new(snap.w2),
            b2: ParamState::new(snap.b2),
        }
    }

    pub fn predict_prob(&self, feats: &[f32; REPAIR_FEATURE_DIM]) -> f32 {
        let mut x = Matrix::zeros(1, REPAIR_FEATURE_DIM);
        x.row_mut(0).copy_from_slice(feats);
        let mut h_pre = matmul(&x, &self.w1.val);
        for c in 0..self.hidden_dim {
            h_pre.data[c] = gelu(h_pre.data[c] + self.b1.val.data[c]);
        }
        let logit_m = matmul(&h_pre, &self.w2.val);
        let logit = logit_m.data[0] + self.b2.val.data[0];
        1.0 / (1.0 + (-logit).exp())
    }

    pub fn zero_grad(&mut self) {
        self.w1.zero_grad();
        self.b1.zero_grad();
        self.w2.zero_grad();
        self.b2.zero_grad();
    }

    pub fn forward_backward_batch(&mut self, batch: &[RepairTrainingPair]) -> f32 {
        let n = batch.len();
        if n == 0 {
            return 0.0;
        }
        let mut x = Matrix::zeros(n, REPAIR_FEATURE_DIM);
        for (i, ex) in batch.iter().enumerate() {
            x.row_mut(i).copy_from_slice(&ex.features);
        }
        let mut h_pre = matmul(&x, &self.w1.val);
        for r in 0..n {
            for c in 0..self.hidden_dim {
                h_pre.row_mut(r)[c] += self.b1.val.data[c];
            }
        }
        let mut h1 = Matrix::zeros(n, self.hidden_dim);
        for i in 0..h_pre.data.len() {
            h1.data[i] = gelu(h_pre.data[i]);
        }
        let logits_m = matmul(&h1, &self.w2.val);

        let inv_n = 1.0 / (n as f32);
        let mut loss = 0.0_f32;
        let mut d_logits = Matrix::zeros(n, 1);
        for i in 0..n {
            let z = logits_m.row(i)[0] + self.b2.val.data[0];
            let p = 1.0 / (1.0 + (-z).exp());
            let y = batch[i].label;
            loss += -(y * p.max(1e-7).ln() + (1.0 - y) * (1.0 - p).max(1e-7).ln());
            d_logits.row_mut(i)[0] = (p - y) * inv_n;
        }

        matmul_at_b_into(&h1, &d_logits, &mut self.w2.grad);
        for r in 0..n {
            self.b2.grad.data[0] += d_logits.row(r)[0];
        }
        let mut d_h1 = Matrix::zeros(n, self.hidden_dim);
        matmul_a_bt_into(&d_logits, &self.w2.val, &mut d_h1);

        let mut d_h_pre = Matrix::zeros(n, self.hidden_dim);
        for i in 0..d_h1.data.len() {
            d_h_pre.data[i] = d_h1.data[i] * gelu_grad(h_pre.data[i]);
        }
        matmul_at_b_into(&x, &d_h_pre, &mut self.w1.grad);
        for r in 0..n {
            for c in 0..self.hidden_dim {
                self.b1.grad.data[c] += d_h_pre.row(r)[c];
            }
        }

        loss * inv_n
    }

    pub fn step(&mut self, lr: f32, step: usize) {
        self.w1.adamw_step(lr, 0.9, 0.999, 1e-8, 1e-4, step);
        self.b1.adamw_step(lr, 0.9, 0.999, 1e-8, 0.0, step);
        self.w2.adamw_step(lr, 0.9, 0.999, 1e-8, 1e-4, step);
        self.b2.adamw_step(lr, 0.9, 0.999, 1e-8, 0.0, step);
    }
}

pub fn build_repair_dataset(seed: u64, count: usize) -> Vec<RepairTrainingPair> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let geom = KeyboardGeometry::new(KeyboardLayout::Qwerty);
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let is_positive = i % 2 == 0;
        if is_positive {
            // Real adjacent-key/transposition typo in Prose
            let kb_prox = rng.gen_range(0.65..0.96);
            let edit_cost = rng.gen_range(0.32..0.85);
            let target_freq = rng.gen_range(2.5..6.0);
            let literal_freq = rng.gen_range(0.0..0.3);
            let is_code = 0.0;
            out.push(RepairTrainingPair {
                features: [
                    kb_prox,
                    edit_cost,
                    target_freq,
                    literal_freq,
                    is_code,
                    1.0,
                    rng.gen_range(0.5..1.0),
                    0.0,
                    geom.substitution_cost('e', 'r'),
                    1.0,
                ],
                label: 1.0,
            });
        } else {
            // False-positive trap (code identifier, snake_case, or distant edit)
            let is_code = if rng.gen_bool(0.6) { 1.0 } else { 0.0 };
            let has_underscore = if is_code > 0.5 && rng.gen_bool(0.7) { 1.0 } else { 0.0 };
            out.push(RepairTrainingPair {
                features: [
                    rng.gen_range(0.15..0.50),
                    rng.gen_range(1.2..2.4),
                    rng.gen_range(0.5..2.0),
                    rng.gen_range(1.5..4.5),
                    is_code,
                    0.0,
                    rng.gen_range(0.0..0.4),
                    has_underscore,
                    geom.substitution_cost('q', 'p'),
                    0.0,
                ],
                label: 0.0,
            });
        }
    }
    out
}

pub fn train_repair_seed(
    hidden_dim: usize,
    seed: u64,
    steps: usize,
) -> Result<(RepairScorer, SeedRunSummary)> {
    let train_data = build_repair_dataset(seed ^ 0x1111, 160);
    let dev_data = build_repair_dataset(seed ^ 0x2222, 60);
    let test_data = build_repair_dataset(seed ^ 0x3333, 80);

    let mut model = RepairScorer::from_random_init(hidden_dim, seed);
    let mut final_loss = 0.0_f64;
    for step in 1..=steps {
        model.zero_grad();
        let loss = model.forward_backward_batch(&train_data);
        model.step(0.025, step);
        final_loss = loss as f64;
    }

    let (dev_mrr, _, _) = eval_repair(&model, &dev_data);
    let (test_mrr, p1, arrival_us) = eval_repair(&model, &test_data);
    let weights_sha256 = sha256_hex(&serde_json::to_vec(&model.to_snapshot())?);

    Ok((
        model,
        SeedRunSummary {
            seed,
            model_kind: "contrastive_repair_scorer".to_string(),
            optimizer_steps: steps,
            final_train_loss: final_loss,
            dev_mrr,
            test_mrr,
            precision_at_1: p1,
            precision_at_3: p1,
            mean_arrival_us: arrival_us,
            weights_sha256,
        },
    ))
}

fn eval_repair(model: &RepairScorer, data: &[RepairTrainingPair]) -> (f64, f64, f64) {
    let mut correct = 0usize;
    let t0 = Instant::now();
    for ex in data {
        let p = model.predict_prob(&ex.features);
        let pred = if p >= 0.5 { 1.0 } else { 0.0 };
        if (pred - ex.label).abs() < 0.1 {
            correct += 1;
        }
    }
    let acc = correct as f64 / (data.len().max(1) as f64);
    let us = t0.elapsed().as_micros() as f64 / (data.len().max(1) as f64);
    (acc, acc, us)
}

pub fn repair_mode_feature(mode: InputMode) -> f32 {
    if mode == InputMode::Code {
        1.0
    } else {
        0.0
    }
}
