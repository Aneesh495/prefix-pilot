use crate::tensor::{matmul, matmul_a_bt_into, matmul_at_b_into, softmax_inplace, Matrix, ParamState};
use pp_types::{sha256_hex, InputMode, LanguageTag, Result, SeedRunSummary};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::time::Instant;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GruConfig {
    pub vocab_size: usize,
    pub d_hidden: usize,
    pub grad_clip_norm: f32,
    pub learning_rate: f32,
    pub weight_decay: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GruSnapshot {
    pub config: GruConfig,
    pub seed: u64,
    pub w_emb: Matrix,
    pub w_xz: Matrix,
    pub w_hz: Matrix,
    pub b_z: Matrix,
    pub w_xr: Matrix,
    pub w_hr: Matrix,
    pub b_r: Matrix,
    pub w_xh: Matrix,
    pub w_hh: Matrix,
    pub b_h: Matrix,
    pub w_out: Matrix,
    pub b_out: Matrix,
}

struct GruStepCache {
    token_id: usize,
    h_prev: Vec<f32>,
    z: Vec<f32>,
    r: Vec<f32>,
    h_tilde: Vec<f32>,
    h_next: Vec<f32>,
    logits_probs: Vec<f32>,
    target_id: usize,
}

/// Recurrent Gated Recurrent Unit (GRU) character/subword language model with
/// analytical BPTT backward pass and O(1)-state incremental decoding.
/// Used for head-to-head architecture ablation against `FluencyTransformer`.
#[derive(Debug, Clone)]
pub struct GruLanguageModel {
    pub config: GruConfig,
    pub seed: u64,
    pub w_emb: ParamState,
    pub w_xz: ParamState,
    pub w_hz: ParamState,
    pub b_z: ParamState,
    pub w_xr: ParamState,
    pub w_hr: ParamState,
    pub b_r: ParamState,
    pub w_xh: ParamState,
    pub w_hh: ParamState,
    pub b_h: ParamState,
    pub w_out: ParamState,
    pub b_out: ParamState,
}

impl GruLanguageModel {
    pub fn from_random_init(config: GruConfig, seed: u64) -> Self {
        let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0x4752_5531);
        let d = config.d_hidden;
        let s = (1.0 / (d as f32)).sqrt();
        Self {
            w_emb: ParamState::new(Matrix::rand_normal_scaled(config.vocab_size, d, 0.05, &mut rng)),
            w_xz: ParamState::new(Matrix::rand_normal_scaled(d, d, s, &mut rng)),
            w_hz: ParamState::new(Matrix::rand_normal_scaled(d, d, s, &mut rng)),
            b_z: ParamState::new(Matrix::zeros(1, d)),
            w_xr: ParamState::new(Matrix::rand_normal_scaled(d, d, s, &mut rng)),
            w_hr: ParamState::new(Matrix::rand_normal_scaled(d, d, s, &mut rng)),
            b_r: ParamState::new(Matrix::zeros(1, d)),
            w_xh: ParamState::new(Matrix::rand_normal_scaled(d, d, s, &mut rng)),
            w_hh: ParamState::new(Matrix::rand_normal_scaled(d, d, s, &mut rng)),
            b_h: ParamState::new(Matrix::zeros(1, d)),
            w_out: ParamState::new(Matrix::rand_normal_scaled(d, config.vocab_size, s, &mut rng)),
            b_out: ParamState::new(Matrix::zeros(1, config.vocab_size)),
            config,
            seed,
        }
    }

    pub fn to_snapshot(&self) -> GruSnapshot {
        GruSnapshot {
            config: self.config.clone(),
            seed: self.seed,
            w_emb: self.w_emb.val.clone(),
            w_xz: self.w_xz.val.clone(),
            w_hz: self.w_hz.val.clone(),
            b_z: self.b_z.val.clone(),
            w_xr: self.w_xr.val.clone(),
            w_hr: self.w_hr.val.clone(),
            b_r: self.b_r.val.clone(),
            w_xh: self.w_xh.val.clone(),
            w_hh: self.w_hh.val.clone(),
            b_h: self.b_h.val.clone(),
            w_out: self.w_out.val.clone(),
            b_out: self.b_out.val.clone(),
        }
    }

    pub fn zero_grad(&mut self) {
        self.w_emb.zero_grad();
        self.w_xz.zero_grad();
        self.w_hz.zero_grad();
        self.b_z.zero_grad();
        self.w_xr.zero_grad();
        self.w_hr.zero_grad();
        self.b_r.zero_grad();
        self.w_xh.zero_grad();
        self.w_hh.zero_grad();
        self.b_h.zero_grad();
        self.w_out.zero_grad();
        self.b_out.zero_grad();
    }

    pub fn step_hidden(&self, token_id: usize, h_prev: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let d = self.config.d_hidden;
        let tid = token_id.min(self.config.vocab_size - 1);
        let x = self.w_emb.val.row(tid);

        let z_x = vec_mat_slice(x, &self.w_xz.val);
        let z_h = vec_mat_slice(h_prev, &self.w_hz.val);
        let r_x = vec_mat_slice(x, &self.w_xr.val);
        let r_h = vec_mat_slice(h_prev, &self.w_hr.val);

        let mut z = vec![0.0_f32; d];
        let mut r = vec![0.0_f32; d];
        let mut rh = vec![0.0_f32; d];
        for i in 0..d {
            z[i] = sigmoid(z_x[i] + z_h[i] + self.b_z.val.data[i]);
            r[i] = sigmoid(r_x[i] + r_h[i] + self.b_r.val.data[i]);
            rh[i] = r[i] * h_prev[i];
        }

        let hx = vec_mat_slice(x, &self.w_xh.val);
        let hh = vec_mat_slice(&rh, &self.w_hh.val);
        let mut h_next = vec![0.0_f32; d];
        for i in 0..d {
            let h_tilde = (hx[i] + hh[i] + self.b_h.val.data[i]).tanh();
            h_next[i] = (1.0 - z[i]) * h_prev[i] + z[i] * h_tilde;
        }

        let mut logits = vec_mat_slice(&h_next, &self.w_out.val);
        for v in 0..self.config.vocab_size {
            logits[v] += self.b_out.val.data[v];
        }
        (h_next, logits)
    }

    pub fn forward_backward(&mut self, inputs: &[usize], targets: &[usize]) -> f32 {
        let t = inputs.len();
        if t == 0 || targets.len() != t {
            return 0.0;
        }
        let d = self.config.d_hidden;
        let v_sz = self.config.vocab_size;
        let mut h = vec![0.0_f32; d];
        let mut caches = Vec::with_capacity(t);
        let mut total_loss = 0.0_f32;

        for pos in 0..t {
            let tid = inputs[pos].min(v_sz - 1);
            let tgt = targets[pos].min(v_sz - 1);
            let x = self.w_emb.val.row(tid);

            let z_x = vec_mat_slice(x, &self.w_xz.val);
            let z_h = vec_mat_slice(&h, &self.w_hz.val);
            let r_x = vec_mat_slice(x, &self.w_xr.val);
            let r_h = vec_mat_slice(&h, &self.w_hr.val);

            let mut z = vec![0.0_f32; d];
            let mut r = vec![0.0_f32; d];
            let mut rh = vec![0.0_f32; d];
            for i in 0..d {
                z[i] = sigmoid(z_x[i] + z_h[i] + self.b_z.val.data[i]);
                r[i] = sigmoid(r_x[i] + r_h[i] + self.b_r.val.data[i]);
                rh[i] = r[i] * h[i];
            }
            let hx = vec_mat_slice(x, &self.w_xh.val);
            let hh = vec_mat_slice(&rh, &self.w_hh.val);
            let mut h_tilde = vec![0.0_f32; d];
            let mut h_next = vec![0.0_f32; d];
            for i in 0..d {
                h_tilde[i] = (hx[i] + hh[i] + self.b_h.val.data[i]).tanh();
                h_next[i] = (1.0 - z[i]) * h[i] + z[i] * h_tilde[i];
            }
            let mut probs = vec_mat_slice(&h_next, &self.w_out.val);
            for v in 0..v_sz {
                probs[v] += self.b_out.val.data[v];
            }
            softmax_inplace(&mut probs);
            total_loss += -(probs[tgt].max(1e-12)).ln();

            caches.push(GruStepCache {
                token_id: tid,
                h_prev: h,
                z,
                r,
                h_tilde,
                h_next: h_next.clone(),
                logits_probs: probs,
                target_id: tgt,
            });
            h = h_next;
        }

        let inv_t = 1.0 / (t as f32);
        let mut dh_next = vec![0.0_f32; d];

        for c in caches.into_iter().rev() {
            let mut d_logits = Matrix::zeros(1, v_sz);
            for v in 0..v_sz {
                let y = if v == c.target_id { 1.0 } else { 0.0 };
                let g = (c.logits_probs[v] - y) * inv_t;
                d_logits.data[v] = g;
                self.b_out.grad.data[v] += g;
            }
            let h_mat = Matrix {
                rows: 1,
                cols: d,
                data: c.h_next.clone(),
            };
            matmul_at_b_into(&h_mat, &d_logits, &mut self.w_out.grad);
            let mut d_h_out = Matrix::zeros(1, d);
            matmul_a_bt_into(&d_logits, &self.w_out.val, &mut d_h_out);

            let mut dh = vec![0.0_f32; d];
            for i in 0..d {
                dh[i] = d_h_out.data[i] + dh_next[i];
            }

            let mut dz_pre = Matrix::zeros(1, d);
            let mut dr_pre = Matrix::zeros(1, d);
            let mut dh_tilde_pre = Matrix::zeros(1, d);
            let mut dh_prev_acc = vec![0.0_f32; d];
            let mut d_rh = vec![0.0_f32; d];

            for i in 0..d {
                dh_prev_acc[i] += dh[i] * (1.0 - c.z[i]);
                let dz = dh[i] * (c.h_tilde[i] - c.h_prev[i]);
                dz_pre.data[i] = dz * c.z[i] * (1.0 - c.z[i]);
                self.b_z.grad.data[i] += dz_pre.data[i];

                let dht = dh[i] * c.z[i];
                dh_tilde_pre.data[i] = dht * (1.0 - c.h_tilde[i] * c.h_tilde[i]);
                self.b_h.grad.data[i] += dh_tilde_pre.data[i];
            }

            let rh_mat = Matrix {
                rows: 1,
                cols: d,
                data: (0..d).map(|i| c.r[i] * c.h_prev[i]).collect(),
            };
            matmul_at_b_into(&rh_mat, &dh_tilde_pre, &mut self.w_hh.grad);
            let mut d_rh_mat = Matrix::zeros(1, d);
            matmul_a_bt_into(&dh_tilde_pre, &self.w_hh.val, &mut d_rh_mat);
            for i in 0..d {
                d_rh[i] = d_rh_mat.data[i];
                dh_prev_acc[i] += d_rh[i] * c.r[i];
                let dr = d_rh[i] * c.h_prev[i];
                dr_pre.data[i] = dr * c.r[i] * (1.0 - c.r[i]);
                self.b_r.grad.data[i] += dr_pre.data[i];
            }

            let x_mat = Matrix {
                rows: 1,
                cols: d,
                data: self.w_emb.val.row(c.token_id).to_vec(),
            };
            let hp_mat = Matrix {
                rows: 1,
                cols: d,
                data: c.h_prev,
            };

            matmul_at_b_into(&x_mat, &dz_pre, &mut self.w_xz.grad);
            matmul_at_b_into(&hp_mat, &dz_pre, &mut self.w_hz.grad);
            matmul_at_b_into(&x_mat, &dr_pre, &mut self.w_xr.grad);
            matmul_at_b_into(&hp_mat, &dr_pre, &mut self.w_hr.grad);
            matmul_at_b_into(&x_mat, &dh_tilde_pre, &mut self.w_xh.grad);

            let dx1 = matmul(&dz_pre, &transpose_mat(&self.w_xz.val));
            let dx2 = matmul(&dr_pre, &transpose_mat(&self.w_xr.val));
            let dx3 = matmul(&dh_tilde_pre, &transpose_mat(&self.w_xh.val));
            let emb_g = self.w_emb.grad.row_mut(c.token_id);
            for i in 0..d {
                emb_g[i] += dx1.data[i] + dx2.data[i] + dx3.data[i];
            }

            let dh1 = matmul(&dz_pre, &transpose_mat(&self.w_hz.val));
            let dh2 = matmul(&dr_pre, &transpose_mat(&self.w_hr.val));
            for i in 0..d {
                dh_next[i] = dh_prev_acc[i] + dh1.data[i] + dh2.data[i];
            }
        }

        total_loss * inv_t
    }

    pub fn clip_and_step(&mut self, step: usize) {
        let lr = self.config.learning_rate;
        let wd = self.config.weight_decay;
        for p in [
            &mut self.w_emb,
            &mut self.w_xz,
            &mut self.w_hz,
            &mut self.b_z,
            &mut self.w_xr,
            &mut self.w_hr,
            &mut self.b_r,
            &mut self.w_xh,
            &mut self.w_hh,
            &mut self.b_h,
            &mut self.w_out,
            &mut self.b_out,
        ] {
            p.adamw_step(lr, 0.9, 0.999, 1e-8, wd, step);
        }
    }
}

pub fn train_gru_seed(
    cfg: &GruConfig,
    tokenizer: &crate::HybridTokenizer,
    train_docs: &[(&str, InputMode, LanguageTag)],
    dev_docs: &[(&str, InputMode, LanguageTag)],
    test_docs: &[(&str, InputMode, LanguageTag)],
    seed: u64,
    steps: usize,
) -> Result<(GruLanguageModel, SeedRunSummary)> {
    let mut model = GruLanguageModel::from_random_init(cfg.clone(), seed);
    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0xCAFE);
    let encoded: Vec<Vec<usize>> = train_docs
        .iter()
        .map(|(t, m, l)| tokenizer.encode_with_tags(t, *m, *l, 64))
        .filter(|s| s.len() >= 6)
        .collect();
    let mut final_loss = 0.0_f64;
    for step in 1..=steps {
        model.zero_grad();
        let seq = &encoded[rng.gen_range(0..encoded.len())];
        final_loss = model.forward_backward(&seq[..seq.len() - 1], &seq[1..]) as f64;
        model.clip_and_step(step);
    }

    let (dev_mrr, _, _, _) = eval_gru(&model, tokenizer, dev_docs);
    let (test_mrr, p1, p3, arr) = eval_gru(&model, tokenizer, test_docs);
    let sha = sha256_hex(&serde_json::to_vec(&model.to_snapshot())?);

    Ok((
        model,
        SeedRunSummary {
            seed,
            model_kind: "gru_sequence_lm".to_string(),
            optimizer_steps: steps,
            final_train_loss: final_loss,
            dev_mrr,
            test_mrr,
            precision_at_1: p1,
            precision_at_3: p3,
            mean_arrival_us: arr,
            weights_sha256: sha,
        },
    ))
}

fn eval_gru(
    model: &GruLanguageModel,
    tokenizer: &crate::HybridTokenizer,
    docs: &[(&str, InputMode, LanguageTag)],
) -> (f64, f64, f64, f64) {
    let mut rr = 0.0;
    let mut p1 = 0usize;
    let mut p3 = 0usize;
    let mut q = 0usize;
    let mut us = 0.0;
    for &(txt, mode, lang) in docs.iter().take(32) {
        let toks = tokenizer.encode_with_tags(txt, mode, lang, 64);
        if toks.len() < 8 {
            continue;
        }
        let split = toks.len() / 2;
        let t0 = Instant::now();
        let mut h = vec![0.0_f32; model.config.d_hidden];
        let mut logits = Vec::new();
        for &tid in &toks[..split] {
            let (hn, lg) = model.step_hidden(tid, &h);
            h = hn;
            logits = lg;
        }
        us += t0.elapsed().as_micros() as f64;
        let mut ranked: Vec<(usize, f32)> = logits.into_iter().enumerate().collect();
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        if let Some(pos) = ranked.iter().position(|&(tid, _)| tid == toks[split]) {
            let r = pos + 1;
            rr += 1.0 / (r as f64);
            if r == 1 {
                p1 += 1;
            }
            if r <= 3 {
                p3 += 1;
            }
        }
        q += 1;
    }
    let qf = q.max(1) as f64;
    (rr / qf, p1 as f64 / qf, p3 as f64 / qf, us / qf)
}

fn vec_mat_slice(x: &[f32], w: &Matrix) -> Vec<f32> {
    let mut out = vec![0.0_f32; w.cols];
    for (p, &xv) in x.iter().enumerate() {
        if xv == 0.0 {
            continue;
        }
        let row = w.row(p);
        for j in 0..w.cols {
            out[j] += xv * row[j];
        }
    }
    out
}

fn transpose_mat(m: &Matrix) -> Matrix {
    let mut out = Matrix::zeros(m.cols, m.rows);
    for r in 0..m.rows {
        for c in 0..m.cols {
            out.row_mut(c)[r] = m.row(r)[c];
        }
    }
    out
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
