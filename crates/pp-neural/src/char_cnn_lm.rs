use crate::tensor::{matmul_a_bt_into, matmul_at_b_into, softmax_inplace, Matrix, ParamState};
use pp_types::{sha256_hex, InputMode, LanguageTag, Result, SeedRunSummary};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::time::Instant;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CharConvConfig {
    pub vocab_size: usize,
    pub d_channels: usize,
    pub kernel_size: usize,
    pub dilations: Vec<usize>,
    pub learning_rate: f32,
    pub weight_decay: f32,
}

impl Default for CharConvConfig {
    fn default() -> Self {
        Self {
            vocab_size: 280,
            d_channels: 48,
            kernel_size: 3,
            dilations: vec![1, 2, 4],
            learning_rate: 5e-3,
            weight_decay: 1e-4,
        }
    }
}

#[derive(Debug, Clone)]
pub struct CausalConvBlock {
    pub dilation: usize,
    pub kernel_size: usize,
    /// `[kernel_size * d_channels x 2 * d_channels]` for Gated Linear Unit (`tanh(a) * sigmoid(b)`).
    pub w_conv: ParamState,
    pub b_conv: ParamState,
    pub w_proj: ParamState,
    pub b_proj: ParamState,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CausalConvBlockSnapshot {
    pub dilation: usize,
    pub kernel_size: usize,
    pub w_conv: Matrix,
    pub b_conv: Matrix,
    pub w_proj: Matrix,
    pub b_proj: Matrix,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CharConvLmSnapshot {
    pub config: CharConvConfig,
    pub seed: u64,
    pub w_emb: Matrix,
    pub blocks: Vec<CausalConvBlockSnapshot>,
    pub w_out: Matrix,
    pub b_out: Matrix,
}

struct ConvBlockCache {
    x_in: Matrix,
    stacked_in: Matrix,
    pre_glu: Matrix,
    gated: Matrix,
    proj_out: Matrix,
}

/// Pure-Rust Causal Dilated 1D Gated Convolutional Language Model (`WaveNet`-style
/// causal receptive field) with full analytical backpropagation and AdamW updates.
/// Serves as a non-recurrent, non-attention convolutional architecture baseline.
#[derive(Debug, Clone)]
pub struct CharConvLm {
    pub config: CharConvConfig,
    pub seed: u64,
    pub w_emb: ParamState,
    pub blocks: Vec<CausalConvBlock>,
    pub w_out: ParamState,
    pub b_out: ParamState,
}

impl CharConvLm {
    pub fn from_random_init(config: CharConvConfig, seed: u64) -> Self {
        let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0x434E_4E31);
        let d = config.d_channels;
        let k = config.kernel_size.max(2);
        let s_conv = (1.0 / ((k * d) as f32)).sqrt();
        let s_proj = (1.0 / (d as f32)).sqrt();

        let w_emb = ParamState::new(Matrix::rand_normal_scaled(config.vocab_size, d, 0.05, &mut rng));
        let mut blocks = Vec::with_capacity(config.dilations.len());
        for &dil in &config.dilations {
            blocks.push(CausalConvBlock {
                dilation: dil.max(1),
                kernel_size: k,
                w_conv: ParamState::new(Matrix::rand_normal_scaled(k * d, 2 * d, s_conv, &mut rng)),
                b_conv: ParamState::new(Matrix::zeros(1, 2 * d)),
                w_proj: ParamState::new(Matrix::rand_normal_scaled(d, d, s_proj, &mut rng)),
                b_proj: ParamState::new(Matrix::zeros(1, d)),
            });
        }
        let w_out = ParamState::new(Matrix::rand_normal_scaled(d, config.vocab_size, s_proj, &mut rng));
        let b_out = ParamState::new(Matrix::zeros(1, config.vocab_size));

        Self {
            config,
            seed,
            w_emb,
            blocks,
            w_out,
            b_out,
        }
    }

    pub fn to_snapshot(&self) -> CharConvLmSnapshot {
        CharConvLmSnapshot {
            config: self.config.clone(),
            seed: self.seed,
            w_emb: self.w_emb.val.clone(),
            blocks: self
                .blocks
                .iter()
                .map(|b| CausalConvBlockSnapshot {
                    dilation: b.dilation,
                    kernel_size: b.kernel_size,
                    w_conv: b.w_conv.val.clone(),
                    b_conv: b.b_conv.val.clone(),
                    w_proj: b.w_proj.val.clone(),
                    b_proj: b.b_proj.val.clone(),
                })
                .collect(),
            w_out: self.w_out.val.clone(),
            b_out: self.b_out.val.clone(),
        }
    }

    pub fn zero_grad(&mut self) {
        self.w_emb.zero_grad();
        self.w_out.zero_grad();
        self.b_out.zero_grad();
        for b in &mut self.blocks {
            b.w_conv.zero_grad();
            b.b_conv.zero_grad();
            b.w_proj.zero_grad();
            b.b_proj.zero_grad();
        }
    }

    pub fn forward_logits(&self, inputs: &[usize]) -> Matrix {
        let t = inputs.len();
        let d = self.config.d_channels;
        let mut x = Matrix::zeros(t, d);
        for (pos, &tid) in inputs.iter().enumerate() {
            x.row_mut(pos)
                .copy_from_slice(self.w_emb.val.row(tid.min(self.config.vocab_size - 1)));
        }

        for block in &self.blocks {
            let stacked = stack_causal_windows(&x, block.kernel_size, block.dilation);
            let mut pre = crate::tensor::matmul(&stacked, &block.w_conv.val);
            for r in 0..t {
                for c in 0..(2 * d) {
                    pre.row_mut(r)[c] += block.b_conv.val.data[c];
                }
            }
            let mut gated = Matrix::zeros(t, d);
            for r in 0..t {
                let pr = pre.row(r);
                let gr = gated.row_mut(r);
                for c in 0..d {
                    let a = pr[c].tanh();
                    let b = sigmoid(pr[d + c]);
                    gr[c] = a * b;
                }
            }
            let mut proj = crate::tensor::matmul(&gated, &block.w_proj.val);
            for r in 0..t {
                for c in 0..d {
                    proj.row_mut(r)[c] += block.b_proj.val.data[c] + x.row(r)[c];
                }
            }
            x = proj;
        }

        let mut logits = crate::tensor::matmul(&x, &self.w_out.val);
        for r in 0..t {
            for v in 0..self.config.vocab_size {
                logits.row_mut(r)[v] += self.b_out.val.data[v];
            }
        }
        logits
    }

    pub fn forward_backward(&mut self, inputs: &[usize], targets: &[usize]) -> f32 {
        let t = inputs.len();
        if t == 0 || targets.len() != t {
            return 0.0;
        }
        let d = self.config.d_channels;
        let v_sz = self.config.vocab_size;

        let mut x = Matrix::zeros(t, d);
        for (pos, &tid) in inputs.iter().enumerate() {
            x.row_mut(pos)
                .copy_from_slice(self.w_emb.val.row(tid.min(v_sz - 1)));
        }

        let mut caches = Vec::with_capacity(self.blocks.len());
        for block in &self.blocks {
            let x_in = x.clone();
            let stacked_in = stack_causal_windows(&x_in, block.kernel_size, block.dilation);
            let mut pre_glu = crate::tensor::matmul(&stacked_in, &block.w_conv.val);
            for r in 0..t {
                for c in 0..(2 * d) {
                    pre_glu.row_mut(r)[c] += block.b_conv.val.data[c];
                }
            }
            let mut gated = Matrix::zeros(t, d);
            for r in 0..t {
                let pr = pre_glu.row(r);
                let gr = gated.row_mut(r);
                for c in 0..d {
                    gr[c] = pr[c].tanh() * sigmoid(pr[d + c]);
                }
            }
            let mut proj_out = crate::tensor::matmul(&gated, &block.w_proj.val);
            for r in 0..t {
                for c in 0..d {
                    proj_out.row_mut(r)[c] += block.b_proj.val.data[c] + x_in.row(r)[c];
                }
            }
            caches.push(ConvBlockCache {
                x_in,
                stacked_in,
                pre_glu,
                gated,
                proj_out: proj_out.clone(),
            });
            x = proj_out;
        }

        let mut logits = crate::tensor::matmul(&x, &self.w_out.val);
        for r in 0..t {
            for v in 0..v_sz {
                logits.row_mut(r)[v] += self.b_out.val.data[v];
            }
        }

        let inv_t = 1.0 / (t as f32);
        let mut loss = 0.0_f32;
        let mut d_logits = Matrix::zeros(t, v_sz);
        for pos in 0..t {
            let mut probs = logits.row(pos).to_vec();
            softmax_inplace(&mut probs);
            let tgt = targets[pos].min(v_sz - 1);
            loss += -(probs[tgt].max(1e-12)).ln();
            let drow = d_logits.row_mut(pos);
            for v in 0..v_sz {
                let y = if v == tgt { 1.0 } else { 0.0 };
                let g = (probs[v] - y) * inv_t;
                drow[v] = g;
                self.b_out.grad.data[v] += g;
            }
        }

        matmul_at_b_into(&x, &d_logits, &mut self.w_out.grad);
        let mut dx = Matrix::zeros(t, d);
        matmul_a_bt_into(&d_logits, &self.w_out.val, &mut dx);

        for (b_idx, cache) in caches.into_iter().enumerate().rev() {
            let block = &mut self.blocks[b_idx];
            let _ = &cache.proj_out;
            for r in 0..t {
                for c in 0..d {
                    block.b_proj.grad.data[c] += dx.row(r)[c];
                }
            }
            matmul_at_b_into(&cache.gated, &dx, &mut block.w_proj.grad);
            let mut d_gated = Matrix::zeros(t, d);
            matmul_a_bt_into(&dx, &block.w_proj.val, &mut d_gated);

            let mut d_pre = Matrix::zeros(t, 2 * d);
            for r in 0..t {
                let pr = cache.pre_glu.row(r);
                let dg = d_gated.row(r);
                let dp = d_pre.row_mut(r);
                for c in 0..d {
                    let tanh_a = pr[c].tanh();
                    let sig_b = sigmoid(pr[d + c]);
                    let da = dg[c] * sig_b * (1.0 - tanh_a * tanh_a);
                    let db = dg[c] * tanh_a * sig_b * (1.0 - sig_b);
                    dp[c] = da;
                    dp[d + c] = db;
                    block.b_conv.grad.data[c] += da;
                    block.b_conv.grad.data[d + c] += db;
                }
            }

            matmul_at_b_into(&cache.stacked_in, &d_pre, &mut block.w_conv.grad);
            let mut d_stacked = Matrix::zeros(t, block.kernel_size * d);
            matmul_a_bt_into(&d_pre, &block.w_conv.val, &mut d_stacked);

            let mut d_x_in = dx; // residual path gradient
            unstack_causal_windows(&d_stacked, block.kernel_size, block.dilation, &mut d_x_in);
            let _ = &cache.x_in;
            dx = d_x_in;
        }

        for (pos, &tid) in inputs.iter().enumerate() {
            let safe = tid.min(v_sz - 1);
            let g_row = self.w_emb.grad.row_mut(safe);
            let dx_row = dx.row(pos);
            for c in 0..d {
                g_row[c] += dx_row[c];
            }
        }

        loss * inv_t
    }

    pub fn step(&mut self, step: usize) {
        let lr = self.config.learning_rate;
        let wd = self.config.weight_decay;
        self.w_emb.adamw_step(lr, 0.9, 0.999, 1e-8, wd, step);
        self.w_out.adamw_step(lr, 0.9, 0.999, 1e-8, wd, step);
        self.b_out.adamw_step(lr, 0.9, 0.999, 1e-8, 0.0, step);
        for b in &mut self.blocks {
            b.w_conv.adamw_step(lr, 0.9, 0.999, 1e-8, wd, step);
            b.b_conv.adamw_step(lr, 0.9, 0.999, 1e-8, 0.0, step);
            b.w_proj.adamw_step(lr, 0.9, 0.999, 1e-8, wd, step);
            b.b_proj.adamw_step(lr, 0.9, 0.999, 1e-8, 0.0, step);
        }
    }
}

pub fn train_char_conv_seed(
    cfg: &CharConvConfig,
    tokenizer: &crate::HybridTokenizer,
    train_docs: &[(&str, InputMode, LanguageTag)],
    dev_docs: &[(&str, InputMode, LanguageTag)],
    test_docs: &[(&str, InputMode, LanguageTag)],
    seed: u64,
    steps: usize,
) -> Result<(CharConvLm, SeedRunSummary)> {
    let mut model = CharConvLm::from_random_init(cfg.clone(), seed);
    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0x1357);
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
        model.step(step);
    }

    let (dev_mrr, _, _, _) = eval_conv(&model, tokenizer, dev_docs);
    let (test_mrr, p1, p3, arr) = eval_conv(&model, tokenizer, test_docs);
    let sha = sha256_hex(&serde_json::to_vec(&model.to_snapshot())?);

    Ok((
        model,
        SeedRunSummary {
            seed,
            model_kind: "char_dilated_conv_lm".to_string(),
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

fn eval_conv(
    model: &CharConvLm,
    tokenizer: &crate::HybridTokenizer,
    docs: &[(&str, InputMode, LanguageTag)],
) -> (f64, f64, f64, f64) {
    let mut rr = 0.0;
    let mut p1 = 0usize;
    let mut p3 = 0usize;
    let mut q = 0usize;
    let mut us = 0.0;
    for &(txt, mode, lang) in docs.iter().take(24) {
        let toks = tokenizer.encode_with_tags(txt, mode, lang, 64);
        if toks.len() < 8 {
            continue;
        }
        let split = toks.len() / 2;
        let t0 = Instant::now();
        let logits_mat = model.forward_logits(&toks[..split]);
        us += t0.elapsed().as_micros() as f64;
        let mut ranked: Vec<(usize, f32)> = logits_mat
            .row(split - 1)
            .iter()
            .copied()
            .enumerate()
            .collect();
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

fn stack_causal_windows(x: &Matrix, kernel_size: usize, dilation: usize) -> Matrix {
    let t = x.rows;
    let d = x.cols;
    let mut out = Matrix::zeros(t, kernel_size * d);
    for pos in 0..t {
        let out_row = out.row_mut(pos);
        for k in 0..kernel_size {
            let lag = (kernel_size - 1 - k) * dilation;
            if pos >= lag {
                let src = x.row(pos - lag);
                out_row[k * d..(k + 1) * d].copy_from_slice(src);
            }
        }
    }
    out
}

fn unstack_causal_windows(d_stacked: &Matrix, kernel_size: usize, dilation: usize, dx_in: &mut Matrix) {
    let t = dx_in.rows;
    let d = dx_in.cols;
    for pos in 0..t {
        let ds_row = d_stacked.row(pos);
        for k in 0..kernel_size {
            let lag = (kernel_size - 1 - k) * dilation;
            if pos >= lag {
                let dst = dx_in.row_mut(pos - lag);
                let src = &ds_row[k * d..(k + 1) * d];
                for c in 0..d {
                    dst[c] += src[c];
                }
            }
        }
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
