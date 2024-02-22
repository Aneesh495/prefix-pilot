use crate::kv_cache::IncrementalKvCache;
use crate::tensor::{
    apply_rope_vec, apply_rope_vec_backward, gelu, gelu_grad, matmul, matmul_a_bt_into,
    matmul_at_b_into, rmsnorm_backward, rmsnorm_forward, softmax_inplace, Matrix, ParamState,
};
use pp_types::{NeuralModelConfig, Result};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone)]
pub struct TransformerLayerParams {
    pub rms_attn: ParamState,
    pub wq: ParamState,
    pub wk: ParamState,
    pub wv: ParamState,
    pub wo: ParamState,
    pub rms_ffn: ParamState,
    pub w_up: ParamState,
    pub w_down: ParamState,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransformerLayerSnapshot {
    pub rms_attn: Matrix,
    pub wq: Matrix,
    pub wk: Matrix,
    pub wv: Matrix,
    pub wo: Matrix,
    pub rms_ffn: Matrix,
    pub w_up: Matrix,
    pub w_down: Matrix,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FluencyTransformerSnapshot {
    pub config: NeuralModelConfig,
    pub seed: u64,
    pub wte: Matrix,
    pub rms_final: Matrix,
    pub layers: Vec<TransformerLayerSnapshot>,
}

struct LayerForwardCache {
    x_in: Matrix,
    x_norm1: Matrix,
    inv_rms1: Vec<f32>,
    q_rope: Matrix,
    k_rope: Matrix,
    v: Matrix,
    attn_weights: Vec<Vec<f32>>, // per head: seq x seq
    attn_out: Matrix,
    x_mid: Matrix,
    x_norm2: Matrix,
    inv_rms2: Vec<f32>,
    ffn_pre: Matrix,
    ffn_act: Matrix,
}

/// Pure-Rust Causal Transformer Language Model with RoPE, Pre-RMSNorm,
/// weight-tied embeddings, analytical backpropagation, and incremental KV-cache decoding.
#[derive(Debug, Clone)]
pub struct FluencyTransformer {
    pub config: NeuralModelConfig,
    pub seed: u64,
    pub wte: ParamState,
    pub rms_final: ParamState,
    pub layers: Vec<TransformerLayerParams>,
}

impl FluencyTransformer {
    pub fn from_random_init(config: NeuralModelConfig, seed: u64) -> Self {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let d = config.d_model;
        let ff = config.d_ff;
        let scale_d = (1.0 / (d as f32)).sqrt();
        let scale_ff = (1.0 / (ff as f32)).sqrt();
        let scale_res = scale_d / ((2.0 * config.n_layers as f32).sqrt());

        let wte = ParamState::new(Matrix::rand_normal_scaled(
            config.vocab_size,
            d,
            0.04,
            &mut rng,
        ));
        let rms_final = ParamState::new(Matrix::ones(1, d));

        let mut layers = Vec::with_capacity(config.n_layers);
        for _ in 0..config.n_layers {
            layers.push(TransformerLayerParams {
                rms_attn: ParamState::new(Matrix::ones(1, d)),
                wq: ParamState::new(Matrix::rand_normal_scaled(d, d, scale_d, &mut rng)),
                wk: ParamState::new(Matrix::rand_normal_scaled(d, d, scale_d, &mut rng)),
                wv: ParamState::new(Matrix::rand_normal_scaled(d, d, scale_d, &mut rng)),
                wo: ParamState::new(Matrix::rand_normal_scaled(d, d, scale_res, &mut rng)),
                rms_ffn: ParamState::new(Matrix::ones(1, d)),
                w_up: ParamState::new(Matrix::rand_normal_scaled(d, ff, scale_d, &mut rng)),
                w_down: ParamState::new(Matrix::rand_normal_scaled(ff, d, scale_ff, &mut rng)),
            });
        }

        Self {
            config,
            seed,
            wte,
            rms_final,
            layers,
        }
    }

    pub fn to_snapshot(&self) -> FluencyTransformerSnapshot {
        FluencyTransformerSnapshot {
            config: self.config.clone(),
            seed: self.seed,
            wte: self.wte.val.clone(),
            rms_final: self.rms_final.val.clone(),
            layers: self
                .layers
                .iter()
                .map(|l| TransformerLayerSnapshot {
                    rms_attn: l.rms_attn.val.clone(),
                    wq: l.wq.val.clone(),
                    wk: l.wk.val.clone(),
                    wv: l.wv.val.clone(),
                    wo: l.wo.val.clone(),
                    rms_ffn: l.rms_ffn.val.clone(),
                    w_up: l.w_up.val.clone(),
                    w_down: l.w_down.val.clone(),
                })
                .collect(),
        }
    }

    pub fn from_snapshot(snap: FluencyTransformerSnapshot) -> Self {
        Self {
            config: snap.config,
            seed: snap.seed,
            wte: ParamState::new(snap.wte),
            rms_final: ParamState::new(snap.rms_final),
            layers: snap
                .layers
                .into_iter()
                .map(|l| TransformerLayerParams {
                    rms_attn: ParamState::new(l.rms_attn),
                    wq: ParamState::new(l.wq),
                    wk: ParamState::new(l.wk),
                    wv: ParamState::new(l.wv),
                    wo: ParamState::new(l.wo),
                    rms_ffn: ParamState::new(l.rms_ffn),
                    w_up: ParamState::new(l.w_up),
                    w_down: ParamState::new(l.w_down),
                })
                .collect(),
        }
    }

    pub fn zero_grad(&mut self) {
        self.wte.zero_grad();
        self.rms_final.zero_grad();
        for l in &mut self.layers {
            l.rms_attn.zero_grad();
            l.wq.zero_grad();
            l.wk.zero_grad();
            l.wv.zero_grad();
            l.wo.zero_grad();
            l.rms_ffn.zero_grad();
            l.w_up.zero_grad();
            l.w_down.zero_grad();
        }
    }

    pub fn clip_and_step(&mut self, lr: f32, step: usize) -> f32 {
        let mut sq = self.wte.grad_sq_norm() + self.rms_final.grad_sq_norm();
        for l in &self.layers {
            sq += l.rms_attn.grad_sq_norm()
                + l.wq.grad_sq_norm()
                + l.wk.grad_sq_norm()
                + l.wv.grad_sq_norm()
                + l.wo.grad_sq_norm()
                + l.rms_ffn.grad_sq_norm()
                + l.w_up.grad_sq_norm()
                + l.w_down.grad_sq_norm();
        }
        let norm = sq.sqrt() as f32;
        if norm > self.config.grad_clip_norm && norm > 0.0 {
            let scale = self.config.grad_clip_norm / norm;
            self.wte.scale_grad(scale);
            self.rms_final.scale_grad(scale);
            for l in &mut self.layers {
                l.rms_attn.scale_grad(scale);
                l.wq.scale_grad(scale);
                l.wk.scale_grad(scale);
                l.wv.scale_grad(scale);
                l.wo.scale_grad(scale);
                l.rms_ffn.scale_grad(scale);
                l.w_up.scale_grad(scale);
                l.w_down.scale_grad(scale);
            }
        }
        let wd = self.config.weight_decay;
        self.wte.adamw_step(lr, 0.9, 0.95, 1e-8, wd, step);
        self.rms_final.adamw_step(lr, 0.9, 0.95, 1e-8, 0.0, step);
        for l in &mut self.layers {
            l.rms_attn.adamw_step(lr, 0.9, 0.95, 1e-8, 0.0, step);
            l.wq.adamw_step(lr, 0.9, 0.95, 1e-8, wd, step);
            l.wk.adamw_step(lr, 0.9, 0.95, 1e-8, wd, step);
            l.wv.adamw_step(lr, 0.9, 0.95, 1e-8, wd, step);
            l.wo.adamw_step(lr, 0.9, 0.95, 1e-8, wd, step);
            l.rms_ffn.adamw_step(lr, 0.9, 0.95, 1e-8, 0.0, step);
            l.w_up.adamw_step(lr, 0.9, 0.95, 1e-8, wd, step);
            l.w_down.adamw_step(lr, 0.9, 0.95, 1e-8, wd, step);
        }
        norm
    }

    /// Full sequence forward + analytical backward pass accumulating gradients on
    /// `(inputs, targets)`, returning mean cross-entropy loss.
    pub fn forward_backward(&mut self, inputs: &[usize], targets: &[usize]) -> f32 {
        let t = inputs.len();
        if t == 0 || targets.len() != t {
            return 0.0;
        }
        let d = self.config.d_model;
        let n_heads = self.config.n_heads;
        let head_dim = d / n_heads;
        let scale = 1.0 / (head_dim as f32).sqrt();

        let mut x = Matrix::zeros(t, d);
        for (pos, &tid) in inputs.iter().enumerate() {
            let safe_id = tid.min(self.config.vocab_size - 1);
            x.row_mut(pos).copy_from_slice(self.wte.val.row(safe_id));
        }

        let mut caches = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let x_in = x.clone();
            let (x_norm1, inv_rms1) = rmsnorm_forward(&x_in, &layer.rms_attn.val.data, 1e-5);
            let mut q = matmul(&x_norm1, &layer.wq.val);
            let mut k = matmul(&x_norm1, &layer.wk.val);
            let v = matmul(&x_norm1, &layer.wv.val);

            for pos in 0..t {
                for h in 0..n_heads {
                    let s = h * head_dim;
                    apply_rope_vec(&mut q.row_mut(pos)[s..s + head_dim], pos);
                    apply_rope_vec(&mut k.row_mut(pos)[s..s + head_dim], pos);
                }
            }

            let mut attn_out = Matrix::zeros(t, d);
            let mut attn_weights = Vec::with_capacity(n_heads);

            for h in 0..n_heads {
                let s = h * head_dim;
                let mut w_mat = vec![0.0_f32; t * t];
                for i in 0..t {
                    let qi = &q.row(i)[s..s + head_dim];
                    let row_w = &mut w_mat[i * t..i * t + (i + 1)];
                    for j in 0..=i {
                        let kj = &k.row(j)[s..s + head_dim];
                        let mut dot = 0.0_f32;
                        for u in 0..head_dim {
                            dot += qi[u] * kj[u];
                        }
                        row_w[j] = dot * scale;
                    }
                    softmax_inplace(row_w);
                    let out_i = &mut attn_out.row_mut(i)[s..s + head_dim];
                    for j in 0..=i {
                        let w_ij = row_w[j];
                        let vj = &v.row(j)[s..s + head_dim];
                        for u in 0..head_dim {
                            out_i[u] += w_ij * vj[u];
                        }
                    }
                }
                attn_weights.push(w_mat);
            }

            let proj = matmul(&attn_out, &layer.wo.val);
            let mut x_mid = x_in.clone();
            x_mid.add_scaled(&proj, 1.0);

            let (x_norm2, inv_rms2) = rmsnorm_forward(&x_mid, &layer.rms_ffn.val.data, 1e-5);
            let ffn_pre = matmul(&x_norm2, &layer.w_up.val);
            let mut ffn_act = Matrix::zeros(ffn_pre.rows, ffn_pre.cols);
            for i in 0..ffn_pre.data.len() {
                ffn_act.data[i] = gelu(ffn_pre.data[i]);
            }
            let ffn_down = matmul(&ffn_act, &layer.w_down.val);
            let mut x_next = x_mid.clone();
            x_next.add_scaled(&ffn_down, 1.0);

            caches.push(LayerForwardCache {
                x_in,
                x_norm1,
                inv_rms1,
                q_rope: q,
                k_rope: k,
                v,
                attn_weights,
                attn_out,
                x_mid,
                x_norm2,
                inv_rms2,
                ffn_pre,
                ffn_act,
            });
            x = x_next;
        }

        let (x_final, inv_rms_final) = rmsnorm_forward(&x, &self.rms_final.val.data, 1e-5);
        // Logits = x_final * wte^T
        let mut logits = Matrix::zeros(t, self.config.vocab_size);
        matmul_a_bt_into(&x_final, &self.wte.val, &mut logits);

        // Cross-entropy loss & d_logits
        let mut total_loss = 0.0_f32;
        let mut d_logits = Matrix::zeros(t, self.config.vocab_size);
        let inv_t = 1.0 / (t as f32);
        for pos in 0..t {
            let mut probs = logits.row(pos).to_vec();
            softmax_inplace(&mut probs);
            let tgt = targets[pos].min(self.config.vocab_size - 1);
            total_loss += -(probs[tgt].max(1e-12)).ln();
            let drow = d_logits.row_mut(pos);
            for v_idx in 0..self.config.vocab_size {
                let target_ind = if v_idx == tgt { 1.0 } else { 0.0 };
                drow[v_idx] = (probs[v_idx] - target_ind) * inv_t;
            }
        }

        // Backward through tied output head:
        // d_x_final = d_logits * wte
        // d_wte += d_logits^T * x_final
        let d_x_final = matmul(&d_logits, &self.wte.val);
        matmul_at_b_into(&d_logits, &x_final, &mut self.wte.grad);

        let mut dx = Matrix::zeros(t, d);
        rmsnorm_backward(
            &d_x_final,
            &x,
            &self.rms_final.val.data,
            &inv_rms_final,
            &mut dx,
            &mut self.rms_final.grad.data,
        );

        // Backward through layers in reverse order
        for (l_idx, cache) in caches.into_iter().enumerate().rev() {
            let layer = &mut self.layers[l_idx];
            // Residual 2: x_next = x_mid + ffn_down
            // d_ffn_down = dx; d_x_mid = dx
            matmul_at_b_into(&cache.ffn_act, &dx, &mut layer.w_down.grad);
            // d_ffn_act = dx * w_down^T
            let mut d_ffn_act = Matrix::zeros(t, self.config.d_ff);
            matmul_a_bt_into(&dx, &layer.w_down.val, &mut d_ffn_act);

            let mut d_ffn_pre = Matrix::zeros(t, self.config.d_ff);
            for i in 0..d_ffn_pre.data.len() {
                d_ffn_pre.data[i] = d_ffn_act.data[i] * gelu_grad(cache.ffn_pre.data[i]);
            }
            matmul_at_b_into(&cache.x_norm2, &d_ffn_pre, &mut layer.w_up.grad);
            let mut d_x_norm2 = Matrix::zeros(t, d);
            matmul_a_bt_into(&d_ffn_pre, &layer.w_up.val, &mut d_x_norm2);

            let mut d_x_mid = dx.clone();
            rmsnorm_backward(
                &d_x_norm2,
                &cache.x_mid,
                &layer.rms_ffn.val.data,
                &cache.inv_rms2,
                &mut d_x_mid,
                &mut layer.rms_ffn.grad.data,
            );

            // Residual 1: x_mid = x_in + proj
            matmul_at_b_into(&cache.attn_out, &d_x_mid, &mut layer.wo.grad);
            let mut d_attn_out = Matrix::zeros(t, d);
            matmul_a_bt_into(&d_x_mid, &layer.wo.val, &mut d_attn_out);

            let mut d_q = Matrix::zeros(t, d);
            let mut d_k = Matrix::zeros(t, d);
            let mut d_v = Matrix::zeros(t, d);

            for h in 0..n_heads {
                let s = h * head_dim;
                let w_mat = &cache.attn_weights[h];
                for i in 0..t {
                    let dout_i = &d_attn_out.row(i)[s..s + head_dim];
                    let qi = &cache.q_rope.row(i)[s..s + head_dim];
                    let mut d_weights = vec![0.0_f32; i + 1];
                    for j in 0..=i {
                        let w_ij = w_mat[i * t + j];
                        let vj = &cache.v.row(j)[s..s + head_dim];
                        let mut dw = 0.0_f32;
                        let dvj = &mut d_v.row_mut(j)[s..s + head_dim];
                        for u in 0..head_dim {
                            dw += dout_i[u] * vj[u];
                            dvj[u] += w_ij * dout_i[u];
                        }
                        d_weights[j] = dw;
                    }
                    // Softmax backward: d_score_j = w_ij * (d_w_j - sum_m w_im * d_w_m)
                    let mut dot_wdw = 0.0_f32;
                    for j in 0..=i {
                        dot_wdw += w_mat[i * t + j] * d_weights[j];
                    }
                    for j in 0..=i {
                        let d_score = w_mat[i * t + j] * (d_weights[j] - dot_wdw) * scale;
                        let kj = &cache.k_rope.row(j)[s..s + head_dim];
                        let dqi = &mut d_q.row_mut(i)[s..s + head_dim];
                        let dkj = &mut d_k.row_mut(j)[s..s + head_dim];
                        for u in 0..head_dim {
                            dqi[u] += d_score * kj[u];
                            dkj[u] += d_score * qi[u];
                        }
                    }
                }
            }

            // Backward through RoPE
            for pos in 0..t {
                for h in 0..n_heads {
                    let s = h * head_dim;
                    apply_rope_vec_backward(&mut d_q.row_mut(pos)[s..s + head_dim], pos);
                    apply_rope_vec_backward(&mut d_k.row_mut(pos)[s..s + head_dim], pos);
                }
            }

            matmul_at_b_into(&cache.x_norm1, &d_q, &mut layer.wq.grad);
            matmul_at_b_into(&cache.x_norm1, &d_k, &mut layer.wk.grad);
            matmul_at_b_into(&cache.x_norm1, &d_v, &mut layer.wv.grad);

            let mut d_x_norm1 = Matrix::zeros(t, d);
            matmul_a_bt_into(&d_q, &layer.wq.val, &mut d_x_norm1);
            matmul_a_bt_into(&d_k, &layer.wk.val, &mut d_x_norm1);
            matmul_a_bt_into(&d_v, &layer.wv.val, &mut d_x_norm1);

            let mut d_x_in = d_x_mid;
            rmsnorm_backward(
                &d_x_norm1,
                &cache.x_in,
                &layer.rms_attn.val.data,
                &cache.inv_rms1,
                &mut d_x_in,
                &mut layer.rms_attn.grad.data,
            );
            dx = d_x_in;
        }

        // Accumulate embedding gradient
        for (pos, &tid) in inputs.iter().enumerate() {
            let safe_id = tid.min(self.config.vocab_size - 1);
            let grad_row = self.wte.grad.row_mut(safe_id);
            let dx_row = dx.row(pos);
            for c in 0..d {
                grad_row[c] += dx_row[c];
            }
        }

        total_loss * inv_t
    }

    /// Incremental forward pass using `IncrementalKvCache`. Only computes the
    /// unmatched suffix tokens and returns `(next_token_logits, reused, recomputed)`.
    pub fn forward_incremental(
        &self,
        tokens: &[usize],
        kv: &mut IncrementalKvCache,
    ) -> Result<(Vec<f32>, usize, usize)> {
        let (reused, suffix) = kv.prepare_prefix(tokens);
        let mut last_hidden = vec![0.0_f32; self.config.d_model];
        let recomputed = suffix.len();

        for (offset, &tid) in suffix.iter().enumerate() {
            let pos = reused + offset;
            last_hidden = self.step_token_with_kv(tid, pos, kv);
            kv.commit_token(tid);
        }

        // Final RMSNorm + tied LM head on `last_hidden`
        let d = self.config.d_model;
        let mut sq = 0.0_f32;
        for &v in &last_hidden {
            sq += v * v;
        }
        let inv_rms = 1.0 / (sq / (d as f32) + 1e-5).sqrt();
        let mut normed = vec![0.0_f32; d];
        for c in 0..d {
            normed[c] = last_hidden[c] * inv_rms * self.rms_final.val.data[c];
        }

        let mut logits = vec![0.0_f32; self.config.vocab_size];
        for v_idx in 0..self.config.vocab_size {
            let emb = self.wte.val.row(v_idx);
            let mut dot = 0.0_f32;
            for c in 0..d {
                dot += normed[c] * emb[c];
            }
            logits[v_idx] = dot;
        }
        Ok((logits, reused, recomputed))
    }

    /// Single-token forward step updating `kv` in-place at `pos`.
    pub fn step_token_with_kv(
        &self,
        token_id: usize,
        pos: usize,
        kv: &mut IncrementalKvCache,
    ) -> Vec<f32> {
        let d = self.config.d_model;
        let n_heads = self.config.n_heads;
        let head_dim = d / n_heads;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let safe_id = token_id.min(self.config.vocab_size - 1);
        let mut x = self.wte.val.row(safe_id).to_vec();

        for (l_idx, layer) in self.layers.iter().enumerate() {
            let x_norm1 = rmsnorm_vec(&x, &layer.rms_attn.val.data, 1e-5);
            let mut q = vec_mat(&x_norm1, &layer.wq.val);
            let mut k = vec_mat(&x_norm1, &layer.wk.val);
            let v = vec_mat(&x_norm1, &layer.wv.val);

            for h in 0..n_heads {
                let s = h * head_dim;
                apply_rope_vec(&mut q[s..s + head_dim], pos);
                apply_rope_vec(&mut k[s..s + head_dim], pos);
            }

            kv.layers[l_idx].push_row(&k, &v);
            let seq_len = kv.layers[l_idx].len;

            let mut attn_out = vec![0.0_f32; d];
            for h in 0..n_heads {
                let s = h * head_dim;
                let qh = &q[s..s + head_dim];
                let mut weights = vec![0.0_f32; seq_len];
                for j in 0..seq_len {
                    let kj = &kv.layers[l_idx].key_at(j)[s..s + head_dim];
                    let mut dot = 0.0_f32;
                    for u in 0..head_dim {
                        dot += qh[u] * kj[u];
                    }
                    weights[j] = dot * scale;
                }
                softmax_inplace(&mut weights);
                let out_h = &mut attn_out[s..s + head_dim];
                for j in 0..seq_len {
                    let wj = weights[j];
                    let vj = &kv.layers[l_idx].value_at(j)[s..s + head_dim];
                    for u in 0..head_dim {
                        out_h[u] += wj * vj[u];
                    }
                }
            }

            let proj = vec_mat(&attn_out, &layer.wo.val);
            for c in 0..d {
                x[c] += proj[c];
            }

            let x_norm2 = rmsnorm_vec(&x, &layer.rms_ffn.val.data, 1e-5);
            let mut up = vec_mat(&x_norm2, &layer.w_up.val);
            for u in &mut up {
                *u = gelu(*u);
            }
            let down = vec_mat(&up, &layer.w_down.val);
            for c in 0..d {
                x[c] += down[c];
            }
        }
        x
    }
}

fn rmsnorm_vec(x: &[f32], gamma: &[f32], eps: f32) -> Vec<f32> {
    let d = x.len();
    let sq: f32 = x.iter().map(|&v| v * v).sum();
    let inv = 1.0 / (sq / (d as f32) + eps).sqrt();
    x.iter()
        .zip(gamma.iter())
        .map(|(&xv, &gv)| xv * inv * gv)
        .collect()
}

fn vec_mat(x: &[f32], w: &Matrix) -> Vec<f32> {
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
