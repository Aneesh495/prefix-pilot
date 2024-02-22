use crate::tensor::{gelu, gelu_grad, matmul, matmul_a_bt_into, matmul_at_b_into, softmax_inplace, Matrix, ParamState};
use pp_types::{BoundaryTag, Candidate, CandidateKind, InputMode, ScoreBreakdown};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

pub const RERANKER_FEATURE_DIM: usize = 18;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ListwiseRerankerSnapshot {
    pub feature_dim: usize,
    pub hidden_dim: usize,
    pub seed: u64,
    pub w1: Matrix,
    pub b1: Matrix,
    pub w_ctx: Matrix,
    pub w2: Matrix,
    pub b2: Matrix,
}

/// Learned Listwise Neural Re-ranker trained from random initialization with
/// ListNet cross-entropy + pairwise ranking margin loss. Combines each
/// candidate's 18-dim feature vector with mean-pooled candidate-list context so
/// scoring adapts to competing alternatives (repair vs completion vs phrase).
#[derive(Debug, Clone)]
pub struct ListwiseReranker {
    pub feature_dim: usize,
    pub hidden_dim: usize,
    pub seed: u64,
    pub w1: ParamState,
    pub b1: ParamState,
    pub w_ctx: ParamState,
    pub w2: ParamState,
    pub b2: ParamState,
}

impl ListwiseReranker {
    pub fn from_random_init(feature_dim: usize, hidden_dim: usize, seed: u64) -> Self {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let s1 = (2.0 / (feature_dim as f32)).sqrt();
        let s2 = (1.0 / (hidden_dim as f32)).sqrt();
        Self {
            feature_dim,
            hidden_dim,
            seed,
            w1: ParamState::new(Matrix::rand_normal_scaled(feature_dim, hidden_dim, s1, &mut rng)),
            b1: ParamState::new(Matrix::zeros(1, hidden_dim)),
            w_ctx: ParamState::new(Matrix::rand_normal_scaled(hidden_dim, hidden_dim, s2, &mut rng)),
            w2: ParamState::new(Matrix::rand_normal_scaled(hidden_dim, 1, s2, &mut rng)),
            b2: ParamState::new(Matrix::zeros(1, 1)),
        }
    }

    pub fn to_snapshot(&self) -> ListwiseRerankerSnapshot {
        ListwiseRerankerSnapshot {
            feature_dim: self.feature_dim,
            hidden_dim: self.hidden_dim,
            seed: self.seed,
            w1: self.w1.val.clone(),
            b1: self.b1.val.clone(),
            w_ctx: self.w_ctx.val.clone(),
            w2: self.w2.val.clone(),
            b2: self.b2.val.clone(),
        }
    }

    pub fn from_snapshot(snap: ListwiseRerankerSnapshot) -> Self {
        Self {
            feature_dim: snap.feature_dim,
            hidden_dim: snap.hidden_dim,
            seed: snap.seed,
            w1: ParamState::new(snap.w1),
            b1: ParamState::new(snap.b1),
            w_ctx: ParamState::new(snap.w_ctx),
            w2: ParamState::new(snap.w2),
            b2: ParamState::new(snap.b2),
        }
    }

    pub fn zero_grad(&mut self) {
        self.w1.zero_grad();
        self.b1.zero_grad();
        self.w_ctx.zero_grad();
        self.w2.zero_grad();
        self.b2.zero_grad();
    }

    pub fn clip_and_step(&mut self, lr: f32, weight_decay: f32, clip: f32, step: usize) {
        let sq = self.w1.grad_sq_norm()
            + self.b1.grad_sq_norm()
            + self.w_ctx.grad_sq_norm()
            + self.w2.grad_sq_norm()
            + self.b2.grad_sq_norm();
        let norm = sq.sqrt() as f32;
        if norm > clip && norm > 0.0 {
            let s = clip / norm;
            self.w1.scale_grad(s);
            self.b1.scale_grad(s);
            self.w_ctx.scale_grad(s);
            self.w2.scale_grad(s);
            self.b2.scale_grad(s);
        }
        self.w1.adamw_step(lr, 0.9, 0.999, 1e-8, weight_decay, step);
        self.b1.adamw_step(lr, 0.9, 0.999, 1e-8, 0.0, step);
        self.w_ctx.adamw_step(lr, 0.9, 0.999, 1e-8, weight_decay, step);
        self.w2.adamw_step(lr, 0.9, 0.999, 1e-8, weight_decay, step);
        self.b2.adamw_step(lr, 0.9, 0.999, 1e-8, 0.0, step);
    }

    /// Scores a candidate matrix `[N x F]` returning `[N]` logits.
    pub fn score_batch(&self, features: &Matrix) -> Vec<f32> {
        let n = features.rows;
        if n == 0 {
            return Vec::new();
        }
        let mut h_pre = matmul(features, &self.w1.val);
        for r in 0..n {
            for c in 0..self.hidden_dim {
                h_pre.row_mut(r)[c] += self.b1.val.data[c];
            }
        }
        let mut h1 = Matrix::zeros(n, self.hidden_dim);
        for i in 0..h_pre.data.len() {
            h1.data[i] = gelu(h_pre.data[i]);
        }

        // Mean-pool list context vector `[1 x H]`
        let mut mean_h = Matrix::zeros(1, self.hidden_dim);
        let inv_n = 1.0 / (n as f32);
        for r in 0..n {
            for c in 0..self.hidden_dim {
                mean_h.data[c] += h1.row(r)[c] * inv_n;
            }
        }
        let ctx_proj = matmul(&mean_h, &self.w_ctx.val);

        let mut h_comb = Matrix::zeros(n, self.hidden_dim);
        for r in 0..n {
            for c in 0..self.hidden_dim {
                h_comb.row_mut(r)[c] = gelu(h1.row(r)[c] + ctx_proj.data[c]);
            }
        }
        let logits_mat = matmul(&h_comb, &self.w2.val);
        (0..n)
            .map(|r| logits_mat.row(r)[0] + self.b2.val.data[0])
            .collect()
    }

    /// Full forward + backward pass for a single candidate list with target
    /// relevance distribution `target_probs` (summing to 1.0), returning ListNet loss.
    pub fn forward_backward_list(&mut self, features: &Matrix, target_probs: &[f32]) -> f32 {
        let n = features.rows;
        if n == 0 || target_probs.len() != n {
            return 0.0;
        }
        let mut h_pre = matmul(features, &self.w1.val);
        for r in 0..n {
            for c in 0..self.hidden_dim {
                h_pre.row_mut(r)[c] += self.b1.val.data[c];
            }
        }
        let mut h1 = Matrix::zeros(n, self.hidden_dim);
        for i in 0..h_pre.data.len() {
            h1.data[i] = gelu(h_pre.data[i]);
        }

        let mut mean_h = Matrix::zeros(1, self.hidden_dim);
        let inv_n = 1.0 / (n as f32);
        for r in 0..n {
            for c in 0..self.hidden_dim {
                mean_h.data[c] += h1.row(r)[c] * inv_n;
            }
        }
        let ctx_proj = matmul(&mean_h, &self.w_ctx.val);

        let mut h_comb_pre = Matrix::zeros(n, self.hidden_dim);
        let mut h_comb = Matrix::zeros(n, self.hidden_dim);
        for r in 0..n {
            for c in 0..self.hidden_dim {
                let pre = h1.row(r)[c] + ctx_proj.data[c];
                h_comb_pre.row_mut(r)[c] = pre;
                h_comb.row_mut(r)[c] = gelu(pre);
            }
        }

        let logits_mat = matmul(&h_comb, &self.w2.val);
        let mut logits: Vec<f32> = (0..n)
            .map(|r| logits_mat.row(r)[0] + self.b2.val.data[0])
            .collect();

        let mut probs = logits.clone();
        softmax_inplace(&mut probs);

        // ListNet cross-entropy: -sum target_i * log(prob_i)
        let mut loss = 0.0_f32;
        let mut d_logits = Matrix::zeros(n, 1);
        for i in 0..n {
            if target_probs[i] > 0.0 {
                loss += -target_probs[i] * probs[i].max(1e-12).ln();
            }
            d_logits.row_mut(i)[0] = probs[i] - target_probs[i];
        }
        // Small pairwise margin term to sharpen separation against top wrong candidates
        if let Some((best_idx, _)) = target_probs
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        {
            for j in 0..n {
                if target_probs[j] < target_probs[best_idx] * 0.5 {
                    let margin = 0.5 - (logits[best_idx] - logits[j]);
                    if margin > 0.0 {
                        loss += 0.2 * margin;
                        d_logits.row_mut(best_idx)[0] -= 0.2;
                        d_logits.row_mut(j)[0] += 0.2;
                    }
                }
            }
        }

        // Backward through output linear
        matmul_at_b_into(&h_comb, &d_logits, &mut self.w2.grad);
        for r in 0..n {
            self.b2.grad.data[0] += d_logits.row(r)[0];
        }
        let mut d_h_comb = Matrix::zeros(n, self.hidden_dim);
        matmul_a_bt_into(&d_logits, &self.w2.val, &mut d_h_comb);

        let mut d_h_comb_pre = Matrix::zeros(n, self.hidden_dim);
        for i in 0..d_h_comb.data.len() {
            d_h_comb_pre.data[i] = d_h_comb.data[i] * gelu_grad(h_comb_pre.data[i]);
        }

        // d_h1 = d_h_comb_pre + (1/n) * (sum_r d_h_comb_pre_r) * w_ctx^T
        let mut d_ctx_proj = Matrix::zeros(1, self.hidden_dim);
        for r in 0..n {
            for c in 0..self.hidden_dim {
                d_ctx_proj.data[c] += d_h_comb_pre.row(r)[c];
            }
        }
        matmul_at_b_into(&mean_h, &d_ctx_proj, &mut self.w_ctx.grad);
        let mut d_mean_h = Matrix::zeros(1, self.hidden_dim);
        matmul_a_bt_into(&d_ctx_proj, &self.w_ctx.val, &mut d_mean_h);

        let mut d_h1 = d_h_comb_pre;
        for r in 0..n {
            for c in 0..self.hidden_dim {
                d_h1.row_mut(r)[c] += d_mean_h.data[c] * inv_n;
            }
        }

        let mut d_h_pre = Matrix::zeros(n, self.hidden_dim);
        for i in 0..d_h_pre.data.len() {
            d_h_pre.data[i] = d_h1.data[i] * gelu_grad(h_pre.data[i]);
        }
        matmul_at_b_into(features, &d_h_pre, &mut self.w1.grad);
        for r in 0..n {
            for c in 0..self.hidden_dim {
                self.b1.grad.data[c] += d_h_pre.row(r)[c];
            }
        }

        logits.clear();
        loss
    }
}

/// Extracts the standardized 18-dim feature vector for listwise scoring.
pub fn extract_candidate_features(
    cand: &Candidate,
    prefix_graphemes: usize,
    mode: InputMode,
    boundary: BoundaryTag,
) -> [f32; RERANKER_FEATURE_DIM] {
    let b: &ScoreBreakdown = &cand.breakdown;
    let is_repair = if cand.kind.is_repair() { 1.0 } else { 0.0 };
    let is_multi = if matches!(cand.kind, CandidateKind::MultiToken | CandidateKind::PhraseCompletion) {
        1.0
    } else {
        0.0
    };
    let is_code = if mode == InputMode::Code { 1.0 } else { 0.0 };
    let is_word_start = if boundary == BoundaryTag::WordStart { 1.0 } else { 0.0 };
    let is_midword = if boundary == BoundaryTag::MidWord { 1.0 } else { 0.0 };

    [
        b.trie_prior,
        b.vault_recency_score,
        b.corpus_bm25_score,
        (b.lm_log_prob / 10.0).clamp(-3.0, 2.0),
        (b.ngram_log_prob / 10.0).clamp(-3.0, 2.0),
        b.edit_distance_cost,
        b.keyboard_proximity_score,
        b.suffix_agreement_score,
        b.domain_match_score,
        (prefix_graphemes as f32 / 12.0).min(1.5),
        (cand.net_grapheme_gain as f32 / 24.0).min(1.5),
        is_repair,
        is_multi,
        is_code,
        is_word_start,
        is_midword,
        cand.confidence,
        if cand.replace_left_bytes > 0 { 1.0 } else { 0.0 },
    ]
}

pub fn build_feature_matrix(
    candidates: &[Candidate],
    prefix_graphemes: usize,
    mode: InputMode,
    boundary: BoundaryTag,
) -> Matrix {
    let mut mat = Matrix::zeros(candidates.len(), RERANKER_FEATURE_DIM);
    for (r, cand) in candidates.iter().enumerate() {
        let feats = extract_candidate_features(cand, prefix_graphemes, mode, boundary);
        mat.row_mut(r).copy_from_slice(&feats);
    }
    mat
}
