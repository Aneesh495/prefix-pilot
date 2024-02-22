use rand::Rng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

/// Dense 2D tensor (`rows x cols`) in row-major order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

impl Matrix {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    pub fn ones(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![1.0; rows * cols],
        }
    }

    pub fn rand_normal_scaled(rows: usize, cols: usize, std_dev: f32, rng: &mut ChaCha8Rng) -> Self {
        let mut data = Vec::with_capacity(rows * cols);
        for _ in 0..(rows * cols) {
            // Box-Muller transform for deterministic Gaussian initialization
            let u1: f32 = rng.gen::<f32>().max(1e-7);
            let u2: f32 = rng.gen::<f32>();
            let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos();
            data.push(z * std_dev);
        }
        Self { rows, cols, data }
    }

    #[inline]
    pub fn row(&self, r: usize) -> &[f32] {
        let start = r * self.cols;
        &self.data[start..start + self.cols]
    }

    #[inline]
    pub fn row_mut(&mut self, r: usize) -> &mut [f32] {
        let start = r * self.cols;
        &mut self.data[start..start + self.cols]
    }

    pub fn zero_fill(&mut self) {
        self.data.fill(0.0);
    }

    pub fn add_scaled(&mut self, other: &Self, scale: f32) {
        debug_assert_eq!(self.data.len(), other.data.len());
        for (a, &b) in self.data.iter_mut().zip(other.data.iter()) {
            *a += scale * b;
        }
    }
}

/// AdamW optimizer state paired with a parameter `Matrix`.
#[derive(Debug, Clone)]
pub struct ParamState {
    pub val: Matrix,
    pub grad: Matrix,
    pub m: Matrix,
    pub v: Matrix,
}

impl ParamState {
    pub fn new(val: Matrix) -> Self {
        let rows = val.rows;
        let cols = val.cols;
        Self {
            val,
            grad: Matrix::zeros(rows, cols),
            m: Matrix::zeros(rows, cols),
            v: Matrix::zeros(rows, cols),
        }
    }

    pub fn zero_grad(&mut self) {
        self.grad.zero_fill();
    }

    pub fn grad_sq_norm(&self) -> f64 {
        self.grad.data.iter().map(|&g| (g as f64) * (g as f64)).sum()
    }

    pub fn scale_grad(&mut self, scale: f32) {
        for g in &mut self.grad.data {
            *g *= scale;
        }
    }

    pub fn adamw_step(&mut self, lr: f32, beta1: f32, beta2: f32, eps: f32, weight_decay: f32, step: usize) {
        let t = step.max(1) as i32;
        let bc1 = 1.0 - beta1.powi(t);
        let bc2 = 1.0 - beta2.powi(t);

        for i in 0..self.val.data.len() {
            let g = self.grad.data[i];
            if !g.is_finite() {
                continue;
            }
            let m_new = beta1 * self.m.data[i] + (1.0 - beta1) * g;
            let v_new = beta2 * self.v.data[i] + (1.0 - beta2) * g * g;
            self.m.data[i] = m_new;
            self.v.data[i] = v_new;
            let m_hat = m_new / bc1;
            let v_hat = v_new / bc2;
            let w = self.val.data[i];
            self.val.data[i] = w - lr * (m_hat / (v_hat.sqrt() + eps) + weight_decay * w);
        }
    }
}

/// Computes `C = A * B` (`m x k` * `k x n` -> `m x n`).
pub fn matmul(a: &Matrix, b: &Matrix) -> Matrix {
    debug_assert_eq!(a.cols, b.rows);
    let m = a.rows;
    let k = a.cols;
    let n = b.cols;
    let mut out = Matrix::zeros(m, n);
    for i in 0..m {
        let a_row = a.row(i);
        let out_row = out.row_mut(i);
        for p in 0..k {
            let av = a_row[p];
            if av == 0.0 {
                continue;
            }
            let b_row = b.row(p);
            for j in 0..n {
                out_row[j] += av * b_row[j];
            }
        }
    }
    out
}

/// Accumulates `C += A * B^T` (`m x k` * `n x k`^T -> `m x n`).
pub fn matmul_a_bt_into(a: &Matrix, b: &Matrix, out: &mut Matrix) {
    debug_assert_eq!(a.cols, b.cols);
    debug_assert_eq!(out.rows, a.rows);
    debug_assert_eq!(out.cols, b.rows);
    let m = a.rows;
    let k = a.cols;
    let n = b.rows;
    for i in 0..m {
        let a_row = a.row(i);
        let out_row = out.row_mut(i);
        for j in 0..n {
            let b_row = b.row(j);
            let mut sum = 0.0_f32;
            for p in 0..k {
                sum += a_row[p] * b_row[p];
            }
            out_row[j] += sum;
        }
    }
}

/// Accumulates `C += A^T * B` (`k x m`^T * `k x n` -> `m x n`).
pub fn matmul_at_b_into(a: &Matrix, b: &Matrix, out: &mut Matrix) {
    debug_assert_eq!(a.rows, b.rows);
    debug_assert_eq!(out.rows, a.cols);
    debug_assert_eq!(out.cols, b.cols);
    let k = a.rows;
    let m = a.cols;
    let n = b.cols;
    for p in 0..k {
        let a_row = a.row(p);
        let b_row = b.row(p);
        for i in 0..m {
            let av = a_row[i];
            if av == 0.0 {
                continue;
            }
            let out_row = out.row_mut(i);
            for j in 0..n {
                out_row[j] += av * b_row[j];
            }
        }
    }
}

/// Row-wise RMSNorm: `y = x * rsqrt(mean(x^2) + eps) * gamma`.
pub fn rmsnorm_forward(x: &Matrix, gamma: &[f32], eps: f32) -> (Matrix, Vec<f32>) {
    let mut y = Matrix::zeros(x.rows, x.cols);
    let mut inv_rms = Vec::with_capacity(x.rows);
    let d = x.cols as f32;
    for r in 0..x.rows {
        let xr = x.row(r);
        let mut sq = 0.0_f32;
        for &v in xr {
            sq += v * v;
        }
        let inv = 1.0 / (sq / d + eps).sqrt();
        inv_rms.push(inv);
        let yr = y.row_mut(r);
        for c in 0..x.cols {
            yr[c] = xr[c] * inv * gamma[c];
        }
    }
    (y, inv_rms)
}

pub fn rmsnorm_backward(
    dy: &Matrix,
    x: &Matrix,
    gamma: &[f32],
    inv_rms: &[f32],
    dx: &mut Matrix,
    dgamma: &mut [f32],
) {
    let d = x.cols as f32;
    for r in 0..x.rows {
        let xr = x.row(r);
        let dyr = dy.row(r);
        let dxr = dx.row_mut(r);
        let inv = inv_rms[r];
        let mut dot = 0.0_f32;
        for c in 0..x.cols {
            dgamma[c] += dyr[c] * xr[c] * inv;
            dot += dyr[c] * gamma[c] * xr[c];
        }
        let coeff = (inv * inv * inv) / d * dot;
        for c in 0..x.cols {
            dxr[c] += dyr[c] * gamma[c] * inv - xr[c] * coeff;
        }
    }
}

#[inline]
pub fn gelu(x: f32) -> f32 {
    let c = (2.0_f32 / std::f32::consts::PI).sqrt();
    0.5 * x * (1.0 + (c * (x + 0.044715 * x * x * x)).tanh())
}

#[inline]
pub fn gelu_grad(x: f32) -> f32 {
    let c = (2.0_f32 / std::f32::consts::PI).sqrt();
    let inner = c * (x + 0.044715 * x * x * x);
    let tanh_v = inner.tanh();
    let sech2 = 1.0 - tanh_v * tanh_v;
    let d_inner = c * (1.0 + 3.0 * 0.044715 * x * x);
    0.5 * (1.0 + tanh_v) + 0.5 * x * sech2 * d_inner
}

pub fn softmax_inplace(logits: &mut [f32]) {
    if logits.is_empty() {
        return;
    }
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0_f32;
    for v in logits.iter_mut() {
        let e = (*v - max_v).exp();
        *v = e;
        sum += e;
    }
    let inv = 1.0 / sum.max(1e-12);
    for v in logits.iter_mut() {
        *v *= inv;
    }
}

/// Applies Rotary Position Embedding (RoPE) in-place on a single head vector `[head_dim]` at `pos`.
pub fn apply_rope_vec(vec: &mut [f32], pos: usize) {
    let half = vec.len() / 2;
    for i in 0..half {
        let freq = 10000.0_f32.powf(-((2 * i) as f32) / (vec.len() as f32));
        let theta = (pos as f32) * freq;
        let (sin_t, cos_t) = theta.sin_cos();
        let x0 = vec[2 * i];
        let x1 = vec[2 * i + 1];
        vec[2 * i] = x0 * cos_t - x1 * sin_t;
        vec[2 * i + 1] = x0 * sin_t + x1 * cos_t;
    }
}

pub fn apply_rope_vec_backward(dvec: &mut [f32], pos: usize) {
    let half = dvec.len() / 2;
    for i in 0..half {
        let freq = 10000.0_f32.powf(-((2 * i) as f32) / (dvec.len() as f32));
        let theta = (pos as f32) * freq;
        let (sin_t, cos_t) = theta.sin_cos();
        let dy0 = dvec[2 * i];
        let dy1 = dvec[2 * i + 1];
        dvec[2 * i] = dy0 * cos_t + dy1 * sin_t;
        dvec[2 * i + 1] = -dy0 * sin_t + dy1 * cos_t;
    }
}
