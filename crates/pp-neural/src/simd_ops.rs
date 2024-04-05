use crate::tensor::Matrix;

/// 8-way unrolled dot product reducing loop-control overhead on CPU vectors.
#[inline]
pub fn dot_unrolled_8(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let chunks = n / 8;
    let mut s0 = 0.0_f32;
    let mut s1 = 0.0_f32;
    let mut s2 = 0.0_f32;
    let mut s3 = 0.0_f32;
    let mut s4 = 0.0_f32;
    let mut s5 = 0.0_f32;
    let mut s6 = 0.0_f32;
    let mut s7 = 0.0_f32;

    for c in 0..chunks {
        let idx = c * 8;
        s0 += a[idx] * b[idx];
        s1 += a[idx + 1] * b[idx + 1];
        s2 += a[idx + 2] * b[idx + 2];
        s3 += a[idx + 3] * b[idx + 3];
        s4 += a[idx + 4] * b[idx + 4];
        s5 += a[idx + 5] * b[idx + 5];
        s6 += a[idx + 6] * b[idx + 6];
        s7 += a[idx + 7] * b[idx + 7];
    }
    let mut sum = (s0 + s1) + (s2 + s3) + (s4 + s5) + (s6 + s7);
    for idx in (chunks * 8)..n {
        sum += a[idx] * b[idx];
    }
    sum
}

/// Cache-tiled blocked matrix multiplication (`C = A * B`) improving L1 locality
/// over naive triple loops on larger sequence/hidden blocks.
pub fn matmul_tiled(a: &Matrix, b: &Matrix, block: usize) -> Matrix {
    debug_assert_eq!(a.cols, b.rows);
    let m = a.rows;
    let k = a.cols;
    let n = b.cols;
    let blk = block.max(4);
    let mut out = Matrix::zeros(m, n);

    for ii in (0..m).step_by(blk) {
        let i_end = (ii + blk).min(m);
        for pp in (0..k).step_by(blk) {
            let p_end = (pp + blk).min(k);
            for jj in (0..n).step_by(blk) {
                let j_end = (jj + blk).min(n);
                for i in ii..i_end {
                    let a_row = a.row(i);
                    let out_row = out.row_mut(i);
                    for p in pp..p_end {
                        let av = a_row[p];
                        if av == 0.0 {
                            continue;
                        }
                        let b_row = b.row(p);
                        for j in jj..j_end {
                            out_row[j] += av * b_row[j];
                        }
                    }
                }
            }
        }
    }
    out
}
