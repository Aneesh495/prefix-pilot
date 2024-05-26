use crate::transformer::FluencyTransformerSnapshot;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CheckpointDiffSummary {
    pub seed_a: u64,
    pub seed_b: u64,
    pub total_params: usize,
    pub l2_distance: f64,
    pub cosine_similarity: f64,
    pub near_zero_weight_fraction: f64,
}

/// Compares two trained `FluencyTransformerSnapshot` checkpoints (such as
/// distinct random-init seeds `101` vs `202`) to verify parameter diversity
/// and absence of dead/collapsed weight matrices.
pub fn diff_transformer_checkpoints(
    a: &FluencyTransformerSnapshot,
    b: &FluencyTransformerSnapshot,
) -> CheckpointDiffSummary {
    let mut vec_a = Vec::new();
    let mut vec_b = Vec::new();

    vec_a.extend_from_slice(&a.wte.data);
    vec_b.extend_from_slice(&b.wte.data);
    for (la, lb) in a.layers.iter().zip(b.layers.iter()) {
        vec_a.extend_from_slice(&la.wq.data);
        vec_b.extend_from_slice(&lb.wq.data);
        vec_a.extend_from_slice(&la.wk.data);
        vec_b.extend_from_slice(&lb.wk.data);
        vec_a.extend_from_slice(&la.wv.data);
        vec_b.extend_from_slice(&lb.wv.data);
        vec_a.extend_from_slice(&la.wo.data);
        vec_b.extend_from_slice(&lb.wo.data);
        vec_a.extend_from_slice(&la.w_up.data);
        vec_b.extend_from_slice(&lb.w_up.data);
        vec_a.extend_from_slice(&la.w_down.data);
        vec_b.extend_from_slice(&lb.w_down.data);
    }

    let n = vec_a.len().min(vec_b.len());
    let mut sq_diff = 0.0_f64;
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    let mut near_zero = 0usize;

    for i in 0..n {
        let va = vec_a[i] as f64;
        let vb = vec_b[i] as f64;
        let d = va - vb;
        sq_diff += d * d;
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
        if va.abs() < 1e-4 {
            near_zero += 1;
        }
    }

    CheckpointDiffSummary {
        seed_a: a.seed,
        seed_b: b.seed,
        total_params: n,
        l2_distance: sq_diff.sqrt(),
        cosine_similarity: dot / ((na.sqrt() * nb.sqrt()).max(1e-12)),
        near_zero_weight_fraction: near_zero as f64 / (n.max(1) as f64),
    }
}
