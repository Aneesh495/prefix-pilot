use crate::tensor::{apply_rope_vec, matmul, rmsnorm_forward, softmax_inplace, Matrix};
use crate::transformer::FluencyTransformer;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TokenSaliency {
    pub position: usize,
    pub token_id: usize,
    pub token_preview: String,
    pub attention_weight: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AttentionProbeReport {
    pub layer_entropies: Vec<f32>,
    pub top_attended_tokens: Vec<TokenSaliency>,
}

/// Inspects self-attention weight distributions at the final context position
/// across `FluencyTransformer` layers to measure attention entropy and expose
/// which prefix tokens drove the prediction.
pub fn probe_transformer_attention(
    model: &FluencyTransformer,
    tokens: &[usize],
    token_labels: &[String],
) -> AttentionProbeReport {
    let t = tokens.len();
    if t == 0 {
        return AttentionProbeReport {
            layer_entropies: Vec::new(),
            top_attended_tokens: Vec::new(),
        };
    }
    let d = model.config.d_model;
    let n_heads = model.config.n_heads;
    let head_dim = d / n_heads;
    let scale = 1.0 / (head_dim as f32).sqrt();

    let mut x = Matrix::zeros(t, d);
    for (pos, &tid) in tokens.iter().enumerate() {
        let safe = tid.min(model.config.vocab_size - 1);
        x.row_mut(pos).copy_from_slice(model.wte.val.row(safe));
    }

    let mut layer_entropies = Vec::with_capacity(model.layers.len());
    let mut last_layer_avg_attn = vec![0.0_f32; t];

    for (l_idx, layer) in model.layers.iter().enumerate() {
        let (xn, _) = rmsnorm_forward(&x, &layer.rms_attn.val.data, 1e-5);
        let mut q = matmul(&xn, &layer.wq.val);
        let mut k = matmul(&xn, &layer.wk.val);
        let v = matmul(&xn, &layer.wv.val);

        for pos in 0..t {
            for h in 0..n_heads {
                let s = h * head_dim;
                apply_rope_vec(&mut q.row_mut(pos)[s..s + head_dim], pos);
                apply_rope_vec(&mut k.row_mut(pos)[s..s + head_dim], pos);
            }
        }

        let mut attn_out = Matrix::zeros(t, d);
        let mut entropy_sum = 0.0_f32;
        if l_idx == model.layers.len() - 1 {
            last_layer_avg_attn.fill(0.0);
        }

        for h in 0..n_heads {
            let s = h * head_dim;
            for i in 0..t {
                let qi = &q.row(i)[s..s + head_dim];
                let mut w = vec![0.0_f32; i + 1];
                for j in 0..=i {
                    let kj = &k.row(j)[s..s + head_dim];
                    let mut dot = 0.0_f32;
                    for u in 0..head_dim {
                        dot += qi[u] * kj[u];
                    }
                    w[j] = dot * scale;
                }
                softmax_inplace(&mut w);
                if i == t - 1 {
                    let ent: f32 = w.iter().map(|&p| if p > 1e-8 { -p * p.ln() } else { 0.0 }).sum();
                    entropy_sum += ent;
                    if l_idx == model.layers.len() - 1 {
                        for j in 0..t {
                            last_layer_avg_attn[j] += w[j] / (n_heads as f32);
                        }
                    }
                }
                let out_i = &mut attn_out.row_mut(i)[s..s + head_dim];
                for j in 0..=i {
                    let vj = &v.row(j)[s..s + head_dim];
                    for u in 0..head_dim {
                        out_i[u] += w[j] * vj[u];
                    }
                }
            }
        }
        layer_entropies.push(entropy_sum / (n_heads as f32));
        let proj = matmul(&attn_out, &layer.wo.val);
        x.add_scaled(&proj, 1.0);
    }

    let mut saliencies: Vec<TokenSaliency> = (0..t)
        .map(|pos| TokenSaliency {
            position: pos,
            token_id: tokens[pos],
            token_preview: token_labels.get(pos).cloned().unwrap_or_default(),
            attention_weight: last_layer_avg_attn[pos],
        })
        .collect();
    saliencies.sort_by(|a, b| {
        b.attention_weight
            .partial_cmp(&a.attention_weight)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    saliencies.truncate(8);

    AttentionProbeReport {
        layer_entropies,
        top_attended_tokens: saliencies,
    }
}
