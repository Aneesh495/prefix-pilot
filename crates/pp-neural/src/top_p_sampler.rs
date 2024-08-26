use crate::tensor::softmax_inplace;
use rand::Rng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Configuration for composable sampling and logits warping pipeline.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SamplingConfig {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub mirostat_tau: f32,
    pub mirostat_eta: f32,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            temperature: 0.8,
            top_k: 32,
            top_p: 0.92,
            min_p: 0.04,
            repetition_penalty: 1.12,
            mirostat_tau: 3.0,
            mirostat_eta: 0.1,
        }
    }
}

/// Output metrics emitted alongside each sampled next token.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SampledTokenOutcome {
    pub token_id: usize,
    pub probability: f32,
    pub surprisal_bits: f64,
    pub shannon_entropy_bits: f64,
    pub candidate_pool_size: usize,
}

/// Composable logits processor chain implementing repetition penalty, temperature scaling,
/// `min_p` truncation, `top_k` cutoff, and `top_p` nucleus filtering.
pub struct LogitsProcessorPipeline;

impl LogitsProcessorPipeline {
    pub fn process_logits(
        raw_logits: &[f32],
        recent_history: &[usize],
        cfg: &SamplingConfig,
    ) -> (Vec<(usize, f32)>, f64) {
        if raw_logits.is_empty() {
            return (Vec::new(), 0.0);
        }

        let mut adjusted = raw_logits.to_vec();

        // 1. CTRL-style multiplicative repetition penalty over recently emitted tokens
        if (cfg.repetition_penalty - 1.0).abs() > 1e-4 {
            let mut seen_counts: HashMap<usize, usize> = HashMap::new();
            for &tid in recent_history {
                *seen_counts.entry(tid).or_insert(0) += 1;
            }
            for (tid, _cnt) in seen_counts {
                if let Some(val) = adjusted.get_mut(tid) {
                    if *val > 0.0 {
                        *val /= cfg.repetition_penalty;
                    } else {
                        *val *= cfg.repetition_penalty;
                    }
                }
            }
        }

        // 2. Temperature scaling + softmax probabilities
        let temp = cfg.temperature.max(0.05);
        for v in &mut adjusted {
            *v /= temp;
        }
        softmax_inplace(&mut adjusted);

        let entropy_bits: f64 = adjusted
            .iter()
            .filter(|&&p| p > 1e-8)
            .map(|&p| -(p as f64) * (p as f64).log2())
            .sum();

        // Sort descending by probability
        let mut ranked: Vec<(usize, f32)> = adjusted.into_iter().enumerate().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));

        // 3. Min-P filter relative to top-1 probability
        let max_prob = ranked.first().map(|x| x.1).unwrap_or(0.0);
        let min_threshold = cfg.min_p.clamp(0.0, 0.99) * max_prob;
        ranked.retain(|&(_, p)| p >= min_threshold && p > 0.0);

        // 4. Top-K cap
        if cfg.top_k > 0 && ranked.len() > cfg.top_k {
            ranked.truncate(cfg.top_k);
        }

        // 5. Top-P nucleus cutoff retaining minimum prefix whose cumulative mass >= top_p
        let top_p = cfg.top_p.clamp(0.05, 1.0);
        let mut cum = 0.0_f32;
        let mut keep = 0usize;
        for &(_, p) in &ranked {
            keep += 1;
            cum += p;
            if cum >= top_p {
                break;
            }
        }
        ranked.truncate(keep.max(1));

        // Re-normalize retained pool
        let sum_p: f32 = ranked.iter().map(|x| x.1).sum::<f32>().max(1e-9);
        for (_, p) in &mut ranked {
            *p /= sum_p;
        }

        (ranked, entropy_bits)
    }

    pub fn sample_deterministic(
        raw_logits: &[f32],
        recent_history: &[usize],
        cfg: &SamplingConfig,
        rng: &mut ChaCha8Rng,
    ) -> SampledTokenOutcome {
        let (pool, entropy_bits) = Self::process_logits(raw_logits, recent_history, cfg);
        let pool_size = pool.len();
        if pool.is_empty() {
            return SampledTokenOutcome {
                token_id: 0,
                probability: 0.0,
                surprisal_bits: 0.0,
                shannon_entropy_bits: 0.0,
                candidate_pool_size: 0,
            };
        }

        let r: f32 = rng.gen();
        let mut acc = 0.0_f32;
        let mut chosen = pool[0];
        for &(tid, p) in &pool {
            acc += p;
            if acc >= r {
                chosen = (tid, p);
                break;
            }
        }
        let surprisal = -((chosen.1 as f64).max(1e-9).log2());
        SampledTokenOutcome {
            token_id: chosen.0,
            probability: chosen.1,
            surprisal_bits: surprisal,
            shannon_entropy_bits: entropy_bits,
            candidate_pool_size: pool_size,
        }
    }
}

/// Stateful Mirostat v2 perplexity/entropy regulator dynamically adjusting surprise threshold `mu`
/// after each emitted token to keep generated phrasing coherent without repetitive loops.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MirostatSampler {
    pub tau: f32,
    pub eta: f32,
    pub mu: f32,
}

impl MirostatSampler {
    pub fn new(tau: f32, eta: f32) -> Self {
        Self {
            tau: tau.max(0.5),
            eta: eta.clamp(0.01, 0.5),
            mu: 2.0 * tau.max(0.5),
        }
    }

    pub fn step_sample(&mut self, raw_logits: &[f32], rng: &mut ChaCha8Rng) -> SampledTokenOutcome {
        let mut probs = raw_logits.to_vec();
        softmax_inplace(&mut probs);

        let entropy_bits: f64 = probs
            .iter()
            .filter(|&&p| p > 1e-8)
            .map(|&p| -(p as f64) * (p as f64).log2())
            .sum();

        let mut ranked: Vec<(usize, f32)> = probs.into_iter().enumerate().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));

        let mut kept: Vec<(usize, f32)> = ranked
            .iter()
            .copied()
            .filter(|&(_, p)| p > 1e-9 && -p.log2() <= self.mu)
            .collect();
        if kept.is_empty() {
            if let Some(first) = ranked.first() {
                kept.push(*first);
            }
        }
        let sum_k: f32 = kept.iter().map(|x| x.1).sum::<f32>().max(1e-9);
        for (_, p) in &mut kept {
            *p /= sum_k;
        }

        let r: f32 = rng.gen();
        let mut acc = 0.0_f32;
        let mut chosen = kept.first().copied().unwrap_or((0, 1.0));
        for &(tid, p) in &kept {
            acc += p;
            if acc >= r {
                chosen = (tid, p);
                break;
            }
        }
        let surprisal = -((chosen.1 as f64).max(1e-9).log2());
        let error = (surprisal as f32) - self.tau;
        self.mu = (self.mu - self.eta * error).clamp(0.5, 24.0);

        SampledTokenOutcome {
            token_id: chosen.0,
            probability: chosen.1,
            surprisal_bits: surprisal,
            shannon_entropy_bits: entropy_bits,
            candidate_pool_size: kept.len(),
        }
    }
}
