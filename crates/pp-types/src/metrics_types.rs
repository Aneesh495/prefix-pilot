use serde::{Deserialize, Serialize};

/// Deterministic latency & score distribution summary with explicit quantile
/// checkpoints and histogram buckets for G03/G05 reporting.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LatencyDistribution {
    pub count: usize,
    pub min_us: u64,
    pub p50_us: u64,
    pub p90_us: u64,
    pub p95_us: u64,
    pub p99_us: u64,
    pub max_us: u64,
    pub mean_us: f64,
    pub histogram_buckets: Vec<HistogramBucket>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HistogramBucket {
    pub label: String,
    pub upper_bound_us: u64,
    pub count: usize,
}

impl LatencyDistribution {
    pub fn from_samples(samples: &[u64]) -> Self {
        if samples.is_empty() {
            return Self {
                count: 0,
                min_us: 0,
                p50_us: 0,
                p90_us: 0,
                p95_us: 0,
                p99_us: 0,
                max_us: 0,
                mean_us: 0.0,
                histogram_buckets: Vec::new(),
            };
        }
        let mut sorted = samples.to_vec();
        sorted.sort_unstable();
        let n = sorted.len();
        let q = |p: f64| -> u64 {
            let idx = ((n - 1) as f64 * p).round() as usize;
            sorted[idx.min(n - 1)]
        };
        let sum: u128 = sorted.iter().map(|&v| v as u128).sum();

        let bounds: &[(&str, u64)] = &[
            ("<=500us", 500),
            ("<=2ms", 2_000),
            ("<=5ms", 5_000),
            ("<=10ms", 10_000),
            ("<=18ms", 18_000),
            (">18ms", u64::MAX),
        ];
        let mut counts = vec![0usize; bounds.len()];
        for &v in &sorted {
            for (b_idx, &(_, ub)) in bounds.iter().enumerate() {
                if v <= ub {
                    counts[b_idx] += 1;
                    break;
                }
            }
        }
        let histogram_buckets = bounds
            .iter()
            .zip(counts)
            .map(|(&(lbl, ub), cnt)| HistogramBucket {
                label: lbl.to_string(),
                upper_bound_us: ub,
                count: cnt,
            })
            .collect();

        Self {
            count: n,
            min_us: sorted[0],
            p50_us: q(0.50),
            p90_us: q(0.90),
            p95_us: q(0.95),
            p99_us: q(0.99),
            max_us: sorted[n - 1],
            mean_us: (sum as f64) / (n as f64),
            histogram_buckets,
        }
    }
}

/// Computes Normalized Discounted Cumulative Gain at `k` (`NDCG@k`) for ranked relevance.
pub fn ndcg_at_k(relevances: &[f64], k: usize) -> f64 {
    let cutoff = k.min(relevances.len());
    if cutoff == 0 {
        return 0.0;
    }
    let dcg: f64 = relevances[..cutoff]
        .iter()
        .enumerate()
        .map(|(i, &rel)| (2.0_f64.powf(rel) - 1.0) / ((i + 2) as f64).log2())
        .sum();
    let mut ideal = relevances.to_vec();
    ideal.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    let idcg: f64 = ideal[..cutoff]
        .iter()
        .enumerate()
        .map(|(i, &rel)| (2.0_f64.powf(rel) - 1.0) / ((i + 2) as f64).log2())
        .sum();
    if idcg <= 1e-12 {
        0.0
    } else {
        dcg / idcg
    }
}
