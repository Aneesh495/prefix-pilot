use crate::benchmarks::{G02TrainingReport, G03BenchmarkReport};
use serde::{Deserialize, Serialize};

/// Golden baseline thresholds stored across CI runs to flag subtle regressions.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegressionBaselineThresholds {
    pub max_allowed_p95_latency_us: u64,
    pub max_allowed_p50_latency_us: u64,
    pub min_required_fluency_mrr: f64,
    pub min_required_repair_mrr: f64,
    pub max_allowed_peak_heap_bytes: usize,
}

impl Default for RegressionBaselineThresholds {
    fn default() -> Self {
        Self {
            max_allowed_p95_latency_us: 25_000,
            max_allowed_p50_latency_us: 10_000,
            min_required_fluency_mrr: 0.15,
            min_required_repair_mrr: 0.50,
            max_allowed_peak_heap_bytes: 32 * 1024 * 1024,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegressionGateCheck {
    pub metric: String,
    pub observed: String,
    pub limit: String,
    pub passed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegressionAuditReport {
    pub all_passed: bool,
    pub checks: Vec<RegressionGateCheck>,
}

/// Evaluates trained G02 quality metrics and G03 latency/heap numbers against regression bounds.
pub struct RegressionGateComparator;

impl RegressionGateComparator {
    pub fn evaluate(
        g02: &G02TrainingReport,
        g03: &G03BenchmarkReport,
        thresholds: &RegressionBaselineThresholds,
    ) -> RegressionAuditReport {
        let fluency_mrr = g02
            .fluency_seeds
            .iter()
            .map(|s| s.test_mrr)
            .sum::<f64>()
            / g02.fluency_seeds.len().max(1) as f64;
        let reranker_mrr = g02
            .reranker_seeds
            .iter()
            .map(|s| s.test_mrr)
            .sum::<f64>()
            / g02.reranker_seeds.len().max(1) as f64;
        let peak_heap_bytes = g03.cache_bytes_allocated + g03.kv_bytes_allocated;

        let checks = vec![
            RegressionGateCheck {
                metric: "p50_latency_us".into(),
                observed: format!("{}us", g03.p50_latency_us),
                limit: format!("<= {}us", thresholds.max_allowed_p50_latency_us),
                passed: g03.p50_latency_us <= thresholds.max_allowed_p50_latency_us,
            },
            RegressionGateCheck {
                metric: "p95_latency_us".into(),
                observed: format!("{}us", g03.p95_latency_us),
                limit: format!("<= {}us", thresholds.max_allowed_p95_latency_us),
                passed: g03.p95_latency_us <= thresholds.max_allowed_p95_latency_us,
            },
            RegressionGateCheck {
                metric: "mean_fluency_mrr".into(),
                observed: format!("{:.4}", fluency_mrr),
                limit: format!(">= {:.4}", thresholds.min_required_fluency_mrr),
                passed: fluency_mrr >= thresholds.min_required_fluency_mrr,
            },
            RegressionGateCheck {
                metric: "mean_reranker_mrr".into(),
                observed: format!("{:.4}", reranker_mrr),
                limit: format!(">= {:.4}", thresholds.min_required_repair_mrr),
                passed: reranker_mrr >= thresholds.min_required_repair_mrr,
            },
            RegressionGateCheck {
                metric: "peak_heap_bytes".into(),
                observed: format!("{} B", peak_heap_bytes),
                limit: format!("<= {} B", thresholds.max_allowed_peak_heap_bytes),
                passed: peak_heap_bytes <= thresholds.max_allowed_peak_heap_bytes,
            },
        ];

        let all_passed = checks.iter().all(|c| c.passed);
        RegressionAuditReport { all_passed, checks }
    }
}
