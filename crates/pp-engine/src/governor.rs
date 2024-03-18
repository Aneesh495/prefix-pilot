use pp_types::BudgetConfig;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum NeuralExecutionPlan {
    FullNeuralAndBeam,
    FastGreedyNeuralOnly,
    SkipNeuralUseFastPath,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LatencyGovernor {
    ewma_neural_us: f64,
    ewma_fast_us: f64,
    samples: u64,
    skipped_neural_count: u64,
    downgraded_beam_count: u64,
}

impl Default for LatencyGovernor {
    fn default() -> Self {
        Self {
            ewma_neural_us: 3_500.0,
            ewma_fast_us: 350.0,
            samples: 0,
            skipped_neural_count: 0,
            downgraded_beam_count: 0,
        }
    }
}

impl LatencyGovernor {
    /// Observes actual `(fast_path_us, neural_us)` latency and updates EWMA estimators.
    pub fn observe(&mut self, fast_us: u64, neural_us: u64) {
        let alpha = if self.samples < 8 { 0.35 } else { 0.15 };
        self.ewma_fast_us = (1.0 - alpha) * self.ewma_fast_us + alpha * (fast_us as f64);
        if neural_us > 0 {
            self.ewma_neural_us = (1.0 - alpha) * self.ewma_neural_us + alpha * (neural_us as f64);
        }
        self.samples += 1;
    }

    /// Plans neural decoding depth given elapsed fast-path time and `BudgetConfig`,
    /// guaranteeing approximated fallback whenever headroom is tight.
    pub fn plan(
        &mut self,
        elapsed_fast_us: u64,
        budget: &BudgetConfig,
        allow_approximate_fallback: bool,
    ) -> (NeuralExecutionPlan, u64) {
        let remaining_total = budget.total_wait_budget_us.saturating_sub(elapsed_fast_us);
        let remaining_neural = budget.neural_budget_us.min(remaining_total);

        if remaining_neural < 500 || (allow_approximate_fallback && self.ewma_neural_us > remaining_neural as f64 * 1.45 && self.samples >= 6) {
            self.skipped_neural_count += 1;
            return (NeuralExecutionPlan::SkipNeuralUseFastPath, 0);
        }

        if allow_approximate_fallback && self.ewma_neural_us > remaining_neural as f64 * 0.75 {
            self.downgraded_beam_count += 1;
            return (NeuralExecutionPlan::FastGreedyNeuralOnly, remaining_neural);
        }

        (NeuralExecutionPlan::FullNeuralAndBeam, remaining_neural)
    }

    pub fn ewma_neural_us(&self) -> f64 {
        self.ewma_neural_us
    }

    pub fn skipped_neural_count(&self) -> u64 {
        self.skipped_neural_count
    }

    pub fn downgraded_beam_count(&self) -> u64 {
        self.downgraded_beam_count
    }
}
