use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "policy", rename_all = "snake_case")]
pub enum LrSchedulePolicy {
    WarmupCosine {
        base_lr: f32,
        min_lr: f32,
        warmup_steps: usize,
        total_steps: usize,
    },
    CyclicTriangular {
        min_lr: f32,
        max_lr: f32,
        half_cycle: usize,
    },
}

impl LrSchedulePolicy {
    pub fn lr_at(&self, step: usize) -> f32 {
        match *self {
            Self::WarmupCosine {
                base_lr,
                min_lr,
                warmup_steps,
                total_steps,
            } => {
                if step <= warmup_steps {
                    return base_lr * (step as f32 / warmup_steps.max(1) as f32);
                }
                let p = ((step - warmup_steps) as f32 / (total_steps - warmup_steps).max(1) as f32)
                    .clamp(0.0, 1.0);
                min_lr + 0.5 * (base_lr - min_lr) * (1.0 + (std::f32::consts::PI * p).cos())
            }
            Self::CyclicTriangular {
                min_lr,
                max_lr,
                half_cycle,
            } => {
                let hc = half_cycle.max(1) as f32;
                let cycle = ((step as f32) / (2.0 * hc)).floor();
                let x = ((step as f32) / hc - 2.0 * cycle - 1.0).abs();
                min_lr + (max_lr - min_lr) * (1.0 - x).max(0.0)
            }
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GradientHealthMonitor {
    pub steps_observed: usize,
    pub max_grad_norm: f32,
    pub spike_events: usize,
    pub non_finite_events: usize,
    pub best_dev_metric: f64,
    pub steps_without_improvement: usize,
}

impl GradientHealthMonitor {
    pub fn record_step(&mut self, grad_norm: f32, dev_metric: Option<f64>) -> bool {
        self.steps_observed += 1;
        if !grad_norm.is_finite() {
            self.non_finite_events += 1;
            return false;
        }
        if grad_norm > self.max_grad_norm {
            self.max_grad_norm = grad_norm;
        }
        if grad_norm > 25.0 {
            self.spike_events += 1;
        }
        if let Some(m) = dev_metric {
            if m > self.best_dev_metric + 1e-5 {
                self.best_dev_metric = m;
                self.steps_without_improvement = 0;
            } else {
                self.steps_without_improvement += 1;
            }
        }
        true
    }

    pub fn should_early_stop(&self, patience: usize) -> bool {
        self.non_finite_events > 0 || self.steps_without_improvement >= patience
    }
}
