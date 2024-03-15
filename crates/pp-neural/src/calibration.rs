use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReliabilityBin {
    pub bin_index: usize,
    pub lower_bound: f64,
    pub upper_bound: f64,
    pub count: usize,
    pub mean_confidence: f64,
    pub empirical_accuracy: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibrationReport {
    pub fitted_temperature: f64,
    pub raw_ece: f64,
    pub calibrated_ece: f64,
    pub raw_brier: f64,
    pub calibrated_brier: f64,
    pub bins: Vec<ReliabilityBin>,
}

/// Evaluates Expected Calibration Error (ECE) and Brier score over `(logit, is_correct)`
/// prediction pairs and fits an optimal scalar temperature `T` by grid search on dev logits.
pub fn fit_temperature_and_ece(pairs: &[(f64, bool)], num_bins: usize) -> CalibrationReport {
    let raw_probs: Vec<(f64, bool)> = pairs
        .iter()
        .map(|&(z, y)| (sigmoid(z), y))
        .collect();
    let (raw_ece, raw_brier, _) = compute_ece_and_brier(&raw_probs, num_bins);

    let mut best_temp = 1.0_f64;
    let mut best_nll = f64::INFINITY;
    for step in 10..=400 {
        let t = (step as f64) * 0.02;
        let mut nll = 0.0_f64;
        for &(z, y) in pairs {
            let p = sigmoid(z / t).clamp(1e-7, 1.0 - 1e-7);
            nll += if y { -p.ln() } else { -(1.0 - p).ln() };
        }
        if nll < best_nll {
            best_nll = nll;
            best_temp = t;
        }
    }

    let cal_probs: Vec<(f64, bool)> = pairs
        .iter()
        .map(|&(z, y)| (sigmoid(z / best_temp), y))
        .collect();
    let (calibrated_ece, calibrated_brier, bins) = compute_ece_and_brier(&cal_probs, num_bins);

    CalibrationReport {
        fitted_temperature: best_temp,
        raw_ece,
        calibrated_ece,
        raw_brier,
        calibrated_brier,
        bins,
    }
}

fn compute_ece_and_brier(probs: &[(f64, bool)], num_bins: usize) -> (f64, f64, Vec<ReliabilityBin>) {
    let k = num_bins.max(2);
    let n = probs.len().max(1) as f64;
    let mut bin_items: Vec<Vec<(f64, bool)>> = vec![Vec::new(); k];
    let mut brier_sum = 0.0_f64;

    for &(p, y) in probs {
        let clamped = p.clamp(0.0, 0.999999);
        let idx = (clamped * (k as f64)).floor() as usize;
        bin_items[idx.min(k - 1)].push((p, y));
        let y_f = if y { 1.0 } else { 0.0 };
        brier_sum += (p - y_f) * (p - y_f);
    }

    let mut ece = 0.0_f64;
    let mut bins = Vec::with_capacity(k);
    for (idx, items) in bin_items.iter().enumerate() {
        let lower = (idx as f64) / (k as f64);
        let upper = ((idx + 1) as f64) / (k as f64);
        if items.is_empty() {
            bins.push(ReliabilityBin {
                bin_index: idx,
                lower_bound: lower,
                upper_bound: upper,
                count: 0,
                mean_confidence: 0.0,
                empirical_accuracy: 0.0,
            });
            continue;
        }
        let mean_conf = items.iter().map(|(p, _)| *p).sum::<f64>() / (items.len() as f64);
        let emp_acc =
            items.iter().filter(|(_, y)| *y).count() as f64 / (items.len() as f64);
        ece += (items.len() as f64 / n) * (mean_conf - emp_acc).abs();
        bins.push(ReliabilityBin {
            bin_index: idx,
            lower_bound: lower,
            upper_bound: upper,
            count: items.len(),
            mean_confidence: mean_conf,
            empirical_accuracy: emp_acc,
        });
    }

    (ece, brier_sum / n, bins)
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}
