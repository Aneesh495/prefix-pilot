use pp_types::{AttributionRecord, TraceEvent, TraceEventPayload};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MotorCostReport {
    pub raw_graphemes_saved: usize,
    pub acceptance_motor_keystrokes: usize,
    pub rejection_motor_keystrokes: usize,
    pub undo_regret_penalty_keystrokes: usize,
    pub net_motor_keystrokes_saved: isize,
    pub effective_effort_reduction: f64,
}

/// Keystroke-Level Model (KLM) motor-effort evaluator distinguishing raw
/// inserted characters from the true human keystroke cost of pressing `Tab`,
/// picking alternative menu items (`1..6` or arrow+Enter), dismissing (`Esc`),
/// or undoing a mistaken completion (`Ctrl+Z`).
pub struct KeystrokeEffortModel {
    pub tab_accept_cost: usize,
    pub alt_menu_cost: usize,
    pub dismiss_cost: usize,
    pub undo_penalty_cost: usize,
}

impl Default for KeystrokeEffortModel {
    fn default() -> Self {
        Self {
            tab_accept_cost: 1,
            alt_menu_cost: 2,
            dismiss_cost: 1,
            undo_penalty_cost: 2,
        }
    }
}

impl KeystrokeEffortModel {
    pub fn evaluate_trace(
        &self,
        events: &[TraceEvent],
        attributions: &[AttributionRecord],
        manual_graphemes: usize,
    ) -> MotorCostReport {
        let mut raw_saved = 0usize;
        let mut acc_cost = 0usize;
        let mut rej_cost = 0usize;
        let mut undo_cost = 0usize;

        for att in attributions {
            if att.undone {
                undo_cost += self.tab_accept_cost + self.undo_penalty_cost;
            } else {
                raw_saved += att.net_graphemes_saved;
                let cost = if att.candidate_id == "c_1" || att.candidate_id.ends_with("_1") {
                    self.tab_accept_cost
                } else {
                    self.alt_menu_cost
                };
                acc_cost += cost;
            }
        }

        for ev in events {
            if matches!(ev.payload, TraceEventPayload::Reject { .. }) {
                rej_cost += self.dismiss_cost;
            }
        }

        let total_cost = (acc_cost + rej_cost + undo_cost) as isize;
        let net_saved = (raw_saved as isize) - total_cost;
        let baseline_effort = (manual_graphemes + raw_saved).max(1) as f64;
        let reduction = (net_saved as f64) / baseline_effort;

        MotorCostReport {
            raw_graphemes_saved: raw_saved,
            acceptance_motor_keystrokes: acc_cost,
            rejection_motor_keystrokes: rej_cost,
            undo_regret_penalty_keystrokes: undo_cost,
            net_motor_keystrokes_saved: net_saved,
            effective_effort_reduction: reduction,
        }
    }
}
