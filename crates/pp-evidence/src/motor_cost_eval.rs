use pp_engine::{KeystrokeEffortModel, MotorCostReport};
use pp_types::TraceSession;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MotorSavingsAudit {
    pub session_id: String,
    pub is_simulated: bool,
    pub raw_credited_graphemes: usize,
    pub motor_report: MotorCostReport,
    pub net_positive_effort: bool,
}

/// Evaluates true net human motor-effort savings on any `TraceSession`,
/// subtracting acceptance, menu-navigation, rejection, and undo keystroke costs
/// from raw character savings.
pub fn audit_trace_motor_savings(session: &TraceSession) -> MotorSavingsAudit {
    let model = KeystrokeEffortModel::default();
    let reported = session.reported_summary.as_ref();
    let attributions = reported.map(|r| r.attributions.as_slice()).unwrap_or(&[]);
    let manual = reported.map(|r| r.manual_graphemes_typed).unwrap_or(0);
    let raw_credited = reported.map(|r| r.credited_graphemes_saved).unwrap_or(0);
    let is_sim = reported.map(|r| r.is_simulated).unwrap_or(false);

    let motor_report = model.evaluate_trace(&session.events, attributions, manual);
    let net_positive_effort = motor_report.net_motor_keystrokes_saved >= 0;

    MotorSavingsAudit {
        session_id: session.session_id.clone(),
        is_simulated: is_sim,
        raw_credited_graphemes: raw_credited,
        motor_report,
        net_positive_effort,
    }
}
