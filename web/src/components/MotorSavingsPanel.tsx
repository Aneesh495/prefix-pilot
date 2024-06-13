import React from "react";

interface MotorCostView {
  raw_graphemes_saved: number;
  acceptance_motor_keystrokes: number;
  rejection_motor_keystrokes: number;
  undo_regret_penalty_keystrokes: number;
  net_motor_keystrokes_saved: number;
  effective_effort_reduction: number;
}

export const MotorSavingsPanel: React.FC = () => {
  const [motor, setMotor] = React.useState<MotorCostView | null>(null);

  const refreshMotor = async () => {
    const res = await fetch("/api/motor/report");
    setMotor(await res.json());
  };

  return (
    <div className="pp-card">
      <div className="pp-card-title">
        <span>KLM Motor-Effort Savings Breakdown</span>
        <button className="pp-btn" onClick={refreshMotor}>
          Compute Net Effort
        </button>
      </div>
      {motor ? (
        <div className="pp-stat-grid">
          <div className="pp-stat-box">
            <div className="pp-stat-label">Raw Graphemes Saved</div>
            <div className="pp-stat-value">{motor.raw_graphemes_saved}</div>
          </div>
          <div className="pp-stat-box">
            <div className="pp-stat-label">Motor Keystroke Cost (Acc/Rej/Undo)</div>
            <div className="pp-stat-value">
              {motor.acceptance_motor_keystrokes} / {motor.rejection_motor_keystrokes} /{" "}
              {motor.undo_regret_penalty_keystrokes}
            </div>
          </div>
          <div className="pp-stat-box">
            <div className="pp-stat-label">Net Motor Keystrokes Saved</div>
            <div className="pp-stat-value" style={{ color: "var(--ok)" }}>
              {motor.net_motor_keystrokes_saved}
            </div>
          </div>
          <div className="pp-stat-box">
            <div className="pp-stat-label">Effective Effort Reduction</div>
            <div className="pp-stat-value">
              {(motor.effective_effort_reduction * 100).toFixed(1)}%
            </div>
          </div>
        </div>
      ) : (
        <div style={{ fontSize: "0.82rem", color: "var(--muted)" }}>
          Subtracts Tab/menu selection, Esc dismissal, and Ctrl+Z undo penalties from raw savings.
        </div>
      )}
    </div>
  );
};
