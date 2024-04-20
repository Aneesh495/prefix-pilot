import React from "react";

interface DesktopReport {
  protocol_version: string;
  handshake_ok: boolean;
  password_field_suppressed: boolean;
  normal_field_predicted: boolean;
  focus_loss_cancelled: boolean;
  scope_purge_ok: boolean;
  all_passed: boolean;
}

export const DesktopBridgePanel: React.FC = () => {
  const [report, setReport] = React.useState<DesktopReport | null>(null);

  const testBridge = async () => {
    const res = await fetch("/api/desktop/conformance");
    setReport(await res.json());
  };

  return (
    <div className="pp-card">
      <div className="pp-card-title">
        <span>First-Party Desktop Integration (pp.desktop.v1)</span>
        <button className="pp-btn" onClick={testBridge}>
          Verify Protocol Conformance
        </button>
      </div>
      <div style={{ fontSize: "0.82rem", color: "var(--muted)" }}>
        Tests NDJSON RPC handshake, macOS AX password/secure-input suppression, focus-loss
        cancellation, normal text completion, and origin-scoped purge.
      </div>
      {report && (
        <div className="pp-stat-grid">
          <div className="pp-stat-box">
            <div className="pp-stat-label">Protocol &amp; Handshake</div>
            <div className="pp-stat-value">
              {report.protocol_version} ({report.handshake_ok ? "OK" : "FAIL"})
            </div>
          </div>
          <div className="pp-stat-box">
            <div className="pp-stat-label">Password Field Suppression</div>
            <div className="pp-stat-value" style={{ color: "var(--ok)" }}>
              {String(report.password_field_suppressed)}
            </div>
          </div>
          <div className="pp-stat-box">
            <div className="pp-stat-label">Focus Loss Cancellation</div>
            <div className="pp-stat-value">{String(report.focus_loss_cancelled)}</div>
          </div>
          <div className="pp-stat-box">
            <div className="pp-stat-label">Normal Completion &amp; Purge</div>
            <div className="pp-stat-value">
              {String(report.normal_field_predicted && report.scope_purge_ok)}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
