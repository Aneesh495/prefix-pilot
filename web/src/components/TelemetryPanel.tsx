import React from "react";
import type { EditorSnapshotDto } from "../types";

export const TelemetryPanel: React.FC<{ snapshot: EditorSnapshotDto }> = ({ snapshot }) => {
  const { telemetry, credit_report, prediction } = snapshot;
  const totalKv = telemetry.kv_reused_tokens + telemetry.kv_recomputed_tokens;
  const kvReusePct = totalKv > 0 ? Math.round((telemetry.kv_reused_tokens / totalKv) * 100) : 0;

  return (
    <div className="pp-card">
      <div className="pp-card-title">
        <span>Inference, KV Cache &amp; Attribution Telemetry</span>
        <span className="pp-badge">{prediction?.budget_status ?? "idle"}</span>
      </div>

      <div className="pp-stat-grid">
        <div className="pp-stat-box">
          <div className="pp-stat-label">Credited Graphemes Saved</div>
          <div className="pp-stat-value" style={{ color: "var(--ok)" }}>
            {credit_report.credited_graphemes_saved} (
            {(credit_report.keystroke_savings_ratio * 100).toFixed(1)}%)
          </div>
        </div>
        <div className="pp-stat-box">
          <div className="pp-stat-label">Accepted / Undone / Rejected</div>
          <div className="pp-stat-value">
            {credit_report.accepted_completions} / {credit_report.undone_completions} /{" "}
            {credit_report.rejected_batches}
          </div>
        </div>
        <div className="pp-stat-box">
          <div className="pp-stat-label">Latency p50 / p95</div>
          <div className="pp-stat-value">
            {telemetry.p50_latency_us} us / {telemetry.p95_latency_us} us
          </div>
        </div>
        <div className="pp-stat-box">
          <div className="pp-stat-label">Incremental KV Prefix Reuse</div>
          <div className="pp-stat-value">
            {kvReusePct}% ({telemetry.kv_reused_tokens}/{totalKv})
          </div>
        </div>
        <div className="pp-stat-box">
          <div className="pp-stat-label">Cancelled / Suppressed</div>
          <div className="pp-stat-value">
            {telemetry.cancelled_predictions} / {telemetry.suppressed_predictions}
          </div>
        </div>
        <div className="pp-stat-box">
          <div className="pp-stat-label">Cache Hits / Budget Cutoffs</div>
          <div className="pp-stat-value">
            {telemetry.cache_hits} / {telemetry.neural_budget_cutoffs}
          </div>
        </div>
      </div>

      <div style={{ fontSize: "0.76rem", color: "var(--muted)" }} className="pp-mono">
        Buffer SHA-256: {snapshot.text_sha256.slice(0, 24)}...
      </div>
    </div>
  );
};
