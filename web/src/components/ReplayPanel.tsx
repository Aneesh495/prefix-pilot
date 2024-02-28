import React from "react";
import type { ReplayVerificationOutcome } from "../types";

interface ReplayPanelProps {
  verification: ReplayVerificationOutcome | null;
  demoSummary: {
    session_id: string;
    final_text: string;
    replay_valid: boolean;
    purged_term_removed: boolean;
    unrelated_term_preserved: boolean;
    credited_graphemes_saved: number;
  } | null;
  onVerifyLiveTrace: () => void;
  onRunPortfolioDemo: () => void;
}

export const ReplayPanel: React.FC<ReplayPanelProps> = ({
  verification,
  demoSummary,
  onVerifyLiveTrace,
  onRunPortfolioDemo,
}) => {
  return (
    <div className="pp-card">
      <div className="pp-card-title">
        <span>Independent Trace Replay &amp; Portfolio Demo</span>
        {verification && (
          <span className={`pp-badge ${verification.valid ? "ok" : "danger"}`}>
            {verification.valid ? "VERIFIED" : "REJECTED"}
          </span>
        )}
      </div>

      <div className="pp-controls-row">
        <button className="pp-btn pp-btn-primary" onClick={onVerifyLiveTrace}>
          Replay &amp; Verify Current Session
        </button>
        <button className="pp-btn" onClick={onRunPortfolioDemo}>
          Run Portfolio Demo (Midword + IME + Purge)
        </button>
      </div>

      {verification && (
        <div className="pp-stat-box pp-mono" style={{ fontSize: "0.79rem" }}>
          <div>
            events={verification.events_replayed} | credited=
            {verification.recomputed_report.credited_graphemes_saved} | hidden_edits=
            {verification.hidden_edits_detected} | leakage=
            {verification.private_leakages_detected}
          </div>
          {verification.failure_reasons.length > 0 && (
            <div style={{ color: "var(--danger)", marginTop: "4px" }}>
              {verification.failure_reasons.join("; ")}
            </div>
          )}
        </div>
      )}

      {demoSummary && (
        <div className="pp-stat-box" style={{ fontSize: "0.81rem" }}>
          <div>
            <strong>Demo Output:</strong>{" "}
            <span className="pp-mono">{demoSummary.final_text}</span>
          </div>
          <div style={{ marginTop: "4px", color: "var(--muted)" }}>
            replay_valid={String(demoSummary.replay_valid)} | saved=
            {demoSummary.credited_graphemes_saved} graphemes | purged_removed=
            {String(demoSummary.purged_term_removed)} | unrelated_kept=
            {String(demoSummary.unrelated_term_preserved)}
          </div>
        </div>
      )}
    </div>
  );
};
