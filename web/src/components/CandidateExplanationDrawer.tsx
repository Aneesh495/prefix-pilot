import React from "react";
import { fetchExplanation } from "../api";
import type { BatchExplanationDto } from "../types";

export const CandidateExplanationDrawer: React.FC = () => {
  const [report, setReport] = React.useState<BatchExplanationDto | null>(null);
  const [err, setErr] = React.useState<string | null>(null);

  const load = React.useCallback(async () => {
    try {
      setErr(null);
      const data = await fetchExplanation();
      setReport(data);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    }
  }, []);

  React.useEffect(() => {
    void load();
  }, [load]);

  return (
    <div className="pp-card" style={{ display: "flex", flexDirection: "column", gap: "10px" }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <div>
          <h3 style={{ margin: 0, fontSize: "15px" }}>
            Candidate Feature Attribution &amp; Margin Explainer
          </h3>
          <div style={{ fontSize: "12px", color: "var(--muted)" }}>
            Counterfactual comparison between top ranked suggestion and runner-up
          </div>
        </div>
        <button className="pp-btn" onClick={load}>
          Explain Batch
        </button>
      </div>

      {err && <div style={{ color: "var(--danger)", fontSize: "12px" }}>{err}</div>}

      {report && (
        <>
          {report.top_pair_comparison ? (
            <div
              style={{
                padding: "8px 10px",
                borderRadius: "8px",
                border: "1px solid var(--border)",
                background: "rgba(15, 23, 42, 0.45)",
                fontSize: "12px",
              }}
            >
              <div>
                <strong>{report.top_pair_comparison.winner_text}</strong> beat{" "}
                <strong>{report.top_pair_comparison.runner_up_text}</strong> (margin{" "}
                <code>{report.top_pair_comparison.total_logit_margin.toFixed(3)}</code>)
              </div>
              <div style={{ color: "var(--muted)", marginTop: "4px" }}>
                Top deciding factor: {report.top_pair_comparison.top_deciding_factor}
              </div>
            </div>
          ) : (
            <div style={{ fontSize: "12px", color: "var(--muted)" }}>
              Type or generate at least two candidates in Studio to view pairwise margin attributions.
            </div>
          )}

          {report.candidate_explanations.slice(0, 3).map((ce) => (
            <div
              key={ce.candidate_id}
              style={{
                padding: "8px",
                borderRadius: "6px",
                border: "1px solid rgba(148, 163, 184, 0.2)",
                fontSize: "12px",
              }}
            >
              <div style={{ display: "flex", justifyContent: "space-between" }}>
                <span>
                  #{ce.rank} <strong>{ce.display_text}</strong> ({ce.primary_source})
                </span>
                <span>{(ce.confidence * 100).toFixed(1)}%</span>
              </div>
              <div style={{ color: "var(--muted)", fontSize: "11px", marginTop: "2px" }}>
                {ce.dominant_reason}
              </div>
            </div>
          ))}
        </>
      )}
    </div>
  );
};
