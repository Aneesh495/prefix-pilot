import React from "react";
import type { Candidate } from "../types";

export const CandidateInspector: React.FC<{ candidates: Candidate[] }> = ({ candidates }) => {
  const [selectedIdx, setSelectedIdx] = React.useState(0);
  const cand = candidates[selectedIdx] ?? candidates[0];

  if (!cand) {
    return (
      <div className="pp-card">
        <div className="pp-card-title">
          <span>Reranker Feature Breakdown</span>
          <span className="pp-badge">no candidates</span>
        </div>
        <div style={{ fontSize: "0.84rem", color: "var(--muted)" }}>
          Trigger a prediction in the editor to inspect multi-source score signals and reranker logits.
        </div>
      </div>
    );
  }

  const rows: Array<{ label: string; value: number; min: number; max: number }> = [
    { label: "Reranker Logit", value: cand.breakdown.reranker_logit, min: -5, max: 10 },
    { label: "Trie Prior", value: cand.breakdown.trie_prior, min: 0, max: 6 },
    { label: "Vault Recency", value: cand.breakdown.vault_recency_score, min: 0, max: 6 },
    { label: "Corpus BM25", value: cand.breakdown.corpus_bm25_score, min: 0, max: 6 },
    { label: "Neural LM LogProb", value: cand.breakdown.lm_log_prob, min: -10, max: 0 },
    { label: "N-gram LogProb", value: cand.breakdown.ngram_log_prob, min: -10, max: 0 },
    { label: "Keyboard Proximity", value: cand.breakdown.keyboard_proximity_score, min: 0, max: 1 },
    { label: "Suffix Agreement", value: cand.breakdown.suffix_agreement_score, min: 0, max: 1 },
    { label: "Edit Distance Cost", value: cand.breakdown.edit_distance_cost, min: 0, max: 3 },
  ];

  return (
    <div className="pp-card">
      <div className="pp-card-title">
        <span>Candidate Feature Inspector</span>
        <select
          className="pp-select"
          value={Math.min(selectedIdx, candidates.length - 1)}
          onChange={(e) => setSelectedIdx(Number(e.target.value))}
        >
          {candidates.map((c, idx) => (
            <option key={c.candidate_id} value={idx}>
              #{idx + 1} {c.display_text} ({Math.round(c.confidence * 100)}%)
            </option>
          ))}
        </select>
      </div>

      <div style={{ display: "flex", flexDirection: "column", gap: "7px" }}>
        {rows.map((r) => {
          const pct = Math.max(
            0,
            Math.min(100, ((r.value - r.min) / Math.max(r.max - r.min, 1e-6)) * 100)
          );
          return (
            <div
              key={r.label}
              style={{
                display: "grid",
                gridTemplateColumns: "145px 1fr 68px",
                alignItems: "center",
                gap: "8px",
                fontSize: "0.78rem",
              }}
            >
              <span style={{ color: "var(--muted)" }}>{r.label}</span>
              <div className="pp-conf-bar" style={{ width: "100%" }}>
                <div className="pp-conf-fill" style={{ width: `${pct.toFixed(0)}%` }} />
              </div>
              <span className="pp-mono" style={{ textAlign: "right" }}>
                {r.value.toFixed(2)}
              </span>
            </div>
          );
        })}
      </div>
    </div>
  );
};
