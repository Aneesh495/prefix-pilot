import React from "react";
import { fetchPrefetchStats } from "../api";
import type { PrefetchStatsResponseDto } from "../types";

export const SpeculativeBenchView: React.FC = () => {
  const [data, setData] = React.useState<PrefetchStatsResponseDto | null>(null);
  const [err, setErr] = React.useState<string | null>(null);

  const refresh = React.useCallback(async () => {
    try {
      setErr(null);
      const res = await fetchPrefetchStats();
      setData(res);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    }
  }, []);

  React.useEffect(() => {
    void refresh();
  }, [refresh]);

  return (
    <div className="pp-card" style={{ display: "flex", flexDirection: "column", gap: "12px" }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <div>
          <h3 style={{ margin: 0, fontSize: "15px" }}>
            Speculative Prefetch, Bloom Filter &amp; MMR Audits
          </h3>
          <div style={{ fontSize: "12px", color: "var(--muted)" }}>
            Next-keystroke lookahead warmer and diversity-penalized candidate diagnostics
          </div>
        </div>
        <button className="pp-btn" onClick={refresh}>
          Refresh Stats
        </button>
      </div>

      {err && <div style={{ color: "var(--danger)", fontSize: "12px" }}>{err}</div>}

      {data && (
        <>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: "8px" }}>
            <div className="pp-stat">
              <span className="pp-stat-label">Prefetch Hit Rate</span>
              <strong>{(data.hit_rate * 100).toFixed(1)}%</strong>
            </div>
            <div className="pp-stat">
              <span className="pp-stat-label">Slots Warmed</span>
              <strong>{data.stats.cache_slots_warmed}</strong>
            </div>
            <div className="pp-stat">
              <span className="pp-stat-label">Bloom Footprint</span>
              <strong>{(data.bloom_bytes / 1024).toFixed(1)} KB</strong>
            </div>
            <div className="pp-stat">
              <span className="pp-stat-label">Est. Bloom FPR</span>
              <strong>{(data.bloom_estimated_fpr * 100).toFixed(3)}%</strong>
            </div>
          </div>

          {data.recent_slots.length > 0 && (
            <div>
              <div style={{ fontSize: "12px", color: "var(--muted)", marginBottom: "6px" }}>
                Recent Speculatively Warmed Keystrokes
              </div>
              <div style={{ display: "flex", flexWrap: "wrap", gap: "6px" }}>
                {data.recent_slots.slice(-8).map((slot, i) => (
                  <span key={`${slot.cache_key_hash}-${i}`} className="pp-pill">
                    &apos;{slot.predicted_next_char}&apos; &rarr; {slot.extended_prefix} (
                    {(slot.source_confidence * 100).toFixed(0)}%)
                  </span>
                ))}
              </div>
            </div>
          )}

          {data.last_ranking_audits.length > 0 && (
            <div style={{ overflowX: "auto" }}>
              <div style={{ fontSize: "12px", color: "var(--muted)", marginBottom: "6px" }}>
                Last Batch Diversity &amp; Regret Audit
              </div>
              <table className="pp-table" style={{ width: "100%", fontSize: "12px" }}>
                <thead>
                  <tr>
                    <th>Candidate</th>
                    <th>Bloom</th>
                    <th>Spec Tok</th>
                    <th>MMR Pen</th>
                    <th>Regret Pen</th>
                    <th>Score</th>
                  </tr>
                </thead>
                <tbody>
                  {data.last_ranking_audits.map((row) => (
                    <tr key={row.candidate_id}>
                      <td>{row.adapted_display}</td>
                      <td>{row.bloom_lexicon_member ? "HIT" : "OOV"}</td>
                      <td>{row.speculative_accepted_tokens}</td>
                      <td>{row.mmr_diversity_penalty.toFixed(3)}</td>
                      <td>{row.regret_risk_penalty.toFixed(3)}</td>
                      <td>{row.final_rank_score.toFixed(3)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </>
      )}
    </div>
  );
};
