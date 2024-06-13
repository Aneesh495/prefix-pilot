import React from "react";

interface TokenSaliencyView {
  position: number;
  token_id: number;
  token_preview: string;
  attention_weight: number;
}

interface AttentionProbeViewData {
  layer_entropies: number[];
  top_attended_tokens: TokenSaliencyView[];
}

export const AttentionProbeView: React.FC = () => {
  const [probe, setProbe] = React.useState<AttentionProbeViewData | null>(null);

  const runProbe = async () => {
    const res = await fetch("/api/attention/probe");
    setProbe(await res.json());
  };

  return (
    <div className="pp-card">
      <div className="pp-card-title">
        <span>Transformer Self-Attention Saliency Probe</span>
        <button className="pp-btn" onClick={runProbe}>
          Probe Current Context
        </button>
      </div>
      {probe ? (
        <div style={{ display: "flex", flexDirection: "column", gap: "8px" }}>
          <div className="pp-controls-row">
            {probe.layer_entropies.map((ent, idx) => (
              <span key={idx} className="pp-badge">
                Layer {idx} Entropy: {ent.toFixed(3)}
              </span>
            ))}
          </div>
          <table className="pp-table">
            <thead>
              <tr>
                <th>Pos</th>
                <th>Token</th>
                <th>Attention Weight</th>
              </tr>
            </thead>
            <tbody>
              {probe.top_attended_tokens.map((t) => (
                <tr key={t.position}>
                  <td className="pp-mono">{t.position}</td>
                  <td className="pp-mono">{JSON.stringify(t.token_preview)}</td>
                  <td className="pp-mono">{(t.attention_weight * 100).toFixed(1)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <div style={{ fontSize: "0.82rem", color: "var(--muted)" }}>
          Click Probe Current Context to inspect which prefix tokens the Transformer attends to.
        </div>
      )}
    </div>
  );
};
