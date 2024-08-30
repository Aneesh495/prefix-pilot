import React from "react";

interface AdapterLayerRow {
  layer: string;
  baseShape: string;
  rank: number;
  alpha: number;
  trainableParams: number;
  reductionRatio: string;
}

const LORA_LAYERS: AdapterLayerRow[] = [
  { layer: "attn.wq", baseShape: "64x64", rank: 4, alpha: 8.0, trainableParams: 512, reductionRatio: "8.0x" },
  { layer: "attn.wk", baseShape: "64x64", rank: 4, alpha: 8.0, trainableParams: 512, reductionRatio: "8.0x" },
  { layer: "attn.wv", baseShape: "64x64", rank: 4, alpha: 8.0, trainableParams: 512, reductionRatio: "8.0x" },
  { layer: "ffn.w_gate", baseShape: "128x64", rank: 4, alpha: 8.0, trainableParams: 768, reductionRatio: "10.7x" },
  { layer: "ffn.w_down", baseShape: "64x128", rank: 4, alpha: 8.0, trainableParams: 768, reductionRatio: "10.7x" },
];

export const LoraAdapterPanel: React.FC = () => {
  const [selectedRank, setSelectedRank] = React.useState<number>(4);

  return (
    <div className="pp-card" style={{ display: "flex", flexDirection: "column", gap: "10px" }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <div>
          <h3 style={{ margin: 0, fontSize: "15px" }}>Scoped LoRA &amp; SwiGLU Parameter Profile</h3>
          <div style={{ fontSize: "12px", color: "var(--muted)" }}>
            Zero-merged runtime weights per origin scope without mutating frozen base parameters
          </div>
        </div>
        <select
          className="pp-select"
          value={selectedRank}
          onChange={(e) => setSelectedRank(Number(e.target.value))}
        >
          <option value={2}>Rank r=2</option>
          <option value={4}>Rank r=4</option>
          <option value={8}>Rank r=8</option>
        </select>
      </div>

      <table className="pp-table" style={{ width: "100%", fontSize: "12px" }}>
        <thead>
          <tr>
            <th>Layer</th>
            <th>Base</th>
            <th>Rank</th>
            <th>Alpha</th>
            <th>Trainable</th>
            <th>Reduction</th>
          </tr>
        </thead>
        <tbody>
          {LORA_LAYERS.map((r) => (
            <tr key={r.layer}>
              <td><code>{r.layer}</code></td>
              <td>{r.baseShape}</td>
              <td>{selectedRank}</td>
              <td>{r.alpha.toFixed(1)}</td>
              <td>{Math.round((r.trainableParams * selectedRank) / r.rank)}</td>
              <td>{r.reductionRatio}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
};
