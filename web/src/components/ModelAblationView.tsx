import React from "react";

interface ComparisonRow {
  model_family: string;
  mean_test_mrr: number;
  precision_at_1: number;
  mean_inference_us: number;
  seed_count: number;
}

interface AblationView {
  comparison_table: ComparisonRow[];
  quantization_compression_ratio: number;
  quantization_cosine_similarity: number;
  calibrated_ece: number;
  tokenizer_audit: {
    vocab_size: number;
    learned_merges: number;
    roundtrip_lossless_verified: boolean;
  };
}

export const ModelAblationView: React.FC = () => {
  const [data, setData] = React.useState<AblationView | null>(null);
  const [loading, setLoading] = React.useState(false);

  const runAblation = async () => {
    setLoading(true);
    try {
      const res = await fetch("/api/models/ablation");
      setData(await res.json());
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="pp-card">
      <div className="pp-card-title">
        <span>5-Way Architecture Ablation &amp; Quantization Audit</span>
        <button className="pp-btn pp-btn-primary" onClick={runAblation} disabled={loading}>
          {loading ? "Training & Comparing..." : "Run 3-Seed Ablation"}
        </button>
      </div>

      {data && (
        <>
          <div className="pp-controls-row">
            <span className="pp-badge ok">
              Int8 Compression: {data.quantization_compression_ratio.toFixed(2)}x (cos=
              {data.quantization_cosine_similarity.toFixed(4)})
            </span>
            <span className="pp-badge">Calibrated ECE: {data.calibrated_ece.toFixed(4)}</span>
            <span className="pp-badge">
              BPE Merges: {data.tokenizer_audit.learned_merges} (lossless=
              {String(data.tokenizer_audit.roundtrip_lossless_verified)})
            </span>
          </div>

          <table className="pp-table">
            <thead>
              <tr>
                <th>Model Family</th>
                <th>Seeds</th>
                <th>Test MRR</th>
                <th>Precision@1</th>
                <th>Latency</th>
              </tr>
            </thead>
            <tbody>
              {data.comparison_table.map((row) => (
                <tr key={row.model_family}>
                  <td>{row.model_family}</td>
                  <td className="pp-mono">{row.seed_count}</td>
                  <td className="pp-mono">{row.mean_test_mrr.toFixed(3)}</td>
                  <td className="pp-mono">{row.precision_at_1.toFixed(3)}</td>
                  <td className="pp-mono">{row.mean_inference_us.toFixed(0)} us</td>
                </tr>
              ))}
            </tbody>
          </table>
        </>
      )}
    </div>
  );
};
