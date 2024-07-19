import React from "react";
import { fetchCalibrationReport } from "../api";
import type { CalibrationReportDto } from "../types";

export const CalibrationReliabilityChart: React.FC = () => {
  const [report, setReport] = React.useState<CalibrationReportDto | null>(null);
  const [err, setErr] = React.useState<string | null>(null);

  const load = React.useCallback(async () => {
    try {
      setErr(null);
      const r = await fetchCalibrationReport();
      setReport(r);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    }
  }, []);

  React.useEffect(() => {
    void load();
  }, [load]);

  const width = 320;
  const height = 180;
  const pad = 28;
  const plotW = width - pad * 2;
  const plotH = height - pad * 2;

  return (
    <div className="pp-card" style={{ display: "flex", flexDirection: "column", gap: "12px" }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <div>
          <h3 style={{ margin: 0, fontSize: "15px" }}>
            Temperature Calibration &amp; Reliability Curve
          </h3>
          <div style={{ fontSize: "12px", color: "var(--muted)" }}>
            Brier score and Expected Calibration Error across confidence bins
          </div>
        </div>
        <button className="pp-btn" onClick={load}>
          Reload
        </button>
      </div>

      {err && <div style={{ color: "var(--danger)", fontSize: "12px" }}>{err}</div>}

      {report && (
        <>
          <div style={{ display: "flex", gap: "8px", flexWrap: "wrap", fontSize: "12px" }}>
            <span className="pp-pill">
              Optimum T: <strong>{report.optimal_temperature.toFixed(3)}</strong>
            </span>
            <span className="pp-pill">
              ECE Before/After:{" "}
              <strong>
                {report.raw_ece.toFixed(3)} &rarr; {report.calibrated_ece.toFixed(3)}
              </strong>
            </span>
            <span className="pp-pill">
              Brier Before/After:{" "}
              <strong>
                {report.raw_brier.toFixed(3)} &rarr; {report.calibrated_brier.toFixed(3)}
              </strong>
            </span>
          </div>

          <svg
            viewBox={`0 0 ${width} ${height}`}
            style={{
              width: "100%",
              maxWidth: "420px",
              background: "rgba(15, 23, 42, 0.45)",
              borderRadius: "8px",
              border: "1px solid var(--border)",
            }}
          >
            <line
              x1={pad}
              y1={height - pad}
              x2={width - pad}
              y2={pad}
              stroke="#64748b"
              strokeDasharray="4 3"
              strokeWidth="1.2"
            />
            <rect
              x={pad}
              y={pad}
              width={plotW}
              height={plotH}
              fill="none"
              stroke="rgba(148,163,184,0.25)"
            />
            {report.bins.map((b, idx) => {
              const barW = plotW / Math.max(1, report.bins.length) - 4;
              const x = pad + idx * (plotW / Math.max(1, report.bins.length)) + 2;
              const accH = Math.max(2, b.empirical_accuracy * plotH);
              const y = height - pad - accH;
              return (
                <g key={b.bin_index}>
                  <rect
                    x={x}
                    y={y}
                    width={Math.max(4, barW)}
                    height={accH}
                    fill={b.count > 0 ? "#38bdf8" : "rgba(148,163,184,0.2)"}
                    opacity={0.85}
                    rx={2}
                  />
                  <circle
                    cx={pad + b.mean_confidence * plotW}
                    cy={height - pad - b.empirical_accuracy * plotH}
                    r={3.5}
                    fill="#34d399"
                  />
                </g>
              );
            })}
            <text x={pad} y={height - 8} fill="#94a3b8" fontSize="9">
              0.0 Confidence
            </text>
            <text x={width - pad - 48} y={height - 8} fill="#94a3b8" fontSize="9">
              1.0 Confidence
            </text>
          </svg>
        </>
      )}
    </div>
  );
};
