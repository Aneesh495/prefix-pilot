import React from "react";
import type { TelemetryDto } from "../types";

interface PagedKvMonitorProps {
  telemetry: TelemetryDto;
}

export const PagedKvMonitor: React.FC<PagedKvMonitorProps> = ({ telemetry }) => {
  const reused = telemetry.kv_reused_tokens;
  const recomputed = telemetry.kv_recomputed_tokens;
  const total = reused + recomputed;
  const reusePct = total > 0 ? (reused / total) * 100 : 0;

  return (
    <div className="pp-card" style={{ display: "flex", flexDirection: "column", gap: "10px" }}>
      <h3 style={{ margin: 0, fontSize: "15px" }}>Paged &amp; Int8 KV Cache Allocator</h3>
      <div style={{ fontSize: "12px", color: "var(--muted)" }}>
        16-token block CoW sharing plus symmetric per-token Int8 slab compression (~3.6x RAM saved)
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: "8px" }}>
        <div className="pp-stat">
          <span className="pp-stat-label">KV Reused</span>
          <strong>{reused} tok</strong>
        </div>
        <div className="pp-stat">
          <span className="pp-stat-label">KV Recomputed</span>
          <strong>{recomputed} tok</strong>
        </div>
        <div className="pp-stat">
          <span className="pp-stat-label">Prefix Hit Ratio</span>
          <strong>{reusePct.toFixed(1)}%</strong>
        </div>
        <div className="pp-stat">
          <span className="pp-stat-label">p95 Latency</span>
          <strong>{(telemetry.p95_latency_us / 1000).toFixed(2)} ms</strong>
        </div>
      </div>
    </div>
  );
};
