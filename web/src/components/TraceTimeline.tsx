import React from "react";
import type { EditorSnapshotDto } from "../types";

export interface TraceEventView {
  seq: number;
  timestamp_ms: number;
  payload: {
    kind: string;
    [key: string]: unknown;
  };
  observed_text_sha256: string | null;
  observed_cursor_grapheme: number | null;
}

export interface TraceSessionView {
  schema_version: string;
  session_id: string;
  source_kind: string;
  events: TraceEventView[];
}

export const TraceTimeline: React.FC<{ snapshot: EditorSnapshotDto }> = ({ snapshot }) => {
  const [trace, setTrace] = React.useState<TraceSessionView | null>(null);
  const [selectedSeq, setSelectedSeq] = React.useState<number | null>(null);
  const [filterKind, setFilterKind] = React.useState<string>("all");

  const loadTrace = React.useCallback(async () => {
    const res = await fetch("/api/trace");
    const data = (await res.json()) as TraceSessionView;
    setTrace(data);
    if (data.events.length > 0) {
      setSelectedSeq(data.events[data.events.length - 1].seq);
    }
  }, []);

  React.useEffect(() => {
    loadTrace().catch(() => {});
  }, [snapshot.version_id, snapshot.generation_id, loadTrace]);

  const events = trace?.events ?? [];
  const filtered =
    filterKind === "all"
      ? events
      : events.filter((e) => e.payload.kind === filterKind);
  const selected = events.find((e) => e.seq === selectedSeq) ?? filtered[filtered.length - 1] ?? null;

  return (
    <div className="pp-card">
      <div className="pp-card-title">
        <span>Replayable Trace Timeline ({events.length} events)</span>
        <div className="pp-controls-row">
          <select
            className="pp-select"
            value={filterKind}
            onChange={(e) => setFilterKind(e.target.value)}
          >
            <option value="all">All Events</option>
            <option value="insert">Insert</option>
            <option value="cursor_jump">Cursor Jump</option>
            <option value="predict_shown">Predict Shown</option>
            <option value="predict_cancelled">Cancelled</option>
            <option value="accept">Accept</option>
            <option value="reject">Reject</option>
            <option value="undo">Undo</option>
            <option value="ime_start">IME Start</option>
            <option value="ime_commit">IME Commit</option>
            <option value="vault_purge">Vault Purge</option>
            <option value="privacy_toggle">Privacy Toggle</option>
          </select>
          <button className="pp-btn" onClick={loadTrace}>
            Refresh
          </button>
        </div>
      </div>

      {filtered.length === 0 ? (
        <div style={{ fontSize: "0.84rem", color: "var(--muted)" }}>
          Type in the editor above to record replayable events with per-step SHA-256 checkpoints.
        </div>
      ) : (
        <div style={{ maxHeight: "220px", overflowY: "auto" }}>
          <table className="pp-table">
            <thead>
              <tr>
                <th>Seq</th>
                <th>Event</th>
                <th>Cursor</th>
                <th>Buffer SHA-256</th>
              </tr>
            </thead>
            <tbody>
              {filtered.map((ev) => (
                <tr
                  key={ev.seq}
                  onClick={() => setSelectedSeq(ev.seq)}
                  style={{
                    cursor: "pointer",
                    background:
                      selected?.seq === ev.seq ? "rgba(56, 189, 248, 0.12)" : "transparent",
                  }}
                >
                  <td className="pp-mono">{ev.seq}</td>
                  <td className="pp-mono">{ev.payload.kind}</td>
                  <td className="pp-mono">{ev.observed_cursor_grapheme ?? "-"}</td>
                  <td className="pp-mono">
                    {ev.observed_text_sha256 ? `${ev.observed_text_sha256.slice(0, 14)}...` : "-"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {selected && (
        <pre
          className="pp-stat-box pp-mono"
          style={{ margin: 0, fontSize: "0.75rem", overflowX: "auto" }}
        >
          {JSON.stringify(selected, null, 2)}
        </pre>
      )}
    </div>
  );
};
