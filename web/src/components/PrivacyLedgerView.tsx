import React from "react";
import { fetchAuditLedger } from "../api";
import type { AuditLedgerResponseDto } from "../types";

export const PrivacyLedgerView: React.FC = () => {
  const [ledger, setLedger] = React.useState<AuditLedgerResponseDto | null>(null);
  const [err, setErr] = React.useState<string | null>(null);

  const load = React.useCallback(async () => {
    try {
      setErr(null);
      const res = await fetchAuditLedger();
      setLedger(res);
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
          <h3 style={{ margin: 0, fontSize: "15px" }}>Tamper-Evident Privacy Audit Ledger</h3>
          <div style={{ fontSize: "12px", color: "var(--muted)" }}>
            SHA-256 hash chain recording privacy toggles, hidden field blocks, and vault purges
          </div>
        </div>
        <button className="pp-btn" onClick={load}>
          Verify Chain
        </button>
      </div>

      {err && <div style={{ color: "var(--danger)", fontSize: "12px" }}>{err}</div>}

      {ledger && (
        <>
          <div style={{ display: "flex", gap: "8px", fontSize: "12px" }}>
            <span className="pp-pill">
              Entries: <strong>{ledger.entry_count}</strong>
            </span>
            <span
              className="pp-pill"
              style={{
                borderColor: ledger.chain_verified ? "var(--success)" : "var(--danger)",
                color: ledger.chain_verified ? "var(--success)" : "var(--danger)",
              }}
            >
              Chain Status: <strong>{ledger.chain_verified ? "VERIFIED" : "BROKEN"}</strong>
            </span>
          </div>

          <div
            style={{
              maxHeight: "190px",
              overflowY: "auto",
              display: "flex",
              flexDirection: "column",
              gap: "6px",
            }}
          >
            {ledger.entries.length === 0 ? (
              <div style={{ fontSize: "12px", color: "var(--muted)" }}>
                No privacy toggles or vault purges recorded in this session yet.
              </div>
            ) : (
              ledger.entries.map((entry) => (
                <div
                  key={entry.seq}
                  style={{
                    padding: "6px 8px",
                    borderRadius: "6px",
                    border: "1px solid var(--border)",
                    fontSize: "11px",
                    fontFamily: "var(--mono)",
                  }}
                >
                  <div>
                    seq #{entry.seq} | ts={entry.ts_sec} | {JSON.stringify(entry.action)}
                  </div>
                  <div style={{ color: "var(--muted)" }}>
                    prev={entry.prev_hash.slice(0, 14)}... &rarr; hash={entry.entry_hash.slice(0, 14)}...
                  </div>
                </div>
              ))
            )}
          </div>
        </>
      )}
    </div>
  );
};
