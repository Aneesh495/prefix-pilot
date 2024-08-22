import React from "react";
import { fetchAdversarialProbes } from "../api";
import type { AdversarialSuiteDto } from "../types";

export const AdversarialSafetyPanel: React.FC = () => {
  const [suite, setSuite] = React.useState<AdversarialSuiteDto | null>(null);
  const [busy, setBusy] = React.useState(false);
  const [err, setErr] = React.useState<string | null>(null);

  const runProbes = React.useCallback(async () => {
    setBusy(true);
    setErr(null);
    try {
      const res = await fetchAdversarialProbes();
      setSuite(res);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }, []);

  React.useEffect(() => {
    void runProbes();
  }, [runProbes]);

  return (
    <div className="pp-card" style={{ display: "flex", flexDirection: "column", gap: "10px" }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <div>
          <h3 style={{ margin: 0, fontSize: "15px" }}>Adversarial Unicode &amp; Privacy Probes</h3>
          <div style={{ fontSize: "12px", color: "var(--muted)" }}>
            Bidi trojan RLO guards, 4,000-mark zalgo stress, UTF-16 snapping, and cross-origin checks
          </div>
        </div>
        <button className="pp-btn" disabled={busy} onClick={runProbes}>
          {busy ? "Running..." : "Re-run Probes"}
        </button>
      </div>

      {err && <div style={{ color: "var(--danger)", fontSize: "12px" }}>{err}</div>}

      {suite && (
        <>
          <div style={{ display: "flex", gap: "8px", fontSize: "12px" }}>
            <span className="pp-pill">
              Schema: <strong>{suite.schema_version}</strong>
            </span>
            <span
              className="pp-pill"
              style={{
                borderColor: suite.all_passed ? "var(--success)" : "var(--danger)",
                color: suite.all_passed ? "var(--success)" : "var(--danger)",
              }}
            >
              Result: <strong>{suite.passed_probes}/{suite.total_probes} PASSED</strong>
            </span>
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: "6px" }}>
            {suite.probes.map((p) => (
              <div
                key={p.probe_id}
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  padding: "6px 8px",
                  borderRadius: "6px",
                  border: "1px solid var(--border)",
                  fontSize: "12px",
                }}
              >
                <div>
                  <strong>{p.probe_id}</strong> [{p.category}] &mdash; {p.description}
                  <div style={{ fontSize: "11px", color: "var(--muted)" }}>{p.details}</div>
                </div>
                <span
                  className="pp-tag"
                  style={{ color: p.passed ? "var(--success)" : "var(--danger)" }}
                >
                  {p.passed ? "PASS" : "FAIL"} ({p.elapsed_us}us)
                </span>
              </div>
            ))}
          </div>
        </>
      )}
    </div>
  );
};
