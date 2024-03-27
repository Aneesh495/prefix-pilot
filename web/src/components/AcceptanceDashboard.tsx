import React from "react";

interface WorkloadReportView {
  total_cases: number;
  passed_cases: number;
  all_passed: boolean;
  results: Array<{
    case_id: string;
    category: string;
    input_sequence: string;
    mode: string;
    language: string;
    top_prediction: string | null;
    budget_status: string;
    passed: boolean;
    detail: string;
  }>;
}

interface HeapAuditView {
  total_estimated_bytes: number;
  budget_ceiling_bytes: number;
  within_total_budget: boolean;
  int8_weight_savings_ratio: number;
  subsystems: Array<{
    subsystem: string;
    allocated_bytes: number;
    budget_limit_bytes: number;
    within_budget: boolean;
  }>;
}

export const AcceptanceDashboard: React.FC = () => {
  const [workloads, setWorkloads] = React.useState<WorkloadReportView | null>(null);
  const [heap, setHeap] = React.useState<HeapAuditView | null>(null);
  const [desktopOk, setDesktopOk] = React.useState<boolean | null>(null);

  const runDiagnostics = async () => {
    const [wRes, hRes, dRes] = await Promise.all([
      fetch("/api/workloads").then((r) => r.json()),
      fetch("/api/heap").then((r) => r.json()),
      fetch("/api/desktop/conformance").then((r) => r.json()),
    ]);
    setWorkloads(wRes);
    setHeap(hRes);
    setDesktopOk(Boolean(dRes.all_passed));
  };

  return (
    <div className="pp-card">
      <div className="pp-card-title">
        <span>Workloads, Memory Audit &amp; Desktop Bridge Diagnostics</span>
        <button className="pp-btn pp-btn-primary" onClick={runDiagnostics}>
          Run Live Diagnostics
        </button>
      </div>

      {desktopOk !== null && (
        <div className="pp-controls-row">
          <span className={`pp-badge ${desktopOk ? "ok" : "danger"}`}>
            Desktop Bridge pp.desktop.v1: {desktopOk ? "PASS" : "FAIL"}
          </span>
          {workloads && (
            <span className={`pp-badge ${workloads.all_passed ? "ok" : "danger"}`}>
              Workloads: {workloads.passed_cases}/{workloads.total_cases}
            </span>
          )}
          {heap && (
            <span className={`pp-badge ${heap.within_total_budget ? "ok" : "danger"}`}>
              Heap: {(heap.total_estimated_bytes / 1024).toFixed(1)} KB (int8{" "}
              {heap.int8_weight_savings_ratio.toFixed(2)}x)
            </span>
          )}
        </div>
      )}

      {workloads && (
        <table className="pp-table">
          <thead>
            <tr>
              <th>Case</th>
              <th>Category</th>
              <th>Top Prediction</th>
              <th>Status</th>
            </tr>
          </thead>
          <tbody>
            {workloads.results.map((r) => (
              <tr key={r.case_id}>
                <td className="pp-mono">{r.case_id}</td>
                <td>{r.category}</td>
                <td className="pp-mono">{r.top_prediction ?? "-"}</td>
                <td>
                  <span className={`pp-badge ${r.passed ? "ok" : "danger"}`}>
                    {r.passed ? "PASS" : "FAIL"}
                  </span>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}

      {heap && (
        <table className="pp-table">
          <thead>
            <tr>
              <th>Subsystem</th>
              <th>Allocated</th>
              <th>Budget</th>
            </tr>
          </thead>
          <tbody>
            {heap.subsystems.map((s) => (
              <tr key={s.subsystem}>
                <td className="pp-mono">{s.subsystem}</td>
                <td className="pp-mono">{(s.allocated_bytes / 1024).toFixed(1)} KB</td>
                <td className="pp-mono">{(s.budget_limit_bytes / (1024 * 1024)).toFixed(1)} MB</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  );
};
