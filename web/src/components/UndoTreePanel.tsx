import React from "react";
import { checkoutUndoNode, fetchUndoTree } from "../api";
import type { EditorSnapshotDto, UndoTreeDto } from "../types";

interface UndoTreePanelProps {
  onSnapshotRestored: (snap: EditorSnapshotDto) => void;
}

export const UndoTreePanel: React.FC<UndoTreePanelProps> = ({ onSnapshotRestored }) => {
  const [tree, setTree] = React.useState<UndoTreeDto | null>(null);
  const [busy, setBusy] = React.useState(false);
  const [err, setErr] = React.useState<string | null>(null);

  const load = React.useCallback(async () => {
    setBusy(true);
    setErr(null);
    try {
      const res = await fetchUndoTree();
      setTree(res);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }, []);

  React.useEffect(() => {
    void load();
  }, [load]);

  const handleCheckout = async (nodeId: number) => {
    setBusy(true);
    setErr(null);
    try {
      const res = await checkoutUndoNode(nodeId);
      onSnapshotRestored(res.snapshot);
      await load();
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="pp-card" style={{ display: "flex", flexDirection: "column", gap: "12px" }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <div>
          <h3 style={{ margin: 0, fontSize: "15px" }}>Branching Undo DAG</h3>
          <div style={{ fontSize: "12px", color: "var(--muted)" }}>
            Alternate accepted continuations remain recoverable without losing history
          </div>
        </div>
        <button className="pp-btn" disabled={busy} onClick={load}>
          Refresh DAG
        </button>
      </div>

      {err && <div style={{ color: "var(--danger)", fontSize: "12px" }}>{err}</div>}

      {tree && (
        <>
          <div style={{ display: "flex", gap: "12px", flexWrap: "wrap", fontSize: "12px" }}>
            <span className="pp-pill">
              Active Node: <strong>#{tree.current_node_id}</strong>
            </span>
            <span className="pp-pill">
              Branch Credit: <strong>{tree.active_branch_credited_savings}g</strong>
            </span>
            <span className="pp-pill">
              Fork Points: <strong>{tree.fork_node_ids.length}</strong>
            </span>
            <span className="pp-pill">
              Total Nodes: <strong>{tree.nodes.length}</strong>
            </span>
          </div>

          <div
            style={{
              maxHeight: "230px",
              overflowY: "auto",
              border: "1px solid var(--border)",
              borderRadius: "8px",
              padding: "8px",
              display: "flex",
              flexDirection: "column",
              gap: "6px",
            }}
          >
            {tree.nodes.map((node) => {
              const isCurrent = node.node_id === tree.current_node_id;
              const isFork = tree.fork_node_ids.includes(node.node_id);
              return (
                <div
                  key={node.node_id}
                  style={{
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                    gap: "8px",
                    padding: "6px 8px",
                    borderRadius: "6px",
                    background: isCurrent ? "rgba(56, 189, 248, 0.14)" : "rgba(15, 23, 42, 0.45)",
                    border: isCurrent
                      ? "1px solid var(--accent)"
                      : "1px solid rgba(148, 163, 184, 0.18)",
                  }}
                >
                  <div style={{ fontSize: "12px", minWidth: 0 }}>
                    <div style={{ display: "flex", gap: "6px", alignItems: "center" }}>
                      <strong>#{node.node_id}</strong>
                      <span className="pp-tag">{node.action}</span>
                      {isFork && <span className="pp-tag">fork</span>}
                      {node.credited_savings > 0 && (
                        <span style={{ color: "var(--success)" }}>+{node.credited_savings}g</span>
                      )}
                    </div>
                    <div
                      style={{
                        color: "var(--muted)",
                        fontFamily: "var(--mono)",
                        whiteSpace: "nowrap",
                        overflow: "hidden",
                        textOverflow: "ellipsis",
                        maxWidth: "360px",
                      }}
                    >
                      v{node.version_id} | {node.label} | &quot;{node.text.slice(-32)}&quot;
                    </div>
                  </div>
                  <button
                    className="pp-btn"
                    disabled={busy || isCurrent}
                    onClick={() => void handleCheckout(node.node_id)}
                  >
                    {isCurrent ? "Active" : "Checkout"}
                  </button>
                </div>
              );
            })}
          </div>
        </>
      )}
    </div>
  );
};
