import React from "react";
import type { VaultEntry } from "../types";

interface VaultPanelProps {
  originScope: string;
  entries: VaultEntry[];
  totalEntries: number;
  scopeCount: number;
  onRefresh: () => void;
  onPurgeTerm: (term: string) => void;
  onPurgeScope: () => void;
  onAgeVault: () => void;
}

export const VaultPanel: React.FC<VaultPanelProps> = ({
  originScope,
  entries,
  totalEntries,
  scopeCount,
  onRefresh,
  onPurgeTerm,
  onPurgeScope,
  onAgeVault,
}) => {
  return (
    <div className="pp-card">
      <div className="pp-card-title">
        <span>Scoped Personal Vault ({originScope})</span>
        <span className="pp-badge">
          {totalEntries} entries / {scopeCount} scopes
        </span>
      </div>

      <div className="pp-controls-row">
        <button className="pp-btn" onClick={onRefresh}>
          Refresh Vault
        </button>
        <button className="pp-btn" onClick={onAgeVault}>
          Age (+168h)
        </button>
        <button className="pp-btn pp-btn-danger" onClick={onPurgeScope}>
          Purge Current Scope
        </button>
      </div>

      {entries.length === 0 ? (
        <div style={{ fontSize: "0.84rem", color: "var(--muted)" }}>
          No personal entries stored in scope <code>{originScope}</code>.
        </div>
      ) : (
        <table className="pp-table">
          <thead>
            <tr>
              <th>Term</th>
              <th>Freq</th>
              <th>Weight</th>
              <th>Action</th>
            </tr>
          </thead>
          <tbody>
            {entries.slice(0, 12).map((e) => (
              <tr key={`${e.origin_scope}:${e.folded}`}>
                <td className="pp-mono">{e.term}</td>
                <td>{e.frequency}</td>
                <td>{e.decayed_weight.toFixed(2)}</td>
                <td>
                  <button
                    className="pp-btn pp-btn-danger"
                    style={{ padding: "2px 7px", fontSize: "0.75rem" }}
                    onClick={() => onPurgeTerm(e.term)}
                  >
                    Purge
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  );
};
