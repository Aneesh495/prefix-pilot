import React from "react";
import { exportVaultEncrypted } from "../api";
import type { EncryptedVaultEnvelopeDto } from "../types";

export const VaultExportPanel: React.FC = () => {
  const [passphrase, setPassphrase] = React.useState("local-backup-key-01");
  const [envelope, setEnvelope] = React.useState<EncryptedVaultEnvelopeDto | null>(null);
  const [err, setErr] = React.useState<string | null>(null);
  const [busy, setBusy] = React.useState(false);

  const handleSeal = async () => {
    setBusy(true);
    setErr(null);
    try {
      const env = await exportVaultEncrypted(passphrase);
      setEnvelope(env);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="pp-card" style={{ display: "flex", flexDirection: "column", gap: "10px" }}>
      <h3 style={{ margin: 0, fontSize: "15px" }}>Encrypted Vault Archive Export</h3>
      <div style={{ fontSize: "12px", color: "var(--muted)" }}>
        Seals origin-scoped personalization memory into an authenticated SHA-256 + XOR-stream JSON envelope
      </div>

      <div style={{ display: "flex", gap: "8px", alignItems: "center" }}>
        <input
          type="password"
          className="pp-input"
          value={passphrase}
          onChange={(e) => setPassphrase(e.target.value)}
          placeholder="Backup passphrase"
          style={{ flex: 1 }}
        />
        <button className="pp-btn pp-btn-primary" disabled={busy || !passphrase} onClick={handleSeal}>
          {busy ? "Sealing..." : "Seal Vault Envelope"}
        </button>
      </div>

      {err && <div style={{ color: "var(--danger)", fontSize: "12px" }}>{err}</div>}

      {envelope && (
        <div
          style={{
            background: "rgba(15, 23, 42, 0.5)",
            border: "1px solid var(--border)",
            borderRadius: "8px",
            padding: "10px",
            fontSize: "12px",
            fontFamily: "var(--mono)",
            display: "flex",
            flexDirection: "column",
            gap: "4px",
          }}
        >
          <div>schema: {envelope.schema_version}</div>
          <div>exported_at_sec: {envelope.exported_at_sec}</div>
          <div>plaintext_sha256: {envelope.plaintext_sha256.slice(0, 24)}...</div>
          <div>mac_sha256: {envelope.mac_sha256.slice(0, 24)}...</div>
          <div>ciphertext_len: {envelope.ciphertext_hex.length / 2} bytes</div>
        </div>
      )}
    </div>
  );
};
