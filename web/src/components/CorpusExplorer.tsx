import React from "react";
import type { InputMode, LanguageTag } from "../types";

interface CorpusDocView {
  doc_id: string;
  author_id: string;
  license: string;
  split: string;
  mode: InputMode;
  language: LanguageTag;
  timestamp_epoch_sec: number;
  text: string;
}

interface CorpusManifestView {
  schema_version: string;
  frozen_split_policy: string;
  total_documents: number;
  documents_sha256: string;
  documents: CorpusDocView[];
}

export const CorpusExplorer: React.FC = () => {
  const [manifest, setManifest] = React.useState<CorpusManifestView | null>(null);
  const [splitFilter, setSplitFilter] = React.useState<string>("all");
  const [newText, setNewText] = React.useState("");
  const [ingestMsg, setIngestMsg] = React.useState<string | null>(null);

  const loadManifest = React.useCallback(async () => {
    const res = await fetch("/api/corpus/manifest");
    setManifest(await res.json());
  }, []);

  React.useEffect(() => {
    loadManifest().catch(() => {});
  }, [loadManifest]);

  const docs = (manifest?.documents ?? []).filter(
    (d) => splitFilter === "all" || d.split === splitFilter
  );

  const submitSafeCorpus = async () => {
    if (!newText.trim()) return;
    const res = await fetch("/api/corpus/ingest", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        doc_id: `local_${Date.now()}`,
        author_id: "local_user",
        license: "User-Supplied-Local",
        permission_cleared: true,
        mode: "prose",
        language: "en",
        text: newText,
      }),
    });
    const data = await res.json();
    if (res.ok) {
      setIngestMsg(
        `Ingested ${data.doc_id} (scrubbed_findings=${data.scrubbed_findings}, total_docs=${data.corpus_docs_total})`
      );
      setNewText("");
    } else {
      setIngestMsg(`Rejected: ${data.error}`);
    }
  };

  return (
    <div className="pp-card">
      <div className="pp-card-title">
        <span>Frozen Corpus Splits &amp; Safe Ingestion ({manifest?.total_documents ?? 0} docs)</span>
        <select
          className="pp-select"
          value={splitFilter}
          onChange={(e) => setSplitFilter(e.target.value)}
        >
          <option value="all">All Splits</option>
          <option value="train">Train Split</option>
          <option value="dev">Dev Split</option>
          <option value="test">Test Split (Held-out)</option>
        </select>
      </div>

      <div className="pp-controls-row">
        <input
          className="pp-input"
          style={{ flex: 1 }}
          placeholder="Ingest safe local text (emails and API keys are scrubbed automatically)..."
          value={newText}
          onChange={(e) => setNewText(e.target.value)}
        />
        <button className="pp-btn pp-btn-primary" onClick={submitSafeCorpus}>
          Scrub &amp; Ingest
        </button>
      </div>
      {ingestMsg && <div className="pp-badge ok">{ingestMsg}</div>}

      <div style={{ maxHeight: "260px", overflowY: "auto" }}>
        <table className="pp-table">
          <thead>
            <tr>
              <th>ID</th>
              <th>Split</th>
              <th>Author</th>
              <th>Mode/Lang</th>
              <th>Excerpt</th>
            </tr>
          </thead>
          <tbody>
            {docs.map((d) => (
              <tr key={d.doc_id}>
                <td className="pp-mono">{d.doc_id}</td>
                <td>
                  <span className="pp-badge">{d.split}</span>
                </td>
                <td className="pp-mono">{d.author_id}</td>
                <td className="pp-mono">
                  {d.mode}/{d.language}
                </td>
                <td style={{ color: "var(--muted)" }}>{d.text.slice(0, 68)}...</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
};
