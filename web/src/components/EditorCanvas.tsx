import React from "react";
import type { Candidate, EditorSnapshotDto } from "../types";

interface EditorCanvasProps {
  snapshot: EditorSnapshotDto;
  onInsertText: (text: string) => void;
  onDeleteLeft: () => void;
  onCursorJump: (targetGrapheme: number) => void;
  onImeStart: (preedit: string) => void;
  onImeUpdate: (preedit: string) => void;
  onImeCommit: (text: string, delayedMs: number) => void;
  onImeCancel: () => void;
  onUndo: () => void;
  onRedo: () => void;
  onAccept: (batchId: string, candidateId: string, partialTokens?: number) => void;
  onReject: (batchId: string) => void;
}

export const EditorCanvas: React.FC<EditorCanvasProps> = ({
  snapshot,
  onInsertText,
  onDeleteLeft,
  onCursorJump,
  onImeStart,
  onImeUpdate,
  onImeCommit,
  onImeCancel,
  onUndo,
  onRedo,
  onAccept,
  onReject,
}) => {
  const [imeStartTs, setImeStartTs] = React.useState<number | null>(null);
  const [localImeInput, setLocalImeInput] = React.useState("");
  const textareaRef = React.useRef<HTMLTextAreaElement | null>(null);

  const batch = snapshot.prediction;
  const topCandidate: Candidate | undefined = batch?.candidates?.[0];

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "z") {
      e.preventDefault();
      if (e.shiftKey) {
        onRedo();
      } else {
        onUndo();
      }
      return;
    }
    if (e.key === "Tab" && batch && topCandidate) {
      e.preventDefault();
      onAccept(batch.batch_id, topCandidate.candidate_id);
      return;
    }
    if ((e.ctrlKey || e.altKey) && e.key === "ArrowRight" && batch && topCandidate) {
      e.preventDefault();
      onAccept(batch.batch_id, topCandidate.candidate_id, 1);
      return;
    }
    if (e.key === "Escape" && batch) {
      e.preventDefault();
      onReject(batch.batch_id);
      return;
    }
    if (e.key === "Backspace" && !snapshot.ime_composing) {
      e.preventDefault();
      onDeleteLeft();
      return;
    }
    if (e.key === "Enter" && !snapshot.ime_composing) {
      e.preventDefault();
      onInsertText("\n");
      return;
    }
    if (
      !e.ctrlKey &&
      !e.metaKey &&
      !e.altKey &&
      e.key.length === 1 &&
      !snapshot.ime_composing
    ) {
      e.preventDefault();
      onInsertText(e.key);
    }
  };

  const handleSelectOrClick = () => {
    const el = textareaRef.current;
    if (!el) return;
    // Approximate UTF-16 selection offset projected via backend grapheme index
    const pos = el.selectionStart ?? snapshot.grapheme_len;
    const clamped = Math.max(0, Math.min(pos, snapshot.grapheme_len));
    if (clamped !== snapshot.cursor_grapheme) {
      onCursorJump(clamped);
    }
  };

  return (
    <div className="pp-card">
      <div className="pp-card-title">
        <span>Incremental Grapheme &amp; IME Editor</span>
        <div className="pp-controls-row">
          <span className="pp-badge">v{snapshot.version_id}</span>
          <span className="pp-badge">gen {snapshot.generation_id}</span>
          <span className="pp-badge">
            g:{snapshot.cursor_grapheme}/{snapshot.grapheme_len} | u16:{snapshot.cursor_utf16} | b:
            {snapshot.cursor_byte}
          </span>
          {snapshot.context.is_password || snapshot.context.private_mode ? (
            <span className="pp-badge danger">SUPPRESSED (PRIVATE/HIDDEN)</span>
          ) : snapshot.ime_composing ? (
            <span className="pp-badge warn">IME PREEDIT ACTIVE</span>
          ) : (
            <span className="pp-badge ok">{batch?.boundary_tag ?? "ready"}</span>
          )}
        </div>
      </div>

      <div className="pp-editor-box">
        <textarea
          ref={textareaRef}
          className="pp-textarea"
          value={snapshot.text}
          readOnly
          onKeyDown={handleKeyDown}
          onClick={handleSelectOrClick}
          onCompositionStart={(e) => {
            setImeStartTs(Date.now());
            onImeStart(e.data || "");
          }}
          onCompositionUpdate={(e) => {
            onImeUpdate(e.data || "");
          }}
          onCompositionEnd={(e) => {
            const delay = imeStartTs ? Date.now() - imeStartTs : 0;
            setImeStartTs(null);
            onImeCommit(e.data || "", delay);
          }}
          placeholder="Click here and type. Use Tab to accept top completion, Ctrl+Right for 1-token partial accept, Esc to reject, Ctrl+Z to undo..."
        />

        <div className="pp-ghost-bar">
          <div>
            <span style={{ color: "var(--muted)" }}>Inline Ghost: </span>
            {topCandidate ? (
              <span className="pp-ghost-preview">
                {topCandidate.replace_left_bytes > 0
                  ? `[repair -> ${topCandidate.display_text}]`
                  : topCandidate.insert_text}
              </span>
            ) : (
              <span style={{ color: "var(--muted)" }}>
                {batch?.budget_status ?? "idle"}
              </span>
            )}
          </div>
          <div className="pp-controls-row">
            {batch && topCandidate && (
              <>
                <button
                  className="pp-btn pp-btn-primary"
                  onClick={() => onAccept(batch.batch_id, topCandidate.candidate_id)}
                >
                  Tab: Accept
                </button>
                <button
                  className="pp-btn"
                  onClick={() => onAccept(batch.batch_id, topCandidate.candidate_id, 1)}
                >
                  +1 Token
                </button>
                <button className="pp-btn" onClick={() => onReject(batch.batch_id)}>
                  Esc: Reject
                </button>
              </>
            )}
            <button className="pp-btn" onClick={onUndo}>
              Undo
            </button>
            <button className="pp-btn" onClick={onRedo}>
              Redo
            </button>
          </div>
        </div>

        <div className="pp-controls-row" style={{ justifyContent: "space-between" }}>
          <div className="pp-controls-row">
            <input
              className="pp-input pp-mono"
              placeholder="IME / Unicode test (e.g. 日本語, café)"
              value={localImeInput}
              onChange={(e) => setLocalImeInput(e.target.value)}
            />
            <button
              className="pp-btn"
              onClick={() => {
                if (localImeInput) onImeStart(localImeInput);
              }}
            >
              IME Start
            </button>
            <button
              className="pp-btn"
              onClick={() => {
                if (localImeInput) {
                  onImeCommit(localImeInput, 300);
                  setLocalImeInput("");
                }
              }}
            >
              IME Commit (300ms)
            </button>
            <button className="pp-btn" onClick={onImeCancel}>
              IME Cancel
            </button>
          </div>
          <div className="pp-controls-row">
            <button
              className="pp-btn"
              onClick={() => onCursorJump(Math.floor(snapshot.grapheme_len / 2))}
            >
              Jump Mid-Buffer
            </button>
            <button
              className="pp-btn"
              onClick={() => onCursorJump(snapshot.grapheme_len)}
            >
              Jump End
            </button>
          </div>
        </div>
      </div>

      <div className="pp-cand-list">
        {(batch?.candidates ?? []).map((cand, idx) => (
          <div key={cand.candidate_id} className={`pp-cand-row ${idx === 0 ? "top" : ""}`}>
            <span className="pp-badge">{idx + 1}</span>
            <div>
              <div className="pp-mono" style={{ fontWeight: 600 }}>
                {cand.display_text}
              </div>
              <div style={{ fontSize: "0.75rem", color: "var(--muted)" }}>
                {cand.kind} | {cand.primary_source} | rerank={cand.breakdown.reranker_logit.toFixed(2)}{" "}
                | lm={cand.breakdown.lm_log_prob.toFixed(2)} | trie={cand.breakdown.trie_prior.toFixed(2)}
              </div>
            </div>
            <div className="pp-conf-bar" title={`Confidence ${(cand.confidence * 100).toFixed(0)}%`}>
              <div
                className="pp-conf-fill"
                style={{ width: `${Math.round(cand.confidence * 100)}%` }}
              />
            </div>
            <button
              className="pp-btn"
              onClick={() => batch && onAccept(batch.batch_id, cand.candidate_id)}
            >
              Apply ({Math.round(cand.confidence * 100)}%)
            </button>
          </div>
        ))}
      </div>
    </div>
  );
};
