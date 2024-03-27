import React from "react";

interface ImeSandboxProps {
  onImeStart: (preedit: string) => void;
  onImeUpdate: (preedit: string) => void;
  onImeCommit: (committedText: string, delayedMs: number) => void;
  onImeCancel: () => void;
}

const PRESET_SEQUENCES: Array<{ label: string; preedit: string; committed: string; delay: number }> = [
  { label: "Japanese (nihon -> 日本語)", preedit: "にほん", committed: "日本語", delay: 320 },
  { label: "Korean Hangul (한글)", preedit: "ㅎㅏㄴㄱㅡㄹ", committed: "한글", delay: 210 },
  { label: "French Dead-Key (cafe' -> café)", preedit: "cafe\u0301", committed: "caf\u00e9", delay: 95 },
  { label: "ZWJ Emoji Cluster", preedit: "scientist", committed: "\u{1F469}\u{200D}\u{1F52C}", delay: 140 },
];

export const ImeSandbox: React.FC<ImeSandboxProps> = ({
  onImeStart,
  onImeUpdate,
  onImeCommit,
  onImeCancel,
}) => {
  const [preedit, setPreedit] = React.useState("にほん");
  const [committed, setCommitted] = React.useState("日本語");
  const [delayMs, setDelayMs] = React.useState(320);

  return (
    <div className="pp-card">
      <div className="pp-card-title">
        <span>IME &amp; Multilingual Composition Sandbox</span>
        <span className="pp-badge">delay: {delayMs} ms</span>
      </div>

      <div className="pp-controls-row">
        {PRESET_SEQUENCES.map((p) => (
          <button
            key={p.label}
            className="pp-btn"
            onClick={() => {
              setPreedit(p.preedit);
              setCommitted(p.committed);
              setDelayMs(p.delay);
            }}
          >
            {p.label}
          </button>
        ))}
      </div>

      <div className="pp-controls-row">
        <input
          className="pp-input pp-mono"
          value={preedit}
          onChange={(e) => setPreedit(e.target.value)}
          placeholder="Preedit string"
        />
        <input
          className="pp-input pp-mono"
          value={committed}
          onChange={(e) => setCommitted(e.target.value)}
          placeholder="Committed string"
        />
        <input
          className="pp-input pp-mono"
          type="number"
          value={delayMs}
          onChange={(e) => setDelayMs(Number(e.target.value) || 0)}
          style={{ width: "92px" }}
        />
      </div>

      <div className="pp-controls-row">
        <button className="pp-btn" onClick={() => onImeStart(preedit)}>
          1. Start Preedit
        </button>
        <button className="pp-btn" onClick={() => onImeUpdate(preedit)}>
          2. Update Clause
        </button>
        <button className="pp-btn pp-btn-primary" onClick={() => onImeCommit(committed, delayMs)}>
          3. Commit ({delayMs}ms)
        </button>
        <button className="pp-btn pp-btn-danger" onClick={onImeCancel}>
          Cancel Preedit
        </button>
      </div>
    </div>
  );
};
