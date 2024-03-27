import React from "react";

type LayoutId = "qwerty" | "dvorak" | "colemak" | "azerty";

const LAYOUT_ROWS: Record<LayoutId, string[]> = {
  qwerty: ["1234567890-=", "qwertyuiop[]", "asdfghjkl;'", "zxcvbnm,./"],
  dvorak: ["1234567890[]", "',.pyfgcrl/=", "aoeuidhtns-", ";qjkxbmwvz"],
  colemak: ["1234567890-=", "qwfpgjluy;[]", "arstdhneio'", "zxcvbkm,./"],
  azerty: ["1234567890)-", "azertyuiop^$", "qsdfghjklm*", "wxcvbn,;:="],
};

function keyCoord(layout: LayoutId, ch: string): [number, number] | null {
  const rows = LAYOUT_ROWS[layout];
  const offsets = [0, 0.5, 0.75, 1.25];
  for (let r = 0; r < rows.length; r++) {
    const idx = rows[r].indexOf(ch);
    if (idx !== -1) {
      return [r, offsets[r] + idx];
    }
  }
  return null;
}

export const KeyboardHeatmap: React.FC = () => {
  const [layout, setLayout] = React.useState<LayoutId>("qwerty");
  const [anchorKey, setAnchorKey] = React.useState<string>("e");

  const anchorPos = keyCoord(layout, anchorKey);

  return (
    <div className="pp-card">
      <div className="pp-card-title">
        <span>Spatial Keyboard Proximity Heatmap</span>
        <div className="pp-controls-row">
          <select
            className="pp-select"
            value={layout}
            onChange={(e) => setLayout(e.target.value as LayoutId)}
          >
            <option value="qwerty">QWERTY</option>
            <option value="dvorak">Dvorak</option>
            <option value="colemak">Colemak</option>
            <option value="azerty">AZERTY</option>
          </select>
          <span className="pp-badge">anchor: {anchorKey}</span>
        </div>
      </div>

      <div style={{ display: "flex", flexDirection: "column", gap: "6px" }}>
        {LAYOUT_ROWS[layout].map((row, rIdx) => (
          <div
            key={rIdx}
            style={{ display: "flex", gap: "5px", marginLeft: `${rIdx * 12}px`, flexWrap: "wrap" }}
          >
            {row.split("").map((k) => {
              const p = keyCoord(layout, k);
              let dist = 3.5;
              if (anchorPos && p) {
                dist = Math.hypot(anchorPos[0] - p[0], anchorPos[1] - p[1]);
              }
              const heat = k === anchorKey ? 1.0 : Math.max(0.08, 1 - dist / 4.0);
              const bg =
                k === anchorKey
                  ? "rgba(56, 189, 248, 0.45)"
                  : dist <= 1.25
                  ? `rgba(251, 191, 36, ${heat * 0.45})`
                  : `rgba(148, 163, 184, ${heat * 0.16})`;
              return (
                <button
                  key={`${rIdx}-${k}`}
                  className="pp-btn pp-mono"
                  onClick={() => setAnchorKey(k)}
                  title={`Key '${k}' distance from '${anchorKey}': ${dist.toFixed(2)}`}
                  style={{
                    minWidth: "30px",
                    padding: "5px 7px",
                    background: bg,
                    borderColor: k === anchorKey ? "var(--accent)" : "var(--border)",
                  }}
                >
                  {k}
                </button>
              );
            })}
          </div>
        ))}
      </div>
      <div style={{ fontSize: "0.76rem", color: "var(--muted)" }}>
        Click any key to inspect spatial substitution weights used by FuzzyErrorModel (adjacent keys
        under 1.2u receive lower penalty than distant keys).
      </div>
    </div>
  );
};
