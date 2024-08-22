import React from "react";

interface LayoutBench {
  name: string;
  keyOrder: string;
  homeRowKeys: string;
  avgFittsTransitionMs: number;
  sameHandStreakPct: number;
}

const LAYOUTS: LayoutBench[] = [
  {
    name: "QWERTY",
    keyOrder: "Q W E R T Y U I O P / A S D F G H J K L",
    homeRowKeys: "A S D F G H J K L",
    avgFittsTransitionMs: 118.4,
    sameHandStreakPct: 48.2,
  },
  {
    name: "Dvorak",
    keyOrder: "P Y F G C R L / A O E U I D H T N S",
    homeRowKeys: "A O E U I D H T N S",
    avgFittsTransitionMs: 101.7,
    sameHandStreakPct: 26.5,
  },
  {
    name: "Colemak",
    keyOrder: "Q W F P G J L U Y / A R S T D H N E I O",
    homeRowKeys: "A R S T D H N E I O",
    avgFittsTransitionMs: 104.2,
    sameHandStreakPct: 31.8,
  },
  {
    name: "AZERTY",
    keyOrder: "A Z E R T Y U I O P / Q S D F G H J K L M",
    homeRowKeys: "Q S D F G H J K L M",
    avgFittsTransitionMs: 121.0,
    sameHandStreakPct: 49.4,
  },
];

export const KeyboardLayoutCompare: React.FC = () => {
  const [selected, setSelected] = React.useState<string>("QWERTY");
  const cur = LAYOUTS.find((l) => l.name === selected) ?? LAYOUTS[0];

  return (
    <div className="pp-card" style={{ display: "flex", flexDirection: "column", gap: "10px" }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <div>
          <h3 style={{ margin: 0, fontSize: "15px" }}>Physical Layout &amp; Fitts Cost Model</h3>
          <div style={{ fontSize: "12px", color: "var(--muted)" }}>
            Anisotropic fat-finger substitution geometry and motor travel time across keyboard maps
          </div>
        </div>
        <select
          className="pp-select"
          value={selected}
          onChange={(e) => setSelected(e.target.value)}
        >
          {LAYOUTS.map((l) => (
            <option key={l.name} value={l.name}>
              {l.name}
            </option>
          ))}
        </select>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: "8px" }}>
        <div className="pp-stat">
          <span className="pp-stat-label">Active Map</span>
          <strong>{cur.name}</strong>
        </div>
        <div className="pp-stat">
          <span className="pp-stat-label">Fitts Travel (ms)</span>
          <strong>{cur.avgFittsTransitionMs.toFixed(1)}</strong>
        </div>
        <div className="pp-stat">
          <span className="pp-stat-label">Same-Hand Ratio</span>
          <strong>{cur.sameHandStreakPct.toFixed(1)}%</strong>
        </div>
      </div>

      <div
        style={{
          fontSize: "11px",
          fontFamily: "var(--mono)",
          color: "var(--muted)",
          padding: "8px",
          background: "rgba(15, 23, 42, 0.45)",
          borderRadius: "6px",
          border: "1px solid var(--border)",
        }}
      >
        <div>Keys: {cur.keyOrder}</div>
        <div>Home: {cur.homeRowKeys}</div>
      </div>
    </div>
  );
};
