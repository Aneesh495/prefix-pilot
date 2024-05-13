import React from "react";

export const HelpShortcutsModal: React.FC<{ open: boolean; onClose: () => void }> = ({
  open,
  onClose,
}) => {
  if (!open) return null;
  const shortcuts: Array<[string, string]> = [
    ["Tab", "Accept top ranked completion candidate"],
    ["Ctrl+Right / Alt+Right", "Partial multi-token accept (+1 word)"],
    ["Esc", "Dismiss and record explicit candidate rejection"],
    ["Ctrl+Z / Cmd+Z", "Undo last edit and revoke completion keystroke credit"],
    ["Ctrl+Shift+Z / Cmd+Shift+Z", "Redo reverted edit delta"],
    ["Private Mode / Password", "Hard-suppress predictions and block all vault learning"],
  ];

  return (
    <div
      style={{
        position: "fixed",
        inset: 0,
        background: "rgba(5, 8, 13, 0.78)",
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        zIndex: 50,
      }}
    >
      <div className="pp-card" style={{ width: "min(560px, 92vw)" }}>
        <div className="pp-card-title">
          <span>Keyboard &amp; Privacy Controls</span>
          <button className="pp-btn" onClick={onClose}>
            Close
          </button>
        </div>
        <table className="pp-table">
          <thead>
            <tr>
              <th>Shortcut / Control</th>
              <th>Behavior</th>
            </tr>
          </thead>
          <tbody>
            {shortcuts.map(([k, desc]) => (
              <tr key={k}>
                <td className="pp-mono">{k}</td>
                <td>{desc}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
};
