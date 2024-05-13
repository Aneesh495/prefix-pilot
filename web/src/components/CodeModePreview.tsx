import React from "react";

interface CodeModePreviewProps {
  text: string;
  cursorGrapheme: number;
}

export const CodeModePreview: React.FC<CodeModePreviewProps> = ({ text, cursorGrapheme }) => {
  const left = text.slice(0, cursorGrapheme);
  const openParen = (left.match(/\(/g) ?? []).length - (left.match(/\)/g) ?? []).length;
  const openBrace = (left.match(/\{/g) ?? []).length - (left.match(/\}/g) ?? []).length;
  const openBracket = (left.match(/\[/g) ?? []).length - (left.match(/\]/g) ?? []).length;

  const lastLine = left.split("\n").pop() ?? "";
  const inComment = lastLine.trimStart().startsWith("//") || lastLine.trimStart().startsWith("#");
  const receiverMatch = lastLine.match(/([a-zA-Z_][a-zA-Z0-9_]*(?:\.|::)[a-zA-Z0-9_]*)$/);

  return (
    <div className="pp-card">
      <div className="pp-card-title">
        <span>Code Lexical Context Preview</span>
        <span className="pp-badge">{inComment ? "comment_line" : receiverMatch ? "member_access" : "identifier"}</span>
      </div>
      <div className="pp-stat-grid">
        <div className="pp-stat-box">
          <div className="pp-stat-label">Nesting Depth ( ) / {"{ }"} / [ ]</div>
          <div className="pp-stat-value">
            {openParen} / {openBrace} / {openBracket}
          </div>
        </div>
        <div className="pp-stat-box">
          <div className="pp-stat-label">Active Receiver Chain</div>
          <div className="pp-stat-value pp-mono" style={{ fontSize: "0.86rem" }}>
            {receiverMatch ? receiverMatch[1] : "(top-level)"}
          </div>
        </div>
      </div>
      <div style={{ fontSize: "0.78rem", color: "var(--muted)" }}>
        In Code mode, automatic inline replacement is disabled so valid identifiers are never
        autocorrected unexpectedly.
      </div>
    </div>
  );
};
