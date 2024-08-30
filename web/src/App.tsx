import React from "react";
import {
  acceptCandidate,
  fetchState,
  fetchVault,
  purgeVault,
  rejectBatch,
  resetSession,
  runPortfolioDemo,
  sendEdit,
  updateModeAndPrivacy,
  verifyCurrentTrace,
} from "./api";
import { AcceptanceDashboard } from "./components/AcceptanceDashboard";
import { AdversarialSafetyPanel } from "./components/AdversarialSafetyPanel";
import { AttentionProbeView } from "./components/AttentionProbeView";
import { CalibrationReliabilityChart } from "./components/CalibrationReliabilityChart";
import { CandidateExplanationDrawer } from "./components/CandidateExplanationDrawer";
import { CandidateInspector } from "./components/CandidateInspector";
import { CodeModePreview } from "./components/CodeModePreview";
import { CorpusExplorer } from "./components/CorpusExplorer";
import { DesktopBridgePanel } from "./components/DesktopBridgePanel";
import { EditorCanvas } from "./components/EditorCanvas";
import { HelpShortcutsModal } from "./components/HelpShortcutsModal";
import { ImeSandbox } from "./components/ImeSandbox";
import { KeyboardHeatmap } from "./components/KeyboardHeatmap";
import { KeyboardLayoutCompare } from "./components/KeyboardLayoutCompare";
import { LoraAdapterPanel } from "./components/LoraAdapterPanel";
import { ModelAblationView } from "./components/ModelAblationView";
import { MotorSavingsPanel } from "./components/MotorSavingsPanel";
import { PagedKvMonitor } from "./components/PagedKvMonitor";
import { PrivacyLedgerView } from "./components/PrivacyLedgerView";
import { ReplayPanel } from "./components/ReplayPanel";
import { SpeculativeBenchView } from "./components/SpeculativeBenchView";
import { TelemetryPanel } from "./components/TelemetryPanel";
import { TraceTimeline } from "./components/TraceTimeline";
import { UndoTreePanel } from "./components/UndoTreePanel";
import { VaultExportPanel } from "./components/VaultExportPanel";
import { VaultPanel } from "./components/VaultPanel";
import { useMonotonicRequestEpoch } from "./hooks/useMonotonicRequestEpoch";
import type {
  EditorSnapshotDto,
  InputMode,
  LanguageTag,
  ReplayVerificationOutcome,
  VaultEntry,
} from "./types";

type ActiveTab = "studio" | "trace" | "keyboard_ime" | "corpus_ablation" | "diagnostics";

export const App: React.FC = () => {
  const [tab, setTab] = React.useState<ActiveTab>("studio");
  const [helpOpen, setHelpOpen] = React.useState(false);
  const { nextEpoch, isCurrent } = useMonotonicRequestEpoch();
  const [snapshot, setSnapshot] = React.useState<EditorSnapshotDto | null>(null);
  const [vaultEntries, setVaultEntries] = React.useState<VaultEntry[]>([]);
  const [vaultTotals, setVaultTotals] = React.useState({ total: 0, scopes: 0 });
  const [verification, setVerification] = React.useState<ReplayVerificationOutcome | null>(null);
  const [demoSummary, setDemoSummary] = React.useState<{
    session_id: string;
    final_text: string;
    replay_valid: boolean;
    purged_term_removed: boolean;
    unrelated_term_preserved: boolean;
    credited_graphemes_saved: number;
  } | null>(null);
  const [errorMsg, setErrorMsg] = React.useState<string | null>(null);

  const refreshVault = React.useCallback(async () => {
    const v = await fetchVault();
    setVaultEntries(v.entries);
    setVaultTotals({ total: v.total_entries, scopes: v.scope_count });
  }, []);

  React.useEffect(() => {
    fetchState()
      .then((s) => {
        setSnapshot(s);
        return refreshVault();
      })
      .catch((e) => setErrorMsg(String(e)));
  }, [refreshVault]);

  const applyAndUpdate = async (fn: () => Promise<EditorSnapshotDto>) => {
    const epoch = nextEpoch();
    try {
      setErrorMsg(null);
      const next = await fn();
      if (!isCurrent(epoch)) return;
      setSnapshot(next);
      await refreshVault();
    } catch (e) {
      if (isCurrent(epoch)) {
        setErrorMsg(e instanceof Error ? e.message : String(e));
      }
    }
  };

  if (!snapshot) {
    return (
      <div className="pp-shell">
        <div className="pp-card">Connecting to local Prefix Pilot engine... {errorMsg}</div>
      </div>
    );
  }

  return (
    <div className="pp-shell">
      <header className="pp-header">
        <div className="pp-brand">
          <h1>Prefix Pilot</h1>
          <p>Local edit-aware autocomplete, Unicode/IME safety, and replayable credit verification</p>
        </div>

        <div className="pp-controls-row">
          <button
            className={`pp-btn ${tab === "studio" ? "pp-btn-primary" : ""}`}
            onClick={() => setTab("studio")}
          >
            Editor Studio
          </button>
          <button
            className={`pp-btn ${tab === "trace" ? "pp-btn-primary" : ""}`}
            onClick={() => setTab("trace")}
          >
            Trace &amp; Features
          </button>
          <button
            className={`pp-btn ${tab === "keyboard_ime" ? "pp-btn-primary" : ""}`}
            onClick={() => setTab("keyboard_ime")}
          >
            Keyboard &amp; IME
          </button>
          <button
            className={`pp-btn ${tab === "corpus_ablation" ? "pp-btn-primary" : ""}`}
            onClick={() => setTab("corpus_ablation")}
          >
            Corpora &amp; Ablations
          </button>
          <button
            className={`pp-btn ${tab === "diagnostics" ? "pp-btn-primary" : ""}`}
            onClick={() => setTab("diagnostics")}
          >
            Workloads &amp; Heap
          </button>
        </div>

        <div className="pp-controls-row">
          <select
            className="pp-select"
            value={snapshot.context.mode}
            onChange={(e) =>
              applyAndUpdate(() =>
                updateModeAndPrivacy({
                  mode: e.target.value as InputMode,
                  language: snapshot.context.language,
                })
              )
            }
          >
            <option value="prose">Mode: Prose</option>
            <option value="code">Mode: Code</option>
            <option value="email_form">Mode: Email / Form</option>
            <option value="multilingual">Mode: Multilingual</option>
            <option value="technical">Mode: Technical</option>
          </select>

          <select
            className="pp-select"
            value={snapshot.context.language}
            onChange={(e) =>
              applyAndUpdate(() =>
                updateModeAndPrivacy({
                  mode: snapshot.context.mode,
                  language: e.target.value as LanguageTag,
                })
              )
            }
          >
            <option value="en">Lang: English (en)</option>
            <option value="fr">Lang: French (fr)</option>
            <option value="es">Lang: Spanish (es)</option>
            <option value="de">Lang: German (de)</option>
            <option value="ja">Lang: Japanese (ja)</option>
            <option value="ko">Lang: Korean (ko)</option>
            <option value="ar">Lang: Arabic (ar)</option>
          </select>

          <button
            className={`pp-btn ${snapshot.context.private_mode ? "pp-btn-danger" : ""}`}
            onClick={() =>
              applyAndUpdate(() =>
                updateModeAndPrivacy({
                  mode: snapshot.context.mode,
                  language: snapshot.context.language,
                  private_mode: !snapshot.context.private_mode,
                })
              )
            }
          >
            {snapshot.context.private_mode ? "Private Mode: ON" : "Private Mode: OFF"}
          </button>

          <button
            className={`pp-btn ${snapshot.context.is_password ? "pp-btn-danger" : ""}`}
            onClick={() =>
              applyAndUpdate(() =>
                updateModeAndPrivacy({
                  mode: snapshot.context.mode,
                  language: snapshot.context.language,
                  is_password: !snapshot.context.is_password,
                })
              )
            }
          >
            {snapshot.context.is_password ? "Password Field: ON" : "Password Field: OFF"}
          </button>

          <button className="pp-btn" onClick={() => setHelpOpen(true)}>
            Shortcuts
          </button>

          <button className="pp-btn" onClick={() => applyAndUpdate(resetSession)}>
            Reset Buffer
          </button>
        </div>
      </header>

      <HelpShortcutsModal open={helpOpen} onClose={() => setHelpOpen(false)} />

      {errorMsg && (
        <div className="pp-card" style={{ borderColor: "var(--danger)", color: "#fecaca" }}>
          {errorMsg}
        </div>
      )}

      {tab === "studio" && (
        <div className="pp-grid">
          <EditorCanvas
            snapshot={snapshot}
            onInsertText={(text) => applyAndUpdate(() => sendEdit({ kind: "insert", text }))}
            onDeleteLeft={() =>
              applyAndUpdate(() =>
                sendEdit({ kind: "delete", left_graphemes: 1, right_graphemes: 0 })
              )
            }
            onCursorJump={(target_grapheme) =>
              applyAndUpdate(() => sendEdit({ kind: "cursor_jump", target_grapheme }))
            }
            onImeStart={(preedit) =>
              applyAndUpdate(() => sendEdit({ kind: "ime_start", preedit }))
            }
            onImeUpdate={(preedit) =>
              applyAndUpdate(() => sendEdit({ kind: "ime_update", preedit }))
            }
            onImeCommit={(text, delayed_ms) =>
              applyAndUpdate(() => sendEdit({ kind: "ime_commit", text, delayed_ms }))
            }
            onImeCancel={() => applyAndUpdate(() => sendEdit({ kind: "ime_cancel" }))}
            onUndo={() => applyAndUpdate(() => sendEdit({ kind: "undo" }))}
            onRedo={() => applyAndUpdate(() => sendEdit({ kind: "redo" }))}
            onAccept={(batchId, candidateId, partialTokens) =>
              applyAndUpdate(() => acceptCandidate(batchId, candidateId, partialTokens))
            }
            onReject={(batchId) =>
              applyAndUpdate(() => rejectBatch(batchId, "user_dismissed"))
            }
          />

          <div style={{ display: "flex", flexDirection: "column", gap: "16px" }}>
            <TelemetryPanel snapshot={snapshot} />
            {snapshot.context.mode === "code" && (
              <CodeModePreview
                text={snapshot.text}
                cursorGrapheme={snapshot.cursor_grapheme}
              />
            )}
            <VaultPanel
              originScope={snapshot.context.origin_scope}
              entries={vaultEntries}
              totalEntries={vaultTotals.total}
              scopeCount={vaultTotals.scopes}
              onRefresh={refreshVault}
              onPurgeTerm={(term) =>
                applyAndUpdate(async () => {
                  const res = await purgeVault({
                    origin_scope: snapshot.context.origin_scope,
                    term,
                  });
                  return res.snapshot;
                })
              }
              onPurgeScope={() =>
                applyAndUpdate(async () => {
                  const res = await purgeVault({
                    origin_scope: snapshot.context.origin_scope,
                  });
                  return res.snapshot;
                })
              }
              onAgeVault={() =>
                applyAndUpdate(async () => {
                  const res = await purgeVault({ hours_elapsed: 168 });
                  return res.snapshot;
                })
              }
            />
            <ReplayPanel
              verification={verification}
              demoSummary={demoSummary}
              onVerifyLiveTrace={async () => {
                const res = await verifyCurrentTrace();
                setVerification(res);
              }}
              onRunPortfolioDemo={async () => {
                const d = await runPortfolioDemo();
                setDemoSummary({
                  session_id: d.session_id,
                  final_text: d.final_text,
                  replay_valid: d.replay_valid,
                  purged_term_removed: d.purged_term_removed,
                  unrelated_term_preserved: d.unrelated_term_preserved,
                  credited_graphemes_saved: d.credit_report.credited_graphemes_saved,
                });
              }}
            />
          </div>
        </div>
      )}

      {tab === "trace" && (
        <div className="pp-grid">
          <div style={{ display: "flex", flexDirection: "column", gap: "16px" }}>
            <TraceTimeline snapshot={snapshot} />
            <UndoTreePanel onSnapshotRestored={(snap) => setSnapshot(snap)} />
            <MotorSavingsPanel />
          </div>
          <div style={{ display: "flex", flexDirection: "column", gap: "16px" }}>
            <CandidateInspector candidates={snapshot.prediction?.candidates ?? []} />
            <CandidateExplanationDrawer />
            <SpeculativeBenchView />
            <AttentionProbeView />
          </div>
        </div>
      )}

      {tab === "keyboard_ime" && (
        <div className="pp-grid">
          <div style={{ display: "flex", flexDirection: "column", gap: "16px" }}>
            <KeyboardHeatmap />
            <KeyboardLayoutCompare />
          </div>
          <ImeSandbox
            onImeStart={(preedit) =>
              applyAndUpdate(() => sendEdit({ kind: "ime_start", preedit }))
            }
            onImeUpdate={(preedit) =>
              applyAndUpdate(() => sendEdit({ kind: "ime_update", preedit }))
            }
            onImeCommit={(text, delayed_ms) =>
              applyAndUpdate(() => sendEdit({ kind: "ime_commit", text, delayed_ms }))
            }
            onImeCancel={() => applyAndUpdate(() => sendEdit({ kind: "ime_cancel" }))}
          />
        </div>
      )}

      {tab === "corpus_ablation" && (
        <div className="pp-grid">
          <CorpusExplorer />
          <div style={{ display: "flex", flexDirection: "column", gap: "16px" }}>
            <ModelAblationView />
            <CalibrationReliabilityChart />
            <LoraAdapterPanel />
          </div>
        </div>
      )}

      {tab === "diagnostics" && (
        <div style={{ display: "flex", flexDirection: "column", gap: "16px" }}>
          <AcceptanceDashboard />
          <AdversarialSafetyPanel />
          <PagedKvMonitor telemetry={snapshot.telemetry} />
          <div className="pp-grid">
            <PrivacyLedgerView />
            <VaultExportPanel />
          </div>
          <DesktopBridgePanel />
        </div>
      )}
    </div>
  );
};
