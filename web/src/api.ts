import type {
  AdversarialSuiteDto,
  AuditLedgerResponseDto,
  BatchExplanationDto,
  CalibrationReportDto,
  EditorSnapshotDto,
  EncryptedVaultEnvelopeDto,
  InputMode,
  LanguageTag,
  PrefetchStatsResponseDto,
  ReplayVerificationOutcome,
  UndoTreeDto,
  VaultEntry,
} from "./types";

async function jsonPost<T>(url: string, body: unknown): Promise<T> {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.error || `HTTP ${res.status}`);
  }
  return data as T;
}

export async function fetchState(): Promise<EditorSnapshotDto> {
  const res = await fetch("/api/state");
  return res.json();
}

export async function resetSession(): Promise<EditorSnapshotDto> {
  return jsonPost<EditorSnapshotDto>("/api/reset", {});
}

export async function sendEdit(payload: Record<string, unknown>): Promise<EditorSnapshotDto> {
  return jsonPost<EditorSnapshotDto>("/api/edit", payload);
}

export async function acceptCandidate(
  batchId: string,
  candidateId: string,
  partialTokens?: number
): Promise<EditorSnapshotDto> {
  return jsonPost<EditorSnapshotDto>("/api/accept", {
    batch_id: batchId,
    candidate_id: candidateId,
    partial_tokens: partialTokens ?? null,
  });
}

export async function rejectBatch(batchId: string, reason: string): Promise<EditorSnapshotDto> {
  return jsonPost<EditorSnapshotDto>("/api/reject", { batch_id: batchId, reason });
}

export async function updateModeAndPrivacy(opts: {
  mode: InputMode;
  language: LanguageTag;
  origin_scope?: string;
  private_mode?: boolean;
  is_password?: boolean;
  is_hidden?: boolean;
  allow_personal_learning?: boolean;
}): Promise<EditorSnapshotDto> {
  return jsonPost<EditorSnapshotDto>("/api/mode", opts);
}

export async function fetchVault(): Promise<{
  origin_scope: string;
  total_entries: number;
  scope_count: number;
  entries: VaultEntry[];
}> {
  const res = await fetch("/api/vault");
  return res.json();
}

export async function purgeVault(opts: {
  origin_scope?: string;
  term?: string;
  purge_all?: boolean;
  hours_elapsed?: number;
}): Promise<{ snapshot: EditorSnapshotDto }> {
  return jsonPost("/api/vault/purge", opts);
}

export async function verifyCurrentTrace(): Promise<ReplayVerificationOutcome> {
  return jsonPost<ReplayVerificationOutcome>("/api/replay/verify", {});
}

export async function runPortfolioDemo(): Promise<{
  session_id: string;
  final_text: string;
  replay_valid: boolean;
  purged_term_removed: boolean;
  unrelated_term_preserved: boolean;
  credit_report: EditorSnapshotDto["credit_report"];
}> {
  return jsonPost("/api/demo/run", {});
}

export async function fetchUndoTree(): Promise<UndoTreeDto> {
  const res = await fetch("/api/undo-tree");
  return res.json();
}

export async function checkoutUndoNode(nodeId: number): Promise<{
  checked_out_node_id: number;
  snapshot: EditorSnapshotDto;
}> {
  return jsonPost("/api/undo-tree/checkout", { node_id: nodeId });
}

export async function fetchAuditLedger(): Promise<AuditLedgerResponseDto> {
  const res = await fetch("/api/audit-ledger");
  return res.json();
}

export async function fetchPrefetchStats(): Promise<PrefetchStatsResponseDto> {
  const res = await fetch("/api/prefetch/stats");
  return res.json();
}

export async function fetchCalibrationReport(): Promise<CalibrationReportDto> {
  const res = await fetch("/api/calibration/report");
  return res.json();
}

export async function exportVaultEncrypted(
  passphrase: string
): Promise<EncryptedVaultEnvelopeDto> {
  return jsonPost("/api/vault/export", { passphrase });
}

export async function fetchExplanation(): Promise<BatchExplanationDto> {
  const res = await fetch("/api/explain");
  return res.json();
}

export async function fetchAdversarialProbes(): Promise<AdversarialSuiteDto> {
  const res = await fetch("/api/adversarial");
  return res.json();
}
