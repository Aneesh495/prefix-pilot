export type InputMode = "prose" | "code" | "email_form" | "multilingual" | "technical";
export type LanguageTag = "en" | "es" | "fr" | "de" | "ja" | "ko" | "ar" | "mixed";

export type CandidateKind =
  | "next_grapheme"
  | "word_completion"
  | "phrase_completion"
  | "multi_token"
  | "autocorrect"
  | "spelling_hint";

export type CandidateSource =
  | "compact_trie"
  | "error_model"
  | "personal_vault"
  | "safe_corpus"
  | "ngram_baseline"
  | "char_subword_lm"
  | "listwise_reranker";

export type WaitBudgetStatus =
  | "completed_full_pipeline"
  | "degraded_neural_budget_cutoff"
  | "cache_hit"
  | "suppressed_private_or_hidden"
  | "suppressed_ime_composing"
  | "suppressed_selection_active"
  | "cancelled_superseded";

export interface ScoreBreakdown {
  trie_prior: number;
  vault_recency_score: number;
  corpus_bm25_score: number;
  lm_log_prob: number;
  ngram_log_prob: number;
  edit_distance_cost: number;
  keyboard_proximity_score: number;
  suffix_agreement_score: number;
  domain_match_score: number;
  reranker_logit: number;
}

export interface Candidate {
  candidate_id: string;
  kind: CandidateKind;
  primary_source: CandidateSource;
  replace_left_bytes: number;
  insert_text: string;
  display_text: string;
  confidence: number;
  net_grapheme_gain: number;
  breakdown: ScoreBreakdown;
}

export interface PredictionBatch {
  batch_id: string;
  version_id: number;
  generation_id: number;
  cursor_byte: number;
  cursor_grapheme: number;
  mode: InputMode;
  language: LanguageTag;
  boundary_tag: string;
  budget_status: WaitBudgetStatus;
  latency_us: number;
  kv_cache_reused_tokens: number;
  kv_cache_recomputed_tokens: number;
  candidates: Candidate[];
}

export interface FieldContext {
  origin_scope: string;
  field_id: string;
  is_password: boolean;
  is_hidden: boolean;
  autocomplete_off: boolean;
  private_mode: boolean;
  allow_personal_learning: boolean;
  mode: InputMode;
  language: LanguageTag;
}

export interface KeystrokeCreditReport {
  session_id: string;
  source_kind: string;
  is_simulated: boolean;
  total_events: number;
  manual_graphemes_typed: number;
  accepted_completions: number;
  undone_completions: number;
  rejected_batches: number;
  cancelled_batches: number;
  credited_graphemes_saved: number;
  final_document_graphemes: number;
  final_document_sha256: string;
  keystroke_savings_ratio: number;
}

export interface TelemetryDto {
  total_predictions: number;
  cache_hits: number;
  cancelled_predictions: number;
  suppressed_predictions: number;
  neural_budget_cutoffs: number;
  p50_latency_us: number;
  p95_latency_us: number;
  kv_reused_tokens: number;
  kv_recomputed_tokens: number;
  vault_entries: number;
  vault_scopes: number;
}

export interface EditorSnapshotDto {
  text: string;
  text_sha256: string;
  cursor_grapheme: number;
  cursor_byte: number;
  cursor_utf16: number;
  grapheme_len: number;
  selection_span: [number, number] | null;
  version_id: number;
  generation_id: number;
  ime_composing: boolean;
  ime_preedit: string | null;
  context: FieldContext;
  credit_report: KeystrokeCreditReport;
  telemetry: TelemetryDto;
  prediction: PredictionBatch | null;
}

export interface VaultEntry {
  term: string;
  folded: string;
  origin_scope: string;
  mode: InputMode;
  language: LanguageTag;
  frequency: number;
  decayed_weight: number;
  last_seen_ts_sec: number;
}

export interface ReplayVerificationOutcome {
  session_id: string;
  recomputed_report: KeystrokeCreditReport;
  events_replayed: number;
  hidden_edits_detected: number;
  misattributed_accepts_detected: number;
  private_leakages_detected: number;
  post_purge_residues_detected: number;
  valid: boolean;
  failure_reasons: string[];
}

export interface UndoNodeDto {
  node_id: number;
  parent_id: number | null;
  children: number[];
  sequence_no: number;
  timestamp_ms: number;
  text: string;
  cursor_grapheme: number;
  version_id: number;
  action: string;
  label: string;
  credited_savings: number;
}

export interface UndoTreeDto {
  current_node_id: number;
  active_branch_credited_savings: number;
  fork_node_ids: number[];
  mermaid: string;
  nodes: UndoNodeDto[];
}

export interface AuditLedgerEntryDto {
  seq: number;
  ts_sec: number;
  action: Record<string, unknown>;
  prev_hash: string;
  entry_hash: string;
}

export interface AuditLedgerResponseDto {
  entry_count: number;
  chain_verified: boolean;
  entries: AuditLedgerEntryDto[];
}

export interface PrefetchEntryDto {
  predicted_next_char: string;
  extended_prefix: string;
  cache_key_hash: string;
  source_confidence: number;
  timestamp_ms: number;
}

export interface RankingAuditRowDto {
  candidate_id: string;
  original_display: string;
  adapted_display: string;
  bloom_lexicon_member: boolean;
  speculative_accepted_tokens: number;
  mmr_diversity_penalty: number;
  regret_risk_penalty: number;
  final_rank_score: number;
}

export interface PrefetchStatsResponseDto {
  stats: {
    plans_generated: number;
    cache_slots_warmed: number;
    prefetch_hits: number;
    prefetch_misses: number;
    invalidated_on_jump: number;
  };
  hit_rate: number;
  recent_slots: PrefetchEntryDto[];
  bloom_bytes: number;
  bloom_estimated_fpr: number;
  last_ranking_audits: RankingAuditRowDto[];
}

export interface ReliabilityBinDto {
  bin_index: number;
  lower: number;
  upper: number;
  count: number;
  mean_confidence: number;
  empirical_accuracy: number;
}

export interface CalibrationReportDto {
  optimal_temperature: number;
  raw_brier: number;
  calibrated_brier: number;
  raw_ece: number;
  calibrated_ece: number;
  bins: ReliabilityBinDto[];
}

export interface EncryptedVaultEnvelopeDto {
  schema_version: string;
  exported_at_sec: number;
  salt_hex: string;
  plaintext_sha256: string;
  ciphertext_hex: string;
  mac_sha256: string;
}

export interface FeatureContributionDto {
  factor_name: string;
  raw_value: number;
  weighted_impact: number;
  share_pct: number;
}

export interface CandidateExplanationDto {
  candidate_id: string;
  rank: number;
  display_text: string;
  confidence: number;
  primary_source: string;
  dominant_reason: string;
  contributions: FeatureContributionDto[];
}

export interface PairwiseMarginDto {
  winner_text: string;
  runner_up_text: string;
  total_logit_margin: number;
  top_deciding_factor: string;
}

export interface BatchExplanationDto {
  batch_id: string;
  mode: string;
  budget_status: string;
  candidate_explanations: CandidateExplanationDto[];
  top_pair_comparison: PairwiseMarginDto | null;
}

export interface AdversarialProbeResultDto {
  probe_id: string;
  category: string;
  description: string;
  passed: boolean;
  elapsed_us: number;
  details: string;
}

export interface AdversarialSuiteDto {
  schema_version: string;
  total_probes: number;
  passed_probes: number;
  all_passed: boolean;
  probes: AdversarialProbeResultDto[];
}
