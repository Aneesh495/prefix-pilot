use crate::cancel::CancellationRegistry;
use crate::completion_ranker_ext::{CompletionRankerExt, RankingAuditRow};
use crate::postprocess::{
    apply_case_policy, apply_suffix_agreement, calibrate_confidences, deduplicate_candidates,
    slice_partial_tokens,
};
use crate::predictive_prefetch::PredictivePrefetcher;
use crate::undo_tree::{UndoActionKind, UndoTree};
use pp_neural::{
    build_feature_matrix, decode_continuations, FluencyTransformer, HybridTokenizer,
    IncrementalKvCache, ListwiseReranker, RERANKER_FEATURE_DIM,
};
use pp_trie::{
    BoundedPredictionCache, CacheKey, CompactRadixTrie, FrequencyBaseline, FuzzyErrorModel,
    LexiconMembershipFilter, NgramBaseline,
};
use pp_types::{
    AttributionRecord, Candidate, CandidateKind, CandidateSource, CasePolicy, EngineConfig,
    ErrorCode, FieldContext, InputMode, KeyboardGeometry, KeystrokeCreditReport, LanguageTag,
    PredictionBatch, PrefixPilotError, Result, ScoreBreakdown, TraceEvent, TraceEventPayload,
    TraceSession, TraceSourceKind, WaitBudgetStatus, TRACE_SCHEMA_VERSION,
};
use pp_unicode::{analyze_cursor_context, ImeSession, IncrementalBuffer};
use pp_vault::{
    PersonalVault, PrivacyAuditAction, PrivacyAuditLedger, PrivacyGuard, PurgeReport,
    SafeCorpusRetriever,
};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::time::Instant;
use unicode_segmentation::UnicodeSegmentation;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EngineTelemetry {
    pub total_predictions: u64,
    pub cache_hits: u64,
    pub neural_budget_cutoffs: u64,
    pub cancelled_predictions: u64,
    pub suppressed_predictions: u64,
    pub latencies_us: Vec<u64>,
    pub kv_reused_tokens: u64,
    pub kv_recomputed_tokens: u64,
}

impl EngineTelemetry {
    pub fn p50_latency_us(&self) -> u64 {
        percentile(&self.latencies_us, 0.50)
    }

    pub fn p95_latency_us(&self) -> u64 {
        percentile(&self.latencies_us, 0.95)
    }
}

fn percentile(vals: &[u64], q: f64) -> u64 {
    if vals.is_empty() {
        return 0;
    }
    let mut sorted = vals.to_vec();
    sorted.sort_unstable();
    let idx = ((sorted.len() - 1) as f64 * q).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

/// Core stateful Prefix Pilot orchestrator unifying buffer state, IME lifecycle,
/// privacy guard, trie + error model + personal vault + safe corpus + neural LM
/// (with incremental KV cache) + listwise neural reranker + trace attribution.
pub struct PrefixPilotEngine {
    pub config: EngineConfig,
    pub buffer: IncrementalBuffer,
    pub ime: ImeSession,
    pub initial_context: FieldContext,
    pub context: FieldContext,
    pub privacy: PrivacyGuard,
    pub keyboard: KeyboardGeometry,
    pub trie: CompactRadixTrie,
    pub ngram_baseline: NgramBaseline,
    pub freq_baseline: FrequencyBaseline,
    pub vault: PersonalVault,
    pub corpus: SafeCorpusRetriever,
    pub tokenizer: HybridTokenizer,
    pub fluency: FluencyTransformer,
    pub reranker: ListwiseReranker,
    pub kv_cache: IncrementalKvCache,
    pub pred_cache: BoundedPredictionCache,
    pub cancel_registry: CancellationRegistry,
    pub telemetry: EngineTelemetry,
    pub undo_tree: UndoTree,
    pub prefetcher: PredictivePrefetcher,
    pub audit_ledger: PrivacyAuditLedger,
    pub ranker_ext: CompletionRankerExt,
    pub lexicon_bloom: LexiconMembershipFilter,
    pub last_ranking_audits: Vec<RankingAuditRow>,
    /// Active uncancelled batches keyed by `batch_id`, cleared on edit/jump/reject.
    active_batches: HashMap<String, PredictionBatch>,
    /// Recorded trace events for live sessions.
    recorded_events: Vec<TraceEvent>,
    manual_graphemes_typed: usize,
    attributions: Vec<AttributionRecord>,
    rejected_batches: usize,
    session_id: String,
    source_kind: TraceSourceKind,
    next_seq: u64,
    now_ts_ms: u64,
}

impl PrefixPilotEngine {
    pub fn new(
        config: EngineConfig,
        context: FieldContext,
        session_id: impl Into<String>,
        source_kind: TraceSourceKind,
    ) -> Result<Self> {
        config.validate()?;
        let buffer = IncrementalBuffer::new("", config.budget.max_document_bytes)?;
        let privacy = PrivacyGuard::new(config.privacy.clone());
        let keyboard = KeyboardGeometry::new(config.keyboard_layout);
        let trie = CompactRadixTrie::new(config.privacy.vault_half_life_hours * 3600.0);
        let vault = PersonalVault::new(config.privacy.clone());
        let tokenizer = HybridTokenizer::new_byte_only(config.neural.vocab_size);
        let fluency = FluencyTransformer::from_random_init(config.neural.clone(), 101);
        let reranker = ListwiseReranker::from_random_init(
            RERANKER_FEATURE_DIM,
            config.neural.reranker_hidden_dim,
            101,
        );
        let kv_cache = IncrementalKvCache::new(
            config.neural.n_layers,
            config.neural.d_model,
            config.neural.max_seq_len,
        );
        let pred_cache = BoundedPredictionCache::new(config.budget.prediction_cache_bytes);

        Ok(Self {
            config,
            buffer,
            ime: ImeSession::default(),
            initial_context: context.clone(),
            context,
            privacy,
            keyboard,
            trie,
            ngram_baseline: NgramBaseline::default(),
            freq_baseline: FrequencyBaseline::default(),
            vault,
            corpus: SafeCorpusRetriever::new(),
            tokenizer,
            fluency,
            reranker,
            kv_cache,
            pred_cache,
            cancel_registry: CancellationRegistry::new(),
            telemetry: EngineTelemetry::default(),
            undo_tree: UndoTree::new("", 0, 1, 1_700_000_000_000),
            prefetcher: PredictivePrefetcher::default(),
            audit_ledger: PrivacyAuditLedger::default(),
            ranker_ext: CompletionRankerExt::default(),
            lexicon_bloom: LexiconMembershipFilter::with_capacity(2048, 12),
            last_ranking_audits: Vec::new(),
            active_batches: HashMap::new(),
            recorded_events: Vec::new(),
            manual_graphemes_typed: 0,
            attributions: Vec::new(),
            rejected_batches: 0,
            session_id: session_id.into(),
            source_kind,
            next_seq: 1,
            now_ts_ms: 1_700_000_000_000,
        })
    }

    pub fn install_neural_models(
        &mut self,
        tokenizer: HybridTokenizer,
        fluency: FluencyTransformer,
        reranker: ListwiseReranker,
    ) {
        self.tokenizer = tokenizer;
        self.tokenizer.rebuild_tables();
        self.kv_cache = IncrementalKvCache::new(
            fluency.config.n_layers,
            fluency.config.d_model,
            fluency.config.max_seq_len,
        );
        self.fluency = fluency;
        self.reranker = reranker;
        self.pred_cache.clear();
    }

    fn invalidate_pending_batches(&mut self, reason: &str) {
        let gen = self.buffer.generation_id();
        let had_active = !self.active_batches.is_empty();
        self.active_batches.clear();
        if self.cancel_registry.mark_superseded(gen) && had_active {
            self.telemetry.cancelled_predictions += 1;
            self.record_event(TraceEventPayload::PredictCancelled {
                generation_id: gen,
                reason: reason.to_string(),
            });
        }
    }

    fn record_event(&mut self, payload: TraceEventPayload) {
        self.now_ts_ms += 25;
        let coord = self.buffer.cursor_coord();
        let sha = self.buffer.text_sha256();
        let seq = self.next_seq;
        self.next_seq += 1;
        self.recorded_events.push(TraceEvent {
            seq,
            timestamp_ms: self.now_ts_ms,
            payload,
            observed_text_sha256: Some(sha),
            observed_cursor_grapheme: Some(coord.grapheme),
        });
    }

    pub fn apply_insert(&mut self, text: &str) -> Result<()> {
        let prev_left = self.buffer.left_context_window(64);
        self.buffer.insert(text)?;
        let cur_left = self.buffer.left_context_window(64);
        let _ = self
            .prefetcher
            .observe_step(&prev_left, &cur_left, self.context.mode, self.context.language);
        self.manual_graphemes_typed += text.graphemes(true).count();
        self.learn_completed_word_on_boundary(text);
        self.undo_tree.push_state(
            self.buffer.text(),
            self.buffer.cursor_grapheme(),
            self.buffer.version_id(),
            self.now_ts_ms,
            UndoActionKind::ManualInsert,
            format!("+{}", text.chars().take(12).collect::<String>()),
            0,
        );
        self.record_event(TraceEventPayload::Insert {
            text: text.to_string(),
        });
        self.invalidate_pending_batches("text_inserted");
        Ok(())
    }

    pub fn apply_delete(&mut self, left_graphemes: usize, right_graphemes: usize) -> Result<()> {
        self.buffer.delete(left_graphemes, right_graphemes)?;
        self.undo_tree.push_state(
            self.buffer.text(),
            self.buffer.cursor_grapheme(),
            self.buffer.version_id(),
            self.now_ts_ms,
            UndoActionKind::ManualDelete,
            format!("-{}L/-{}R", left_graphemes, right_graphemes),
            0,
        );
        self.record_event(TraceEventPayload::Delete {
            left_graphemes,
            right_graphemes,
        });
        self.invalidate_pending_batches("text_deleted");
        Ok(())
    }

    pub fn apply_replace(&mut self, start_g: usize, end_g: usize, text: &str) -> Result<()> {
        self.buffer.replace_grapheme_span(start_g, end_g, text)?;
        self.manual_graphemes_typed += text.graphemes(true).count();
        self.record_event(TraceEventPayload::Replace {
            start_grapheme: start_g,
            end_grapheme: end_g,
            text: text.to_string(),
        });
        self.invalidate_pending_batches("text_replaced");
        Ok(())
    }

    pub fn cursor_jump(&mut self, target_grapheme: usize) -> Result<()> {
        self.buffer.cursor_jump(target_grapheme)?;
        self.prefetcher.invalidate_on_cursor_jump();
        self.record_event(TraceEventPayload::CursorJump { target_grapheme });
        self.invalidate_pending_batches("cursor_jumped");
        Ok(())
    }

    pub fn set_selection(&mut self, anchor_g: usize, focus_g: usize) -> Result<()> {
        self.buffer.set_selection(anchor_g, focus_g)?;
        self.record_event(TraceEventPayload::SelectionChange {
            anchor_grapheme: anchor_g,
            focus_grapheme: focus_g,
        });
        self.invalidate_pending_batches("selection_changed");
        Ok(())
    }

    pub fn ime_start(&mut self, preedit: &str) {
        let cur = self.buffer.cursor_grapheme();
        self.ime.start(cur, preedit, self.now_ts_ms);
        self.record_event(TraceEventPayload::ImeStart {
            preedit: preedit.to_string(),
        });
        self.invalidate_pending_batches("ime_started");
    }

    pub fn ime_update(&mut self, preedit: &str, active_clause_idx: usize) {
        let cur = self.buffer.cursor_grapheme();
        self.ime
            .update(cur, preedit, active_clause_idx, self.now_ts_ms);
        self.record_event(TraceEventPayload::ImeUpdate {
            preedit: preedit.to_string(),
            active_clause_idx,
        });
        self.invalidate_pending_batches("ime_updated");
    }

    pub fn ime_commit(&mut self, committed_text: &str, delayed_ms: u64) -> Result<()> {
        let _ = self.ime.commit(delayed_ms);
        self.buffer.insert(committed_text)?;
        self.manual_graphemes_typed += committed_text.graphemes(true).count();
        self.learn_completed_word_on_boundary(committed_text);
        self.record_event(TraceEventPayload::ImeCommit {
            committed_text: committed_text.to_string(),
            delayed_ms,
        });
        self.invalidate_pending_batches("ime_committed");
        Ok(())
    }

    pub fn ime_cancel(&mut self) {
        self.ime.cancel();
        self.record_event(TraceEventPayload::ImeCancel);
        self.invalidate_pending_batches("ime_cancelled");
    }

    pub fn toggle_privacy(&mut self, private_mode: bool, is_password: bool, is_hidden: bool) {
        self.context.private_mode = private_mode;
        self.context.is_password = is_password;
        self.context.is_hidden = is_hidden;
        let ts_sec = self.now_ts_ms / 1000;
        if private_mode {
            self.audit_ledger.record(
                ts_sec,
                PrivacyAuditAction::PrivacyEnabled {
                    origin_scope: self.context.origin_scope.clone(),
                },
            );
        } else {
            self.audit_ledger.record(
                ts_sec,
                PrivacyAuditAction::PrivacyDisabled {
                    origin_scope: self.context.origin_scope.clone(),
                },
            );
        }
        if is_password || is_hidden {
            self.audit_ledger.record(
                ts_sec,
                PrivacyAuditAction::HiddenFieldBlocked {
                    field_id: self.context.field_id.clone(),
                },
            );
        }
        self.record_event(TraceEventPayload::PrivacyToggle {
            private_mode,
            is_password,
            is_hidden,
        });
        self.invalidate_pending_batches("privacy_toggled");
    }

    pub fn switch_mode(&mut self, mode: InputMode, language: LanguageTag) {
        self.context.mode = mode;
        self.context.language = language;
        self.record_event(TraceEventPayload::ModeSwitch { mode, language });
        self.invalidate_pending_batches("mode_switched");
    }

    pub fn purge_vault(
        &mut self,
        origin_scope: Option<&str>,
        term: Option<&str>,
        purge_all: bool,
    ) -> PurgeReport {
        let report = self.vault.purge(origin_scope, term, purge_all);
        let ts_sec = self.now_ts_ms / 1000;
        self.audit_ledger.record(
            ts_sec,
            PrivacyAuditAction::SelectivePurge {
                origin_scope: origin_scope.map(str::to_string),
                term: term.map(str::to_string),
                removed: report.entries_removed,
            },
        );
        if purge_all {
            self.pred_cache.clear();
        } else if let Some(s) = origin_scope {
            self.pred_cache.invalidate_scope(s);
        } else {
            self.pred_cache.clear();
        }
        self.record_event(TraceEventPayload::VaultPurge {
            origin_scope: origin_scope.map(str::to_string),
            term: term.map(str::to_string),
            purge_all,
        });
        self.invalidate_pending_batches("vault_purged");
        report
    }

    pub fn age_vault(&mut self, hours_elapsed: f64) -> usize {
        let pruned = self.vault.age_entries(hours_elapsed);
        self.audit_ledger.record(
            self.now_ts_ms / 1000,
            PrivacyAuditAction::VaultAged {
                hours: hours_elapsed.round().max(0.0) as u64,
                pruned,
            },
        );
        self.pred_cache.clear();
        self.record_event(TraceEventPayload::VaultAge { hours_elapsed });
        pruned
    }

    fn learn_completed_word_on_boundary(&mut self, inserted: &str) {
        if !self.privacy.can_learn(&self.context) {
            return;
        }
        if !inserted.chars().any(char::is_whitespace) {
            return;
        }
        let left = self.buffer.left_context_window(96);
        let words: Vec<&str> = left
            .split_whitespace()
            .filter(|w| w.len() >= 2 && w.len() <= 64)
            .collect();
        if let Some(&last_word) = words.last() {
            let clean = last_word.trim_matches(|c: char| !c.is_alphanumeric() && c != '_' && c != '-');
            if clean.len() >= 2 {
                let prev = if words.len() >= 2 {
                    Some(words[words.len() - 2])
                } else {
                    None
                };
                let ts_sec = self.now_ts_ms / 1000;
                let _ = self.vault.learn_term(&self.context, clean, prev, ts_sec, 1.0);
                self.trie.insert(clean, 1, ts_sec, self.context.mode, self.context.language);
                self.lexicon_bloom.insert(&clean.to_lowercase());
            }
        }
    }

    /// Runs the full online autocomplete, repair, and reranking pipeline with
    /// privacy suppression, IME/selection suppression, cooperative cancellation,
    /// wait-budget enforcement, and incremental KV caching.
    pub fn predict(&mut self) -> Result<PredictionBatch> {
        let t0 = Instant::now();
        self.telemetry.total_predictions += 1;

        let version_id = self.buffer.version_id();
        let generation_id = self.buffer.generation_id();
        let coord = self.buffer.cursor_coord();
        let batch_id = format!("b_{}_{}", version_id, generation_id);
        let token = self.cancel_registry.issue_token(generation_id);

        let left_ctx = self.buffer.left_context_window(128);
        let cur_ctx = analyze_cursor_context(
            self.buffer.text(),
            coord.byte,
            self.buffer.has_selection(),
            self.ime.is_composing(),
            self.context.mode,
            self.context.language,
        );

        // 1. Privacy / hidden field suppression
        if self.privacy.check_prediction_allowed(&self.context).is_err() {
            self.telemetry.suppressed_predictions += 1;
            return Ok(PredictionBatch::suppressed(
                batch_id,
                version_id,
                generation_id,
                coord.byte,
                coord.grapheme,
                self.context.mode,
                cur_ctx.inferred_language,
                cur_ctx.boundary_tag,
                WaitBudgetStatus::SuppressedPrivateOrHidden,
                t0.elapsed().as_micros() as u64,
            ));
        }

        // 2. IME active or non-empty selection suppression
        if self.ime.is_composing() {
            self.telemetry.suppressed_predictions += 1;
            return Ok(PredictionBatch::suppressed(
                batch_id,
                version_id,
                generation_id,
                coord.byte,
                coord.grapheme,
                self.context.mode,
                cur_ctx.inferred_language,
                cur_ctx.boundary_tag,
                WaitBudgetStatus::SuppressedImeComposing,
                t0.elapsed().as_micros() as u64,
            ));
        }
        if self.buffer.has_selection() {
            self.telemetry.suppressed_predictions += 1;
            return Ok(PredictionBatch::suppressed(
                batch_id,
                version_id,
                generation_id,
                coord.byte,
                coord.grapheme,
                self.context.mode,
                cur_ctx.inferred_language,
                cur_ctx.boundary_tag,
                WaitBudgetStatus::SuppressedSelectionActive,
                t0.elapsed().as_micros() as u64,
            ));
        }

        let policy = self.config.policy_for(self.context.mode);
        let cache_key = CacheKey {
            context_tail: left_ctx.chars().rev().take(48).collect::<String>().chars().rev().collect(),
            mode: self.context.mode,
            case_policy: policy.case_policy,
            origin_scope: self.context.origin_scope.clone(),
        };

        if let Some(mut cached) = self.pred_cache.get(&cache_key) {
            self.telemetry.cache_hits += 1;
            cached.batch_id = batch_id.clone();
            cached.version_id = version_id;
            cached.generation_id = generation_id;
            cached.cursor_byte = coord.byte;
            cached.cursor_grapheme = coord.grapheme;
            cached.budget_status = WaitBudgetStatus::CacheHit;
            cached.latency_us = t0.elapsed().as_micros() as u64;
            self.telemetry.latencies_us.push(cached.latency_us);
            self.register_shown_batch(&cached);
            return Ok(cached);
        }

        let now_sec = self.now_ts_ms / 1000;
        let prefix = cur_ctx.left_prefix.as_str();
        let prefix_g = prefix.graphemes(true).count();
        let words_before: Vec<&str> = left_ctx.split_whitespace().collect();
        let prev1 = if prefix.is_empty() {
            words_before.last().copied()
        } else if words_before.len() >= 2 {
            Some(words_before[words_before.len() - 2])
        } else {
            None
        };
        let prev2 = if prefix.is_empty() && words_before.len() >= 2 {
            Some(words_before[words_before.len() - 2])
        } else if !prefix.is_empty() && words_before.len() >= 3 {
            Some(words_before[words_before.len() - 3])
        } else {
            None
        };

        let mut raw_candidates: Vec<Candidate> = Vec::new();
        let mut idx_counter = 0usize;

        // 3. Personal Vault scoped query (isolated to origin_scope)
        for vhit in self.vault.query_scope(
            &self.context,
            prefix,
            prev1,
            now_sec,
            policy.case_policy,
            4,
        ) {
            let adapted = apply_case_policy(prefix, &vhit.entry.term, policy.case_policy);
            if adapted.len() > prefix.len() {
                let raw_ins = &adapted[prefix.len()..];
                let (ins, suf_score) = apply_suffix_agreement(
                    raw_ins,
                    &cur_ctx.right_suffix,
                    policy.suffix_agreement_required,
                );
                if !ins.is_empty() {
                    idx_counter += 1;
                    raw_candidates.push(Candidate {
                        candidate_id: format!("c_{}", idx_counter),
                        kind: CandidateKind::WordCompletion,
                        primary_source: CandidateSource::PersonalVault,
                        replace_left_bytes: 0,
                        net_grapheme_gain: ins.graphemes(true).count(),
                        insert_text: ins,
                        display_text: adapted,
                        confidence: 0.5,
                        breakdown: ScoreBreakdown {
                            vault_recency_score: vhit.effective_score as f32,
                            suffix_agreement_score: suf_score,
                            domain_match_score: 1.0,
                            lm_log_prob: -4.5,
                            ngram_log_prob: self.ngram_baseline.score_next(prev2, prev1, &vhit.entry.term) as f32,
                            ..Default::default()
                        },
                    });
                }
            }
        }

        // 4. Compact Radix Trie prefix completions
        for thit in self.trie.query_prefix(
            prefix,
            now_sec,
            self.context.mode,
            policy.case_policy,
            6,
        ) {
            let adapted = apply_case_policy(prefix, &thit.surface, policy.case_policy);
            if adapted.len() > prefix.len() {
                let raw_ins = &adapted[prefix.len()..];
                let (ins, suf_score) = apply_suffix_agreement(
                    raw_ins,
                    &cur_ctx.right_suffix,
                    policy.suffix_agreement_required,
                );
                if !ins.is_empty() {
                    idx_counter += 1;
                    raw_candidates.push(Candidate {
                        candidate_id: format!("c_{}", idx_counter),
                        kind: CandidateKind::WordCompletion,
                        primary_source: CandidateSource::CompactTrie,
                        replace_left_bytes: 0,
                        net_grapheme_gain: ins.graphemes(true).count(),
                        insert_text: ins,
                        display_text: adapted,
                        confidence: 0.5,
                        breakdown: ScoreBreakdown {
                            trie_prior: thit.score as f32,
                            suffix_agreement_score: suf_score,
                            domain_match_score: if thit.language == cur_ctx.inferred_language { 1.0 } else { 0.6 },
                            lm_log_prob: -4.5,
                            ngram_log_prob: self.ngram_baseline.score_next(prev2, prev1, &thit.surface) as f32,
                            ..Default::default()
                        },
                    });
                }
            }
        }

        // 4b. Context-aware N-gram candidate generator (contributes trigram/bigram completions)
        for (ng_word, ng_lp) in self
            .ngram_baseline
            .predict_prefix(prev2, prev1, prefix, 6)
        {
            let adapted = apply_case_policy(prefix, &ng_word, policy.case_policy);
            if adapted.len() > prefix.len() {
                let raw_ins = &adapted[prefix.len()..];
                let (ins, suf_score) = apply_suffix_agreement(
                    raw_ins,
                    &cur_ctx.right_suffix,
                    policy.suffix_agreement_required,
                );
                if !ins.is_empty() {
                    idx_counter += 1;
                    raw_candidates.push(Candidate {
                        candidate_id: format!("c_{}", idx_counter),
                        kind: CandidateKind::WordCompletion,
                        primary_source: CandidateSource::NgramBaseline,
                        replace_left_bytes: 0,
                        net_grapheme_gain: ins.graphemes(true).count(),
                        insert_text: ins,
                        display_text: adapted,
                        confidence: 0.5,
                        breakdown: ScoreBreakdown {
                            trie_prior: 0.8,
                            ngram_log_prob: ng_lp as f32,
                            lm_log_prob: -4.0,
                            suffix_agreement_score: suf_score,
                            domain_match_score: 1.0,
                            ..Default::default()
                        },
                    });
                }
            }
        }

        // 5. Safe Corpus multi-token / phrase retrieval
        if policy.enable_multi_token && !prefix.is_empty() {
            for chit in self.corpus.retrieve_continuations(
                &left_ctx,
                prefix,
                self.context.mode,
                4,
            ) {
                if chit.completion_phrase.len() > prefix.len()
                    && chit.completion_phrase.to_lowercase().starts_with(&prefix.to_lowercase())
                {
                    let adapted_phrase = apply_case_policy(prefix, &chit.completion_phrase, CasePolicy::SmartCase);
                    let raw_ins = &adapted_phrase[prefix.len()..];
                    let (ins, suf_score) = apply_suffix_agreement(
                        raw_ins,
                        &cur_ctx.right_suffix,
                        policy.suffix_agreement_required,
                    );
                    if !ins.is_empty() {
                        idx_counter += 1;
                        let is_phrase = ins.contains(' ');
                        let ng_lp = self.ngram_baseline.score_next(prev2, prev1, &adapted_phrase) as f32;
                        raw_candidates.push(Candidate {
                            candidate_id: format!("c_{}", idx_counter),
                            kind: if is_phrase {
                                CandidateKind::PhraseCompletion
                            } else {
                                CandidateKind::WordCompletion
                            },
                            primary_source: CandidateSource::SafeCorpus,
                            replace_left_bytes: 0,
                            net_grapheme_gain: ins.graphemes(true).count(),
                            insert_text: ins,
                            display_text: adapted_phrase.clone(),
                            confidence: 0.5,
                            breakdown: ScoreBreakdown {
                                corpus_bm25_score: chit.bm25_score as f32,
                                suffix_agreement_score: suf_score,
                                domain_match_score: 1.0,
                                lm_log_prob: -3.5,
                                ngram_log_prob: ng_lp,
                                ..Default::default()
                            },
                        });
                    }
                    // Also emit the first word alone so single-word completion carries BM25 context boost
                    if let Some(first_word) = adapted_phrase.split_whitespace().next() {
                        if first_word.len() > prefix.len() {
                            let w_ins_raw = &first_word[prefix.len()..];
                            let (w_ins, w_suf) = apply_suffix_agreement(
                                w_ins_raw,
                                &cur_ctx.right_suffix,
                                policy.suffix_agreement_required,
                            );
                            if !w_ins.is_empty() {
                                idx_counter += 1;
                                let w_ng = self.ngram_baseline.score_next(prev2, prev1, first_word) as f32;
                                raw_candidates.push(Candidate {
                                    candidate_id: format!("c_{}", idx_counter),
                                    kind: CandidateKind::WordCompletion,
                                    primary_source: CandidateSource::SafeCorpus,
                                    replace_left_bytes: 0,
                                    net_grapheme_gain: w_ins.graphemes(true).count(),
                                    insert_text: w_ins,
                                    display_text: first_word.to_string(),
                                    confidence: 0.55,
                                    breakdown: ScoreBreakdown {
                                        trie_prior: 1.0,
                                        corpus_bm25_score: chit.bm25_score as f32,
                                        suffix_agreement_score: w_suf,
                                        domain_match_score: 1.0,
                                        lm_log_prob: -3.0,
                                        ngram_log_prob: w_ng,
                                        ..Default::default()
                                    },
                                });
                            }
                        }
                    }
                }
            }
        }

        // 6. Fuzzy Error Model (Autocorrect & Spelling Hints) when not midword
        let has_exact_prefix_hits = !raw_candidates.is_empty();
        if !cur_ctx.is_midword && prefix_g >= 3 {
            let max_rep = if has_exact_prefix_hits { 1 } else { 3 };
            let repairs = FuzzyErrorModel::suggest_repairs(
                prefix,
                &self.trie,
                &self.keyboard,
                self.config.max_edit_distance_repair,
                max_rep,
            );
            for rep in repairs {
                let kind = if policy.enable_autocorrect && rep.raw_damerau_distance == 1 && !has_exact_prefix_hits {
                    CandidateKind::Autocorrect
                } else {
                    CandidateKind::SpellingHint
                };
                idx_counter += 1;
                raw_candidates.push(Candidate {
                    candidate_id: format!("c_{}", idx_counter),
                    kind,
                    primary_source: CandidateSource::ErrorModel,
                    replace_left_bytes: prefix.len(),
                    net_grapheme_gain: rep.replacement.graphemes(true).count(),
                    insert_text: rep.replacement.clone(),
                    display_text: rep.replacement,
                    confidence: 0.4,
                    breakdown: ScoreBreakdown {
                        trie_prior: if has_exact_prefix_hits { 0.1 } else { rep.prior_score as f32 },
                        edit_distance_cost: rep.weighted_edit_cost + if has_exact_prefix_hits { 2.5 } else { 0.0 },
                        keyboard_proximity_score: rep.keyboard_proximity_score,
                        suffix_agreement_score: 1.0,
                        domain_match_score: if has_exact_prefix_hits { 0.2 } else { 0.9 },
                        lm_log_prob: -7.5,
                        ngram_log_prob: -7.5,
                        ..Default::default()
                    },
                });
            }
        }

        // Check cancellation before expensive neural decoding
        if token.is_cancelled() {
            self.telemetry.cancelled_predictions += 1;
            return Ok(PredictionBatch::suppressed(
                batch_id,
                version_id,
                generation_id,
                coord.byte,
                coord.grapheme,
                self.context.mode,
                cur_ctx.inferred_language,
                cur_ctx.boundary_tag,
                WaitBudgetStatus::CancelledSuperseded,
                t0.elapsed().as_micros() as u64,
            ));
        }

        // 7. Neural Char/Subword LM decoding with Incremental KV cache + WaitBudget
        let mut budget_status = WaitBudgetStatus::CompletedFullPipeline;
        let mut kv_reused = 0usize;
        let mut kv_recomputed = 0usize;
        let elapsed_us = t0.elapsed().as_micros() as u64;

        if elapsed_us < self.config.budget.neural_budget_us {
            let rem_neural_us = self.config.budget.neural_budget_us - elapsed_us;
            let dec = decode_continuations(
                &self.fluency,
                &self.tokenizer,
                &mut self.kv_cache,
                &left_ctx,
                self.context.mode,
                cur_ctx.inferred_language,
                3,
                if policy.enable_multi_token { 8 } else { 4 },
                rem_neural_us,
                &token.local_flag,
            )?;
            kv_reused = dec.reused_kv_tokens;
            kv_recomputed = dec.recomputed_kv_tokens;
            self.telemetry.kv_reused_tokens += kv_reused as u64;
            self.telemetry.kv_recomputed_tokens += kv_recomputed as u64;

            if dec.cancelled {
                self.telemetry.cancelled_predictions += 1;
                return Ok(PredictionBatch::suppressed(
                    batch_id,
                    version_id,
                    generation_id,
                    coord.byte,
                    coord.grapheme,
                    self.context.mode,
                    cur_ctx.inferred_language,
                    cur_ctx.boundary_tag,
                    WaitBudgetStatus::CancelledSuperseded,
                    t0.elapsed().as_micros() as u64,
                ));
            }
            if dec.budget_exhausted {
                budget_status = WaitBudgetStatus::DegradedNeuralBudgetCutoff;
                self.telemetry.neural_budget_cutoffs += 1;
            }

            for dcont in dec.continuations {
                let (ins, suf_score) = apply_suffix_agreement(
                    &dcont.text,
                    &cur_ctx.right_suffix,
                    policy.suffix_agreement_required,
                );
                if ins.is_empty() {
                    continue;
                }
                let kind = if ins.graphemes(true).count() == 1 {
                    CandidateKind::NextGrapheme
                } else if ins.contains(' ') {
                    CandidateKind::MultiToken
                } else {
                    CandidateKind::WordCompletion
                };
                idx_counter += 1;
                let full_disp = format!("{}{}", prefix, ins);
                let ng_lp = self.ngram_baseline.score_next(prev2, prev1, &full_disp) as f32;
                raw_candidates.push(Candidate {
                    candidate_id: format!("c_{}", idx_counter),
                    kind,
                    primary_source: CandidateSource::CharSubwordLm,
                    replace_left_bytes: 0,
                    net_grapheme_gain: ins.graphemes(true).count(),
                    display_text: full_disp,
                    insert_text: ins,
                    confidence: 0.5,
                    breakdown: ScoreBreakdown {
                        lm_log_prob: dcont.log_prob,
                        ngram_log_prob: ng_lp,
                        suffix_agreement_score: suf_score,
                        domain_match_score: 0.85,
                        ..Default::default()
                    },
                });
            }
        } else {
            budget_status = WaitBudgetStatus::DegradedNeuralBudgetCutoff;
            self.telemetry.neural_budget_cutoffs += 1;
        }

        // 8. Deduplicate and re-rank with the Listwise Neural Re-ranker
        let mut deduped = deduplicate_candidates(raw_candidates, policy.case_policy);
        if !deduped.is_empty() {
            let feats = build_feature_matrix(
                &deduped,
                prefix_g,
                self.context.mode,
                cur_ctx.boundary_tag,
            );
            let logits = self.reranker.score_batch(&feats);
            for (cand, logit) in deduped.iter_mut().zip(logits.into_iter()) {
                // Fuse learned reranker logit with calibrated multi-source evidence
                let word_bonus = if cand.kind == CandidateKind::WordCompletion { 0.85 } else { 0.0 };
                let evidence_blend = 0.45 * cand.breakdown.trie_prior
                    + 0.70 * cand.breakdown.vault_recency_score
                    + 0.55 * cand.breakdown.corpus_bm25_score
                    + 0.80 * (cand.breakdown.ngram_log_prob + 9.0).max(0.0)
                    + word_bonus
                    - 0.90 * cand.breakdown.edit_distance_cost;
                cand.breakdown.reranker_logit = 0.4 * logit + evidence_blend;
            }
            deduped.sort_by(|a, b| {
                b.breakdown
                    .reranker_logit
                    .partial_cmp(&a.breakdown.reranker_logit)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.display_text.cmp(&b.display_text))
            });
            deduped.truncate(self.config.budget.max_candidates);
            calibrate_confidences(&mut deduped);
        }

        let (ranked_final, audits) = self.ranker_ext.rerank_with_diversity_and_case(
            deduped,
            &cur_ctx.left_prefix,
            &left_ctx,
            policy.case_policy,
            self.context.mode,
            cur_ctx.inferred_language,
            None,
            None,
        );
        self.last_ranking_audits = audits;
        let deduped = ranked_final;

        if token.is_cancelled() {
            self.telemetry.cancelled_predictions += 1;
            return Ok(PredictionBatch::suppressed(
                batch_id,
                version_id,
                generation_id,
                coord.byte,
                coord.grapheme,
                self.context.mode,
                cur_ctx.inferred_language,
                cur_ctx.boundary_tag,
                WaitBudgetStatus::CancelledSuperseded,
                t0.elapsed().as_micros() as u64,
            ));
        }

        let latency_us = t0.elapsed().as_micros() as u64;
        self.telemetry.latencies_us.push(latency_us);

        let batch = PredictionBatch {
            batch_id,
            version_id,
            generation_id,
            cursor_byte: coord.byte,
            cursor_grapheme: coord.grapheme,
            mode: self.context.mode,
            language: cur_ctx.inferred_language,
            boundary_tag: cur_ctx.boundary_tag,
            budget_status,
            latency_us,
            kv_cache_reused_tokens: kv_reused,
            kv_cache_recomputed_tokens: kv_recomputed,
            candidates: deduped,
        };

        self.pred_cache.insert(cache_key, batch.clone());
        let _ = self.prefetcher.warm_from_batch(
            &left_ctx,
            &cur_ctx.right_suffix,
            &self.context,
            policy.case_policy,
            &self.trie,
            &batch,
            &mut self.pred_cache,
            self.now_ts_ms,
        );
        self.register_shown_batch(&batch);
        Ok(batch)
    }

    fn register_shown_batch(&mut self, batch: &PredictionBatch) {
        if batch.candidates.is_empty() {
            return;
        }
        self.active_batches.insert(batch.batch_id.clone(), batch.clone());
        self.record_event(TraceEventPayload::PredictShown {
            batch_id: batch.batch_id.clone(),
            generation_id: batch.generation_id,
            text_version: batch.version_id,
            cursor_grapheme: batch.cursor_grapheme,
            candidates: batch.candidates.clone(),
            latency_us: batch.latency_us,
            cancelled_prior: false,
        });
    }

    /// Accepts a candidate (full or `partial_tokens` for multi-token adjustment)
    /// strictly verifying the batch is still active and matches the current version & cursor.
    pub fn accept_candidate(
        &mut self,
        batch_id: &str,
        candidate_id: &str,
        partial_tokens: Option<usize>,
    ) -> Result<AttributionRecord> {
        let batch = self.active_batches.get(batch_id).cloned().ok_or_else(|| {
            PrefixPilotError::new(
                ErrorCode::SupersededGeneration,
                format!("batch '{}' is not active or was superseded", batch_id),
            )
        })?;

        if batch.version_id != self.buffer.version_id()
            || batch.generation_id != self.buffer.generation_id()
            || batch.cursor_grapheme != self.buffer.cursor_grapheme()
        {
            return Err(PrefixPilotError::new(
                ErrorCode::SupersededGeneration,
                "cannot accept prediction for superseded editor version or cursor",
            ));
        }

        let cand = batch
            .candidates
            .iter()
            .find(|c| c.candidate_id == candidate_id)
            .cloned()
            .ok_or_else(|| {
                PrefixPilotError::new(
                    ErrorCode::AttributionMismatch,
                    format!("candidate '{}' not found in batch '{}'", candidate_id, batch_id),
                )
            })?;

        let accepted_text = match partial_tokens {
            Some(n) if cand.replace_left_bytes == 0 => slice_partial_tokens(&cand.insert_text, n),
            _ => cand.insert_text.clone(),
        };
        let accepted_g = accepted_text.graphemes(true).count();
        let saved_g = if cand.replace_left_bytes > 0 {
            // Repair replaces typed word; credit only net new characters saved (>= 0)
            accepted_g.saturating_sub(cand.replace_left_bytes.min(accepted_g))
        } else {
            accepted_g
        };

        if cand.replace_left_bytes > 0 {
            // Calibrate personal keyboard confusion if repair was accepted
            let left = self.buffer.left_context_window(32);
            let typed_tail: String = left
                .chars()
                .rev()
                .take(cand.replace_left_bytes.min(16))
                .collect::<String>()
                .chars()
                .rev()
                .collect();
            for (tc, ic) in typed_tail.chars().zip(accepted_text.chars()) {
                if tc != ic {
                    self.keyboard.record_confusion(tc, ic);
                }
            }
            self.buffer.replace_left_bytes_attributed(
                cand.replace_left_bytes,
                &accepted_text,
                Some(batch_id.to_string()),
            )?;
        } else {
            self.buffer.insert_attributed(
                &accepted_text,
                true,
                Some(batch_id.to_string()),
            )?;
        }

        // Learn accepted completion into scoped personal vault if permitted
        if self.privacy.can_learn(&self.context) {
            let ts_sec = self.now_ts_ms / 1000;
            let _ = self
                .vault
                .learn_term(&self.context, &cand.display_text, None, ts_sec, 1.5);
            self.lexicon_bloom.insert(&cand.display_text.to_lowercase());
        }

        let ukind = if cand.kind.is_repair() {
            UndoActionKind::AcceptRepair
        } else {
            UndoActionKind::AcceptCompletion
        };
        self.undo_tree.push_state(
            self.buffer.text(),
            self.buffer.cursor_grapheme(),
            self.buffer.version_id(),
            self.now_ts_ms,
            ukind,
            format!("accept:{}", cand.display_text.chars().take(16).collect::<String>()),
            saved_g,
        );

        self.active_batches.clear();
        let seq = self.next_seq;
        let rec = AttributionRecord {
            seq,
            batch_id: batch_id.to_string(),
            candidate_id: candidate_id.to_string(),
            text_version: batch.version_id,
            cursor_grapheme: batch.cursor_grapheme,
            net_graphemes_saved: saved_g,
            undone: false,
        };
        self.attributions.push(rec.clone());
        self.record_event(TraceEventPayload::Accept {
            batch_id: batch_id.to_string(),
            candidate_id: candidate_id.to_string(),
            accepted_graphemes: accepted_g,
            accepted_text,
        });
        Ok(rec)
    }

    pub fn reject_batch(&mut self, batch_id: &str, reason: &str) {
        self.active_batches.remove(batch_id);
        self.rejected_batches += 1;
        self.record_event(TraceEventPayload::Reject {
            batch_id: batch_id.to_string(),
            reason: reason.to_string(),
        });
    }

    pub fn undo(&mut self) -> Result<bool> {
        let Some(delta) = self.buffer.undo() else {
            return Ok(false);
        };
        let _ = self.undo_tree.step_undo();
        if delta.was_completion_accept {
            if let Some(bid) = &delta.batch_id {
                if let Some(att) = self
                    .attributions
                    .iter_mut()
                    .rev()
                    .find(|a| a.batch_id == *bid && !a.undone)
                {
                    att.undone = true;
                }
            }
            self.vault
                .rollback_term(&self.context.origin_scope, &delta.inserted_text, None, 1.5);
        }
        self.record_event(TraceEventPayload::Undo);
        self.invalidate_pending_batches("undo");
        Ok(true)
    }

    pub fn redo(&mut self) -> Result<bool> {
        let Some(_delta) = self.buffer.redo() else {
            return Ok(false);
        };
        let _ = self.undo_tree.step_redo(None);
        self.record_event(TraceEventPayload::Redo);
        self.invalidate_pending_batches("redo");
        Ok(true)
    }

    pub fn credit_report(&mut self) -> KeystrokeCreditReport {
        let credited_saved: usize = self
            .attributions
            .iter()
            .filter(|a| !a.undone)
            .map(|a| a.net_graphemes_saved)
            .sum();
        let accepted_completions = self.attributions.iter().filter(|a| !a.undone).count();
        let undone_completions = self.attributions.iter().filter(|a| a.undone).count();
        let total_effective = self.manual_graphemes_typed + credited_saved;
        let ratio = if total_effective == 0 {
            0.0
        } else {
            credited_saved as f64 / total_effective as f64
        };
        let final_g = self.buffer.grapheme_len();
        KeystrokeCreditReport {
            session_id: self.session_id.clone(),
            source_kind: self.source_kind,
            is_simulated: matches!(self.source_kind, TraceSourceKind::SimulatedEvaluation),
            total_events: self.recorded_events.len(),
            manual_graphemes_typed: self.manual_graphemes_typed,
            accepted_completions,
            undone_completions,
            rejected_batches: self.rejected_batches,
            cancelled_batches: self.telemetry.cancelled_predictions as usize,
            credited_graphemes_saved: credited_saved,
            final_document_graphemes: final_g,
            final_document_sha256: self.buffer.text_sha256(),
            keystroke_savings_ratio: ratio,
            attributions: self.attributions.clone(),
        }
    }

    pub fn export_trace(&mut self) -> TraceSession {
        let summary = self.credit_report();
        TraceSession {
            schema_version: TRACE_SCHEMA_VERSION.to_string(),
            session_id: self.session_id.clone(),
            source_kind: self.source_kind,
            initial_text: String::new(),
            initial_context: self.initial_context.clone(),
            events: self.recorded_events.clone(),
            reported_summary: Some(summary),
        }
    }
}
