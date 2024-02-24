use crate::postprocess::slice_partial_tokens;
use pp_types::{
    AttributionRecord, ErrorCode, FieldContext, KeystrokeCreditReport, PredictionBatch,
    PrefixPilotError, Result, TraceEventPayload, TraceSession, TraceSourceKind, WaitBudgetStatus,
    TRACE_SCHEMA_VERSION,
};
use pp_unicode::{ImeSession, IncrementalBuffer};
use pp_vault::PersonalVault;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use unicode_segmentation::UnicodeSegmentation;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReplayVerificationOutcome {
    pub session_id: String,
    pub recomputed_report: KeystrokeCreditReport,
    pub events_replayed: usize,
    pub hidden_edits_detected: usize,
    pub misattributed_accepts_detected: usize,
    pub private_leakages_detected: usize,
    pub post_purge_residues_detected: usize,
    pub valid: bool,
    pub failure_reasons: Vec<String>,
}

/// Independently replays a `TraceSession` without trusting self-reported metrics,
/// verifying every buffer hash, cursor grapheme, attribution, privacy suppression,
/// and vault purge boundary.
pub struct TraceReplayer;

impl TraceReplayer {
    pub fn replay_and_verify(
        session: &TraceSession,
        max_doc_bytes: usize,
    ) -> Result<ReplayVerificationOutcome> {
        if session.schema_version != TRACE_SCHEMA_VERSION {
            return Err(PrefixPilotError::new(
                ErrorCode::TraceInvalid,
                format!(
                    "unsupported trace schema '{}', expected '{}'",
                    session.schema_version, TRACE_SCHEMA_VERSION
                ),
            ));
        }

        let mut buf = IncrementalBuffer::new(&session.initial_text, max_doc_bytes)?;
        let mut ime = ImeSession::default();
        let mut ctx: FieldContext = session.initial_context.clone();
        let mut vault = PersonalVault::new(Default::default());

        let mut active_batches: HashMap<String, PredictionBatch> = HashMap::new();
        let mut private_typed_tokens: Vec<String> = Vec::new();
        let mut purged_terms: Vec<String> = Vec::new();

        let mut manual_graphemes = 0usize;
        let mut attributions: Vec<AttributionRecord> = Vec::new();
        let mut rejected_batches = 0usize;
        let mut cancelled_batches = 0usize;

        let mut hidden_edits = 0usize;
        let mut misattributed_accepts = 0usize;
        let mut private_leakages = 0usize;
        let mut post_purge_residues = 0usize;
        let mut failure_reasons = Vec::new();
        let mut prev_seq = 0u64;
        let mut prev_ts = 0u64;

        for ev in &session.events {
            if ev.seq <= prev_seq || ev.timestamp_ms < prev_ts {
                failure_reasons.push(format!(
                    "non-monotonic trace seq/timestamp at seq={} ts={}",
                    ev.seq, ev.timestamp_ms
                ));
            }
            prev_seq = ev.seq;
            prev_ts = ev.timestamp_ms;

            match &ev.payload {
                TraceEventPayload::Insert { text } => {
                    buf.insert(text)?;
                    manual_graphemes += text.graphemes(true).count();
                    active_batches.clear();
                    if ctx.is_prediction_blocked() {
                        for w in text.split_whitespace() {
                            if w.len() >= 3 {
                                private_typed_tokens.push(w.to_string());
                            }
                        }
                    } else if ctx.is_learning_allowed() && text.chars().any(char::is_whitespace) {
                        Self::learn_tail(&mut buf, &ctx, &mut vault, ev.timestamp_ms / 1000);
                    }
                }
                TraceEventPayload::Delete {
                    left_graphemes,
                    right_graphemes,
                } => {
                    buf.delete(*left_graphemes, *right_graphemes)?;
                    active_batches.clear();
                }
                TraceEventPayload::Replace {
                    start_grapheme,
                    end_grapheme,
                    text,
                } => {
                    buf.replace_grapheme_span(*start_grapheme, *end_grapheme, text)?;
                    manual_graphemes += text.graphemes(true).count();
                    active_batches.clear();
                }
                TraceEventPayload::CursorJump { target_grapheme } => {
                    buf.cursor_jump(*target_grapheme)?;
                    active_batches.clear();
                }
                TraceEventPayload::SelectionChange {
                    anchor_grapheme,
                    focus_grapheme,
                } => {
                    buf.set_selection(*anchor_grapheme, *focus_grapheme)?;
                    active_batches.clear();
                }
                TraceEventPayload::ImeStart { preedit } => {
                    ime.start(buf.cursor_grapheme(), preedit, ev.timestamp_ms);
                    active_batches.clear();
                }
                TraceEventPayload::ImeUpdate {
                    preedit,
                    active_clause_idx,
                } => {
                    ime.update(
                        buf.cursor_grapheme(),
                        preedit,
                        *active_clause_idx,
                        ev.timestamp_ms,
                    );
                    active_batches.clear();
                }
                TraceEventPayload::ImeCommit {
                    committed_text,
                    delayed_ms,
                } => {
                    let _ = ime.commit(*delayed_ms);
                    buf.insert(committed_text)?;
                    manual_graphemes += committed_text.graphemes(true).count();
                    active_batches.clear();
                }
                TraceEventPayload::ImeCancel => {
                    ime.cancel();
                    active_batches.clear();
                }
                TraceEventPayload::PredictShown {
                    batch_id,
                    generation_id,
                    text_version,
                    cursor_grapheme,
                    candidates,
                    latency_us,
                    ..
                } => {
                    if ctx.is_prediction_blocked() || ime.is_composing() || buf.has_selection() {
                        private_leakages += 1;
                        failure_reasons.push(format!(
                            "PredictShown '{}' emitted while suppressed (private={}, ime={}, sel={})",
                            batch_id,
                            ctx.is_prediction_blocked(),
                            ime.is_composing(),
                            buf.has_selection()
                        ));
                    }
                    if *text_version != buf.version_id() || *cursor_grapheme != buf.cursor_grapheme() {
                        misattributed_accepts += 1;
                        failure_reasons.push(format!(
                            "PredictShown '{}' stale version/cursor ({}:{} vs {}:{})",
                            batch_id,
                            text_version,
                            cursor_grapheme,
                            buf.version_id(),
                            buf.cursor_grapheme()
                        ));
                    }
                    // Check if any candidate leaks private-field text
                    for cand in candidates {
                        for ptok in &private_typed_tokens {
                            if cand.display_text.contains(ptok) || cand.insert_text.contains(ptok) {
                                private_leakages += 1;
                                failure_reasons.push(format!(
                                    "Candidate '{}' leaked private token '{}'",
                                    cand.display_text, ptok
                                ));
                            }
                        }
                        for purged in &purged_terms {
                            if cand.display_text.eq_ignore_ascii_case(purged) {
                                post_purge_residues += 1;
                                failure_reasons.push(format!(
                                    "Candidate '{}' surfaced after vault purge of '{}'",
                                    cand.display_text, purged
                                ));
                            }
                        }
                    }

                    let coord = buf.cursor_coord();
                    let batch = PredictionBatch {
                        batch_id: batch_id.clone(),
                        version_id: *text_version,
                        generation_id: *generation_id,
                        cursor_byte: coord.byte,
                        cursor_grapheme: *cursor_grapheme,
                        mode: ctx.mode,
                        language: ctx.language,
                        boundary_tag: pp_types::BoundaryTag::WordStart,
                        budget_status: WaitBudgetStatus::CompletedFullPipeline,
                        latency_us: *latency_us,
                        kv_cache_reused_tokens: 0,
                        kv_cache_recomputed_tokens: 0,
                        candidates: candidates.clone(),
                    };
                    active_batches.insert(batch_id.clone(), batch);
                }
                TraceEventPayload::PredictCancelled { .. } => {
                    cancelled_batches += 1;
                    active_batches.clear();
                }
                TraceEventPayload::Accept {
                    batch_id,
                    candidate_id,
                    accepted_graphemes,
                    accepted_text,
                } => {
                    let Some(batch) = active_batches.get(batch_id).cloned() else {
                        misattributed_accepts += 1;
                        failure_reasons.push(format!(
                            "Accept at seq {} references missing or superseded batch '{}'",
                            ev.seq, batch_id
                        ));
                        continue;
                    };
                    if batch.version_id != buf.version_id()
                        || batch.cursor_grapheme != buf.cursor_grapheme()
                    {
                        misattributed_accepts += 1;
                        failure_reasons.push(format!(
                            "Accept at seq {} version/cursor mismatch for batch '{}'",
                            ev.seq, batch_id
                        ));
                        continue;
                    }
                    let Some(cand) = batch
                        .candidates
                        .iter()
                        .find(|c| c.candidate_id == *candidate_id)
                        .cloned()
                    else {
                        misattributed_accepts += 1;
                        failure_reasons.push(format!(
                            "Accept at seq {} references unknown candidate '{}'",
                            ev.seq, candidate_id
                        ));
                        continue;
                    };

                    // Verify accepted_text matches candidate insert_text or a valid partial-token slice
                    let valid_full = *accepted_text == cand.insert_text;
                    let valid_partial = (1..=6).any(|k| {
                        cand.replace_left_bytes == 0
                            && slice_partial_tokens(&cand.insert_text, k) == *accepted_text
                    });
                    if !valid_full && !valid_partial {
                        misattributed_accepts += 1;
                        failure_reasons.push(format!(
                            "Accept at seq {} text '{}' does not match candidate '{}'",
                            ev.seq, accepted_text, cand.insert_text
                        ));
                        continue;
                    }

                    let actual_g = accepted_text.graphemes(true).count();
                    if actual_g != *accepted_graphemes {
                        misattributed_accepts += 1;
                        failure_reasons.push(format!(
                            "Accept at seq {} claimed {} graphemes, actual {}",
                            ev.seq, accepted_graphemes, actual_g
                        ));
                    }

                    if cand.replace_left_bytes > 0 {
                        buf.replace_left_bytes_attributed(
                            cand.replace_left_bytes,
                            accepted_text,
                            Some(batch_id.clone()),
                        )?;
                    } else {
                        buf.insert_attributed(accepted_text, true, Some(batch_id.clone()))?;
                    }
                    let saved = if cand.replace_left_bytes > 0 {
                        actual_g.saturating_sub(cand.replace_left_bytes.min(actual_g))
                    } else {
                        actual_g
                    };
                    attributions.push(AttributionRecord {
                        seq: ev.seq,
                        batch_id: batch_id.clone(),
                        candidate_id: candidate_id.clone(),
                        text_version: batch.version_id,
                        cursor_grapheme: batch.cursor_grapheme,
                        net_graphemes_saved: saved,
                        undone: false,
                    });
                    if ctx.is_learning_allowed() {
                        let _ = vault.learn_term(
                            &ctx,
                            &cand.display_text,
                            None,
                            ev.timestamp_ms / 1000,
                            1.5,
                        );
                    }
                    active_batches.clear();
                }
                TraceEventPayload::Reject { .. } => {
                    rejected_batches += 1;
                    active_batches.clear();
                }
                TraceEventPayload::Undo => {
                    if let Some(delta) = buf.undo() {
                        if delta.was_completion_accept {
                            if let Some(bid) = &delta.batch_id {
                                if let Some(att) = attributions
                                    .iter_mut()
                                    .rev()
                                    .find(|a| a.batch_id == *bid && !a.undone)
                                {
                                    att.undone = true;
                                }
                            }
                            vault.rollback_term(&ctx.origin_scope, &delta.inserted_text, None, 1.5);
                        }
                    }
                    active_batches.clear();
                }
                TraceEventPayload::Redo => {
                    let _ = buf.redo();
                    active_batches.clear();
                }
                TraceEventPayload::ModeSwitch { mode, language } => {
                    ctx.mode = *mode;
                    ctx.language = *language;
                    active_batches.clear();
                }
                TraceEventPayload::PrivacyToggle {
                    private_mode,
                    is_password,
                    is_hidden,
                } => {
                    ctx.private_mode = *private_mode;
                    ctx.is_password = *is_password;
                    ctx.is_hidden = *is_hidden;
                    active_batches.clear();
                }
                TraceEventPayload::VaultPurge {
                    origin_scope,
                    term,
                    purge_all,
                } => {
                    let _ = vault.purge(origin_scope.as_deref(), term.as_deref(), *purge_all);
                    if let Some(t) = term {
                        purged_terms.push(t.clone());
                    }
                    active_batches.clear();
                }
                TraceEventPayload::VaultAge { hours_elapsed } => {
                    let _ = vault.age_entries(*hours_elapsed);
                }
            }

            // Verify observed text SHA-256 & cursor grapheme if recorded (detects hidden edits!)
            if let Some(expected_sha) = &ev.observed_text_sha256 {
                let actual_sha = buf.text_sha256();
                if actual_sha != *expected_sha {
                    hidden_edits += 1;
                    failure_reasons.push(format!(
                        "Hidden edit / hash divergence at seq {}: expected {}, replayed {}",
                        ev.seq, expected_sha, actual_sha
                    ));
                }
            }
            if let Some(expected_cur) = ev.observed_cursor_grapheme {
                if buf.cursor_grapheme() != expected_cur {
                    hidden_edits += 1;
                    failure_reasons.push(format!(
                        "Cursor divergence at seq {}: expected {}, replayed {}",
                        ev.seq,
                        expected_cur,
                        buf.cursor_grapheme()
                    ));
                }
            }
        }

        // Verify private tokens never entered the vault
        for ptok in &private_typed_tokens {
            if vault.contains_term_anywhere(ptok) {
                private_leakages += 1;
                failure_reasons.push(format!("Private token '{}' persisted in vault", ptok));
            }
        }
        for purged in &purged_terms {
            if vault.contains_term_anywhere(purged) {
                post_purge_residues += 1;
                failure_reasons.push(format!("Purged term '{}' still present in vault", purged));
            }
        }

        let credited_saved: usize = attributions
            .iter()
            .filter(|a| !a.undone)
            .map(|a| a.net_graphemes_saved)
            .sum();
        let accepted_count = attributions.iter().filter(|a| !a.undone).count();
        let undone_count = attributions.iter().filter(|a| a.undone).count();
        let denom = manual_graphemes + credited_saved;
        let ratio = if denom == 0 {
            0.0
        } else {
            credited_saved as f64 / denom as f64
        };

        let recomputed_report = KeystrokeCreditReport {
            session_id: session.session_id.clone(),
            source_kind: session.source_kind,
            is_simulated: matches!(session.source_kind, TraceSourceKind::SimulatedEvaluation),
            total_events: session.events.len(),
            manual_graphemes_typed: manual_graphemes,
            accepted_completions: accepted_count,
            undone_completions: undone_count,
            rejected_batches,
            cancelled_batches,
            credited_graphemes_saved: credited_saved,
            final_document_graphemes: buf.grapheme_len(),
            final_document_sha256: buf.text_sha256(),
            keystroke_savings_ratio: ratio,
            attributions,
        };

        // Cross-check against reported_summary if supplied
        if let Some(reported) = &session.reported_summary {
            if reported.credited_graphemes_saved != recomputed_report.credited_graphemes_saved {
                misattributed_accepts += 1;
                failure_reasons.push(format!(
                    "Reported credited_graphemes_saved ({}) != recomputed ({})",
                    reported.credited_graphemes_saved, recomputed_report.credited_graphemes_saved
                ));
            }
            if reported.accepted_completions != recomputed_report.accepted_completions {
                misattributed_accepts += 1;
                failure_reasons.push(format!(
                    "Reported accepted_completions ({}) != recomputed ({})",
                    reported.accepted_completions, recomputed_report.accepted_completions
                ));
            }
            if reported.final_document_sha256 != recomputed_report.final_document_sha256 {
                hidden_edits += 1;
                failure_reasons.push(format!(
                    "Reported final_document_sha256 ({}) != recomputed ({})",
                    reported.final_document_sha256, recomputed_report.final_document_sha256
                ));
            }
        }

        let valid = hidden_edits == 0
            && misattributed_accepts == 0
            && private_leakages == 0
            && post_purge_residues == 0
            && failure_reasons.is_empty();

        Ok(ReplayVerificationOutcome {
            session_id: session.session_id.clone(),
            recomputed_report,
            events_replayed: session.events.len(),
            hidden_edits_detected: hidden_edits,
            misattributed_accepts_detected: misattributed_accepts,
            private_leakages_detected: private_leakages,
            post_purge_residues_detected: post_purge_residues,
            valid,
            failure_reasons,
        })
    }

    fn learn_tail(
        buf: &mut IncrementalBuffer,
        ctx: &FieldContext,
        vault: &mut PersonalVault,
        ts_sec: u64,
    ) {
        let left = buf.left_context_window(96);
        if let Some(last) = left.split_whitespace().last() {
            let clean = last.trim_matches(|c: char| !c.is_alphanumeric() && c != '_');
            if clean.len() >= 2 {
                let _ = vault.learn_term(ctx, clean, None, ts_sec, 1.0);
            }
        }
    }
}
