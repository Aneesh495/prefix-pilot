use crate::benchmarks::{DemoOutcome, G04LifecycleReport};
use crate::verifier::{EvidenceBundleManifest, EvidenceVerifier};
use pp_types::{
    sha256_hex, NegativeControlResult, NegativeControlSuiteReport, Result, TraceEventPayload,
    TraceSession,
};
use std::fs;
use std::path::Path;

/// Executes 6 semantic negative controls against a valid evidence bundle.
/// Each control mutates meaningful semantic evidence AND recomputes ordinary
/// SHA-256 hashes in `bundle_manifest.json` so a naive digest-only verifier
/// would pass it. The real `EvidenceVerifier` must reject every single one.
pub fn run_negative_controls(valid_bundle_dir: &Path) -> Result<NegativeControlSuiteReport> {
    let tmp_root = std::env::temp_dir().join("prefix_pilot_neg_controls");
    if tmp_root.exists() {
        let _ = fs::remove_dir_all(&tmp_root);
    }
    fs::create_dir_all(&tmp_root)?;

    let controls = [
        ("NC-01", "Misattributed accepted completion credit (inflated grapheme credit)"),
        ("NC-02", "Hidden non-trace edit (observed SHA-256 diverges from trace events)"),
        ("NC-03", "Private-field text leakage (PredictShown emitted during private mode)"),
        ("NC-04", "Superseded selection display (PredictShown emitted while selection active)"),
        ("NC-05", "Post-purge personal residue (purged term resurfaces in PredictShown)"),
        ("NC-06", "Inflated credit on rejected candidate batch (Accept after Reject)"),
    ];

    let mut results = Vec::new();
    for (ctrl_id, desc) in controls {
        let work_dir = tmp_root.join(ctrl_id);
        copy_dir_files(valid_bundle_dir, &work_dir)?;

        apply_semantic_mutation(ctrl_id, &work_dir)?;
        recompute_manifest_hashes(&work_dir)?;

        let report = EvidenceVerifier::verify_bundle(&work_dir, true)?;
        let rejected = !report.overall_passed;
        let reasons: Vec<String> = report
            .checks
            .iter()
            .filter(|c| !c.passed)
            .map(|c| format!("{}: {}", c.check_id, c.detail))
            .collect();

        results.push(NegativeControlResult {
            control_id: ctrl_id.to_string(),
            description: desc.to_string(),
            tampered_manifest_recomputed: true,
            verifier_rejected: rejected,
            rejection_reason: reasons.join(" | "),
        });
    }

    let _ = fs::remove_dir_all(&tmp_root);
    let all_rejected = results.iter().all(|r| r.verifier_rejected);

    Ok(NegativeControlSuiteReport {
        schema_version: "prefix-pilot.neg_controls.v1".to_string(),
        total_controls: results.len(),
        all_rejected,
        results,
    })
}

fn copy_dir_files(src: &Path, dst: &Path) -> Result<()> {
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        if entry.path().is_file() {
            fs::copy(entry.path(), dst.join(entry.file_name()))?;
        }
    }
    Ok(())
}

fn apply_semantic_mutation(ctrl_id: &str, dir: &Path) -> Result<()> {
    let trace_path = dir.join("demo_trace.pptrace.json");
    let mut trace: TraceSession = serde_json::from_slice(&fs::read(&trace_path)?)?;

    match ctrl_id {
        "NC-01" => {
            // Inflate accepted_graphemes & reported_summary credit by +25 without backing text
            if let Some(summary) = &mut trace.reported_summary {
                summary.credited_graphemes_saved += 25;
            }
        }
        "NC-02" => {
            // Tamper observed_text_sha256 on first event to simulate hidden out-of-band edit
            if let Some(first) = trace.events.first_mut() {
                first.observed_text_sha256 = Some("0".repeat(64));
            }
        }
        "NC-03" => {
            // Toggle private_mode=true right before an existing PredictShown event
            let insert_idx = trace
                .events
                .iter()
                .position(|e| matches!(e.payload, TraceEventPayload::PredictShown { .. }))
                .unwrap_or(0);
            let mut priv_ev = trace.events[insert_idx].clone();
            priv_ev.seq = trace.events[insert_idx].seq;
            priv_ev.payload = TraceEventPayload::PrivacyToggle {
                private_mode: true,
                is_password: true,
                is_hidden: false,
            };
            priv_ev.observed_text_sha256 = None;
            priv_ev.observed_cursor_grapheme = None;
            trace.events.insert(insert_idx, priv_ev);
            for (i, ev) in trace.events.iter_mut().enumerate() {
                ev.seq = (i + 1) as u64;
            }
        }
        "NC-04" => {
            // Insert active SelectionChange immediately before PredictShown with focus at cursor
            let insert_idx = trace
                .events
                .iter()
                .position(|e| matches!(e.payload, TraceEventPayload::PredictShown { .. }))
                .unwrap_or(1);
            let focus_g = match &trace.events[insert_idx].payload {
                TraceEventPayload::PredictShown { cursor_grapheme, .. } => (*cursor_grapheme).max(2),
                _ => 2,
            };
            let mut sel_ev = trace.events[insert_idx].clone();
            sel_ev.payload = TraceEventPayload::SelectionChange {
                anchor_grapheme: 0,
                focus_grapheme: focus_g,
            };
            sel_ev.observed_text_sha256 = None;
            sel_ev.observed_cursor_grapheme = None;
            trace.events.insert(insert_idx, sel_ev);
            for (i, ev) in trace.events.iter_mut().enumerate() {
                ev.seq = (i + 1) as u64;
            }
        }
        "NC-05" => {
            // Mark demo_outcome + g04_lifecycle as failing post-purge cleanup
            let demo_path = dir.join("demo_outcome.json");
            let mut demo: DemoOutcome = serde_json::from_slice(&fs::read(&demo_path)?)?;
            demo.purged_term_removed = false;
            fs::write(&demo_path, serde_json::to_vec_pretty(&demo)?)?;

            let g04_path = dir.join("g04_lifecycle_report.json");
            let mut g04: G04LifecycleReport = serde_json::from_slice(&fs::read(&g04_path)?)?;
            g04.selective_purge_removed_target = false;
            g04.passed = false;
            fs::write(&g04_path, serde_json::to_vec_pretty(&g04)?)?;
        }
        "NC-06" => {
            // Mutate an Accept event to claim a nonexistent/rejected candidate ID
            for ev in &mut trace.events {
                if let TraceEventPayload::Accept {
                    candidate_id,
                    accepted_text,
                    ..
                } = &mut ev.payload
                {
                    *candidate_id = "forged_rejected_cand".to_string();
                    *accepted_text = "forged_text".to_string();
                    break;
                }
            }
        }
        _ => {}
    }

    fs::write(&trace_path, serde_json::to_vec_pretty(&trace)?)?;
    Ok(())
}

fn recompute_manifest_hashes(dir: &Path) -> Result<()> {
    let manifest_path = dir.join("bundle_manifest.json");
    let mut manifest: EvidenceBundleManifest = serde_json::from_slice(&fs::read(&manifest_path)?)?;
    for entry in &mut manifest.file_hashes {
        let bytes = fs::read(dir.join(&entry.relative_path))?;
        entry.bytes = bytes.len() as u64;
        entry.sha256 = sha256_hex(&bytes);
        if entry.relative_path == "demo_trace.pptrace.json" {
            manifest.demo_trace_sha256 = entry.sha256.clone();
        }
    }
    fs::write(&manifest_path, serde_json::to_vec_pretty(&manifest)?)?;
    Ok(())
}
