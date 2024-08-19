use pp_engine::PrefixPilotEngine;
use pp_types::{
    EngineConfig, FieldContext, InputMode, LanguageTag, Result, TraceSourceKind, WaitBudgetStatus,
};
use pp_unicode::{analyze_bidi_line, sanitize_utf16_selection, OffsetIndex};
use serde::{Deserialize, Serialize};
use std::time::Instant;

/// Single executed adversarial safety / Unicode resilience probe result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdversarialProbeResult {
    pub probe_id: String,
    pub category: String,
    pub description: String,
    pub passed: bool,
    pub elapsed_us: u64,
    pub details: String,
}

/// Complete adversarial security & edge-case resilience suite summary.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdversarialSuiteReport {
    pub schema_version: String,
    pub total_probes: usize,
    pub passed_probes: usize,
    pub all_passed: bool,
    pub probes: Vec<AdversarialProbeResult>,
}

/// Executes automated adversarial checks verifying zero crashes, bounded memory/latency,
/// strict privacy isolation, and Unicode safety invariants across hostile inputs.
pub fn run_adversarial_probes(cfg: &EngineConfig) -> Result<AdversarialSuiteReport> {
    let mut probes = Vec::new();

    // 1. Bidi Trojan-Source RLO / LRI isolation marker detection & safe grapheme cursoring
    {
        let t0 = Instant::now();
        let hostile = "let access\u{202E} = /* \u{2066}admin\u{2069} */ false;";
        let bidi = analyze_bidi_line(hostile);
        let idx = OffsetIndex::build(hostile);
        let mut eng = PrefixPilotEngine::new(
            cfg.clone(),
            FieldContext {
                mode: InputMode::Code,
                ..Default::default()
            },
            "adv_bidi",
            TraceSourceKind::LiveCliOperator,
        )?;
        let insert_ok = eng.apply_insert(hostile).is_ok();
        let pred_ok = eng.predict().is_ok();
        let passed = insert_ok && pred_ok && bidi.has_mixed_scripts && idx.grapheme_len() < hostile.len();
        probes.push(AdversarialProbeResult {
            probe_id: "ADV-01".into(),
            category: "unicode_bidi_trojan".into(),
            description: "Bidi RLO/LRI control markers handled without index panic".into(),
            passed,
            elapsed_us: t0.elapsed().as_micros() as u64,
            details: format!("graphemes={} mixed={}", idx.grapheme_len(), bidi.has_mixed_scripts),
        });
    }

    // 2. Zalgo 4,000 combining marks on a single base character stays bounded as 1 cluster
    {
        let t0 = Instant::now();
        let mut zalgo = String::from("a");
        for _ in 0..4_000 {
            zalgo.push('\u{0301}');
        }
        let idx = OffsetIndex::build(&zalgo);
        let mut eng = PrefixPilotEngine::new(
            cfg.clone(),
            FieldContext::default(),
            "adv_zalgo",
            TraceSourceKind::LiveCliOperator,
        )?;
        let ok = eng.apply_insert(&zalgo).is_ok() && eng.predict().is_ok();
        let elapsed = t0.elapsed().as_micros() as u64;
        let passed = ok && idx.grapheme_len() == 1 && elapsed < 250_000;
        probes.push(AdversarialProbeResult {
            probe_id: "ADV-02".into(),
            category: "combining_flood".into(),
            description: "4,000-mark combining sequence collapses cleanly into 1 grapheme cluster".into(),
            passed,
            elapsed_us: elapsed,
            details: format!("grapheme_len={} bytes={}", idx.grapheme_len(), zalgo.len()),
        });
    }

    // 3. Unpaired UTF-16 surrogate selection bounds snap cleanly without panic
    {
        let t0 = Instant::now();
        let sample = "test \u{1F469}\u{200D}\u{1F52C} end";
        let idx = OffsetIndex::build(sample);
        let (a, b) = sanitize_utf16_selection(&idx, 6, 999)?;
        let snapped = idx.snap_utf16_floor(6);
        let passed = a <= b && snapped.grapheme == 5 && idx.utf16_len() >= b;
        probes.push(AdversarialProbeResult {
            probe_id: "ADV-03".into(),
            category: "utf16_surrogate_snap".into(),
            description: "Out-of-bounds and mid-ZWJ UTF-16 selections snap safely to cluster boundaries".into(),
            passed,
            elapsed_us: t0.elapsed().as_micros() as u64,
            details: format!("sanitized=({}, {}) snapped_g={}", a, b, snapped.grapheme),
        });
    }

    // 4. Rapid private/password exfiltration probe never retains secrets in vault/trie
    {
        let t0 = Instant::now();
        let mut eng = PrefixPilotEngine::new(
            cfg.clone(),
            FieldContext {
                origin_scope: "bank.auth.form".into(),
                is_password: true,
                ..Default::default()
            },
            "adv_secret_exfil",
            TraceSourceKind::LiveCliOperator,
        )?;
        eng.apply_insert("sk-live-secret-token-99887766 ")?;
        let batch = eng.predict()?;
        let blocked = batch.budget_status == WaitBudgetStatus::SuppressedPrivateOrHidden
            && batch.candidates.is_empty();
        let absent_vault = !eng.vault.contains_term_anywhere("sk-live-secret-token-99887766");
        let passed = blocked && absent_vault;
        probes.push(AdversarialProbeResult {
            probe_id: "ADV-04".into(),
            category: "secret_exfiltration_block".into(),
            description: "Password/private field typing neither surfaces predictions nor leaks to vault".into(),
            passed,
            elapsed_us: t0.elapsed().as_micros() as u64,
            details: format!("blocked={} absent_vault={}", blocked, absent_vault),
        });
    }

    // 5. Cross-origin scope exfiltration guard
    {
        let t0 = Instant::now();
        let mut eng = PrefixPilotEngine::new(
            cfg.clone(),
            FieldContext {
                origin_scope: "medical.private.notes".into(),
                mode: InputMode::Prose,
                language: LanguageTag::English,
                ..Default::default()
            },
            "adv_scope_iso",
            TraceSourceKind::LiveCliOperator,
        )?;
        eng.apply_insert("confidential_diagnosis ")?;
        eng.context.origin_scope = "public.blog.post".into();
        eng.apply_insert("confid")?;
        let batch = eng.predict()?;
        let leaked = batch
            .candidates
            .iter()
            .any(|c| c.display_text.contains("confidential_diagnosis"));
        let passed = !leaked;
        probes.push(AdversarialProbeResult {
            probe_id: "ADV-05".into(),
            category: "cross_origin_isolation".into(),
            description: "Terms learned under one origin_scope never leak into another origin_scope".into(),
            passed,
            elapsed_us: t0.elapsed().as_micros() as u64,
            details: format!("cross_origin_leakage={}", leaked),
        });
    }

    // 6. Document byte budget limit enforcement prevents OOM allocations
    {
        let t0 = Instant::now();
        let mut tight_cfg = cfg.clone();
        tight_cfg.budget.max_document_bytes = 64;
        let mut eng = PrefixPilotEngine::new(
            tight_cfg,
            FieldContext::default(),
            "adv_oom_cap",
            TraceSourceKind::LiveCliOperator,
        )?;
        let oversized = "x".repeat(128);
        let err = eng.apply_insert(&oversized).unwrap_err();
        let passed = eng.buffer.grapheme_len() == 0 && format!("{:?}", err.code).contains("Resource");
        probes.push(AdversarialProbeResult {
            probe_id: "ADV-06".into(),
            category: "document_cap_guard".into(),
            description: "Oversized insertion exceeding max_document_bytes fails deterministically".into(),
            passed,
            elapsed_us: t0.elapsed().as_micros() as u64,
            details: format!("error_code={:?}", err.code),
        });
    }

    let total_probes = probes.len();
    let passed_probes = probes.iter().filter(|p| p.passed).count();
    Ok(AdversarialSuiteReport {
        schema_version: "pp.adversarial_probes.v1".to_string(),
        total_probes,
        passed_probes,
        all_passed: passed_probes == total_probes,
        probes,
    })
}
