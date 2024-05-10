use crate::benchmarks::{
    G02TrainingReport, G03BenchmarkReport, G04LifecycleReport, G05EvaluationReport,
};
use pp_types::{Result, VerificationReport};
use std::fs;
use std::path::Path;

/// Renders a complete, human-auditable Markdown acceptance dossier alongside
/// the JSON verification bundle.
pub fn write_markdown_dossier(
    out_path: &Path,
    verification: &VerificationReport,
    g02: &G02TrainingReport,
    g03: &G03BenchmarkReport,
    g04: &G04LifecycleReport,
    g05: &G05EvaluationReport,
) -> Result<()> {
    let mut md = String::new();
    md.push_str(&format!("# Prefix Pilot Acceptance Dossier ({})\n\n", verification.bundle_id));
    md.push_str(&format!("- Source Revision: `{}`\n", verification.source_revision));
    md.push_str(&format!("- Config SHA-256: `{}`\n", verification.config_sha256));
    md.push_str(&format!("- Overall Status: `{}`\n\n", verification.overall_passed));

    md.push_str("## Gate Summary\n\n| Gate | Title | Passed |\n| --- | --- | --- |\n");
    for g in &verification.gates {
        md.push_str(&format!("| {:?} | {} | {} |\n", g.gate, g.title, g.passed));
    }

    md.push_str("\n## G02: Three-Seed Neural Training vs Baselines\n\n");
    md.push_str(&format!(
        "- Frequency Baseline MRR: `{:.4}`\n- N-gram Baseline MRR: `{:.4}`\n- Prefix Pilot Simulated MRR: `{:.4}`\n",
        g02.freq_baseline_mrr, g02.ngram_baseline_mrr, g02.prefix_pilot_sim_mrr
    ));
    md.push_str(&format!(
        "- Observed Demo Keystroke Savings Ratio: `{:.4}`\n- Simulated Test Savings Ratio: `{:.4}` (`{}` graphemes)\n",
        g02.observed_demo_savings_ratio, g02.simulated_test_savings_ratio, g02.simulated_credited_graphemes
    ));

    md.push_str("\n## G03: Latency, Cancellation, and Long-File Performance\n\n");
    md.push_str(&format!(
        "- Hardware: `{} {} ({} cores)`\n- Rapid p50 / p95: `{} us` / `{} us`\n- Long File ({} graphemes) p50 / p95: `{} us` / `{} us`\n- KV Prefix Reuse Ratio: `{:.3}`\n",
        g03.hardware.os,
        g03.hardware.arch,
        g03.hardware.logical_cores,
        g03.p50_latency_us,
        g03.p95_latency_us,
        g03.long_file_graphemes,
        g03.long_file_p50_us,
        g03.long_file_p95_us,
        g03.kv_cache_hit_ratio
    ));

    md.push_str("\n## G04: Lifecycle, Privacy, and Vault Purge\n\n");
    md.push_str(&format!(
        "- Accept / Reject / Undo Revoke: `{}` / `{}` / `{}`\n- Privacy Suppression (Read / Write): `{}` / `{}`\n- Selective Purge (Target Removed / Unrelated Kept): `{}` / `{}`\n",
        g04.accept_worked,
        g04.reject_worked,
        g04.undo_revoked_credit,
        g04.privacy_blocked_prediction,
        g04.privacy_blocked_learning,
        g04.selective_purge_removed_target,
        g04.selective_purge_preserved_unrelated
    ));

    md.push_str("\n## G05: Domain & Multilingual Slices\n\n| Mode | Language | Queries | MRR | Sim Savings |\n| --- | --- | --- | --- | --- |\n");
    for d in &g05.domain_metrics {
        md.push_str(&format!(
            "| {:?} | {:?} | {} | {:.3} | {:.3} |\n",
            d.mode, d.language, d.queries, d.mrr, d.simulated_savings_ratio
        ));
    }

    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(out_path, md)?;
    Ok(())
}
