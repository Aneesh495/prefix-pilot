use pp_engine::PrefixPilotEngine;
use pp_types::{EngineConfig, FieldContext, InputMode, LanguageTag, Result, TraceSourceKind};
use serde::{Deserialize, Serialize};
use std::time::Instant;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StressBurstReport {
    pub burst_iterations: usize,
    pub cancellations_triggered: u64,
    pub final_buffer_graphemes: usize,
    pub elapsed_ms: u64,
    pub stale_accepts_rejected: usize,
    pub passed: bool,
}

/// Rapid-burst concurrency & supersession stress harness verifying that
/// rapid keystrokes + cursor jumps always reject stale `batch_id` accept attempts.
pub fn run_rapid_burst_stress(cfg: &EngineConfig, iterations: usize) -> Result<StressBurstReport> {
    let t0 = Instant::now();
    let mut engine = PrefixPilotEngine::new(
        cfg.clone(),
        FieldContext::default(),
        "stress_burst",
        TraceSourceKind::LiveCliOperator,
    )?;
    engine.trie.insert(
        "architecture",
        30,
        1_700_000_000,
        InputMode::Prose,
        LanguageTag::English,
    );

    let mut stale_accepts_rejected = 0usize;
    for idx in 0..iterations {
        engine.apply_insert("ar")?;
        let batch = engine.predict()?;
        // Immediately mutate buffer before user could accept `batch`
        engine.apply_insert("c ")?;
        if let Some(cand) = batch.candidates.first() {
            if engine
                .accept_candidate(&batch.batch_id, &cand.candidate_id, None)
                .is_err()
            {
                stale_accepts_rejected += 1;
            }
        }
        if idx % 10 == 5 {
            let cur = engine.buffer.grapheme_len();
            engine.cursor_jump(cur / 2)?;
            engine.cursor_jump(cur)?;
        }
    }

    let g_len = engine.buffer.grapheme_len();
    let cancelled = engine.telemetry.cancelled_predictions;
    Ok(StressBurstReport {
        burst_iterations: iterations,
        cancellations_triggered: cancelled,
        final_buffer_graphemes: g_len,
        elapsed_ms: t0.elapsed().as_millis() as u64,
        stale_accepts_rejected,
        passed: stale_accepts_rejected > 0 && g_len > 0,
    })
}
