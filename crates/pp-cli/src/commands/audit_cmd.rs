use pp_evidence::{audit_session_regret, audit_trace_motor_savings, run_rapid_burst_stress};
use pp_neural::{probe_transformer_attention, FluencyTransformer, HybridTokenizer};
use pp_types::{EngineConfig, InputMode, LanguageTag, Result, TraceSession};
use std::fs;
use std::path::Path;

pub fn execute_motor_audit(trace_path: &Path) -> Result<()> {
    let session: TraceSession = serde_json::from_slice(&fs::read(trace_path)?)?;
    let motor = audit_trace_motor_savings(&session);
    let regret = audit_session_regret(&session, 0.25);
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "motor_savings": motor,
            "regret_audit": regret,
        }))?
    );
    Ok(())
}

pub fn execute_burst_stress(iterations: usize) -> Result<()> {
    let cfg = EngineConfig::default();
    let rep = run_rapid_burst_stress(&cfg, iterations)?;
    println!("{}", serde_json::to_string_pretty(&rep)?);
    if !rep.passed {
        std::process::exit(2);
    }
    Ok(())
}

pub fn execute_probe_attention(text: &str) -> Result<()> {
    let cfg = EngineConfig::default();
    let model = FluencyTransformer::from_random_init(cfg.neural.clone(), 101);
    let tok = HybridTokenizer::new_byte_only(cfg.neural.vocab_size);
    let ids = tok.encode_with_tags(text, InputMode::Prose, LanguageTag::English, cfg.neural.max_seq_len);
    let labels: Vec<String> = ids
        .iter()
        .map(|&tid| {
            let b = tok.token_bytes(tid);
            if b.is_empty() {
                format!("<{}>", tid)
            } else {
                String::from_utf8_lossy(b).to_string()
            }
        })
        .collect();
    let probe = probe_transformer_attention(&model, &ids, &labels);
    println!("{}", serde_json::to_string_pretty(&probe)?);
    Ok(())
}
