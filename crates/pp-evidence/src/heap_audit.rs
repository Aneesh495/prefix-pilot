use pp_engine::PrefixPilotEngine;
use pp_neural::audit_transformer_quantization;
use pp_trie::PackedTrieCodec;
use pp_types::Result;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemorySubsystemAudit {
    pub subsystem: String,
    pub allocated_bytes: usize,
    pub budget_limit_bytes: usize,
    pub within_budget: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EngineHeapAuditReport {
    pub total_estimated_bytes: usize,
    pub budget_ceiling_bytes: usize,
    pub within_total_budget: bool,
    pub subsystems: Vec<MemorySubsystemAudit>,
    pub int8_weight_savings_ratio: f64,
}

/// Deterministic heap and storage footprint auditor verifying every Prefix Pilot
/// subsystem stays within configured memory and disk caps.
pub fn audit_engine_heap(engine: &mut PrefixPilotEngine) -> Result<EngineHeapAuditReport> {
    let (_, trie_audit) = PackedTrieCodec::encode(&engine.trie)?;
    let q_audit = audit_transformer_quantization(&engine.fluency);
    let pred_cache_bytes = engine.pred_cache.telemetry().current_bytes;
    let kv_bytes = engine.kv_cache.stats.allocated_bytes;
    let buffer_bytes = engine.buffer.byte_len() * 3; // UTF-8 + OffsetIndex boundary vectors
    let vault_bytes = engine.vault.total_entries() * 192;

    let subsystems = vec![
        MemorySubsystemAudit {
            subsystem: "fluency_transformer_f32".into(),
            allocated_bytes: q_audit.f32_weight_bytes,
            budget_limit_bytes: 16 * 1024 * 1024,
            within_budget: q_audit.f32_weight_bytes <= 16 * 1024 * 1024,
        },
        MemorySubsystemAudit {
            subsystem: "incremental_kv_cache".into(),
            allocated_bytes: kv_bytes,
            budget_limit_bytes: 16 * 1024 * 1024,
            within_budget: kv_bytes <= 16 * 1024 * 1024,
        },
        MemorySubsystemAudit {
            subsystem: "bounded_prediction_cache".into(),
            allocated_bytes: pred_cache_bytes,
            budget_limit_bytes: engine.config.budget.prediction_cache_bytes,
            within_budget: pred_cache_bytes <= engine.config.budget.prediction_cache_bytes,
        },
        MemorySubsystemAudit {
            subsystem: "compact_radix_trie".into(),
            allocated_bytes: trie_audit.serialized_bytes,
            budget_limit_bytes: 16 * 1024 * 1024,
            within_budget: trie_audit.serialized_bytes <= 16 * 1024 * 1024,
        },
        MemorySubsystemAudit {
            subsystem: "scoped_personal_vault".into(),
            allocated_bytes: vault_bytes,
            budget_limit_bytes: engine.config.privacy.max_vault_bytes,
            within_budget: vault_bytes <= engine.config.privacy.max_vault_bytes,
        },
        MemorySubsystemAudit {
            subsystem: "incremental_text_buffer".into(),
            allocated_bytes: buffer_bytes,
            budget_limit_bytes: engine.config.budget.max_document_bytes * 4,
            within_budget: buffer_bytes <= engine.config.budget.max_document_bytes * 4,
        },
    ];

    let total_estimated_bytes: usize = subsystems.iter().map(|s| s.allocated_bytes).sum();
    let budget_ceiling_bytes = 128 * 1024 * 1024;
    let within_total_budget =
        total_estimated_bytes <= budget_ceiling_bytes && subsystems.iter().all(|s| s.within_budget);

    Ok(EngineHeapAuditReport {
        total_estimated_bytes,
        budget_ceiling_bytes,
        within_total_budget,
        subsystems,
        int8_weight_savings_ratio: q_audit.compression_ratio,
    })
}
