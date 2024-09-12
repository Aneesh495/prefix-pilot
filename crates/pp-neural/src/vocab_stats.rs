use crate::tokenizer::{HybridTokenizer, BYTE_BASE_OFFSET, MERGE_BASE_OFFSET};
use pp_types::{InputMode, LanguageTag};
use pp_unicode::IncrementalBuffer;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModeTokenStats {
    pub mode: InputMode,
    pub language: LanguageTag,
    pub total_bytes: usize,
    pub total_graphemes: usize,
    pub total_tokens: usize,
    pub byte_fallback_tokens: usize,
    pub bpe_merged_tokens: usize,
    pub tokens_per_grapheme: f64,
    pub byte_fallback_rate: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TokenizerAuditReport {
    pub vocab_size: usize,
    pub learned_merges: usize,
    pub slice_stats: Vec<ModeTokenStats>,
    pub roundtrip_lossless_verified: bool,
}

/// Evaluates `HybridTokenizer` fertility, byte-fallback rate, and lossless UTF-8
/// roundtrip fidelity across diverse modes and scripts.
pub fn audit_tokenizer(
    tokenizer: &HybridTokenizer,
    samples: &[(&str, InputMode, LanguageTag)],
) -> TokenizerAuditReport {
    let mut slice_stats = Vec::new();
    let mut lossless = true;

    for &(txt, mode, lang) in samples {
        let ids = tokenizer.encode_raw(txt);
        let decoded = tokenizer.decode_bytes(&ids);
        if decoded != txt.as_bytes() {
            lossless = false;
        }
        let g_len = IncrementalBuffer::count_graphemes(txt).max(1);
        let byte_fallback_tokens = ids
            .iter()
            .filter(|&&id| (BYTE_BASE_OFFSET..MERGE_BASE_OFFSET).contains(&id))
            .count();
        let bpe_merged_tokens = ids.iter().filter(|&&id| id >= MERGE_BASE_OFFSET).count();

        slice_stats.push(ModeTokenStats {
            mode,
            language: lang,
            total_bytes: txt.len(),
            total_graphemes: g_len,
            total_tokens: ids.len(),
            byte_fallback_tokens,
            bpe_merged_tokens,
            tokens_per_grapheme: ids.len() as f64 / g_len as f64,
            byte_fallback_rate: byte_fallback_tokens as f64 / (ids.len().max(1) as f64),
        });
    }

    TokenizerAuditReport {
        vocab_size: tokenizer.vocab_size,
        learned_merges: tokenizer.merges.len(),
        slice_stats,
        roundtrip_lossless_verified: lossless,
    }
}
