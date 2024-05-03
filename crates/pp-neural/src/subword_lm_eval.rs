use crate::kv_cache::IncrementalKvCache;
use crate::tensor::softmax_inplace;
use crate::tokenizer::HybridTokenizer;
use crate::transformer::FluencyTransformer;
use pp_types::{InputMode, LanguageTag, Result};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SlicePerplexity {
    pub mode: InputMode,
    pub language: LanguageTag,
    pub tokens_evaluated: usize,
    pub bytes_evaluated: usize,
    pub mean_nll_nats: f64,
    pub token_perplexity: f64,
    pub bits_per_byte: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PerplexityReport {
    pub overall_mean_nll: f64,
    pub overall_bits_per_byte: f64,
    pub slices: Vec<SlicePerplexity>,
}

/// Evaluates `FluencyTransformer` token perplexity and information-theoretic
/// bits-per-byte (BPB) across held-out slices using `IncrementalKvCache`.
pub fn evaluate_fluency_perplexity(
    model: &FluencyTransformer,
    tokenizer: &HybridTokenizer,
    docs: &[(&str, InputMode, LanguageTag)],
) -> Result<PerplexityReport> {
    let mut kv = IncrementalKvCache::new(
        model.config.n_layers,
        model.config.d_model,
        model.config.max_seq_len,
    );
    let mut slices = Vec::new();
    let mut total_nll = 0.0_f64;
    let mut total_toks = 0usize;
    let mut total_bytes = 0usize;

    for &(txt, mode, lang) in docs {
        let tokens = tokenizer.encode_with_tags(txt, mode, lang, model.config.max_seq_len);
        if tokens.len() < 5 {
            continue;
        }
        kv.reset();
        let mut doc_nll = 0.0_f64;
        let mut doc_toks = 0usize;
        for step in 3..(tokens.len() - 1) {
            let prefix = &tokens[..=step];
            let target = tokens[step + 1].min(model.config.vocab_size - 1);
            let (mut logits, _, _) = model.forward_incremental(prefix, &mut kv)?;
            softmax_inplace(&mut logits);
            let p = logits[target].max(1e-9) as f64;
            doc_nll += -p.ln();
            doc_toks += 1;
        }
        let doc_bytes = txt.len().max(1);
        let mean_nll = doc_nll / (doc_toks.max(1) as f64);
        let bpb = (doc_nll / std::f64::consts::LN_2) / (doc_bytes as f64);

        total_nll += doc_nll;
        total_toks += doc_toks;
        total_bytes += doc_bytes;

        slices.push(SlicePerplexity {
            mode,
            language: lang,
            tokens_evaluated: doc_toks,
            bytes_evaluated: doc_bytes,
            mean_nll_nats: mean_nll,
            token_perplexity: mean_nll.exp(),
            bits_per_byte: bpb,
        });
    }

    Ok(PerplexityReport {
        overall_mean_nll: total_nll / (total_toks.max(1) as f64),
        overall_bits_per_byte: (total_nll / std::f64::consts::LN_2) / (total_bytes.max(1) as f64),
        slices,
    })
}
