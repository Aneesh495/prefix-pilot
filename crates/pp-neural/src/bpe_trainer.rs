use crate::tokenizer::{BpeMerge, HybridTokenizer, BYTE_BASE_OFFSET, MERGE_BASE_OFFSET};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum PreTokClass {
    AsciiAlpha,
    AsciiDigit,
    Whitespace,
    Punctuation,
    NonAscii,
}

/// Script- and class-isolated pre-tokenizer preventing subword merges from
/// crossing whitespace, punctuation, or ASCII/Unicode script boundaries.
pub struct PreTokenizer;

impl PreTokenizer {
    pub fn split_chunks(text: &str) -> Vec<&str> {
        if text.is_empty() {
            return Vec::new();
        }
        let mut chunks = Vec::new();
        let mut start = 0usize;
        let mut prev_cls: Option<PreTokClass> = None;

        for (b_idx, ch) in text.char_indices() {
            let cls = if ch.is_whitespace() {
                PreTokClass::Whitespace
            } else if ch.is_ascii_alphabetic() || ch == '_' {
                PreTokClass::AsciiAlpha
            } else if ch.is_ascii_digit() {
                PreTokClass::AsciiDigit
            } else if ch.is_ascii_punctuation() {
                PreTokClass::Punctuation
            } else {
                PreTokClass::NonAscii
            };
            if let Some(p) = prev_cls {
                if p != cls || cls == PreTokClass::Punctuation {
                    chunks.push(&text[start..b_idx]);
                    start = b_idx;
                }
            }
            prev_cls = Some(cls);
        }
        if start < text.len() {
            chunks.push(&text[start..]);
        }
        chunks
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BpeTrainingReport {
    pub target_vocab_size: usize,
    pub learned_merges: usize,
    pub unique_pre_chunks: usize,
    pub final_compression_ratio: f64,
}

/// Trains a `HybridTokenizer` respecting `PreTokenizer` chunk boundaries so
/// learned subwords stay linguistically coherent.
pub struct StreamingBpeTrainer;

impl StreamingBpeTrainer {
    pub fn train(docs: &[&str], target_vocab_size: usize, min_freq: usize) -> (HybridTokenizer, BpeTrainingReport) {
        let vocab = target_vocab_size.max(MERGE_BASE_OFFSET);
        let max_merges = vocab - MERGE_BASE_OFFSET;

        let mut chunk_freqs: HashMap<String, usize> = HashMap::new();
        let mut raw_bytes = 0usize;
        for doc in docs {
            raw_bytes += doc.len();
            for chunk in PreTokenizer::split_chunks(doc) {
                if chunk.len() >= 2 && chunk.len() <= 48 {
                    *chunk_freqs.entry(chunk.to_string()).or_insert(0) += 1;
                }
            }
        }

        let mut words: Vec<(Vec<usize>, usize)> = chunk_freqs
            .iter()
            .map(|(w, &f)| {
                let ids: Vec<usize> = w.as_bytes().iter().map(|&b| BYTE_BASE_OFFSET + b as usize).collect();
                (ids, f)
            })
            .collect();

        let mut id_to_bytes = vec![Vec::new(); vocab];
        for b in 0..256 {
            id_to_bytes[BYTE_BASE_OFFSET + b] = vec![b as u8];
        }
        let mut merges = Vec::new();

        for step in 0..max_merges {
            let mut pair_counts: HashMap<(usize, usize), usize> = HashMap::new();
            for (seq, freq) in &words {
                for w in seq.windows(2) {
                    *pair_counts.entry((w[0], w[1])).or_insert(0) += *freq;
                }
            }
            let best = pair_counts
                .into_iter()
                .filter(|(_, c)| *c >= min_freq.max(2))
                .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0)));
            let Some(((left, right), _)) = best else {
                break;
            };

            let merged_id = MERGE_BASE_OFFSET + step;
            let mut merged_bytes = id_to_bytes[left].clone();
            merged_bytes.extend_from_slice(&id_to_bytes[right]);
            id_to_bytes[merged_id] = merged_bytes.clone();
            merges.push(BpeMerge {
                left,
                right,
                merged_id,
                bytes: merged_bytes,
            });

            for (seq, _) in &mut words {
                if seq.len() < 2 {
                    continue;
                }
                let mut i = 0usize;
                let mut next = Vec::with_capacity(seq.len());
                while i < seq.len() {
                    if i + 1 < seq.len() && seq[i] == left && seq[i + 1] == right {
                        next.push(merged_id);
                        i += 2;
                    } else {
                        next.push(seq[i]);
                        i += 1;
                    }
                }
                *seq = next;
            }
        }

        let mut tok = HybridTokenizer::new_byte_only(vocab);
        tok.merges = merges;
        tok.rebuild_tables();

        let encoded_tokens: usize = docs.iter().map(|d| tok.encode_raw(d).len()).sum();
        let ratio = raw_bytes.max(1) as f64 / (encoded_tokens.max(1) as f64);

        let report = BpeTrainingReport {
            target_vocab_size: vocab,
            learned_merges: tok.merges.len(),
            unique_pre_chunks: chunk_freqs.len(),
            final_compression_ratio: ratio,
        };
        (tok, report)
    }
}
