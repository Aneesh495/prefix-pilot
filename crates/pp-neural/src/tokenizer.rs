use pp_types::{InputMode, LanguageTag};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

pub const SPECIAL_TOKEN_COUNT: usize = 16;
pub const BOS_TOKEN: usize = 0;
pub const EOS_TOKEN: usize = 1;
pub const PAD_TOKEN: usize = 2;
pub const IME_TOKEN: usize = 3;
pub const MODE_PROSE_TOKEN: usize = 4;
pub const MODE_CODE_TOKEN: usize = 5;
pub const MODE_EMAIL_TOKEN: usize = 6;
pub const MODE_MULTI_TOKEN: usize = 7;
pub const MODE_TECH_TOKEN: usize = 8;
pub const LANG_EN_TOKEN: usize = 9;
pub const LANG_ES_TOKEN: usize = 10;
pub const LANG_FR_TOKEN: usize = 11;
pub const LANG_DE_TOKEN: usize = 12;
pub const LANG_JA_TOKEN: usize = 13;
pub const LANG_KO_TOKEN: usize = 14;
pub const LANG_AR_TOKEN: usize = 15;
pub const BYTE_BASE_OFFSET: usize = SPECIAL_TOKEN_COUNT;
pub const MERGE_BASE_OFFSET: usize = SPECIAL_TOKEN_COUNT + 256;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BpeMerge {
    pub left: usize,
    pub right: usize,
    pub merged_id: usize,
    pub bytes: Vec<u8>,
}

/// Lossless Hybrid Byte + Learned Subword BPE Tokenizer with explicit mode and
/// language prefix tags. Every arbitrary UTF-8 string encodes losslessly.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HybridTokenizer {
    pub vocab_size: usize,
    pub merges: Vec<BpeMerge>,
    #[serde(skip)]
    pair_lookup: HashMap<(usize, usize), usize>,
    #[serde(skip)]
    id_to_bytes: Vec<Vec<u8>>,
}

impl HybridTokenizer {
    pub fn new_byte_only(vocab_size: usize) -> Self {
        let mut tok = Self {
            vocab_size: vocab_size.max(MERGE_BASE_OFFSET),
            merges: Vec::new(),
            pair_lookup: HashMap::new(),
            id_to_bytes: Vec::new(),
        };
        tok.rebuild_tables();
        tok
    }

    /// Learns BPE merges exclusively from `train_docs` up to `vocab_size`.
    pub fn train_bpe(train_docs: &[&str], vocab_size: usize) -> Self {
        let target_vocab = vocab_size.max(MERGE_BASE_OFFSET);
        let num_merges = target_vocab - MERGE_BASE_OFFSET;
        let mut tok = Self::new_byte_only(target_vocab);

        // Work over capped training chunks so BPE learning runs in milliseconds
        let mut sequences: Vec<Vec<usize>> = train_docs
            .iter()
            .take(400)
            .map(|doc| {
                doc.as_bytes()
                    .iter()
                    .take(512)
                    .map(|&b| BYTE_BASE_OFFSET + b as usize)
                    .collect()
            })
            .collect();

        for step in 0..num_merges {
            let mut counts: HashMap<(usize, usize), usize> = HashMap::new();
            for seq in &sequences {
                for w in seq.windows(2) {
                    *counts.entry((w[0], w[1])).or_insert(0) += 1;
                }
            }
            let best = counts
                .into_iter()
                .filter(|(_, c)| *c >= 3)
                .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0)));
            let Some(((left, right), _)) = best else {
                break;
            };

            let merged_id = MERGE_BASE_OFFSET + step;
            let mut merged_bytes = tok.id_to_bytes[left].clone();
            merged_bytes.extend_from_slice(&tok.id_to_bytes[right]);

            tok.merges.push(BpeMerge {
                left,
                right,
                merged_id,
                bytes: merged_bytes.clone(),
            });
            tok.pair_lookup.insert((left, right), merged_id);
            if merged_id < tok.id_to_bytes.len() {
                tok.id_to_bytes[merged_id] = merged_bytes;
            } else {
                tok.id_to_bytes.push(merged_bytes);
            }

            // Apply merge across sequences
            for seq in &mut sequences {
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
        tok.rebuild_tables();
        tok
    }

    pub fn rebuild_tables(&mut self) {
        self.pair_lookup.clear();
        self.id_to_bytes = vec![Vec::new(); self.vocab_size.max(MERGE_BASE_OFFSET)];
        for b in 0..256 {
            self.id_to_bytes[BYTE_BASE_OFFSET + b] = vec![b as u8];
        }
        for m in &self.merges {
            self.pair_lookup.insert((m.left, m.right), m.merged_id);
            if m.merged_id < self.id_to_bytes.len() {
                self.id_to_bytes[m.merged_id] = m.bytes.clone();
            }
        }
    }

    pub fn mode_token(mode: InputMode) -> usize {
        match mode {
            InputMode::Prose => MODE_PROSE_TOKEN,
            InputMode::Code => MODE_CODE_TOKEN,
            InputMode::EmailForm => MODE_EMAIL_TOKEN,
            InputMode::Multilingual => MODE_MULTI_TOKEN,
            InputMode::Technical => MODE_TECH_TOKEN,
        }
    }

    pub fn lang_token(lang: LanguageTag) -> usize {
        match lang {
            LanguageTag::English => LANG_EN_TOKEN,
            LanguageTag::Spanish => LANG_ES_TOKEN,
            LanguageTag::French => LANG_FR_TOKEN,
            LanguageTag::German => LANG_DE_TOKEN,
            LanguageTag::Japanese => LANG_JA_TOKEN,
            LanguageTag::Korean => LANG_KO_TOKEN,
            LanguageTag::Arabic => LANG_AR_TOKEN,
            LanguageTag::Mixed => LANG_EN_TOKEN,
        }
    }

    pub fn encode_with_tags(
        &self,
        text: &str,
        mode: InputMode,
        lang: LanguageTag,
        max_tokens: usize,
    ) -> Vec<usize> {
        let mut raw = self.encode_raw(text);
        let budget = max_tokens.saturating_sub(3);
        if raw.len() > budget {
            let start = raw.len() - budget;
            raw = raw.split_off(start);
        }
        let mut out = Vec::with_capacity(raw.len() + 3);
        out.push(BOS_TOKEN);
        out.push(Self::mode_token(mode));
        out.push(Self::lang_token(lang));
        out.extend_from_slice(&raw);
        out
    }

    pub fn encode_raw(&self, text: &str) -> Vec<usize> {
        if text.is_empty() {
            return Vec::new();
        }
        let mut ids: Vec<usize> = text
            .as_bytes()
            .iter()
            .map(|&b| BYTE_BASE_OFFSET + b as usize)
            .collect();

        if self.merges.is_empty() {
            return ids;
        }
        // Apply learned merges greedily in rank order
        for m in &self.merges {
            if ids.len() < 2 {
                break;
            }
            let mut i = 0usize;
            let mut next = Vec::with_capacity(ids.len());
            let mut changed = false;
            while i < ids.len() {
                if i + 1 < ids.len() && ids[i] == m.left && ids[i + 1] == m.right {
                    next.push(m.merged_id);
                    i += 2;
                    changed = true;
                } else {
                    next.push(ids[i]);
                    i += 1;
                }
            }
            if changed {
                ids = next;
            }
        }
        ids
    }

    pub fn decode_bytes(&self, tokens: &[usize]) -> Vec<u8> {
        let mut bytes = Vec::new();
        for &tid in tokens {
            if tid >= BYTE_BASE_OFFSET && tid < self.id_to_bytes.len() {
                bytes.extend_from_slice(&self.id_to_bytes[tid]);
            }
        }
        bytes
    }

    pub fn decode_lossy(&self, tokens: &[usize]) -> String {
        String::from_utf8_lossy(&self.decode_bytes(tokens)).to_string()
    }

    pub fn token_bytes(&self, tid: usize) -> &[u8] {
        if tid < self.id_to_bytes.len() {
            &self.id_to_bytes[tid]
        } else {
            &[]
        }
    }
}
