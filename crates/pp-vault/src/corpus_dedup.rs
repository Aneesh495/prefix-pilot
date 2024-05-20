use pp_types::sha256_hex;
use serde::{Deserialize, Serialize};

/// 64-bit SimHash near-duplicate document detector preventing repeated copies
/// of user-supplied files from inflating frequency/BM25 priors.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct NearDuplicateFilter {
    seen_hashes: Vec<(String, u64)>,
    max_hamming_distance: u32,
}

impl NearDuplicateFilter {
    pub fn new(max_hamming_distance: u32) -> Self {
        Self {
            seen_hashes: Vec::new(),
            max_hamming_distance,
        }
    }

    pub fn simhash64(text: &str) -> u64 {
        let mut accum = [0i32; 64];
        let words: Vec<&str> = text.split_whitespace().collect();
        for win in words.windows(2) {
            let shingle = format!("{} {}", win[0].to_lowercase(), win[1].to_lowercase());
            let digest = sha256_hex(shingle.as_bytes());
            let h = u64::from_str_radix(&digest[..16], 16).unwrap_or(0);
            for bit in 0..64 {
                if ((h >> bit) & 1) == 1 {
                    accum[bit] += 1;
                } else {
                    accum[bit] -= 1;
                }
            }
        }
        let mut out = 0u64;
        for bit in 0..64 {
            if accum[bit] > 0 {
                out |= 1u64 << bit;
            }
        }
        out
    }

    /// Returns `Some(duplicate_doc_id)` if `text` is within `max_hamming_distance`
    /// of a previously registered document; otherwise registers it and returns `None`.
    pub fn check_and_register(&mut self, doc_id: &str, text: &str) -> Option<String> {
        let sig = Self::simhash64(text);
        for (existing_id, existing_sig) in &self.seen_hashes {
            if (sig ^ existing_sig).count_ones() <= self.max_hamming_distance {
                return Some(existing_id.clone());
            }
        }
        self.seen_hashes.push((doc_id.to_string(), sig));
        None
    }
}
