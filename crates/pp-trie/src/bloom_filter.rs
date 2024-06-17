use serde::{Deserialize, Serialize};

/// Split-block / double-hashed Bloom Filter for O(1) negative membership checks
/// over large personal and domain lexicons before executing edit-distance search.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LexiconMembershipFilter {
    bits: Vec<u64>,
    num_bits: usize,
    k_hashes: u32,
    inserted_items: usize,
}

impl LexiconMembershipFilter {
    pub fn with_capacity(expected_items: usize, bits_per_item: usize) -> Self {
        let total_bits = (expected_items.max(64) * bits_per_item.max(8)).next_power_of_two();
        let words = total_bits / 64;
        Self {
            bits: vec![0u64; words],
            num_bits: total_bits,
            k_hashes: 5,
            inserted_items: 0,
        }
    }

    pub fn insert(&mut self, term: &str) {
        let (h1, h2) = fnv1a_pair(term.as_bytes());
        let mask = self.num_bits - 1;
        for i in 0..self.k_hashes {
            let bit_idx = (h1.wrapping_add((i as u64).wrapping_mul(h2)) as usize) & mask;
            self.bits[bit_idx >> 6] |= 1u64 << (bit_idx & 63);
        }
        self.inserted_items += 1;
    }

    pub fn probably_contains(&self, term: &str) -> bool {
        let (h1, h2) = fnv1a_pair(term.as_bytes());
        let mask = self.num_bits - 1;
        for i in 0..self.k_hashes {
            let bit_idx = (h1.wrapping_add((i as u64).wrapping_mul(h2)) as usize) & mask;
            if (self.bits[bit_idx >> 6] & (1u64 << (bit_idx & 63))) == 0 {
                return false;
            }
        }
        true
    }

    pub fn byte_size(&self) -> usize {
        self.bits.len() * std::mem::size_of::<u64>()
    }

    pub fn estimated_false_positive_rate(&self) -> f64 {
        let m = self.num_bits as f64;
        let k = self.k_hashes as f64;
        let n = self.inserted_items as f64;
        (1.0 - (-k * n / m).exp()).powf(k)
    }
}

fn fnv1a_pair(bytes: &[u8]) -> (u64, u64) {
    let mut h1: u64 = 0xcbf29ce484222325;
    let mut h2: u64 = 0x9e3779b97f4a7c15;
    for &b in bytes {
        h1 ^= b as u64;
        h1 = h1.wrapping_mul(0x100000001b3);
        h2 = h2.wrapping_mul(0xbf58476d1ce4e5b9) ^ (b as u64).wrapping_add(17);
    }
    (h1, h2 | 1)
}
