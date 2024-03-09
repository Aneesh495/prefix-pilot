use crate::radix_trie::CompactRadixTrie;
use pp_types::{sha256_hex, ErrorCode, PrefixPilotError, Result};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

pub const PACKED_TRIE_MAGIC: &[u8; 8] = b"PPTRIE01";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrieMemoryAudit {
    pub entry_count: usize,
    pub node_count: usize,
    pub serialized_bytes: usize,
    pub bytes_per_entry: usize,
    pub payload_sha256: String,
}

/// Compact binary envelope (`PPTRIE01` + SHA-256 + JSON/compressed node table)
/// for deterministic trie persistence, checksum verification, and memory auditing.
pub struct PackedTrieCodec;

impl PackedTrieCodec {
    pub fn encode(trie: &CompactRadixTrie) -> Result<(Vec<u8>, TrieMemoryAudit)> {
        let payload = serde_json::to_vec(trie)?;
        let sha = sha256_hex(&payload);
        let mut out = Vec::with_capacity(8 + 64 + payload.len());
        out.extend_from_slice(PACKED_TRIE_MAGIC);
        out.extend_from_slice(sha.as_bytes());
        out.extend_from_slice(&payload);

        let audit = TrieMemoryAudit {
            entry_count: trie.len(),
            node_count: trie.node_count(),
            serialized_bytes: out.len(),
            bytes_per_entry: out.len() / trie.len().max(1),
            payload_sha256: sha,
        };
        Ok((out, audit))
    }

    pub fn decode(bytes: &[u8]) -> Result<CompactRadixTrie> {
        if bytes.len() < 72 || &bytes[0..8] != PACKED_TRIE_MAGIC {
            return Err(PrefixPilotError::new(
                ErrorCode::IntegrityViolation,
                "invalid packed trie header magic",
            ));
        }
        let expected_sha = std::str::from_utf8(&bytes[8..72]).map_err(|_| {
            PrefixPilotError::new(ErrorCode::IntegrityViolation, "invalid packed trie checksum")
        })?;
        let payload = &bytes[72..];
        let actual_sha = sha256_hex(payload);
        if actual_sha != expected_sha {
            return Err(PrefixPilotError::new(
                ErrorCode::IntegrityViolation,
                format!(
                    "packed trie checksum mismatch: expected {}, got {}",
                    expected_sha, actual_sha
                ),
            ));
        }
        let trie: CompactRadixTrie = serde_json::from_slice(payload)?;
        Ok(trie)
    }

    pub fn save_atomic(trie: &CompactRadixTrie, path: &Path) -> Result<TrieMemoryAudit> {
        let (bytes, audit) = Self::encode(trie)?;
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let tmp = path.with_extension("tmp");
        fs::write(&tmp, &bytes)?;
        fs::rename(&tmp, path)?;
        Ok(audit)
    }

    pub fn load_verified(path: &Path) -> Result<CompactRadixTrie> {
        let bytes = fs::read(path)?;
        Self::decode(&bytes)
    }
}
