use crate::corpus::CorpusDocument;
use crate::scrubber::CorpusScrubber;
use pp_types::{ErrorCode, InputMode, LanguageTag, PrefixPilotError, Result};
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardedIngestStats {
    pub shards_emitted: usize,
    pub total_bytes_read: usize,
    pub findings_scrubbed: usize,
}

/// Streaming bounded-memory corpus reader that splits large local files into
/// clean, PII-scrubbed `CorpusDocument` shards without loading multi-hundred-MB
/// files into memory all at once.
pub struct ShardedCorpusReader {
    pub max_shard_bytes: usize,
    pub max_total_bytes: usize,
}

impl Default for ShardedCorpusReader {
    fn default() -> Self {
        Self {
            max_shard_bytes: 32 * 1024,
            max_total_bytes: 64 * 1024 * 1024,
        }
    }
}

impl ShardedCorpusReader {
    pub fn stream_file_into_shards(
        &self,
        path: &Path,
        base_doc_id: &str,
        author_id: &str,
        license: &str,
        permission_cleared: bool,
        mode: InputMode,
        language: LanguageTag,
        split: &str,
    ) -> Result<(Vec<CorpusDocument>, ShardedIngestStats)> {
        if !permission_cleared {
            return Err(PrefixPilotError::new(
                ErrorCode::CorpusUnauthorized,
                "refusing to stream uncleared corpus file",
            ));
        }
        let file = File::open(path)?;
        let reader = BufReader::new(file);
        let mut docs = Vec::new();
        let mut curr = String::new();
        let mut total_bytes = 0usize;
        let mut scrubbed_count = 0usize;
        let mut shard_idx = 0usize;

        for line_res in reader.lines() {
            let line = line_res?;
            total_bytes += line.len() + 1;
            if total_bytes > self.max_total_bytes {
                return Err(PrefixPilotError::new(
                    ErrorCode::ResourceLimitExceeded,
                    format!(
                        "corpus stream exceeded max_total_bytes ({})",
                        self.max_total_bytes
                    ),
                ));
            }
            let scrub = CorpusScrubber::scrub(&line);
            scrubbed_count += scrub.findings.len();
            curr.push_str(&scrub.sanitized_text);
            curr.push('\n');

            if curr.len() >= self.max_shard_bytes {
                shard_idx += 1;
                docs.push(CorpusDocument {
                    doc_id: format!("{}_shard_{:03}", base_doc_id, shard_idx),
                    author_id: author_id.to_string(),
                    license: license.to_string(),
                    permission_cleared: true,
                    mode,
                    language,
                    timestamp_epoch_sec: 1_700_000_000 + shard_idx as u64,
                    split: split.to_string(),
                    text: std::mem::take(&mut curr),
                });
            }
        }

        if !curr.trim().is_empty() {
            shard_idx += 1;
            docs.push(CorpusDocument {
                doc_id: format!("{}_shard_{:03}", base_doc_id, shard_idx),
                author_id: author_id.to_string(),
                license: license.to_string(),
                permission_cleared: true,
                mode,
                language,
                timestamp_epoch_sec: 1_700_000_000 + shard_idx as u64,
                split: split.to_string(),
                text: curr,
            });
        }

        Ok((
            docs,
            ShardedIngestStats {
                shards_emitted: shard_idx,
                total_bytes_read: total_bytes,
                findings_scrubbed: scrubbed_count,
            },
        ))
    }
}
