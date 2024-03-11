use crate::vault::PersonalVault;
use pp_types::{
    sha256_hex, ErrorCode, FieldContext, PrefixPilotError, PrivacyPolicy, Result,
};
use serde::{Deserialize, Serialize};
use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum WalOp {
    Learn {
        ctx: FieldContext,
        term: String,
        prev_token: Option<String>,
        ts_sec: u64,
        weight_delta: f64,
    },
    Rollback {
        origin_scope: String,
        term: String,
        prev_token: Option<String>,
        weight_delta: f64,
    },
    Purge {
        origin_scope: Option<String>,
        term: Option<String>,
        purge_all: bool,
    },
    Age {
        hours_elapsed: f64,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WalRecord {
    pub seq: u64,
    pub op: WalOp,
    pub record_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WalRecoveryReport {
    pub records_replayed: usize,
    pub truncated_partial_tail_bytes: usize,
    pub skipped_corrupt_lines: usize,
    pub final_entries: usize,
}

/// Append-only Write-Ahead Log protecting `PersonalVault` against partial-write
/// crashes and enabling deterministic checkpoint compaction.
pub struct VaultWal {
    wal_path: std::path::PathBuf,
    next_seq: u64,
}

impl VaultWal {
    pub fn open(wal_path: impl AsRef<Path>) -> Result<Self> {
        let wal_path = wal_path.as_ref().to_path_buf();
        if let Some(parent) = wal_path.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut next_seq = 1u64;
        if wal_path.exists() {
            let file = fs::File::open(&wal_path)?;
            for line in BufReader::new(file).lines().map_while(|l| l.ok()) {
                if let Ok(rec) = serde_json::from_str::<WalRecord>(&line) {
                    next_seq = next_seq.max(rec.seq + 1);
                }
            }
        }
        Ok(Self { wal_path, next_seq })
    }

    pub fn append(&mut self, op: WalOp) -> Result<u64> {
        let seq = self.next_seq;
        self.next_seq += 1;
        let op_bytes = serde_json::to_vec(&op)?;
        let record_sha256 = sha256_hex(&op_bytes);
        let rec = WalRecord {
            seq,
            op,
            record_sha256,
        };
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.wal_path)?;
        let encoded = serde_json::to_string(&rec)?;
        writeln!(file, "{}", encoded)?;
        file.flush()?;
        Ok(seq)
    }

    /// Replays all valid WAL records onto `vault`, safely ignoring any incomplete
    /// trailing line left by a mid-write crash.
    pub fn recover_into(
        wal_path: &Path,
        policy: PrivacyPolicy,
        snapshot_path: Option<&Path>,
    ) -> Result<(PersonalVault, WalRecoveryReport)> {
        let mut vault = match snapshot_path {
            Some(p) if p.exists() => PersonalVault::load_verified(p, policy)?,
            _ => PersonalVault::new(policy),
        };
        if !wal_path.exists() {
            return Ok((
                vault,
                WalRecoveryReport {
                    records_replayed: 0,
                    truncated_partial_tail_bytes: 0,
                    skipped_corrupt_lines: 0,
                    final_entries: 0,
                },
            ));
        }

        let raw = fs::read_to_string(wal_path)?;
        let mut replayed = 0usize;
        let mut skipped = 0usize;
        let mut truncated_bytes = 0usize;
        let lines: Vec<&str> = raw.split('\n').collect();

        for (idx, line) in lines.iter().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let is_last = idx == lines.len() - 1 && !raw.ends_with('\n');
            match serde_json::from_str::<WalRecord>(trimmed) {
                Ok(rec) => {
                    let expected = sha256_hex(&serde_json::to_vec(&rec.op)?);
                    if expected != rec.record_sha256 {
                        if is_last {
                            truncated_bytes += trimmed.len();
                            continue;
                        }
                        return Err(PrefixPilotError::new(
                            ErrorCode::VaultCorrupted,
                            format!("WAL checksum mismatch at seq {}", rec.seq),
                        ));
                    }
                    match rec.op {
                        WalOp::Learn {
                            ctx,
                            term,
                            prev_token,
                            ts_sec,
                            weight_delta,
                        } => {
                            let _ = vault.learn_term(
                                &ctx,
                                &term,
                                prev_token.as_deref(),
                                ts_sec,
                                weight_delta,
                            )?;
                        }
                        WalOp::Rollback {
                            origin_scope,
                            term,
                            prev_token,
                            weight_delta,
                        } => {
                            vault.rollback_term(
                                &origin_scope,
                                &term,
                                prev_token.as_deref(),
                                weight_delta,
                            );
                        }
                        WalOp::Purge {
                            origin_scope,
                            term,
                            purge_all,
                        } => {
                            let _ = vault.purge(
                                origin_scope.as_deref(),
                                term.as_deref(),
                                purge_all,
                            );
                        }
                        WalOp::Age { hours_elapsed } => {
                            let _ = vault.age_entries(hours_elapsed);
                        }
                    }
                    replayed += 1;
                }
                Err(_) if is_last => {
                    truncated_bytes += trimmed.len();
                }
                Err(_) => {
                    skipped += 1;
                }
            }
        }

        let final_entries = vault.total_entries();
        Ok((
            vault,
            WalRecoveryReport {
                records_replayed: replayed,
                truncated_partial_tail_bytes: truncated_bytes,
                skipped_corrupt_lines: skipped,
                final_entries,
            },
        ))
    }

    /// Compacts WAL into an atomic snapshot and truncates the WAL cleanly.
    pub fn compact(&mut self, vault: &PersonalVault, snapshot_path: &Path) -> Result<String> {
        let sha = vault.save_atomic(snapshot_path)?;
        fs::write(&self.wal_path, b"")?;
        self.next_seq = 1;
        Ok(sha)
    }
}
