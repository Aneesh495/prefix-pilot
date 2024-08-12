use pp_types::{ErrorCode, PrefixPilotError, Result};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};

pub const KV_BLOCK_TOKENS: usize = 16;

/// Single fixed-size physical KV memory block holding `KV_BLOCK_TOKENS` token slots
/// per layer, with reference count enabling copy-on-write prefix sharing across beams/tabs.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhysicalKvBlock {
    pub block_id: usize,
    pub d_model: usize,
    pub filled_tokens: usize,
    pub ref_count: usize,
    pub keys: Vec<f32>,
    pub values: Vec<f32>,
}

impl PhysicalKvBlock {
    pub fn new(block_id: usize, d_model: usize) -> Self {
        let cap = KV_BLOCK_TOKENS * d_model;
        Self {
            block_id,
            d_model,
            filled_tokens: 0,
            ref_count: 1,
            keys: vec![0.0; cap],
            values: vec![0.0; cap],
        }
    }

    pub fn is_full(&self) -> bool {
        self.filled_tokens >= KV_BLOCK_TOKENS
    }

    pub fn append_slot(&mut self, k: &[f32], v: &[f32]) -> Result<usize> {
        if self.filled_tokens >= KV_BLOCK_TOKENS {
            return Err(PrefixPilotError::new(
                ErrorCode::ResourceLimitExceeded,
                "PhysicalKvBlock is full",
            ));
        }
        if k.len() != self.d_model || v.len() != self.d_model {
            return Err(PrefixPilotError::new(
                ErrorCode::ConfigInvalid,
                "PhysicalKvBlock dimension mismatch",
            ));
        }
        let slot = self.filled_tokens;
        let off = slot * self.d_model;
        self.keys[off..off + self.d_model].copy_from_slice(k);
        self.values[off..off + self.d_model].copy_from_slice(v);
        self.filled_tokens += 1;
        Ok(slot)
    }

    pub fn read_slot(&self, slot: usize) -> Option<(&[f32], &[f32])> {
        if slot >= self.filled_tokens {
            return None;
        }
        let off = slot * self.d_model;
        Some((
            &self.keys[off..off + self.d_model],
            &self.values[off..off + self.d_model],
        ))
    }
}

/// Statistics summarizing paged block pool utilization and CoW savings.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PagedKvStats {
    pub total_blocks: usize,
    pub free_blocks: usize,
    pub allocated_blocks: usize,
    pub active_sequences: usize,
    pub shared_cow_references: usize,
    pub pool_memory_bytes: usize,
}

/// Paged KV-cache memory manager eliminating contiguous allocation waste via fixed 16-token blocks,
/// free-list block recycling, and Copy-on-Write (CoW) sequence forking for beam search.
#[derive(Debug, Clone)]
pub struct PagedKvAllocator {
    pub d_model: usize,
    pub max_blocks: usize,
    blocks: Vec<PhysicalKvBlock>,
    free_list: VecDeque<usize>,
    page_tables: HashMap<u64, Vec<usize>>,
    seq_lengths: HashMap<u64, usize>,
    next_seq_id: u64,
}

impl PagedKvAllocator {
    pub fn new(d_model: usize, max_blocks: usize) -> Self {
        let mut blocks = Vec::with_capacity(max_blocks);
        let mut free_list = VecDeque::with_capacity(max_blocks);
        for bid in 0..max_blocks {
            blocks.push(PhysicalKvBlock::new(bid, d_model));
            blocks[bid].ref_count = 0;
            free_list.push_back(bid);
        }
        Self {
            d_model,
            max_blocks,
            blocks,
            free_list,
            page_tables: HashMap::new(),
            seq_lengths: HashMap::new(),
            next_seq_id: 1,
        }
    }

    pub fn allocate_sequence(&mut self) -> u64 {
        let sid = self.next_seq_id;
        self.next_seq_id += 1;
        self.page_tables.insert(sid, Vec::new());
        self.seq_lengths.insert(sid, 0);
        sid
    }

    /// Forks an existing sequence via zero-copy CoW reference increment on all full prefix blocks.
    pub fn fork_sequence(&mut self, parent_seq_id: u64) -> Result<u64> {
        let parent_blocks = self
            .page_tables
            .get(&parent_seq_id)
            .ok_or_else(|| PrefixPilotError::new(ErrorCode::InvalidOffset, "Parent sequence missing"))?
            .clone();
        let len = *self.seq_lengths.get(&parent_seq_id).unwrap_or(&0);
        for &bid in &parent_blocks {
            self.blocks[bid].ref_count += 1;
        }
        let child_id = self.next_seq_id;
        self.next_seq_id += 1;
        self.page_tables.insert(child_id, parent_blocks);
        self.seq_lengths.insert(child_id, len);
        Ok(child_id)
    }

    /// Appends one K/V token vector to `seq_id`, allocating or CoW-cloning tail blocks on demand.
    pub fn append_token(&mut self, seq_id: u64, k: &[f32], v: &[f32]) -> Result<()> {
        let table = self
            .page_tables
            .get_mut(&seq_id)
            .ok_or_else(|| PrefixPilotError::new(ErrorCode::InvalidOffset, "Unknown sequence id"))?;

        let need_new_block = match table.last() {
            None => true,
            Some(&last_bid) => self.blocks[last_bid].is_full(),
        };

        if need_new_block {
            let new_bid = self.free_list.pop_front().ok_or_else(|| {
                PrefixPilotError::new(ErrorCode::ResourceLimitExceeded, "Paged KV pool exhausted")
            })?;
            let blk = &mut self.blocks[new_bid];
            blk.filled_tokens = 0;
            blk.ref_count = 1;
            blk.append_slot(k, v)?;
            table.push(new_bid);
        } else {
            let last_bid = *table.last().expect("checked non-empty");
            if self.blocks[last_bid].ref_count > 1 {
                // Copy-on-Write split before mutating shared tail block
                let clone_bid = self.free_list.pop_front().ok_or_else(|| {
                    PrefixPilotError::new(ErrorCode::ResourceLimitExceeded, "Paged KV CoW exhausted")
                })?;
                let src = self.blocks[last_bid].clone();
                self.blocks[last_bid].ref_count -= 1;
                self.blocks[clone_bid] = PhysicalKvBlock {
                    block_id: clone_bid,
                    d_model: src.d_model,
                    filled_tokens: src.filled_tokens,
                    ref_count: 1,
                    keys: src.keys,
                    values: src.values,
                };
                self.blocks[clone_bid].append_slot(k, v)?;
                *table.last_mut().unwrap() = clone_bid;
            } else {
                self.blocks[last_bid].append_slot(k, v)?;
            }
        }

        if let Some(len) = self.seq_lengths.get_mut(&seq_id) {
            *len += 1;
        }
        Ok(())
    }

    pub fn read_token(&self, seq_id: u64, pos: usize) -> Option<(&[f32], &[f32])> {
        let len = *self.seq_lengths.get(&seq_id)?;
        if pos >= len {
            return None;
        }
        let table = self.page_tables.get(&seq_id)?;
        let blk_idx = pos / KV_BLOCK_TOKENS;
        let slot = pos % KV_BLOCK_TOKENS;
        let bid = *table.get(blk_idx)?;
        self.blocks[bid].read_slot(slot)
    }

    pub fn free_sequence(&mut self, seq_id: u64) {
        if let Some(table) = self.page_tables.remove(&seq_id) {
            self.seq_lengths.remove(&seq_id);
            for bid in table {
                let blk = &mut self.blocks[bid];
                if blk.ref_count > 0 {
                    blk.ref_count -= 1;
                }
                if blk.ref_count == 0 {
                    blk.filled_tokens = 0;
                    self.free_list.push_back(bid);
                }
            }
        }
    }

    pub fn stats(&self) -> PagedKvStats {
        let shared = self
            .blocks
            .iter()
            .filter(|b| b.ref_count > 1)
            .map(|b| b.ref_count - 1)
            .sum();
        let bytes_per_blk = KV_BLOCK_TOKENS * self.d_model * 2 * std::mem::size_of::<f32>();
        PagedKvStats {
            total_blocks: self.max_blocks,
            free_blocks: self.free_list.len(),
            allocated_blocks: self.max_blocks - self.free_list.len(),
            active_sequences: self.page_tables.len(),
            shared_cow_references: shared,
            pool_memory_bytes: self.max_blocks * bytes_per_blk,
        }
    }
}
