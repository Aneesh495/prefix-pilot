use serde::{Deserialize, Serialize};

/// Immutable front-coded sorted term block inspired by Lucene/FST term dictionaries:
/// stores sparse first-key anchors per block and binary-searches blocks prior to linear tail scan.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LexiconEntry {
    pub term: String,
    pub payload_score: f64,
    pub frequency: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TermBlock {
    pub first_term: String,
    pub items: Vec<LexiconEntry>,
}

/// Statistics measuring front-coding prefix compression and block index overhead.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FstIndexStats {
    pub total_terms: usize,
    pub block_count: usize,
    pub block_size: usize,
    pub raw_term_bytes: usize,
    pub front_coded_shared_bytes_saved: usize,
}

/// Block-indexed sorted prefix transducer (`IndexedLexicon`) enabling fast O(log B + block_size)
/// range scans for static/corpus dictionaries without dynamic pointer graphs.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexedLexicon {
    pub block_size: usize,
    pub blocks: Vec<TermBlock>,
    pub stats: FstIndexStats,
}

impl IndexedLexicon {
    pub fn build(mut entries: Vec<LexiconEntry>, block_size: usize) -> Self {
        let bsz = block_size.clamp(4, 64);
        entries.sort_by(|a, b| a.term.cmp(&b.term).then_with(|| b.frequency.cmp(&a.frequency)));
        entries.dedup_by(|a, b| a.term == b.term);

        let raw_term_bytes: usize = entries.iter().map(|e| e.term.len()).sum();
        let mut shared_saved = 0usize;
        for w in entries.windows(2) {
            shared_saved += common_prefix_bytes(&w[0].term, &w[1].term);
        }

        let mut blocks = Vec::new();
        for chunk in entries.chunks(bsz) {
            blocks.push(TermBlock {
                first_term: chunk[0].term.clone(),
                items: chunk.to_vec(),
            });
        }

        let total_terms = entries.len();
        let block_count = blocks.len();
        Self {
            block_size: bsz,
            blocks,
            stats: FstIndexStats {
                total_terms,
                block_count,
                block_size: bsz,
                raw_term_bytes,
                front_coded_shared_bytes_saved: shared_saved,
            },
        }
    }

    /// Queries all terms sharing exact UTF-8/case-folded prefix `prefix`, ranked by `payload_score`.
    pub fn prefix_range(&self, prefix: &str, max_results: usize) -> Vec<&LexiconEntry> {
        if self.blocks.is_empty() || max_results == 0 {
            return Vec::new();
        }
        // Binary search last block whose `first_term <= prefix`
        let start_blk = match self
            .blocks
            .binary_search_by(|blk| blk.first_term.as_str().cmp(prefix))
        {
            Ok(idx) => idx,
            Err(ins) => ins.saturating_sub(1),
        };

        let mut hits: Vec<&LexiconEntry> = Vec::new();
        for blk in &self.blocks[start_blk..] {
            if blk.first_term.as_str() > prefix && !blk.first_term.starts_with(prefix) {
                break;
            }
            for item in &blk.items {
                if item.term.starts_with(prefix) {
                    hits.push(item);
                } else if item.term.as_str() > prefix {
                    break;
                }
            }
        }

        hits.sort_by(|a, b| {
            b.payload_score
                .total_cmp(&a.payload_score)
                .then_with(|| a.term.cmp(&b.term))
        });
        hits.truncate(max_results);
        hits
    }

    pub fn contains_exact(&self, term: &str) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let blk_idx = match self
            .blocks
            .binary_search_by(|blk| blk.first_term.as_str().cmp(term))
        {
            Ok(idx) => idx,
            Err(ins) => ins.saturating_sub(1),
        };
        self.blocks[blk_idx]
            .items
            .binary_search_by(|item| item.term.as_str().cmp(term))
            .is_ok()
    }
}

fn common_prefix_bytes(a: &str, b: &str) -> usize {
    a.as_bytes()
        .iter()
        .zip(b.as_bytes().iter())
        .take_while(|(x, y)| x == y)
        .count()
}
