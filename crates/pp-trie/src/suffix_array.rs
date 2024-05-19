use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SubstringMatch {
    pub start_byte: usize,
    pub snippet: String,
}

/// Suffix array over safe local corpus text supporting O(log N) binary-search
/// exact substring and contextual continuation retrieval.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SuffixArrayCorpus {
    corpus: String,
    sa: Vec<usize>,
}

impl SuffixArrayCorpus {
    pub fn build(corpus: impl Into<String>) -> Self {
        let corpus = corpus.into();
        let mut sa: Vec<usize> = corpus.char_indices().map(|(b, _)| b).collect();
        sa.sort_by(|&a, &b| corpus[a..].cmp(&corpus[b..]));
        Self { corpus, sa }
    }

    pub fn len_bytes(&self) -> usize {
        self.corpus.len()
    }

    pub fn entry_count(&self) -> usize {
        self.sa.len()
    }

    /// Finds up to `limit` occurrences of `query` along with trailing continuation snippets.
    pub fn search_continuations(
        &self,
        query: &str,
        snippet_max_chars: usize,
        limit: usize,
    ) -> Vec<SubstringMatch> {
        if query.is_empty() || self.sa.is_empty() || limit == 0 {
            return Vec::new();
        }
        // Lower bound binary search
        let mut lo = 0usize;
        let mut hi = self.sa.len();
        while lo < hi {
            let mid = (lo + hi) / 2;
            let suf = &self.corpus[self.sa[mid]..];
            if suf < query {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }

        let mut matches = Vec::new();
        for &pos in &self.sa[lo..] {
            let suf = &self.corpus[pos..];
            if !suf.starts_with(query) {
                break;
            }
            let snippet: String = suf.chars().take(snippet_max_chars).collect();
            matches.push(SubstringMatch {
                start_byte: pos,
                snippet,
            });
            if matches.len() >= limit {
                break;
            }
        }
        matches
    }
}
