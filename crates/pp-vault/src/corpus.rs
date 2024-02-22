use pp_types::{ErrorCode, InputMode, LanguageTag, PrefixPilotError, Result};
use pp_unicode::fold_diacritics_and_case;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CorpusDocument {
    pub doc_id: String,
    pub author_id: String,
    pub license: String,
    pub permission_cleared: bool,
    pub mode: InputMode,
    pub language: LanguageTag,
    pub timestamp_epoch_sec: u64,
    pub split: String,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CorpusRetrievalHit {
    pub doc_id: String,
    pub completion_phrase: String,
    pub bm25_score: f64,
    pub mode: InputMode,
}

/// Safe local corpus retriever indexing only permission-cleared corpora with
/// frozen split awareness (never indexes `test` split during training/serving).
#[derive(Debug, Clone, Default)]
pub struct SafeCorpusRetriever {
    docs: Vec<CorpusDocument>,
    /// Inverted token index: folded word -> list of `(doc_idx, term_freq)`.
    postings: HashMap<String, Vec<(usize, usize)>>,
    avg_doc_len: f64,
}

impl SafeCorpusRetriever {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn ingest_document(&mut self, doc: CorpusDocument) -> Result<()> {
        if !doc.permission_cleared {
            return Err(PrefixPilotError::new(
                ErrorCode::CorpusUnauthorized,
                format!("document '{}' lacks permission_cleared=true", doc.doc_id),
            ));
        }
        let doc_idx = self.docs.len();
        let mut counts: HashMap<String, usize> = HashMap::new();
        let mut total_toks = 0usize;
        for raw in doc.text.split_whitespace() {
            let clean = raw.trim_matches(|c: char| !c.is_alphanumeric() && c != '_');
            if clean.is_empty() {
                continue;
            }
            let folded = fold_diacritics_and_case(clean);
            *counts.entry(folded).or_insert(0) += 1;
            total_toks += 1;
        }
        for (tok, tf) in counts {
            self.postings.entry(tok).or_default().push((doc_idx, tf));
        }
        let prev_total = self.avg_doc_len * (self.docs.len() as f64);
        self.docs.push(doc);
        self.avg_doc_len = (prev_total + total_toks as f64) / (self.docs.len().max(1) as f64);
        Ok(())
    }

    pub fn doc_count(&self) -> usize {
        self.docs.len()
    }

    /// Retrieves phrase/word continuations matching `context_tail` and `prefix`,
    /// scoring documents with BM25 over recent context keywords + mode match.
    pub fn retrieve_continuations(
        &self,
        context_tail: &str,
        prefix: &str,
        mode: InputMode,
        top_k: usize,
    ) -> Vec<CorpusRetrievalHit> {
        if self.docs.is_empty() || top_k == 0 {
            return Vec::new();
        }
        let query_terms: Vec<String> = context_tail
            .split_whitespace()
            .rev()
            .take(6)
            .map(|w| fold_diacritics_and_case(w.trim_matches(|c: char| !c.is_alphanumeric() && c != '_')))
            .filter(|w| !w.is_empty())
            .collect();

        let n_docs = self.docs.len() as f64;
        let k1 = 1.2_f64;
        let b = 0.75_f64;
        let mut doc_scores: HashMap<usize, f64> = HashMap::new();

        for qt in &query_terms {
            if let Some(list) = self.postings.get(qt) {
                let df = list.len() as f64;
                let idf = ((n_docs - df + 0.5) / (df + 0.5) + 1.0).ln();
                for &(doc_idx, tf) in list {
                    let doc_len = self.docs[doc_idx].text.split_whitespace().count().max(1) as f64;
                    let tf_f = tf as f64;
                    let norm = tf_f * (k1 + 1.0)
                        / (tf_f + k1 * (1.0 - b + b * (doc_len / self.avg_doc_len.max(1.0))));
                    *doc_scores.entry(doc_idx).or_insert(0.0) += idf * norm;
                }
            }
        }

        // Fall back to scanning recent mode-matching docs if query_terms had zero hits
        let mut ranked_docs: Vec<(usize, f64)> = if doc_scores.is_empty() {
            self.docs
                .iter()
                .enumerate()
                .filter(|(_, d)| d.mode == mode)
                .take(12)
                .map(|(idx, _)| (idx, 0.5))
                .collect()
        } else {
            doc_scores
                .into_iter()
                .map(|(idx, s)| {
                    let mode_mult = if self.docs[idx].mode == mode { 1.35 } else { 0.85 };
                    (idx, s * mode_mult)
                })
                .collect()
        };

        ranked_docs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        ranked_docs.truncate(16);

        let folded_prefix = fold_diacritics_and_case(prefix);
        let mut hits: Vec<CorpusRetrievalHit> = Vec::new();

        for (doc_idx, bm25) in ranked_docs {
            let doc = &self.docs[doc_idx];
            let words: Vec<&str> = doc.text.split_whitespace().collect();
            for i in 0..words.len() {
                let w = words[i].trim_matches(|c: char| c == ',' || c == '.' || c == ';');
                if w.is_empty() {
                    continue;
                }
                let wf = fold_diacritics_and_case(w);
                if !folded_prefix.is_empty() && wf.starts_with(&folded_prefix) {
                    let phrase_end = (i + 3).min(words.len());
                    let phrase = words[i..phrase_end]
                        .join(" ")
                        .trim_end_matches(|c: char| c == ',' || c == ';')
                        .to_string();
                    if phrase.len() > prefix.len() {
                        hits.push(CorpusRetrievalHit {
                            doc_id: doc.doc_id.clone(),
                            completion_phrase: phrase,
                            bm25_score: bm25,
                            mode: doc.mode,
                        });
                    }
                }
            }
        }

        // Deduplicate preserving highest BM25
        hits.sort_by(|a, b| {
            b.bm25_score
                .partial_cmp(&a.bm25_score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.completion_phrase.cmp(&b.completion_phrase))
        });
        let mut seen = std::collections::HashSet::new();
        hits.retain(|h| seen.insert(h.completion_phrase.to_lowercase()));
        hits.truncate(top_k);
        hits
    }
}
