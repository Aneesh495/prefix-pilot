use pp_unicode::split_identifier_subtokens;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SymbolEntry {
    pub symbol: String,
    pub container: Option<String>,
    pub subtokens: Vec<String>,
    pub frequency: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SymbolMatch {
    pub symbol: String,
    pub container: Option<String>,
    pub match_score: f64,
}

/// Code-aware identifier and member-access symbol index supporting
/// sub-identifier matching (`camelCase`, `snake_case`) and `receiver.member` hints.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CodeSymbolIndex {
    symbols: HashMap<String, SymbolEntry>,
    subtoken_postings: HashMap<String, Vec<String>>,
    member_map: HashMap<String, Vec<String>>,
}

impl CodeSymbolIndex {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn observe_identifier(&mut self, symbol: &str, container: Option<&str>) {
        if symbol.len() < 2 {
            return;
        }
        let subtokens = split_identifier_subtokens(symbol);
        let key = symbol.to_string();
        if let Some(entry) = self.symbols.get_mut(&key) {
            entry.frequency += 1;
            return;
        }
        for sub in &subtokens {
            let sl = sub.to_lowercase();
            self.subtoken_postings.entry(sl).or_default().push(key.clone());
        }
        if let Some(cont) = container {
            self.member_map
                .entry(cont.to_lowercase())
                .or_default()
                .push(key.clone());
        }
        self.symbols.insert(
            key,
            SymbolEntry {
                symbol: symbol.to_string(),
                container: container.map(str::to_string),
                subtokens,
                frequency: 1,
            },
        );
    }

    /// Indexes code text by extracting identifiers and `receiver.member` / `Type::method` pairs.
    pub fn ingest_code_snippet(&mut self, code: &str) {
        let mut prev_ident: Option<String> = None;
        let mut saw_member_op = false;
        let mut curr = String::new();

        for ch in code.chars() {
            if ch.is_alphanumeric() || ch == '_' {
                curr.push(ch);
            } else {
                if !curr.is_empty() {
                    let cont = if saw_member_op {
                        prev_ident.as_deref()
                    } else {
                        None
                    };
                    self.observe_identifier(&curr, cont);
                    prev_ident = Some(std::mem::take(&mut curr));
                    saw_member_op = false;
                }
                if ch == '.' || ch == ':' {
                    saw_member_op = true;
                } else if !ch.is_whitespace() {
                    saw_member_op = false;
                }
            }
        }
        if !curr.is_empty() {
            let cont = if saw_member_op {
                prev_ident.as_deref()
            } else {
                None
            };
            self.observe_identifier(&curr, cont);
        }
    }

    pub fn query_symbols(
        &self,
        prefix: &str,
        receiver_hint: Option<&str>,
        top_k: usize,
    ) -> Vec<SymbolMatch> {
        if prefix.is_empty() || top_k == 0 {
            return Vec::new();
        }
        let pl = prefix.to_lowercase();
        let mut scored: HashMap<String, f64> = HashMap::new();

        if let Some(recv) = receiver_hint {
            if let Some(members) = self.member_map.get(&recv.to_lowercase()) {
                for m in members {
                    if m.to_lowercase().starts_with(&pl) {
                        *scored.entry(m.clone()).or_insert(0.0) += 4.0;
                    }
                }
            }
        }

        for (sym, entry) in &self.symbols {
            let sl = sym.to_lowercase();
            if sl.starts_with(&pl) {
                let case_bonus = if sym.starts_with(prefix) { 1.4 } else { 1.0 };
                let s = ((entry.frequency as f64).ln_1p() + 2.0) * case_bonus;
                let e = scored.entry(sym.clone()).or_insert(0.0);
                if s > *e {
                    *e = s;
                }
            } else if entry
                .subtokens
                .iter()
                .any(|sub| sub.to_lowercase().starts_with(&pl))
            {
                let s = (entry.frequency as f64).ln_1p() + 0.8;
                let e = scored.entry(sym.clone()).or_insert(0.0);
                if s > *e {
                    *e = s;
                }
            }
        }

        let mut out: Vec<SymbolMatch> = scored
            .into_iter()
            .map(|(symbol, match_score)| {
                let container = self.symbols.get(&symbol).and_then(|e| e.container.clone());
                SymbolMatch {
                    symbol,
                    container,
                    match_score,
                }
            })
            .collect();
        out.sort_by(|a, b| {
            b.match_score
                .partial_cmp(&a.match_score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.symbol.cmp(&b.symbol))
        });
        out.truncate(top_k);
        out
    }
}
