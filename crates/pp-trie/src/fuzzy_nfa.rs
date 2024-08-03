use serde::{Deserialize, Serialize};

/// Fast Myers bit-parallel Levenshtein automaton operating on Unicode scalar values
/// for `max_edits <= 3` without dynamic-programming heap matrix allocation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BitVecLevenshteinAutomaton {
    query: Vec<char>,
    max_edits: usize,
}

impl BitVecLevenshteinAutomaton {
    pub fn new(query: &str, max_edits: usize) -> Self {
        let q: Vec<char> = query.chars().take(63).collect();
        Self {
            query: q,
            max_edits: max_edits.min(4),
        }
    }

    pub fn query_len(&self) -> usize {
        self.query.len()
    }

    /// Computes exact edit distance between `self.query` and `candidate` using bit-parallel
    /// Myers state transitions (`pv`, `mv`, `eq`). Returns `Some(distance)` if `distance <= max_edits`.
    pub fn match_within_distance(&self, candidate: &str) -> Option<usize> {
        let c_chars: Vec<char> = candidate.chars().take(63).collect();
        let m = self.query.len();
        let n = c_chars.len();

        if m.abs_diff(n) > self.max_edits {
            return None;
        }
        if m == 0 {
            return (n <= self.max_edits).then_some(n);
        }
        if n == 0 {
            return (m <= self.max_edits).then_some(m);
        }

        let mask = if m == 63 { (1u64 << 63) - 1 } else { (1u64 << m) - 1 };
        let high_bit = 1u64 << (m - 1);

        let mut pv: u64 = mask;
        let mut mv: u64 = 0;
        let mut score = m;

        for &ch in &c_chars {
            let mut eq: u64 = 0;
            for (i, &qc) in self.query.iter().enumerate() {
                if qc == ch {
                    eq |= 1u64 << i;
                }
            }
            let xv = eq | mv;
            let xh = (((eq & pv).wrapping_add(pv)) ^ pv) | eq;
            let mut ph = mv | !(xh | pv);
            let mut mh = pv & xh;

            if (ph & high_bit) != 0 {
                score += 1;
            } else if (mh & high_bit) != 0 {
                score -= 1;
            }

            ph = ((ph << 1) | 1) & mask;
            mh = (mh << 1) & mask;
            pv = mh | !(xv | ph);
            mv = ph & xv;
        }

        (score <= self.max_edits).then_some(score)
    }

    /// Computes minimal edit distance over any prefix of `candidate` (prefix-tolerant matching),
    /// returning `(distance, matched_prefix_chars)`.
    pub fn best_prefix_match(&self, candidate: &str) -> Option<(usize, usize)> {
        let c_chars: Vec<char> = candidate.chars().take(63).collect();
        let m = self.query.len();
        if m == 0 {
            return Some((0, 0));
        }

        let mask = if m == 63 { (1u64 << 63) - 1 } else { (1u64 << m) - 1 };
        let high_bit = 1u64 << (m - 1);
        let mut pv: u64 = mask;
        let mut mv: u64 = 0;
        let mut score = m;
        let mut best: Option<(usize, usize)> = None;

        for (pos, &ch) in c_chars.iter().enumerate() {
            let mut eq: u64 = 0;
            for (i, &qc) in self.query.iter().enumerate() {
                if qc == ch {
                    eq |= 1u64 << i;
                }
            }
            let xv = eq | mv;
            let xh = (((eq & pv).wrapping_add(pv)) ^ pv) | eq;
            let mut ph = mv | !(xh | pv);
            let mut mh = pv & xh;

            if (ph & high_bit) != 0 {
                score += 1;
            } else if (mh & high_bit) != 0 {
                score -= 1;
            }

            if score <= self.max_edits {
                match best {
                    None => best = Some((score, pos + 1)),
                    Some((bs, _)) if score < bs => best = Some((score, pos + 1)),
                    _ => {}
                }
            }

            ph = ((ph << 1) | 1) & mask;
            mh = (mh << 1) & mask;
            pv = mh | !(xv | ph);
            mv = ph & xv;
        }
        best
    }

    /// Scans a slice of `(term, frequency)` entries returning matches sorted by edit distance then frequency.
    pub fn filter_candidates<'a>(
        &self,
        dictionary: &'a [(&'a str, u64)],
        max_results: usize,
    ) -> Vec<(&'a str, usize, u64)> {
        let mut hits: Vec<(&'a str, usize, u64)> = dictionary
            .iter()
            .filter_map(|&(term, freq)| {
                self.match_within_distance(term).map(|d| (term, d, freq))
            })
            .collect();
        hits.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| b.2.cmp(&a.2)).then_with(|| a.0.cmp(b.0)));
        hits.truncate(max_results);
        hits
    }
}
