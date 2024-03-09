use pp_unicode::fold_diacritics_and_case;
use serde::{Deserialize, Serialize};

/// Computes a phonetic skeleton (Double-Metaphone inspired) for English and
/// European Latin spelling hints so phonetic slips (`ph` vs `f`, `tion` vs `shun`,
/// `ei` vs `ie`, doubled consonants) surface accurate spelling hints.
pub fn phonetic_skeleton(word: &str) -> String {
    let folded = fold_diacritics_and_case(word);
    let mut s = folded
        .replace("tion", "shun")
        .replace("sion", "shun")
        .replace("ph", "f")
        .replace("gh", "f")
        .replace("kn", "n")
        .replace("wr", "r")
        .replace("qu", "kw")
        .replace("ck", "k")
        .replace("ce", "se")
        .replace("ci", "si")
        .replace("cy", "sy")
        .replace("chr", "kr");

    if s.starts_with("x") {
        s.replace_range(0..1, "z");
    }

    let mut out = String::with_capacity(s.len());
    let mut prev_ch: Option<char> = None;
    for (idx, ch) in s.chars().enumerate() {
        if !ch.is_ascii_alphanumeric() {
            continue;
        }
        // Collapse consecutive duplicate letters (e.g. "accomodate" vs "accommodate")
        if prev_ch == Some(ch) {
            continue;
        }
        prev_ch = Some(ch);

        // Keep leading vowel, drop internal vowels to capture consonantal skeleton
        let is_vowel = matches!(ch, 'a' | 'e' | 'i' | 'o' | 'u' | 'y');
        if is_vowel && idx > 0 {
            continue;
        }
        let norm_ch = match ch {
            'c' => 'k',
            'q' => 'k',
            'v' => 'f',
            'z' => 's',
            _ => ch,
        };
        if out.chars().last() != Some(norm_ch) {
            out.push(norm_ch);
        }
    }
    out
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhoneticHint {
    pub candidate: String,
    pub phonetic_similarity: f32,
    pub skeleton_match: bool,
}

/// Computes normalized similarity between two phonetic skeletons in `[0.0, 1.0]`.
pub fn phonetic_similarity(a: &str, b: &str) -> (f32, bool) {
    let sa = phonetic_skeleton(a);
    let sb = phonetic_skeleton(b);
    if sa.is_empty() || sb.is_empty() {
        return (0.0, false);
    }
    if sa == sb {
        return (1.0, true);
    }
    let ca: Vec<char> = sa.chars().collect();
    let cb: Vec<char> = sb.chars().collect();
    let n = ca.len();
    let m = cb.len();
    let mut dp = vec![vec![0usize; m + 1]; n + 1];
    for i in 0..=n {
        dp[i][0] = i;
    }
    for j in 0..=m {
        dp[0][j] = j;
    }
    for i in 1..=n {
        for j in 1..=m {
            let cost = usize::from(ca[i - 1] != cb[j - 1]);
            dp[i][j] = (dp[i - 1][j] + 1)
                .min(dp[i][j - 1] + 1)
                .min(dp[i - 1][j - 1] + cost);
        }
    }
    let max_len = n.max(m) as f32;
    let sim = (1.0 - (dp[n][m] as f32 / max_len)).clamp(0.0, 1.0);
    (sim, false)
}
