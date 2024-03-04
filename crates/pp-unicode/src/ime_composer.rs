use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Input method engine mode for deterministic local composition simulation
/// and testing of Japanese Romaji, Korean Hangul Jamo, and Latin dead keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImeInputScheme {
    JapaneseRomaji,
    KoreanJamo,
    LatinDeadKey,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComposerSnapshot {
    pub scheme: ImeInputScheme,
    pub committed_prefix: String,
    pub pending_raw: String,
    pub display_preedit: String,
}

/// Deterministic multi-script IME preedit composer supporting:
/// 1. Japanese Romaji -> Hiragana conversion (including small tsu gemination)
/// 2. Korean 2-bulsik Hangul Jamo -> Hangul Syllable (AC00..D7A3) composition
/// 3. Latin dead-key accent composition (`'` + `e` -> `é`, `~` + `n` -> `ñ`, etc.)
#[derive(Debug, Clone)]
pub struct LocalImeComposer {
    scheme: ImeInputScheme,
    committed: String,
    raw_tail: String,
    romaji_table: HashMap<&'static str, &'static str>,
    deadkey_table: HashMap<(char, char), char>,
    hangul_l: Vec<char>,
    hangul_v: Vec<char>,
    hangul_t: Vec<char>,
}

impl LocalImeComposer {
    pub fn new(scheme: ImeInputScheme) -> Self {
        Self {
            scheme,
            committed: String::new(),
            raw_tail: String::new(),
            romaji_table: build_romaji_table(),
            deadkey_table: build_deadkey_table(),
            hangul_l: vec![
                'g', 'G', 'n', 'd', 'D', 'r', 'm', 'b', 'B', 's', 'S', 'j', 'J', 'c', 'k', 't',
                'p', 'h',
            ],
            hangul_v: vec![
                'a', 'A', 'e', 'E', 'o', 'O', 'u', 'U', 'y', 'i',
            ],
            hangul_t: vec![
                ' ', 'g', 'G', 'n', 'd', 'r', 'm', 'b', 's', 'S', 'j', 'c', 'k', 't', 'p', 'h',
            ],
        }
    }

    pub fn feed_key(&mut self, ch: char) -> ComposerSnapshot {
        match self.scheme {
            ImeInputScheme::JapaneseRomaji => self.feed_romaji(ch),
            ImeInputScheme::KoreanJamo => self.feed_hangul(ch),
            ImeInputScheme::LatinDeadKey => self.feed_deadkey(ch),
        }
        self.snapshot()
    }

    pub fn backspace(&mut self) -> ComposerSnapshot {
        if self.raw_tail.pop().is_none() {
            self.committed.pop();
        }
        self.snapshot()
    }

    pub fn commit_all(&mut self) -> String {
        if !self.raw_tail.is_empty() {
            if self.scheme == ImeInputScheme::JapaneseRomaji && self.raw_tail == "n" {
                self.committed.push('ん');
            } else if self.scheme == ImeInputScheme::KoreanJamo {
                let s = self.render_hangul_pending();
                self.committed.push_str(&s);
            } else {
                self.committed.push_str(&self.raw_tail);
            }
            self.raw_tail.clear();
        }
        std::mem::take(&mut self.committed)
    }

    pub fn reset(&mut self) {
        self.committed.clear();
        self.raw_tail.clear();
    }

    pub fn snapshot(&self) -> ComposerSnapshot {
        let pending_rendered = match self.scheme {
            ImeInputScheme::KoreanJamo => self.render_hangul_pending(),
            _ => self.raw_tail.clone(),
        };
        ComposerSnapshot {
            scheme: self.scheme,
            committed_prefix: self.committed.clone(),
            pending_raw: self.raw_tail.clone(),
            display_preedit: format!("{}{}", self.committed, pending_rendered),
        }
    }

    fn feed_romaji(&mut self, ch: char) {
        let lc = ch.to_ascii_lowercase();
        if !lc.is_ascii_alphabetic() {
            if self.raw_tail == "n" {
                self.committed.push('ん');
                self.raw_tail.clear();
            } else if !self.raw_tail.is_empty() {
                self.committed.push_str(&self.raw_tail);
                self.raw_tail.clear();
            }
            self.committed.push(ch);
            return;
        }

        // Gemination: double consonant (except 'n') emits small tsu 'っ'
        if self.raw_tail.len() == 1 {
            let prev = self.raw_tail.chars().next().unwrap();
            if prev == lc && prev != 'n' && !matches!(lc, 'a' | 'i' | 'u' | 'e' | 'o') {
                self.committed.push('っ');
                return;
            }
            if prev == 'n' && !matches!(lc, 'a' | 'i' | 'u' | 'e' | 'o' | 'y' | 'n') {
                self.committed.push('ん');
                self.raw_tail.clear();
            }
        }

        self.raw_tail.push(lc);
        if let Some(&kana) = self.romaji_table.get(self.raw_tail.as_str()) {
            self.committed.push_str(kana);
            self.raw_tail.clear();
        } else if self.raw_tail.len() >= 4 {
            let first = self.raw_tail.remove(0);
            self.committed.push(first);
        }
    }

    fn feed_deadkey(&mut self, ch: char) {
        if let Some(dead) = self.raw_tail.chars().next() {
            self.raw_tail.clear();
            if let Some(&composed) = self.deadkey_table.get(&(dead, ch)) {
                self.committed.push(composed);
            } else {
                self.committed.push(dead);
                self.committed.push(ch);
            }
            return;
        }
        if matches!(ch, '\'' | '`' | '^' | '~' | '"') {
            self.raw_tail.push(ch);
        } else {
            self.committed.push(ch);
        }
    }

    fn feed_hangul(&mut self, ch: char) {
        self.raw_tail.push(ch);
        let chars: Vec<char> = self.raw_tail.chars().collect();
        if chars.len() >= 3 {
            // Try composing L + V + T syllable or flush L + V before next L
            if let (Some(l_idx), Some(v_idx)) = (
                self.hangul_l.iter().position(|&c| c == chars[0]),
                self.hangul_v.iter().position(|&c| c == chars[1]),
            ) {
                let is_t = self.hangul_t.iter().position(|&c| c == chars[2]);
                if let Some(t_idx) = is_t {
                    let syl = compose_hangul_syllable(l_idx, v_idx * 2, t_idx);
                    self.committed.push(syl);
                    self.raw_tail = chars[3..].iter().collect();
                    return;
                }
            }
            let syl = self.render_hangul_pending();
            self.committed.push_str(&syl);
            self.raw_tail.clear();
        }
    }

    fn render_hangul_pending(&self) -> String {
        let chars: Vec<char> = self.raw_tail.chars().collect();
        if chars.len() >= 2 {
            if let (Some(l_idx), Some(v_idx)) = (
                self.hangul_l.iter().position(|&c| c == chars[0]),
                self.hangul_v.iter().position(|&c| c == chars[1]),
            ) {
                let t_idx = chars
                    .get(2)
                    .and_then(|c| self.hangul_t.iter().position(|t| t == c))
                    .unwrap_or(0);
                return compose_hangul_syllable(l_idx, v_idx * 2, t_idx).to_string();
            }
        }
        self.raw_tail.clone()
    }
}

fn compose_hangul_syllable(l_idx: usize, v_idx: usize, t_idx: usize) -> char {
    let l = l_idx.min(18) as u32;
    let v = v_idx.min(20) as u32;
    let t = t_idx.min(27) as u32;
    let cp = 0xAC00 + (l * 21 + v) * 28 + t;
    char::from_u32(cp).unwrap_or('가')
}

fn build_romaji_table() -> HashMap<&'static str, &'static str> {
    let pairs: &[(&str, &str)] = &[
        ("a", "あ"), ("i", "い"), ("u", "う"), ("e", "え"), ("o", "お"),
        ("ka", "か"), ("ki", "き"), ("ku", "く"), ("ke", "け"), ("ko", "こ"),
        ("sa", "さ"), ("shi", "し"), ("si", "し"), ("su", "す"), ("se", "せ"), ("so", "そ"),
        ("ta", "た"), ("chi", "ち"), ("ti", "ち"), ("tsu", "つ"), ("tu", "つ"), ("te", "て"), ("to", "と"),
        ("na", "な"), ("ni", "に"), ("nu", "ぬ"), ("ne", "ね"), ("no", "の"),
        ("ha", "は"), ("hi", "ひ"), ("fu", "ふ"), ("hu", "ふ"), ("he", "へ"), ("ho", "ほ"),
        ("ma", "ま"), ("mi", "み"), ("mu", "む"), ("me", "め"), ("mo", "も"),
        ("ya", "や"), ("yu", "ゆ"), ("yo", "よ"),
        ("ra", "ら"), ("ri", "り"), ("ru", "る"), ("re", "れ"), ("ro", "ろ"),
        ("wa", "わ"), ("wo", "を"), ("nn", "ん"),
        ("ga", "が"), ("gi", "ぎ"), ("gu", "ぐ"), ("ge", "げ"), ("go", "ご"),
        ("za", "ざ"), ("ji", "じ"), ("zu", "ず"), ("ze", "ぜ"), ("zo", "ぞ"),
        ("da", "だ"), ("de", "で"), ("do", "ど"),
        ("ba", "ば"), ("bi", "び"), ("bu", "ぶ"), ("be", "べ"), ("bo", "ぼ"),
        ("pa", "ぱ"), ("pi", "ぴ"), ("pu", "ぷ"), ("pe", "ぺ"), ("po", "ぽ"),
        ("kya", "きゃ"), ("kyu", "きゅ"), ("kyo", "きょ"),
        ("sha", "しゃ"), ("shu", "しゅ"), ("sho", "しょ"),
        ("cha", "ちゃ"), ("chu", "ちゅ"), ("cho", "ちょ"),
        ("nya", "にゃ"), ("nyu", "にゅ"), ("nyo", "にょ"),
        ("rya", "りゃ"), ("ryu", "りゅ"), ("ryo", "りょ"),
    ];
    pairs.iter().copied().collect()
}

fn build_deadkey_table() -> HashMap<(char, char), char> {
    let pairs: &[((char, char), char)] = &[
        (('\'', 'a'), 'á'), (('\'', 'e'), 'é'), (('\'', 'i'), 'í'), (('\'', 'o'), 'ó'), (('\'', 'u'), 'ú'),
        (('\'', 'A'), 'Á'), (('\'', 'E'), 'É'), (('\'', 'I'), 'Í'), (('\'', 'O'), 'Ó'), (('\'', 'U'), 'Ú'),
        (('`', 'a'), 'à'), (('`', 'e'), 'è'), (('`', 'i'), 'ì'), (('`', 'o'), 'ò'), (('`', 'u'), 'ù'),
        (('^', 'a'), 'â'), (('^', 'e'), 'ê'), (('^', 'i'), 'î'), (('^', 'o'), 'ô'), (('^', 'u'), 'û'),
        (('"', 'a'), 'ä'), (('"', 'o'), 'ö'), (('"', 'u'), 'ü'), (('"', 'i'), 'ï'), (('"', 'e'), 'ë'),
        (('~', 'n'), 'ñ'), (('~', 'N'), 'Ñ'), (('~', 'a'), 'ã'), (('~', 'o'), 'õ'),
        (('\'', 'c'), 'ç'),
    ];
    pairs.iter().copied().collect()
}
