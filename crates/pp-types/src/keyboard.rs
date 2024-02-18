use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Supported physical keyboard geometries for spatial substitution cost
/// and personalized typo calibration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KeyboardLayout {
    Qwerty,
    Dvorak,
    Colemak,
    Azerty,
}

impl KeyboardLayout {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Qwerty => "qwerty",
            Self::Dvorak => "dvorak",
            Self::Colemak => "colemak",
            Self::Azerty => "azerty",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct KeyPosition {
    pub row: f32,
    pub col: f32,
    pub hand: u8,
}

/// Spatial keyboard distance and personalized substitution-confusion model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KeyboardGeometry {
    pub layout: KeyboardLayout,
    positions: HashMap<char, KeyPosition>,
    /// Observed personal key-pair confusion counts `(typed, intended) -> count`.
    personal_confusions: HashMap<(char, char), u32>,
}

impl KeyboardGeometry {
    pub fn new(layout: KeyboardLayout) -> Self {
        let rows: [&str; 4] = match layout {
            KeyboardLayout::Qwerty => ["1234567890-=", "qwertyuiop[]", "asdfghjkl;'", "zxcvbnm,./"],
            KeyboardLayout::Dvorak => ["1234567890[]", "',.pyfgcrl/=", "aoeuidhtns-", ";qjkxbmwvz"],
            KeyboardLayout::Colemak => ["1234567890-=", "qwfpgjluy;[]", "arstdhneio'", "zxcvbkm,./"],
            KeyboardLayout::Azerty => ["1234567890)-", "azertyuiop^$", "qsdfghjklm*", "wxcvbn,;:="],
        };
        let offsets = [0.0_f32, 0.5, 0.75, 1.25];
        let mut positions = HashMap::new();
        for (r_idx, row_str) in rows.iter().enumerate() {
            let x_off = offsets[r_idx];
            for (c_idx, ch) in row_str.chars().enumerate() {
                let col = x_off + c_idx as f32;
                let hand = if c_idx < 5 { 0 } else { 1 };
                positions.insert(
                    ch,
                    KeyPosition {
                        row: r_idx as f32,
                        col,
                        hand,
                    },
                );
            }
        }
        positions.insert(
            ' ',
            KeyPosition {
                row: 4.0,
                col: 5.5,
                hand: 1,
            },
        );
        Self {
            layout,
            positions,
            personal_confusions: HashMap::new(),
        }
    }

    pub fn position(&self, ch: char) -> Option<KeyPosition> {
        let lower = ch.to_lowercase().next().unwrap_or(ch);
        self.positions.get(&lower).copied()
    }

    /// Returns Euclidean physical distance in key-width units; falls back to
    /// 3.5 for unmapped symbols.
    pub fn key_distance(&self, a: char, b: char) -> f32 {
        let la = a.to_lowercase().next().unwrap_or(a);
        let lb = b.to_lowercase().next().unwrap_or(b);
        if la == lb {
            return 0.0;
        }
        match (self.position(la), self.position(lb)) {
            (Some(pa), Some(pb)) => {
                let dr = pa.row - pb.row;
                let dc = pa.col - pb.col;
                (dr * dr + dc * dc).sqrt()
            }
            _ => 3.5,
        }
    }

    /// Normalized substitution penalty in `[0.05, 1.2]`. Adjacent keys and
    /// frequently observed personal slips get lower cost than distant keys.
    pub fn substitution_cost(&self, typed: char, intended: char) -> f32 {
        let lt = typed.to_lowercase().next().unwrap_or(typed);
        let li = intended.to_lowercase().next().unwrap_or(intended);
        if lt == li {
            return 0.0;
        }
        let dist = self.key_distance(lt, li);
        let base = if dist <= 1.2 {
            0.35
        } else if dist <= 2.2 {
            0.65
        } else {
            1.0
        };
        let obs = self.personal_confusions.get(&(lt, li)).copied().unwrap_or(0);
        let personal_discount = 1.0 / (1.0 + 0.15 * obs as f32);
        (base * personal_discount).clamp(0.15, 1.15)
    }

    /// Records an accepted autocorrect substitution to personalize future edit weights.
    pub fn record_confusion(&mut self, typed: char, intended: char) {
        let lt = typed.to_lowercase().next().unwrap_or(typed);
        let li = intended.to_lowercase().next().unwrap_or(intended);
        if lt != li {
            *self.personal_confusions.entry((lt, li)).or_insert(0) += 1;
        }
    }

    pub fn confusion_count(&self, typed: char, intended: char) -> u32 {
        let lt = typed.to_lowercase().next().unwrap_or(typed);
        let li = intended.to_lowercase().next().unwrap_or(intended);
        self.personal_confusions.get(&(lt, li)).copied().unwrap_or(0)
    }

    /// True if keys belong to opposite hands, which increases adjacent-order transposition likelihood.
    pub fn is_cross_hand(&self, a: char, b: char) -> bool {
        match (self.position(a), self.position(b)) {
            (Some(pa), Some(pb)) => pa.hand != pb.hand,
            _ => false,
        }
    }
}
