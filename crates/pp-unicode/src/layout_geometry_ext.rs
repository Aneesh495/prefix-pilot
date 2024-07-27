use pp_types::KeyboardLayout;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Normalized 2D physical key bounding box and center coordinate (in keycap width units).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct PhysicalKeyGeometry {
    pub ch: char,
    pub row: u8,
    pub col: u8,
    pub center_x: f64,
    pub center_y: f64,
    pub width: f64,
}

/// Complete 2D spatial layout model supporting QWERTY, AZERTY, QWERTZ, Dvorak, and Colemak
/// with staggered row offsets, Euclidean distances, Gaussian slip log-likelihoods, and Fitts's law timing.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KeyboardLayoutModel {
    pub layout: KeyboardLayout,
    pub keys: HashMap<char, PhysicalKeyGeometry>,
    pub sigma_x: f64,
    pub sigma_y: f64,
}

impl KeyboardLayoutModel {
    pub fn build(layout: KeyboardLayout) -> Self {
        let rows: [&str; 3] = match layout {
            KeyboardLayout::Qwerty => ["qwertyuiop", "asdfghjkl", "zxcvbnm"],
            KeyboardLayout::Azerty => ["azertyuiop", "qsdfghjklm", "wxcvbn"],
            KeyboardLayout::Dvorak => ["pyfgcrl", "aoeuidhtns", "qjkxbmwvz"],
            KeyboardLayout::Colemak => ["qwfpgjluy", "arstdhneio", "zxcvbkm"],
        };
        let row_stagger = [0.0_f64, 0.25_f64, 0.75_f64];
        let mut keys = HashMap::new();
        for (r_idx, row_str) in rows.iter().enumerate() {
            for (c_idx, ch) in row_str.chars().enumerate() {
                let cx = row_stagger[r_idx] + c_idx as f64 + 0.5;
                let cy = r_idx as f64 + 0.5;
                keys.insert(
                    ch,
                    PhysicalKeyGeometry {
                        ch,
                        row: r_idx as u8,
                        col: c_idx as u8,
                        center_x: cx,
                        center_y: cy,
                        width: 1.0,
                    },
                );
            }
        }
        Self {
            layout,
            keys,
            sigma_x: 0.72,
            sigma_y: 0.68,
        }
    }

    pub fn key_distance(&self, a: char, b: char) -> f64 {
        let la = a.to_lowercase().next().unwrap_or(a);
        let lb = b.to_lowercase().next().unwrap_or(b);
        if la == lb {
            return 0.0;
        }
        match (self.keys.get(&la), self.keys.get(&lb)) {
            (Some(ka), Some(kb)) => {
                let dx = ka.center_x - kb.center_x;
                let dy = ka.center_y - kb.center_y;
                (dx * dx + dy * dy).sqrt()
            }
            _ => 3.5,
        }
    }

    /// Anisotropic 2D Gaussian fat-finger slip penalty (`>= 0`, `0` = identical key).
    pub fn substitution_cost(&self, typed: char, intended: char) -> f64 {
        let la = typed.to_lowercase().next().unwrap_or(typed);
        let lb = intended.to_lowercase().next().unwrap_or(intended);
        if la == lb {
            return 0.0;
        }
        match (self.keys.get(&la), self.keys.get(&lb)) {
            (Some(ka), Some(kb)) => {
                let nx = (ka.center_x - kb.center_x) / self.sigma_x;
                let ny = (ka.center_y - kb.center_y) / self.sigma_y;
                let sq = 0.5 * (nx * nx + ny * ny);
                sq.min(3.5)
            }
            _ => 2.5,
        }
    }

    /// Estimates finger travel time in milliseconds between two characters via Fitts's Law
    /// (`MT = a + b * log2(1 + D / W)`).
    pub fn fitts_transition_ms(&self, prev: char, next: char) -> f64 {
        let dist = self.key_distance(prev, next);
        let a = 62.0;
        let b = 48.0;
        a + b * (1.0 + dist).log2()
    }

    /// Estimates total physical typing cost across an entire string on this layout.
    pub fn sequence_motor_cost_ms(&self, text: &str) -> f64 {
        let chars: Vec<char> = text.chars().filter(|c| c.is_alphanumeric()).collect();
        if chars.is_empty() {
            return 0.0;
        }
        let mut total = 62.0;
        for w in chars.windows(2) {
            total += self.fitts_transition_ms(w[0], w[1]);
        }
        total
    }

    /// Returns nearest adjacent keys sorted by spatial Euclidean proximity.
    pub fn nearest_neighbors(&self, target: char, max_k: usize) -> Vec<(char, f64)> {
        let lt = target.to_lowercase().next().unwrap_or(target);
        let mut list: Vec<(char, f64)> = self
            .keys
            .keys()
            .filter(|&&c| c != lt)
            .map(|&c| (c, self.key_distance(lt, c)))
            .collect();
        list.sort_by(|a, b| a.1.total_cmp(&b.1));
        list.truncate(max_k);
        list
    }
}
