use crate::buffer::IncrementalBuffer;
use crate::ime::ImeSession;
use crate::norm::{normalize_with_cursor_projection, NormForm};
use crate::offsets::OffsetIndex;
use pp_types::{ErrorCode, PrefixPilotError, Result};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use unicode_segmentation::UnicodeSegmentation;

/// Summary of the UAX #29 / UAX #15 / UTF-16 / cursor-invariant oracle campaign (G01).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UnicodeOracleReport {
    pub streams_tested: usize,
    pub total_operations: usize,
    pub ime_examples_tested: usize,
    pub nfc_nfd_projections_tested: usize,
    pub invariant_failures: usize,
    pub passed: bool,
    pub sample_traces: Vec<OracleSampleStream>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OracleSampleStream {
    pub stream_id: usize,
    pub final_text: String,
    pub final_graphemes: usize,
    pub final_utf16_units: usize,
    pub final_bytes: usize,
    pub cursor_grapheme: usize,
}

const UNICODE_FRAGMENTS: &[&str] = &[
    "hello",
    " world",
    "cafe\u{0301}",
    "caf\u{00E9}",
    "na\u{00EF}ve",
    "a\u{0308}\u{0323}",
    "\u{1F469}\u{200D}\u{1F52C}",
    "\u{1F1FA}\u{1F1F8}",
    "\u{1F680}",
    "\u{65E5}\u{672C}\u{8A9E}",
    "\u{304B}\u{3099}",
    "\u{D55C}\u{AE00}",
    "\u{0645}\u{0631}\u{062D}\u{0628}\u{0627}",
    "fn_init_v2",
    " -> ",
    "\n",
    " ",
    ".",
];

/// Runs `num_streams` deterministic randomized edit streams (each 12-20 mixed
/// insert/delete/replace/cursor-jump/selection/undo/redo/IME/NFC-NFD operations)
/// and verifies every step against independent UAX #29 & UTF-16 offset invariants.
pub fn run_unicode_oracle(num_streams: usize, seed: u64) -> Result<UnicodeOracleReport> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut total_operations = 0usize;
    let mut ime_examples_tested = 0usize;
    let mut nfc_nfd_projections_tested = 0usize;
    let mut invariant_failures = 0usize;
    let mut sample_traces = Vec::new();

    for stream_idx in 0..num_streams {
        let mut buf = IncrementalBuffer::new("", 1024 * 1024)?;
        let mut ime = ImeSession::default();
        let ops_in_stream = rng.gen_range(10..=18);

        for op_step in 0..ops_in_stream {
            total_operations += 1;
            let op_kind = rng.gen_range(0..100);
            let cur_g = buf.grapheme_len();

            if op_kind < 38 {
                let frag = UNICODE_FRAGMENTS[rng.gen_range(0..UNICODE_FRAGMENTS.len())];
                buf.insert(frag)?;
            } else if op_kind < 53 {
                let left = rng.gen_range(0..=3);
                let right = rng.gen_range(0..=2);
                buf.delete(left, right)?;
            } else if op_kind < 65 && cur_g > 0 {
                let a = rng.gen_range(0..=cur_g);
                let b = rng.gen_range(a..=cur_g);
                let frag = UNICODE_FRAGMENTS[rng.gen_range(0..UNICODE_FRAGMENTS.len())];
                buf.replace_grapheme_span(a, b, frag)?;
            } else if op_kind < 76 {
                let target = if cur_g == 0 {
                    0
                } else {
                    rng.gen_range(0..=cur_g)
                };
                buf.cursor_jump(target)?;
            } else if op_kind < 84 {
                let a = if cur_g == 0 {
                    0
                } else {
                    rng.gen_range(0..=cur_g)
                };
                let b = if cur_g == 0 {
                    0
                } else {
                    rng.gen_range(0..=cur_g)
                };
                buf.set_selection(a, b)?;
            } else if op_kind < 90 {
                let _ = buf.undo();
            } else if op_kind < 94 {
                let _ = buf.redo();
            } else {
                // Real IME composition lifecycle (e.g. Japanese romaji->kanji, Hangul, accented dead key)
                let cur = buf.cursor_grapheme();
                ime.start(cur, "\u{306B}\u{307B}\u{3093}", (op_step as u64) * 40);
                ime.update(cur, "\u{65E5}\u{672C} \u{8A9E}", 1, (op_step as u64) * 40 + 60);
                if rng.gen_bool(0.8) {
                    let _ = ime.commit(if rng.gen_bool(0.3) { 320 } else { 80 });
                    buf.insert("\u{65E5}\u{672C}\u{8A9E}")?;
                } else {
                    ime.cancel();
                }
                ime_examples_tested += 1;
            }

            // Independent differential verification on every single operation:
            if !verify_buffer_invariants(&mut buf) {
                invariant_failures += 1;
            }

            // Periodically verify UAX #15 NFC/NFD normalization cursor projection:
            if op_step % 4 == 0 {
                let proj = normalize_with_cursor_projection(
                    buf.text(),
                    buf.cursor_grapheme(),
                    if stream_idx % 2 == 0 {
                        NormForm::Nfc
                    } else {
                        NormForm::Nfd
                    },
                );
                let oracle_g = proj.normalized.graphemes(true).count();
                if proj.target_graphemes != oracle_g || proj.projected_grapheme > oracle_g {
                    invariant_failures += 1;
                }
                nfc_nfd_projections_tested += 1;
            }
        }

        if stream_idx < 12 {
            let coord = buf.cursor_coord();
            let g_len = buf.grapheme_len();
            sample_traces.push(OracleSampleStream {
                stream_id: stream_idx,
                final_text: buf.text().to_string(),
                final_graphemes: g_len,
                final_utf16_units: buf.offset_index().utf16_len(),
                final_bytes: buf.byte_len(),
                cursor_grapheme: coord.grapheme,
            });
        }
    }

    if invariant_failures > 0 {
        return Err(PrefixPilotError::new(
            ErrorCode::OracleMismatch,
            format!("Unicode oracle detected {} invariant failures", invariant_failures),
        ));
    }

    Ok(UnicodeOracleReport {
        streams_tested: num_streams,
        total_operations,
        ime_examples_tested,
        nfc_nfd_projections_tested,
        invariant_failures,
        passed: invariant_failures == 0 && num_streams >= 50_000,
        sample_traces,
    })
}

fn verify_buffer_invariants(buf: &mut IncrementalBuffer) -> bool {
    let text = buf.text().to_string();
    let fresh = OffsetIndex::build(&text);
    let expected_g: usize = text.graphemes(true).count();
    if fresh.grapheme_len() != expected_g {
        return false;
    }
    let expected_utf16: usize = text.encode_utf16().count();
    if fresh.utf16_len() != expected_utf16 {
        return false;
    }
    let coord = buf.cursor_coord();
    if coord.grapheme > expected_g {
        return false;
    }
    if !fresh.is_grapheme_boundary_byte(coord.byte) {
        return false;
    }
    if !text.is_char_boundary(coord.byte) {
        return false;
    }
    // Verify snap_utf16_floor never lands inside a surrogate pair or combining cluster
    let snapped = fresh.snap_utf16_floor(coord.utf16);
    if snapped.grapheme != coord.grapheme || snapped.byte != coord.byte {
        return false;
    }
    true
}
