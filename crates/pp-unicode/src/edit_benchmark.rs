//! Synthetic editor measurements, separate from the G03 prediction-latency report.
use crate::{IncrementalBuffer, OffsetIndex, TextCoordinate};
use pp_types::{sha256_hex, ErrorCode, PrefixPilotError, Result};
use serde::{Deserialize, Serialize};
use std::time::Instant;
use unicode_segmentation::UnicodeSegmentation;

const SCHEMA: &str = "prefix-pilot.synthetic-editor.v1";
const EDITS: [&str; 8] = ["x", "\u{0301}", "", "\r", "👩\u{200d}", "🇧", " z ", "\r\n"];

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EditEvidence {
    pub fixture: String,
    pub position: String,
    pub initial_bytes: usize,
    pub initial_graphemes: usize,
    pub edits: usize,
    pub undo_redo_pairs: usize,
    pub coordinates_checked: usize,
    pub final_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EditTiming {
    pub samples_ns: Vec<u64>,
    pub p50_ns: u64,
    pub p95_ns: u64,
}

impl EditTiming {
    fn from_samples(samples_ns: Vec<u64>) -> Self {
        let mut ordered = samples_ns.clone();
        ordered.sort_unstable();
        Self {
            p50_ns: ordered[ordered.len() / 2],
            p95_ns: ordered[(ordered.len() * 95 / 100).min(ordered.len() - 1)],
            samples_ns,
        }
    }

    fn valid(&self) -> bool {
        self.samples_ns.len() == EDITS.len()
            && *self == Self::from_samples(self.samples_ns.clone())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EditBenchmarkRow {
    pub evidence: EditEvidence,
    pub edit: EditTiming,
    pub full_index_rebuild: EditTiming,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EditBenchmarkReport {
    pub schema: String,
    pub rows: Vec<EditBenchmarkRow>,
}

fn mismatch(reason: &str) -> PrefixPilotError {
    PrefixPilotError::new(ErrorCode::OracleMismatch, reason.to_string())
}

fn reference(text: &str) -> Vec<TextCoordinate> {
    let mut result = vec![TextCoordinate::default()];
    let mut utf16 = 0;
    let mut scalar = 0;
    for (byte, cluster) in text.grapheme_indices(true) {
        utf16 += cluster.encode_utf16().count();
        scalar += cluster.chars().count();
        result.push(TextCoordinate {
            byte: byte + cluster.len(),
            utf16,
            scalar,
            grapheme: result.len(),
        });
    }
    result
}

fn check_index(index: &OffsetIndex, expected: &[TextCoordinate]) -> Result<usize> {
    if index.grapheme_len() + 1 != expected.len() {
        return Err(mismatch("grapheme count differs from complete-text oracle"));
    }
    for coord in expected {
        if index.coord_at_grapheme(coord.grapheme)? != *coord {
            return Err(mismatch("byte, UTF-16 or scalar boundary mismatch"));
        }
    }
    Ok(expected.len())
}

fn check_buffer(
    buffer: &mut IncrementalBuffer,
    text: &str,
    coords: &[TextCoordinate],
    cursor: usize,
) -> Result<usize> {
    if buffer.text() != text || buffer.cursor_grapheme() != cursor {
        return Err(mismatch("edited text or cursor differs from literal replay"));
    }
    check_index(buffer.offset_index(), coords)
}

fn elapsed_ns(start: Instant) -> u64 {
    start.elapsed().as_nanos().min(u64::MAX as u128) as u64
}

fn run_case(name: &str, position: &str, initial: &str) -> Result<EditBenchmarkRow> {
    let mut expected_text = initial.to_owned();
    let mut coords = reference(initial);
    let initial_graphemes = coords.len() - 1;
    let mut buffer = IncrementalBuffer::new(initial, initial.len() + 4096)?;
    let mut checked = check_buffer(&mut buffer, initial, &coords, initial_graphemes)?;
    let mut edit_ns = Vec::new();
    let mut rebuild_ns = Vec::new();
    let mut pairs = 0;
    for (step, replacement) in EDITS.iter().enumerate() {
        let len = coords.len() - 1;
        let start = match position {
            "front" => step.min(len),
            "middle" => (len / 2 + step).min(len),
            "tail" => len.saturating_sub(step),
            _ => return Err(mismatch("unknown synthetic edit position")),
        };
        let end = (start + step % 3).min(len);
        let start_byte = coords[start].byte;
        let end_byte = coords[end].byte;
        let previous_cursor = buffer.cursor_grapheme();
        let previous_text = expected_text.clone();
        expected_text.replace_range(start_byte..end_byte, replacement);

        // Time the actual public editor operation, including offset updates,
        // cursor projection and history. Oracle work is outside the timer.
        let timer = Instant::now();
        buffer.replace_grapheme_span(start, end, replacement)?;
        edit_ns.push(elapsed_ns(timer));

        // Separately report the cost of building a complete index on the
        // resulting text. This reference omits history and text mutation.
        let timer = Instant::now();
        let rebuilt = OffsetIndex::build(&expected_text);
        rebuild_ns.push(elapsed_ns(timer));
        coords = reference(&expected_text);
        let cursor = coords.partition_point(|c| c.byte <= start_byte + replacement.len()) - 1;
        checked += check_buffer(&mut buffer, &expected_text, &coords, cursor)?;
        checked += check_index(&rebuilt, &coords)?;

        if step % 4 == 0 {
            buffer.undo().ok_or_else(|| mismatch("missing undo delta"))?;
            let previous_coords = reference(&previous_text);
            checked += check_buffer(&mut buffer, &previous_text, &previous_coords, previous_cursor)?;
            buffer.redo().ok_or_else(|| mismatch("missing redo delta"))?;
            checked += check_buffer(&mut buffer, &expected_text, &coords, cursor)?;
            pairs += 1;
        }
    }
    Ok(EditBenchmarkRow {
        evidence: EditEvidence {
            fixture: name.to_owned(),
            position: position.to_owned(),
            initial_bytes: initial.len(),
            initial_graphemes,
            edits: EDITS.len(),
            undo_redo_pairs: pairs,
            coordinates_checked: checked,
            final_sha256: sha256_hex(expected_text.as_bytes()),
        },
        edit: EditTiming::from_samples(edit_ns),
        full_index_rebuild: EditTiming::from_samples(rebuild_ns),
    })
}

/// Runs only fixed synthetic strings. No corpus, personal history, file input,
/// model, server, or desktop integration is involved.
pub fn run_synthetic_edit_benchmark() -> Result<EditBenchmarkReport> {
    let fixtures = [
        ("ascii", "alpha beta gamma delta\n".repeat(6000)),
        ("mixed", "alpha e\u{0301} 👩\u{200d}🔬 🇦🇧\r\n".repeat(10_500)),
        ("no_anchor_ri", "a".repeat(120_000) + &"🇦".repeat(12_000) + "!"),
    ];
    let mut rows = Vec::new();
    for (name, text) in &fixtures {
        for position in ["front", "middle", "tail"] {
            rows.push(run_case(name, position, text)?);
        }
    }
    Ok(EditBenchmarkReport { schema: SCHEMA.to_string(), rows })
}

/// Replays all fixed synthetic fixtures and independently checks deterministic
/// evidence. Sample summaries are recalculated; wall-clock authenticity is
/// not established by checking a saved report.
pub fn verify_synthetic_edit_report(report: &EditBenchmarkReport) -> Result<()> {
    if report.schema != SCHEMA || report.rows.len() != 9 {
        return Err(mismatch("invalid synthetic edit report shape"));
    }
    let expected = run_synthetic_edit_benchmark()?;
    for (actual, reference) in report.rows.iter().zip(&expected.rows) {
        if actual.evidence != reference.evidence
            || !actual.edit.valid()
            || !actual.full_index_rebuild.valid()
        {
            return Err(mismatch("synthetic edit receipt or timing summary differs"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn synthetic_edit_benchmark_receipts_and_tamper_controls() {
        let mut report = run_synthetic_edit_benchmark().unwrap();
        assert_eq!(report.rows.len(), 9);
        assert!(report.rows.iter().all(|r| r.evidence.initial_graphemes >= 100_000
            && r.evidence.edits == 8 && r.evidence.undo_redo_pairs == 2));
        verify_synthetic_edit_report(&report).unwrap();
        report.rows[0].evidence.final_sha256 = "wrong".into();
        assert!(verify_synthetic_edit_report(&report).is_err());
        report.rows[0].evidence.final_sha256 = run_case("ascii", "front", &"alpha beta gamma delta\n".repeat(6000))
            .unwrap().evidence.final_sha256;
        report.rows[0].edit.p95_ns = report.rows[0].edit.p95_ns.wrapping_add(1);
        assert!(verify_synthetic_edit_report(&report).is_err());
    }

    #[test]
    fn bounded_synthetic_editor_rejects_invalid_edits_without_mutation() {
        let mut buffer = IncrementalBuffer::new("abc", 3).unwrap();
        let before = buffer.text_sha256();
        assert!(buffer.replace_grapheme_span(1, 1, "x").is_err());
        assert!(buffer.replace_grapheme_span(4, 4, "").is_err());
        assert_eq!(buffer.text_sha256(), before);
        assert_eq!(buffer.version_id(), 0);
    }
}
