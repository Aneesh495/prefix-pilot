#![allow(unknown_lints, clippy::needless_range_loop, clippy::too_many_arguments, clippy::manual_is_multiple_of)]

pub mod bidi;
pub mod buffer;
pub mod case_folding;
pub mod context_window_ring;
pub mod diff_patch;
pub mod edit_benchmark;
pub mod grapheme;
pub mod grapheme_cluster_table_ext;
pub mod grapheme_edit_ops;
pub mod ime;
pub mod ime_composer;
pub mod layout_geometry_ext;
pub mod line_wrap;
pub mod norm;
pub mod offsets;
pub mod oracle;
pub mod rope_chunked;
pub mod script_detector;
pub mod script_profiles;
pub mod surrogate;
pub mod unicode_tables;
pub mod word_break;

pub use bidi::{
    analyze_bidi_line, caret_inline_direction, classify_char_bidi, classify_grapheme_bidi,
    logical_to_visual_grapheme, BaseDirection, BidiClass, BidiLineLayout, BidiRun,
};
pub use buffer::{EditDelta, IncrementalBuffer};
pub use case_folding::{ObservedCaseShape, UnicodeCaseEngine};
pub use context_window_ring::GraphemeRingBuffer;
pub use diff_patch::{diff_grapheme_texts, diff_to_trace_payloads, DiffOpKind, GraphemeDiffOp};
pub use grapheme::{
    analyze_cursor_context, classify_grapheme, infer_language_from_window, is_word_grapheme,
    CursorTokenContext, ScriptClass,
};
pub use grapheme_cluster_table_ext::{
    classify_char_width, grapheme_display_width, ClusterWidthClass, TerminalWidthProjector,
};
pub use grapheme_edit_ops::GraphemeEditOps;
pub use ime::{ImePhase, ImeSession};
pub use ime_composer::{ComposerSnapshot, ImeInputScheme, LocalImeComposer};
pub use layout_geometry_ext::{KeyboardLayoutModel, PhysicalKeyGeometry};
pub use line_wrap::{locate_visual_cursor, wrap_graphemes_to_width, VisualCursorPos, VisualLine};
pub use norm::{
    fold_diacritics_and_case, normalize_str, normalize_with_cursor_projection, NormForm,
    NormalizedProjection,
};
pub use offsets::{OffsetIndex, TextCoordinate};
pub use oracle::{run_unicode_oracle, OracleSampleStream, UnicodeOracleReport};
pub use rope_chunked::ChunkedRope;
pub use script_detector::{MultiScriptDetector, ScriptDistribution};
pub use script_profiles::ScriptLocaleProfile;
pub use surrogate::{sanitize_utf16_selection, LineColumnCoord, LineColumnIndex};
pub use unicode_tables::{count_complex_clusters, gcb_property, segment_uax29_clusters, GcbProperty};
pub use word_break::{
    segment_sentences, segment_words_with_subtokens, sentence_context_around,
    split_identifier_subtokens, SentenceSpan, WordSpan,
};

#[cfg(test)]
mod tests {
    use super::*;
    use pp_types::{BoundaryTag, CasePolicy, InputMode, LanguageTag};

    #[test]
    fn zwj_emoji_and_regional_indicators_never_split() {
        let s = "hi \u{1F469}\u{200D}\u{1F52C}\u{1F1FA}\u{1F1F8}!";
        let idx = OffsetIndex::build(s);
        // 'h', 'i', ' ', scientist emoji (1 grapheme!), US flag (1 grapheme!), '!'
        assert_eq!(idx.grapheme_len(), 6);
        // Attempting to snap mid-UTF16 surrogate of the scientist emoji snaps cleanly to its start
        let scientist_coord = idx.coord_at_grapheme(3).unwrap();
        let mid_utf16 = scientist_coord.utf16 + 2;
        let snapped = idx.snap_utf16_floor(mid_utf16);
        assert_eq!(snapped.grapheme, 3);
        assert_eq!(snapped.byte, scientist_coord.byte);
    }

    #[test]
    fn nfc_nfd_cursor_projection_preserves_grapheme_position() {
        let nfd = "cafe\u{0301} au lait";
        let proj = normalize_with_cursor_projection(nfd, 4, NormForm::Nfc);
        assert_eq!(proj.normalized, "caf\u{00E9} au lait");
        assert_eq!(proj.projected_grapheme, 4);
    }

    #[test]
    fn midword_cursor_and_undo_redo_maintain_exact_versions() {
        let mut buf = IncrementalBuffer::new("function", 65_536).unwrap();
        let v0 = buf.version_id();
        buf.cursor_jump(4).unwrap();
        let cursor_byte = buf.cursor_coord().byte;
        let has_sel = buf.has_selection();
        let ctx = analyze_cursor_context(
            buf.text(),
            cursor_byte,
            has_sel,
            false,
            InputMode::Code,
            LanguageTag::English,
        );
        assert!(ctx.is_midword);
        assert_eq!(ctx.left_prefix, "func");
        assert_eq!(ctx.right_suffix, "tion");
        assert_eq!(ctx.boundary_tag, BoundaryTag::MidWord);

        buf.insert("_v2_").unwrap();
        assert_eq!(buf.text(), "func_v2_tion");
        assert!(buf.version_id() > v0);
        buf.undo().unwrap();
        assert_eq!(buf.text(), "function");
        assert_eq!(buf.cursor_grapheme(), 4);
        buf.redo().unwrap();
        assert_eq!(buf.text(), "func_v2_tion");
    }

    #[test]
    fn oracle_1000_streams_passes_in_unit_test() {
        let report = run_unicode_oracle(1000, 42).unwrap();
        assert_eq!(report.invariant_failures, 0);
        assert!(report.ime_examples_tested > 50);
    }

    #[test]
    fn bidi_romaji_deadkey_and_subtokens_behave_cleanly() {
        let bidi = analyze_bidi_line("\u{0645}\u{0631}\u{062D}\u{0628}\u{0627} hello");
        assert_eq!(bidi.base_direction, BaseDirection::Rtl);
        assert!(bidi.has_mixed_scripts);

        let mut romaji = LocalImeComposer::new(ImeInputScheme::JapaneseRomaji);
        for ch in "nihongo".chars() {
            romaji.feed_key(ch);
        }
        assert_eq!(romaji.commit_all(), "にほんご");

        let mut dk = LocalImeComposer::new(ImeInputScheme::LatinDeadKey);
        for ch in "caf'e".chars() {
            dk.feed_key(ch);
        }
        assert_eq!(dk.commit_all(), "café");

        let sub = split_identifier_subtokens("validateHTTPConfig_v2");
        assert_eq!(sub, vec!["validate", "HTTP", "Config", "v", "2"]);

        let sample = "cafe\u{0301} \u{1F469}\u{200D}\u{1F52C}\u{1F1FA}\u{1F1F8} \u{1100}\u{1161}\r\nx";
        let ours = segment_uax29_clusters(sample);
        let ref_clusters: Vec<&str> = unicode_segmentation::UnicodeSegmentation::graphemes(sample, true).collect();
        assert_eq!(ours, ref_clusters);

        let fr = ScriptLocaleProfile::for_language(LanguageTag::French);
        assert_eq!(fr.strip_elision_prefix("l'editeur"), ("l'", "editeur"));

        let mut rope = ChunkedRope::from_str("hello world ".repeat(400).as_str());
        assert!(rope.chunk_count() >= 2);
        let orig_g = rope.len_graphemes();
        rope.insert_at_grapheme(6, "local ").unwrap();
        assert_eq!(rope.len_graphemes(), orig_g + 6);

        let mut b = IncrementalBuffer::new("abc def", 4096).unwrap();
        assert_eq!(GraphemeEditOps::delete_word_left(&mut b, InputMode::Prose).unwrap(), 3);
        assert_eq!(b.text(), "abc ");

        let wrapped = wrap_graphemes_to_width("日本語 hello world", 8);
        assert!(wrapped.len() >= 2);
        let ops = diff_grapheme_texts("cafe\u{0301} au lait", "caf\u{00E9} black");
        assert!(!ops.is_empty());

        assert_eq!(UnicodeCaseEngine::to_uppercase_locale("straße", LanguageTag::German), "STRASSE");
        assert_eq!(
            UnicodeCaseEngine::adapt_candidate_casing("Val", "validate", CasePolicy::SmartCase, LanguageTag::English),
            "Validate"
        );

        let mut ring = GraphemeRingBuffer::with_capacity(16);
        ring.load_around_cursor("cafe\u{0301} world", 6);
        ring.push_insert_at_cursor("_");
        assert!(ring.left_window(8).ends_with("cafe\u{0301}_"));
        assert!(ring.shift_cursor(2));
        assert!(ring.shift_cursor(-2));

        let qwerty = KeyboardLayoutModel::build(pp_types::KeyboardLayout::Qwerty);
        let dvorak = KeyboardLayoutModel::build(pp_types::KeyboardLayout::Dvorak);
        assert!(qwerty.key_distance('a', 's') < qwerty.key_distance('a', 'p'));
        assert!(dvorak.sequence_motor_cost_ms("theory") > 0.0);
        assert!(!qwerty.nearest_neighbors('g', 4).is_empty());

        let twp = TerminalWidthProjector::build("a\u{0301}日\u{1F469}\u{200D}\u{1F52C}b");
        assert_eq!(twp.column_at_grapheme(0), 0);
        assert_eq!(twp.column_at_grapheme(1), 1);
        assert_eq!(twp.column_at_grapheme(2), 3);
        assert_eq!(twp.total_columns, 6);

        let sd_de = MultiScriptDetector::classify("Die große Straße und Konfiguration für das System");
        assert_eq!(sd_de.detected_language, LanguageTag::German);
        let sd_ja = MultiScriptDetector::classify("これは日本語の入力テストです");
        assert_eq!(sd_ja.detected_language, LanguageTag::Japanese);
    }
}
