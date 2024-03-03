# Walkthrough 01: Grapheme-Safe Editing, UTF-16 Snapping, and IME Lifecycle

This walkthrough traces how Prefix Pilot keeps cursor offsets and text versions valid across combining marks, ZWJ emoji sequences, midword jumps, and delayed IME commits.

## 1. Dense Multi-Coordinate Offset Index
`OffsetIndex::build` in [offsets.rs](../../crates/pp-unicode/src/offsets.rs#L17-L48) scans `text.grapheme_indices(true)` and records aligned boundary tables for UTF-8 byte offsets, UTF-16 code units, and Unicode scalar counts.
- Surrogate pairs and ZWJ emoji clusters never split when snapping via `snap_utf16_floor` in [offsets.rs](../../crates/pp-unicode/src/offsets.rs#L85-L92).
- On buffers at or above 4,096 graphemes, `patch_after_replace` in [offsets.rs](../../crates/pp-unicode/src/offsets.rs#L118-L220) anchors on surrounding whitespace or newline boundaries, re-segments only the localized edit slice, and shifts tail offsets in O(edit + tail_shift).

## 2. UAX #15 Normalization Cursor Projection
When normalizing NFD combining accents to NFC (or vice versa), `normalize_with_cursor_projection` in [norm.rs](../../crates/pp-unicode/src/norm.rs#L30-L52) normalizes the left prefix independently and projects the grapheme index onto the full normalized string.

## 3. IME Composition and Delayed Commit Suppression
`ImeSession` in [ime.rs](../../crates/pp-unicode/src/ime.rs#L22-L98) tracks `Idle` vs `Composing` phases, clause breaks, and `delayed_commit_count` when commits take 250 ms or more. Inside [pipeline.rs](../../crates/pp-engine/src/pipeline.rs#L400-L416), active IME composition returns `WaitBudgetStatus::SuppressedImeComposing` with zero candidates.

## 4. Independent Oracle Verification
`run_unicode_oracle` in [oracle.rs](../../crates/pp-unicode/src/oracle.rs#L48-L150) exercises 50,000+ generated edit streams with mixed Unicode fragments and IME sequences, cross-checked by the independent Python segmenter in [unicode_oracle.py](../../research/unicode_oracle.py).
