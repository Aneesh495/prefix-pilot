# ADR-002: Localized UAX #29 Incremental Offset Patching

- Status: Accepted
- Date: 2026-12-27

## Context
Editors must map cleanly between UTF-8 bytes, UTF-16 code units (used by browser DOMs and JS runtimes), Unicode scalars, and UAX #29 extended grapheme clusters. Re-scanning a 125,000-grapheme document on every keystroke produces unacceptable tail latency in interactive typing.

## Decision
`OffsetIndex` maintains dense boundary arrays (`grapheme_to_byte`, `grapheme_to_utf16`, `grapheme_to_scalar`) and uses `patch_after_replace` on buffers of 4,096 or more graphemes. It anchors left and right on ASCII whitespace or newline boundaries around the edited span, re-segments only the local slice, and shifts the suffix deltas.

## Consequences
- Positive: Long-file edits drop from hundreds of milliseconds to low single-digit milliseconds while preserving exact UAX #29 cluster boundaries and surrogate-safe UTF-16 snapping.
- Tradeoff: Non-whitespace-delimited 100k-character lines fall back to scanning up to the anchor window cap or full rebuild on edge cases.
