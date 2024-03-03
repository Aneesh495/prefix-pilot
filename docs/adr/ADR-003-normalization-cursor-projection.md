# ADR-003: UAX #15 Normalization Cursor Projection

- Status: Accepted
- Date: 2026-12-27

## Context
Decomposed input (NFD, such as `e` + U+0301) and precomposed input (NFC, such as U+00E9) represent identical user-perceived characters. Normalizing an entire buffer naively can shift scalar or byte offsets and place the caret mid-cluster.

## Decision
`normalize_with_cursor_projection` projects the cursor grapheme index by normalizing the left prefix independently and clamping to valid UAX #29 boundaries on the full normalized string.

## Consequences
- Positive: Cursor positions remain anchored on valid grapheme boundaries across NFC, NFD, NFKC, and NFKD transforms.
- Tradeoff: Malformed leading combining marks immediately after a cursor clamp conservatively to the normalized target bound.
