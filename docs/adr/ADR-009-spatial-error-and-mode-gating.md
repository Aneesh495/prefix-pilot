# ADR-009: Spatial Keyboard Error Model and Mode-Specific Repair Gating

- Status: Accepted
- Date: 2026-12-27

## Context
Standard edit distance treats all character substitutions equally, even though adjacent-key slips (such as `e` vs `r` on QWERTY) and cross-hand transpositions are far more likely than distant key swaps. Furthermore, aggressive inline autocorrect in source code editors corrupts valid variable names.

## Decision
`KeyboardGeometry` models physical key coordinates and hand assignments across QWERTY, Dvorak, Colemak, and AZERTY layouts and calibrates personal confusion counts when repairs are accepted. `FuzzyErrorModel` computes spatially weighted Damerau-Levenshtein costs. `InputMode::Code` disables automatic replacement (`allow_autocorrect() == false`) and restricts error suggestions to non-intrusive spelling hints.

## Consequences
- Positive: Adjacent-key and transposition typos rank higher in prose without introducing autocorrect false positives on code identifiers.
- Tradeoff: Users on custom non-standard split layouts fall back to default spatial distances until personal confusion counts accumulate.
