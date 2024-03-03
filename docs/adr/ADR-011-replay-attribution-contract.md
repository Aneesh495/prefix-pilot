# ADR-011: Replayable Trace Format and Strict Keystroke Credit Attribution

- Status: Accepted
- Date: 2026-12-27

## Context
Autocomplete systems can overstate productivity if dismissed suggestions, hidden edits, or superseded batches are counted toward keystroke savings, or if simulated acceptance is mixed with observed human interaction.

## Decision
`TraceSession` (`prefix-pilot.trace.v1`) records every edit, cursor jump, selection, IME phase, `PredictShown`, `Accept`, `Reject`, `Undo`, privacy toggle, and vault purge with post-event buffer SHA-256 and cursor grapheme coordinates. `TraceReplayer` grants keystroke credit only when an explicit `Accept` matches an active uncancelled `PredictShown` batch for the exact version and cursor, revokes credit on immediate `Undo`, and separates `LiveBrowserUi`/`LiveCliOperator` totals from `SimulatedEvaluation`.

## Consequences
- Positive: Independent verification catches hidden edits, forged accepts, and inflated credits even if bundle hashes are recomputed.
- Tradeoff: Trace logs record character-level editing sequences, so traces from private sessions must remain excluded from shared artifacts.
