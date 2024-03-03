# ADR-004: Explicit IME Composition State Machine and Suppression

- Status: Accepted
- Date: 2026-12-27

## Context
Japanese, Chinese, Korean, and dead-key input methods emit intermediate preedit strings and clause candidates (`compositionstart`, `compositionupdate`, `compositionend`) with variable commit delays. Showing inline ghost text or autocorrecting during active preedit confuses users and corrupts composition ranges.

## Decision
`ImeSession` models `Idle` and `Composing` phases explicitly, segments preedit clauses, and records delayed commit timings (`delayed_ms`). `PrefixPilotEngine::predict` returns `WaitBudgetStatus::SuppressedImeComposing` with an empty candidate list whenever `ime.is_composing()` is true, and `TraceReplayer` rejects any trace containing `PredictShown` during active IME composition.

## Consequences
- Positive: Zero interference with OS or browser IME candidate windows; delayed commits remain measurable in error reports.
- Tradeoff: Predictions pause during multi-clause composition until commit or cancellation.
