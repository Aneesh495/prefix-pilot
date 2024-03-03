# ADR-005: Generation-Epoch Cooperative Cancellation

- Status: Accepted
- Date: 2026-12-27

## Context
Fast typing, midword cursor jumps, and selection changes routinely supersede an in-flight prediction before decoding finishes. Displaying a stale suggestion after the caret moves causes wrong insertions and invalidates keystroke attribution.

## Decision
`IncrementalBuffer` bumps a monotonic `generation_id` on every insert, delete, replace, cursor jump, selection change, undo, redo, or privacy toggle. `CancellationRegistry` issues a `CancellationToken` bound to that `generation_id` and checks `token.is_cancelled()` before neural decoding, inside decoding loops, and before committing `PredictShown`. `accept_candidate` also rejects any batch whose `version_id`, `generation_id`, or `cursor_grapheme` no longer matches the buffer.

## Consequences
- Positive: Stale predictions are aborted early and can never receive keystroke credit.
- Tradeoff: Rapid bursts produce higher measured cancellation rates, which must be reported honestly alongside latency.
