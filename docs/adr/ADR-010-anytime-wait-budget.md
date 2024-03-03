# ADR-010: Anytime Wait-Budget Degradation Policy

- Status: Accepted
- Date: 2026-12-27

## Context
Interactive typing degrades noticeably if autocomplete stalls waiting on neural decoding under CPU contention or long-context cold starts.

## Decision
`BudgetConfig` enforces explicit `neural_budget_us` and `total_wait_budget_us` bounds. Fast generators (vault, radix trie, n-gram, error model) execute first; `decode_continuations` monitors elapsed time at every branch and token step, stopping early with `WaitBudgetStatus::DegradedNeuralBudgetCutoff` while returning ranked fast-path suggestions.

## Consequences
- Positive: Interactive responsiveness remains bounded even on slower hardware or bursts.
- Tradeoff: Multi-token neural continuations may be truncated to fast-path word completions during transient CPU spikes.
