# ADR-008: Scoped Personal Lexicon Vault with Selective Purge and Exponential Aging

- Status: Accepted
- Date: 2026-12-27

## Context
Personalization improves completion relevance on domain vocabulary and repetitive forms, but mixing entries across applications or failing to delete sensitive terms breaks user trust and leaks context across origins.

## Decision
`PersonalVault` partitions all entries strictly by `origin_scope` (such as `local.editor.default` vs `work.notes` vs `personal.journal`), enforces `PrivacyGuard` checks before any write, applies exponential half-life aging (`vault_half_life_hours`), rolls back entries on immediate undo, and supports selective purge by scope, term, or full wipe while verifying disk snapshots with SHA-256 checksums.

## Consequences
- Positive: Purging a sensitive term or origin leaves unrelated scopes intact and is provably audited in acceptance tests and negative controls.
- Tradeoff: Terms do not transfer automatically across distinct origin scopes unless indexed through an explicit permission-cleared corpus.
