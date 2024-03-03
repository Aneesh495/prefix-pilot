# Walkthrough 03: Privacy Suppression, Scoped Vault Purge, and Undo Rollback

This walkthrough traces how Prefix Pilot protects private/hidden fields, isolates personal lexicon entries by origin scope, and handles selective purges and undo.

## 1. Field Privacy and Hidden Input Blocking
`FieldContext` in [mode.rs](../../crates/pp-types/src/mode.rs#L118-L151) captures `origin_scope`, `is_password`, `is_hidden`, `autocomplete_off`, `private_mode`, and `allow_personal_learning`. `PrivacyGuard` in [privacy.rs](../../crates/pp-vault/src/privacy.rs#L13-L52) blocks both prediction reads and personal vault writes whenever any suppression flag is set or opt-in learning is false.

## 2. Origin-Scoped Lexicon Storage and Aging
`PersonalVault` in [vault.rs](../../crates/pp-vault/src/vault.rs#L48-L250) stores entries inside `BTreeMap<String, HashMap<...>>` keyed strictly by `origin_scope`. `query_scope` reads only the caller's scope bucket. `age_entries` applies exponential half-life decay and prunes terms below `vault_prune_threshold`.

## 3. Selective Purge and Undo Credit Revocation
`PersonalVault::purge` removes matching terms or scopes while preserving unrelated scopes and terms, and `PrefixPilotEngine::purge_vault` in [pipeline.rs](../../crates/pp-engine/src/pipeline.rs#L313-L333) invalidates matching prediction cache keys immediately. When a user presses undo on an accepted completion, `PrefixPilotEngine::undo` in [pipeline.rs](../../crates/pp-engine/src/pipeline.rs#L597-L619) marks the corresponding `AttributionRecord` as `undone = true` and calls `vault.rollback_term`.
