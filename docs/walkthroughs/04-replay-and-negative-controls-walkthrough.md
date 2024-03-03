# Walkthrough 04: Trace Replay Verification and Semantic Negative Controls

This walkthrough traces the end-to-end portfolio demonstration, independent trace replay, and semantic tamper rejection.

## 1. End-to-End Portfolio Demo
`run_portfolio_demo` in [benchmarks.rs](../../crates/pp-evidence/src/benchmarks.rs#L94-L176) drives a real `PrefixPilotEngine` session through:
1. Partial typing (`config`) with candidate rejection followed by accepting `configuration`.
2. A midword cursor jump inserting `_v2_` inside `configuration`.
3. Acceptance of a personal vault term (`telemetry_snapshot`).
4. A Japanese IME composition (`にほん` -> `日本語`) with prediction suppression during preedit and delayed commit (`310 ms`).
5. Selective purge of `ephemeral_secret_project` while preserving `telemetry_snapshot`.

## 2. Independent Replay and Attribution Rules
`TraceReplayer::replay_and_verify` in [replay.rs](../../crates/pp-engine/src/replay.rs#L32-L299) replays every event on a fresh `IncrementalBuffer`, `ImeSession`, and `PersonalVault`, checking every post-event `observed_text_sha256` and `observed_cursor_grapheme`, rejecting any `Accept` without an active uncancelled `PredictShown` batch for the exact version and cursor, and checking for post-purge or private-field leakage.

## 3. Semantic Negative Controls
`run_negative_controls` in [neg_controls.rs](../../crates/pp-evidence/src/neg_controls.rs#L17-L163) mutates a verified evidence bundle across six failure modes (`NC-01` through `NC-06`), recomputes ordinary SHA-256 digests in `bundle_manifest.json`, and confirms `EvidenceVerifier::verify_bundle` in [verifier.rs](../../crates/pp-evidence/src/verifier.rs#L94-L280) rejects all six.
