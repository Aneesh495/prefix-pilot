# ADR-012: Semantic Negative Controls Beyond Digest Verification

- Status: Accepted
- Date: 2026-12-27

## Context
Checksum manifests detect accidental file corruption or naive tampering, but fail if an attacker or buggy exporter recomputes ordinary SHA-256 digests after fabricating keystroke credits or hiding private-field text leakage.

## Decision
`pp-evidence::neg_controls` exercises six semantic mutations (`NC-01` through `NC-06`) covering misattributed acceptance credit, hidden non-trace edits, private-field prediction leakage, superseded selection display, post-purge personal residue, and forged candidate acceptance. After each mutation, the suite recomputes ordinary SHA-256 hashes in `bundle_manifest.json` and requires `EvidenceVerifier` to reject all six bundles.

## Consequences
- Positive: Verification guarantees semantic invariant enforcement rather than surface file-hash consistency alone.
- Tradeoff: Running the negative control suite executes full trace replay six times during acceptance validation.
