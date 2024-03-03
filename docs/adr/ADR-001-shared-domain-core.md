# ADR-001: Shared Domain Core Across CLI, Browser Editor, and Desktop Bridge

- Status: Accepted
- Date: 2026-12-27

## Context
Prefix Pilot targets three execution surfaces: a browser editor studio, an operator CLI, and an optional first-party desktop integration daemon. Re-implementing Unicode offset logic, privacy suppression, or ranking independently per surface would create drift between what the user sees and what the replay verifier validates.

## Decision
All surfaces bind to the same Rust domain crates (`pp-types`, `pp-unicode`, `pp-trie`, `pp-vault`, `pp-neural`, `pp-engine`). The HTTP server (`pp-server`) and the `pp.desktop.v1` NDJSON/Unix-socket bridge both drive `PrefixPilotEngine` directly rather than duplicating state machines in TypeScript or shell scripts.

## Consequences
- Positive: Buffer hashes, grapheme offsets, privacy toggles, and attribution credits behave identically across CLI, web editor, and desktop bridge.
- Tradeoff: Browser edits incur a local loopback HTTP round-trip to `127.0.0.1`, which remains well under 1 ms locally.
