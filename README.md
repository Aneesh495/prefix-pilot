# Prefix Pilot

Prefix Pilot is a from-scratch, local edit-aware autocomplete and text-repair system spanning a browser editor studio, an operator CLI, and a first-party desktop integration bridge (`pp.desktop.v1`). It combines UAX #29/UAX #15 grapheme-safe incremental text buffers, IME composition tracking, a compressed radix trie, a spatial keyboard Damerau-Levenshtein error model, an origin-scoped personal lexicon vault, a safe local corpus retriever, a pure-Rust causal Transformer LM with incremental prefix KV caching, and a learned listwise neural reranker trained from random initialization.

## Architecture Overview

```mermaid
flowchart LR
  n0["Keyboard & IME Edit Events (pp-unicode)"]
  n1["Incremental Buffer & Privacy Guard (pp-vault)"]
  n2["Trie, Error Model, Corpus & KV-Cached LM (pp-trie + pp-neural)"]
  n3["Listwise Reranker & Editor UI / CLI / Desktop (pp-engine + pp-server)"]
  n0 --> n1
  n1 --> n2
  n2 --> n3
  V["Independent Replay & Negative-Control Verifier (pp-evidence)"]
  n0 -.-> V
  n3 -.-> V
```

Architecture diagrams and rendered artifacts live in [docs/diagrams](docs/diagrams/01-system-overview.svg), architectural decision records live in [docs/adr](docs/adr/ADR-001-shared-domain-core.md), and source-linked walkthroughs live in [docs/walkthroughs](docs/walkthroughs/01-unicode-ime-walkthrough.md). See [RUNBOOK.md](docs/RUNBOOK.md) for data contracts, failure recovery semantics, limitations, and performance methodology.

## Quick Start

### Prerequisites
- Rust toolchain (`cargo` and `rustc`, edition 2021)
- Node.js 20+ and `npm` (for building the React/TypeScript browser editor)
- Python 3.11+ with `numpy` and `scipy` (for the independent Unicode oracle and evaluation charts)
- Graphviz `dot` (optional, for re-rendering `.dot` diagrams)

### Build, Test, and Run Acceptance Gates
```bash
# 1. Build web UI and run all Rust unit/integration tests
cd web && npm install --no-audit --no-fund && npm run typecheck && npm run build && cd ..
cargo test --workspace --release

# 2. Bootstrap frozen corpus splits and default config/vault
make bootstrap

# 3. Run the 50,000-stream Unicode differential oracle and Python cross-check
make oracle

# 4. Run the full G01-G06 acceptance campaign, independent verification, and 6 negative controls
make acceptance
make verify EVIDENCE=evidence/acceptance
make neg-controls

# 5. Launch the local Browser Editor Studio at http://127.0.0.1:8787
make serve PORT=8787
```

### CLI Examples
```bash
# Single-shot completion inference in code mode
cargo run --release -p pp-cli -- infer --text "fn validate_conf" --mode code --lang en

# Run the portfolio demonstration (midword cursor jump, IME composition, rejection, accept, purge)
cargo run --release -p pp-cli -- demo --run-id quick-demo --out-dir evidence/quick-demo

# Independently replay and verify an exported trace
cargo run --release -p pp-cli -- replay --trace evidence/quick-demo/demo_trace.pptrace.json

# Self-test the first-party desktop integration protocol (pp.desktop.v1)
cargo run --release -p pp-cli -- desktop-bridge --self-test

# Extended benchmarks: distillation, speculative KV verification, undo DAG, adversarial safety
cargo run --release -p pp-cli -- speculative-bench --steps 16
cargo run --release -p pp-cli -- distill --steps 24
cargo run --release -p pp-cli -- undo-tree-demo
cargo run --release -p pp-cli -- adversarial-audit
```

## Acceptance Gates and Scope of Measured Claims

- **G01 (Unicode & Suppression)**: `pp-unicode` is verified against 50,000 generated edit streams (combining marks, ZWJ emoji, regional indicators, surrogate pairs, midword jumps, undo/redo, and delayed IME compositions) with zero invariant failures and zero stale/private displays.
- **G02 (3-Seed Random-Init ML vs Baselines)**: Both the causal Transformer fluency LM and listwise reranker are trained from random initialization across three seeds (`101`, `202`, `303`) on frozen author and chronological splits. Observed demo keystroke savings are strictly separated from simulated evaluation metrics (`TraceSourceKind::SimulatedEvaluation`).
- **G03 (Latency, Cancellation & Long-File Edits)**: Benchmarks measure p50/p95 prediction latency, cancellation rate, KV-cache prefix reuse ratio, bounded cache memory, and incremental edits on documents exceeding 100,000 graphemes.
- **Synthetic editor edit benchmark**: `prefix-pilot edit-bench` measures the actual edit and offset-maintenance path, separately from G03 prediction timing. It runs 72 fixed edits across ASCII, mixed Unicode, and unanchored regional-indicator documents with front, middle, and tail positions. Every edit and periodic undo/redo is checked against a complete-text oracle. Save the JSON and run `prefix-pilot edit-bench --verify-report <file>` to recheck deterministic evidence and timing summaries. Full-index rebuild timing is a separate reference, not a claim of equivalent end-to-end editor performance. No personal text, corpus, or model input is used.

- **G04 (Human Control, Privacy & Vault Purge)**: Verifies accept, reject, undo credit revocation, multi-token partial acceptance, private/password field suppression, origin-scoped selective purge with unrelated scope preservation, and exponential aging.
- **G05 (Multilingual & Uncertainty Analysis)**: Reports domain and multilingual metrics across Prose, Code, Email/Form, Technical, French, Spanish, and German slices alongside explicit uncertain/rejected probe cases.
- **G06 (Unified Surfaces)**: Browser editor studio (`web/`), CLI (`pp-cli`), and desktop bridge (`pp-server`) all execute through `PrefixPilotEngine`.

## License
MIT License. See [LICENSE](LICENSE).
