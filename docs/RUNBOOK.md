# Prefix Pilot Operations, Contracts, and Performance Runbook

## 1. Data Contracts
- **Configuration (`prefix-pilot.config.v1`)**: Defined in `crates/pp-types/src/config.rs`. `EngineConfig::validate()` rejects unsupported schema versions, invalid neural/total wait budgets, non-divisible attention head dimensions, and out-of-range edit distances before mutating any state.
- **Replayable Trace (`prefix-pilot.trace.v1`)**: Defined in `crates/pp-types/src/trace.rs`. Captures `TraceEvent` sequences (`Insert`, `Delete`, `Replace`, `CursorJump`, `SelectionChange`, `ImeStart`, `ImeUpdate`, `ImeCommit`, `ImeCancel`, `PredictShown`, `PredictCancelled`, `Accept`, `Reject`, `Undo`, `Redo`, `ModeSwitch`, `PrivacyToggle`, `VaultPurge`, `VaultAge`) with optional per-event SHA-256 buffer digests and cursor grapheme positions.
- **Desktop Integration (`pp.desktop.v1`)**: Defined in `crates/pp-server/src/desktop_bridge.rs`. Exposes NDJSON RPC over stdio or Unix domain sockets (`Handshake`, `AttachField`, `SyncInsert`, `SyncDelete`, `CursorJump`, `ImeStart`, `ImeCommit`, `RequestCompletion`, `Accept`, `FocusLost`, `PurgeScope`).

## 2. Operator Runbook
1. Bootstrap frozen corpus splits and initial config/vault:
   ```bash
   cargo run --release -p pp-cli -- bootstrap --out-dir data/bootstrap
   ```
2. Train 3 random-init seeds for Fluency LM and Listwise Reranker:
   ```bash
   cargo run --release -p pp-cli -- train --data-dir data/bootstrap --out-dir models/trained
   ```
3. Run the 50,000-stream Unicode differential oracle and Python cross-check:
   ```bash
   make oracle
   ```
4. Run the portfolio demonstration (midword jump, IME, rejection, accept, purge):
   ```bash
   make demo
   ```
5. Run full G01 through G06 acceptance, independent verification, and negative controls:
   ```bash
   make acceptance && make verify EVIDENCE=evidence/acceptance && make neg-controls
   ```
6. Start the Browser Editor UI and local HTTP server:
   ```bash
   cd web && npm run build && cd .. && make serve PORT=8787
   ```

## 3. Degraded Modes and Failure Recovery
- **Neural Wait-Budget Cutoff (`WaitBudgetStatus::DegradedNeuralBudgetCutoff`)**: When elapsed prediction time reaches `neural_budget_us`, decoding halts and returns fast-path trie, vault, corpus, and n-gram candidates without blocking keystrokes.
- **Superseded Cancellation (`WaitBudgetStatus::CancelledSuperseded`)**: Any keystroke, cursor jump, or focus loss increments `generation_id` and sets the `CancellationToken`, discarding in-flight results prior to UI commit.
- **Vault Corruption (`ErrorCode::VaultCorrupted`)**: `PersonalVault::save_atomic` writes to a `.tmp` sibling and renames atomically with a payload SHA-256 digest. Corrupted snapshots fail checksum verification on load instead of silently serving bad weights.
- **Clean Cleanup**: Temporary negative-control staging directories under the OS temp folder are removed automatically at the end of `run_negative_controls`.

## 4. Known Limitations and Unfavorable Cases
- **Compact Model Capacity**: The local CPU-trainable Transformer (`d_model=64`, `n_layers=2`) runs within strict laptop latency and disk limits, so open-ended creative multi-sentence generation is out of scope; completions intentionally target next-grapheme, word, short phrase, and repair spans.
- **Code Mode Autocorrect Suppression**: `InputMode::Code` disables automatic inline replacement so valid identifiers (such as `rx_buf`) are not rewritten into prose words; users see non-destructive spelling hints instead.
- **OOV and Adversarial Prefixes**: Out-of-vocabulary prefixes (such as `xq`) produce low-confidence candidates or empty batches and are surfaced as rejected/uncertain cases rather than forced completions.
- **Delayed IME Commits**: Active IME preedit suppresses all inline ghost text until composition commits or cancels, even when OS commit delays exceed 300 ms.
