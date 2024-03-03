# ADR-006: Pure-Rust Causal Transformer and Incremental Prefix KV Cache

- Status: Accepted
- Date: 2026-12-27

## Context
External deep learning runtimes add multi-gigabyte dependencies and opaque execution overhead. Prefix Pilot needs deterministic multi-seed training from random initialization, inspectable gradients, and fast prefix-reusing online decoding within tight local memory and latency limits.

## Decision
`pp-neural` implements a pure-Rust multi-layer causal Transformer with RoPE, Pre-RMSNorm, weight-tied embeddings, analytical backpropagation, and AdamW optimization. During inference, `IncrementalKvCache` computes the longest common token prefix (`lcp_len`) against prior context, retains `0..lcp_len` layer K/V rows verbatim, and recomputes only the modified suffix. Multi-candidate speculative rollouts truncate back to `base_kv_len` between branches.

## Consequences
- Positive: Zero heavyweight ML runtime dependencies, deterministic weight SHA-256 checksums, and high prefix KV reuse during sequential typing.
- Tradeoff: Model capacity is intentionally compact so CPU training across three seeds and sub-20 ms online decoding remain practical on standard laptops.
