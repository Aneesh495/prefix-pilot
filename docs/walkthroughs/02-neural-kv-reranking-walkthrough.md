# Walkthrough 02: Incremental KV Caching and 3-Seed Neural Ranking

This walkthrough traces the pure-Rust Transformer LM, incremental prefix KV cache, and listwise neural reranker.

## 1. Hybrid Byte + BPE Subword Tokenization
`HybridTokenizer` in [tokenizer.rs](../../crates/pp-neural/src/tokenizer.rs#L31-L162) reserves 16 special control tokens (including mode and language prefix tokens) and 256 byte-fallback tokens before learned BPE merges, guaranteeing lossless encoding for any UTF-8 input.

## 2. Longest-Common-Prefix KV Cache Reuse
`IncrementalKvCache::prepare_prefix` in [kv_cache.rs](../../crates/pp-neural/src/kv_cache.rs#L68-L102) compares incoming token IDs against `cached_tokens`, computes `lcp_len`, truncates K/V layer vectors to `lcp_len`, and instructs `FluencyTransformer::forward_incremental` in [transformer.rs](../../crates/pp-neural/src/transformer.rs#L343-L378) to compute only the diverged suffix. During multi-branch decoding in [decoder.rs](../../crates/pp-neural/src/decoder.rs#L35-L154), each rollout truncates back to `base_kv_len` so speculative continuations do not corrupt the prefix cache.

## 3. Listwise Reranker and 3-Seed Training
`ListwiseReranker` in [reranker.rs](../../crates/pp-neural/src/reranker.rs#L25-L194) combines 18 per-candidate features with mean-pooled candidate-list context and trains via ListNet cross-entropy plus pairwise margin loss. `train_fluency_seed` and `train_reranker_seed` in [trainer.rs](../../crates/pp-neural/src/trainer.rs#L33-L202) train seeds `101`, `202`, and `303` from random initialization on the frozen training split only.
