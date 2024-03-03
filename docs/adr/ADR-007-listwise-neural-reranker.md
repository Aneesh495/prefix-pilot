# ADR-007: Listwise Neural Reranker Over Multi-Source Candidate Features

- Status: Accepted
- Date: 2026-12-27

## Context
Prefix Pilot generates candidates from heterogeneous sources: the personal lexicon vault, compact radix trie, context n-gram model, safe local corpus retriever, spatial error model, and character/subword neural LM. Independent raw scores from each source live on incompatible scales.

## Decision
`ListwiseReranker` extracts an 18-dimensional feature vector per candidate, applies a learned feature projection, mean-pools a list-level context representation across all competing candidates in the batch, and predicts final ranking logits trained with ListNet cross-entropy plus a pairwise ranking margin loss across three random-initialization seeds.

## Consequences
- Positive: Candidate scoring adapts dynamically when competing word completions, phrases, and repairs appear together, and exact prefix completions suppress premature autocorrect hijacking.
- Tradeoff: Requires calibrated negative/floor log-probabilities (`-7.5` to `-9.0`) when a generator does not score a candidate, rather than leaving missing log-probs at `0.0`.
