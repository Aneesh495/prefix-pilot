#!/usr/bin/env python3
"""
Summarizes tokenizer fertility, byte-fallback rate, and int8 quantization
compression from `prefix-pilot tokenizer-compare` output JSON.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def summarize_tokenizer_compare(json_path: Path) -> dict[str, object]:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    byte_toks = int(data["byte_only_tokens"])
    bpe_toks = int(data["bpe_tokens"])
    uni_toks = int(data["unigram_viterbi_tokens"])
    return {
        "byte_only_tokens": byte_toks,
        "bpe_tokens": bpe_toks,
        "unigram_viterbi_tokens": uni_toks,
        "bpe_reduction_vs_bytes": 1.0 - (bpe_toks / max(byte_toks, 1)),
        "unigram_reduction_vs_bytes": 1.0 - (uni_toks / max(byte_toks, 1)),
        "bpe_lossless": bool(data["bpe_lossless"]),
        "int8_compression_ratio": data["transformer_int8_audit"]["compression_ratio"],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(summarize_tokenizer_compare(args.input), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
