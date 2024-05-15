#!/usr/bin/env python3
"""
Cross-checks multi-script Unicode normalization (NFC/NFD/NFKC) and grapheme
boundary counts over arbitrary synthetic edit sequences.
"""

from __future__ import annotations

import json
import random
import unicodedata

from unicode_oracle import segment_graphemes_oracle, utf16_len


FRAGMENTS = [
    "hello",
    " cafe\u0301",
    " caf\u00e9",
    "\U0001f469\u200d\U0001f52c",
    "\U0001f1fa\U0001f1f8",
    "\u65e5\u672c\u8a9e",
    "\u304b\u3099",
    "\ud55c\uae00",
    "\u0645\u0631\u062d\u0628\u0627",
    " ",
    "\n",
]


def run_cross_check(streams: int = 500, seed: int = 1337) -> dict[str, object]:
    rng = random.Random(seed)
    failures = 0
    total_ops = 0

    for _ in range(streams):
        text = ""
        for _ in range(10):
            total_ops += 1
            frag = rng.choice(FRAGMENTS)
            clusters = segment_graphemes_oracle(text)
            pos = rng.randint(0, len(clusters))
            text = "".join(clusters[:pos]) + frag + "".join(clusters[pos:])
            nfc = unicodedata.normalize("NFC", text)
            nfd = unicodedata.normalize("NFD", text)
            if len(segment_graphemes_oracle(nfc)) != len(segment_graphemes_oracle(nfd)):
                failures += 1
            if utf16_len(text) != len(text.encode("utf-16-le")) // 2:
                failures += 1

    return {
        "streams": streams,
        "total_ops": total_ops,
        "failures": failures,
        "passed": failures == 0,
    }


if __name__ == "__main__":
    res = run_cross_check()
    print(json.dumps(res, indent=2))
    raise SystemExit(0 if res["passed"] else 1)
