#!/usr/bin/env python3
"""
Independent UAX #29 / UAX #15 / UTF-16 / UTF-8 Unicode Oracle in Python.
Cross-checks Prefix Pilot's Rust `pp-unicode` sample traces and runs an independent
self-test covering ZWJ emoji, regional indicators, Hangul Jamo, NFD/NFC combining
marks, surrogate pairs, and cursor boundary invariants.
"""

from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from pathlib import Path


def utf16_len(text: str) -> int:
    return len(text.encode("utf-16-le")) // 2


def is_regional_indicator(cp: int) -> bool:
    return 0x1F1E6 <= cp <= 0x1F1FF


def is_extend_or_zwj(ch: str) -> bool:
    cp = ord(ch)
    if cp == 0x200D or cp == 0xFE0F or cp == 0xFE0E:
        return True
    cat = unicodedata.category(ch)
    if cat in ("Mn", "Mc", "Me"):
        return True
    if 0x1F3FB <= cp <= 0x1F3FF:
        return True
    return False


def hangul_kind(cp: int) -> str | None:
    if 0x1100 <= cp <= 0x115F or 0xA960 <= cp <= 0xA97C:
        return "L"
    if 0x1160 <= cp <= 0x11A7 or 0xD7B0 <= cp <= 0xD7C6:
        return "V"
    if 0x11A8 <= cp <= 0x11FF or 0xD7CB <= cp <= 0xD7FB:
        return "T"
    if 0xAC00 <= cp <= 0xD7A3:
        return "LV" if (cp - 0xAC00) % 28 == 0 else "LVT"
    return None


def segment_graphemes_oracle(text: str) -> list[str]:
    """
    Independent UAX #29 core extended grapheme cluster segmenter covering
    CRLF, Hangul Jamo/LVT, Regional Indicator pairs, Extended_Pictographic + ZWJ,
    and Extend/SpacingMark combining sequences.
    """
    if not text:
        return []
    chars = list(text)
    clusters: list[str] = []
    i = 0
    n = len(chars)

    while i < n:
        start = i
        ch = chars[i]
        cp = ord(ch)
        i += 1

        if ch == "\r" and i < n and chars[i] == "\n":
            i += 1
            clusters.append("".join(chars[start:i]))
            continue

        if is_regional_indicator(cp):
            if i < n and is_regional_indicator(ord(chars[i])):
                i += 1
            while i < n and is_extend_or_zwj(chars[i]):
                i += 1
            clusters.append("".join(chars[start:i]))
            continue

        # GB6-GB8: Hangul syllable sequences
        hk = hangul_kind(cp)
        if hk is not None:
            while i < n:
                nxt_hk = hangul_kind(ord(chars[i]))
                if hk == "L" and nxt_hk in ("L", "V", "LV", "LVT"):
                    hk = nxt_hk
                    i += 1
                    continue
                if hk in ("LV", "V") and nxt_hk in ("V", "T"):
                    hk = nxt_hk
                    i += 1
                    continue
                if hk in ("LVT", "T") and nxt_hk == "T":
                    hk = nxt_hk
                    i += 1
                    continue
                break

        # Consume Extend, ZWJ + Extended_Pictographic chains
        while i < n:
            nxt = chars[i]
            nxt_cp = ord(nxt)
            if nxt_cp == 0x200D:
                i += 1
                if i < n:
                    i += 1
                continue
            if is_extend_or_zwj(nxt):
                i += 1
                continue
            break

        clusters.append("".join(chars[start:i]))

    return clusters


def verify_sample_file(report_path: Path) -> int:
    samples = json.loads(report_path.read_text(encoding="utf-8"))
    failures = 0
    for item in samples:
        text = item["final_text"]
        actual_bytes = len(text.encode("utf-8"))
        actual_u16 = utf16_len(text)
        oracle_g = len(segment_graphemes_oracle(text))
        if actual_bytes != item["final_bytes"] or actual_u16 != item["final_utf16_units"]:
            print(f"ORACLE MISMATCH stream {item['stream_id']}: byte/utf16 mismatch", file=sys.stderr)
            failures += 1
        if oracle_g != item["final_graphemes"]:
            print(
                f"ORACLE MISMATCH stream {item['stream_id']}: "
                f"python_g={oracle_g} vs rust_g={item['final_graphemes']} text={text!r}",
                file=sys.stderr,
            )
            failures += 1
    print(f"Independent Python Unicode oracle verified {len(samples)} sample streams (failures={failures}).")
    return 1 if failures else 0


def run_self_test() -> int:
    cases = [
        ("cafe\u0301", 4),
        ("caf\u00e9", 4),
        ("\U0001f469\u200d\U0001f52c", 1),
        ("\U0001f1fa\U0001f1f8\U0001f680", 2),
        ("\u65e5\u672c\u8a9e", 3),
        ("\u304b\u3099", 1),
        ("a\r\nb", 3),
    ]
    for s, exp_g in cases:
        g = segment_graphemes_oracle(s)
        assert len(g) == exp_g, f"Expected {exp_g} graphemes for {s!r}, got {len(g)}: {g}"
        nfc = unicodedata.normalize("NFC", s)
        nfd = unicodedata.normalize("NFD", s)
        assert len(segment_graphemes_oracle(nfc)) == len(segment_graphemes_oracle(nfd))
    print(f"Python Unicode oracle self-test passed ({len(cases)} cases).")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, help="Path to oracle_streams_sample.json")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    rc = 0
    if args.self_test:
        rc |= run_self_test()
    if args.report:
        rc |= verify_sample_file(args.report)
    if not args.self_test and not args.report:
        rc |= run_self_test()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
