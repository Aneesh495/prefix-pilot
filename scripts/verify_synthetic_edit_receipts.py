#!/usr/bin/env python3
"""Independent literal reference for the fixed synthetic editor benchmark alphabet.

This is intentionally not a general Unicode segmenter. It rejects characters
outside the benchmark's known alphabet and implements the pertinent CR/LF,
Extend/ZWJ, pictographic ZWJ and RI pairing rules directly.
"""
import hashlib
import json
import sys

EDITS = ["x", "\u0301", "", "\r", "👩\u200d", "🇧", " z ", "\r\n"]
FIXTURES = [
    ("ascii", "alpha beta gamma delta\n" * 6000),
    ("mixed", "alpha e\u0301 👩\u200d🔬 🇦🇧\r\n" * 10500),
    ("no_anchor_ri", "a" * 120000 + "🇦" * 12000 + "!"),
]
EP = {"👩", "🔬"}
RI = {"🇦", "🇧"}
EXT = "\u0301"
ZWJ = "\u200d"
CONTROL = {"\r", "\n"}
ALLOWED = set("abcdefghijklmnopqrstuvwxyz !\r\n") | EP | RI | {EXT, ZWJ}


def boundaries(text):
    if not set(text) <= ALLOWED:
        raise ValueError("outside literal benchmark alphabet")
    coords = [0]
    consecutive_ri = int(bool(text) and text[0] in RI)
    for i in range(1, len(text)):
        before, current = text[i - 1], text[i]
        if before == "\r" and current == "\n":
            joined = True
        elif before in CONTROL or current in CONTROL:
            joined = False
        elif current in {EXT, ZWJ}:
            joined = True
        elif before == ZWJ and current in EP:
            j = i - 2
            while j >= 0 and text[j] == EXT:
                j -= 1
            joined = j >= 0 and text[j] in EP
        else:
            joined = before in RI and current in RI and consecutive_ri % 2 == 1
        if not joined:
            coords.append(i)
        consecutive_ri = consecutive_ri + 1 if current in RI else 0
    if text:
        coords.append(len(text))
    return coords


def evidence(name, position, initial):
    text = initial
    coords = boundaries(text)
    initial_count = len(coords) - 1
    checked = len(coords)
    pairs = 0
    for step, replacement in enumerate(EDITS):
        length = len(coords) - 1
        start = {
            "front": min(step, length),
            "middle": min(length // 2 + step, length),
            "tail": max(0, length - step),
        }[position]
        end = min(start + step % 3, length)
        previous = len(coords)
        text = text[:coords[start]] + replacement + text[coords[end]:]
        coords = boundaries(text)
        checked += 2 * len(coords)
        if step % 4 == 0:
            checked += previous + len(coords)
            pairs += 1
    return {
        "fixture": name,
        "position": position,
        "initial_bytes": len(initial.encode("utf-8")),
        "initial_graphemes": initial_count,
        "edits": len(EDITS),
        "undo_redo_pairs": pairs,
        "coordinates_checked": checked,
        "final_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }


def main():
    expected = [
        evidence(name, position, initial)
        for name, initial in FIXTURES
        for position in ["front", "middle", "tail"]
    ]
    if len(sys.argv) == 1:
        print(json.dumps(expected))
        return
    with open(sys.argv[1], encoding="utf-8") as source:
        report = json.load(source)
    assert report["schema"] == "prefix-pilot.synthetic-editor.v1"
    assert [row["evidence"] for row in report["rows"]] == expected
    for row in report["rows"]:
        for label in ["edit", "full_index_rebuild"]:
            metric = row[label]
            samples = sorted(metric["samples_ns"])
            assert len(samples) == len(EDITS) and all(type(k) is int and k >= 0 for k in samples)
            assert metric["p50_ns"] == samples[len(samples) // 2]
            assert metric["p95_ns"] == samples[len(samples) * 95 // 100]
    print("independent literal Python replay: 9 receipts, 72 edits, 18 undo/redo pairs")


if __name__ == "__main__":
    main()
