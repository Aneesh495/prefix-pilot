#!/usr/bin/env python3
"""
Confidence calibration and reliability curve evaluator for Prefix Pilot
candidate confidence scores vs observed acceptance accuracy.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def evaluate_calibration(pairs: list[tuple[float, bool]], bins: int = 5) -> dict[str, object]:
    if not pairs:
        return {"ece": 0.0, "brier": 0.0, "bins": []}
    probs = np.array([p for p, _ in pairs], dtype=float)
    labels = np.array([1.0 if y else 0.0 for _, y in pairs], dtype=float)
    brier = float(np.mean((probs - labels) ** 2))

    ece = 0.0
    bin_rows = []
    edges = np.linspace(0.0, 1.0, bins + 1)
    n = len(pairs)
    for idx in range(bins):
        lo, hi = float(edges[idx]), float(edges[idx + 1])
        if idx == bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            bin_rows.append({"bin": idx, "count": 0, "mean_conf": 0.0, "acc": 0.0})
            continue
        mc = float(np.mean(probs[mask]))
        acc = float(np.mean(labels[mask]))
        ece += (cnt / n) * abs(mc - acc)
        bin_rows.append({"bin": idx, "count": cnt, "mean_conf": mc, "acc": acc})

    return {"ece": float(ece), "brier": brier, "bins": bin_rows}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, help="Optional output JSON path")
    args = parser.parse_args()
    sample = [(0.88, True), (0.76, True), (0.64, True), (0.45, False), (0.22, False), (0.18, False)]
    rep = evaluate_calibration(sample)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
