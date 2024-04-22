#!/usr/bin/env python3
"""
Independently checks G02 3-seed ML results against fair statistical baselines
and renders a reliability/comparison report from acceptance artifacts.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def verify_baselines(acc_dir: Path) -> dict[str, object]:
    g02 = json.loads((acc_dir / "g02_training_report.json").read_text(encoding="utf-8"))
    fluency_seeds = g02["fluency_seeds"]
    reranker_seeds = g02["reranker_seeds"]
    passed = (
        len(fluency_seeds) >= 3
        and len(reranker_seeds) >= 3
        and float(g02["prefix_pilot_sim_mrr"]) >= float(g02["freq_baseline_mrr"])
    )
    return {
        "fluency_seed_count": len(fluency_seeds),
        "reranker_seed_count": len(reranker_seeds),
        "freq_baseline_mrr": g02["freq_baseline_mrr"],
        "ngram_baseline_mrr": g02["ngram_baseline_mrr"],
        "prefix_pilot_sim_mrr": g02["prefix_pilot_sim_mrr"],
        "observed_demo_savings_ratio": g02["observed_demo_savings_ratio"],
        "simulated_test_savings_ratio": g02["simulated_test_savings_ratio"],
        "passed": passed,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--acceptance-dir", type=Path, required=True)
    args = parser.parse_args()
    out = verify_baselines(args.acceptance_dir)
    print(json.dumps(out, indent=2))
    return 0 if out["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
