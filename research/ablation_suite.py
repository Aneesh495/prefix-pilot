#!/usr/bin/env python3
"""
Runs deterministic ablation analyses over Prefix Pilot's acceptance bundle:
1. 3-seed variance & confidence intervals for Fluency Transformer and Listwise Reranker
2. Baseline delta table (Prefix Pilot vs Frequency vs N-gram)
3. Latency & KV-cache prefix-reuse efficiency analysis
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def compute_seed_stats(seeds: list[dict]) -> dict[str, float]:
    mrrs = np.array([s["test_mrr"] for s in seeds], dtype=float)
    p1s = np.array([s["precision_at_1"] for s in seeds], dtype=float)
    arr = np.array([s["mean_arrival_us"] for s in seeds], dtype=float)
    return {
        "n_seeds": len(seeds),
        "mrr_mean": float(np.mean(mrrs)),
        "mrr_std": float(np.std(mrrs, ddof=1)) if len(mrrs) > 1 else 0.0,
        "mrr_min": float(np.min(mrrs)),
        "mrr_max": float(np.max(mrrs)),
        "p_at_1_mean": float(np.mean(p1s)),
        "arrival_us_mean": float(np.mean(arr)),
    }


def run_ablations(acc_dir: Path, out_path: Path) -> dict[str, object]:
    g02 = json.loads((acc_dir / "g02_training_report.json").read_text(encoding="utf-8"))
    g03 = json.loads((acc_dir / "g03_latency_bench.json").read_text(encoding="utf-8"))
    g04 = json.loads((acc_dir / "g04_lifecycle_report.json").read_text(encoding="utf-8"))
    g05 = json.loads((acc_dir / "g05_multilingual_report.json").read_text(encoding="utf-8"))

    fluency_stats = compute_seed_stats(g02["fluency_seeds"])
    reranker_stats = compute_seed_stats(g02["reranker_seeds"])

    sim_mrr = float(g02["prefix_pilot_sim_mrr"])
    freq_mrr = float(g02["freq_baseline_mrr"])
    ngram_mrr = float(g02["ngram_baseline_mrr"])

    report = {
        "fluency_3seed": fluency_stats,
        "reranker_3seed": reranker_stats,
        "pipeline_vs_baselines": {
            "prefix_pilot_sim_mrr": sim_mrr,
            "freq_baseline_mrr": freq_mrr,
            "ngram_baseline_mrr": ngram_mrr,
            "gain_over_freq_abs": sim_mrr - freq_mrr,
            "gain_over_ngram_abs": sim_mrr - ngram_mrr,
        },
        "latency_and_kv_efficiency": {
            "rapid_p50_us": g03["p50_latency_us"],
            "rapid_p95_us": g03["p95_latency_us"],
            "long_file_graphemes": g03["long_file_graphemes"],
            "long_file_p95_us": g03["long_file_p95_us"],
            "kv_cache_hit_ratio": g03["kv_cache_hit_ratio"],
            "cancellation_rate": g03["cancellation_rate"],
        },
        "lifecycle_gates": {
            "undo_revoked_credit": g04["undo_revoked_credit"],
            "privacy_blocked": g04["privacy_blocked_prediction"] and g04["privacy_blocked_learning"],
            "purge_selective": g04["selective_purge_removed_target"]
            and g04["selective_purge_preserved_unrelated"],
        },
        "multilingual_slices": len(g05["domain_metrics"]),
        "autocorrect_false_positive_rate": g05["autocorrect_false_positive_rate"],
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--acceptance-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run_ablations(args.acceptance_dir, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
