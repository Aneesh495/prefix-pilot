#!/usr/bin/env python3
"""
Statistical evaluation and clean SVG figure generation for Prefix Pilot
acceptance evidence (`G01` through `G06`). Uses NumPy/SciPy without heavy
plotting runtime dependencies and writes deterministic SVG charts under `docs/figures/`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats


def svg_bar_chart(
    title: str,
    subtitle: str,
    labels: list[str],
    values: list[float],
    unit: str,
    out_path: Path,
    color: str = "#38bdf8",
) -> None:
    width = 760
    height = 360
    pad_l, pad_r, pad_t, pad_b = 72, 32, 68, 68
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    max_v = max(max(values, default=1.0), 1e-6) * 1.15
    bar_w = plot_w / max(len(labels), 1)

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#0c1118" rx="8"/>',
        f'<text x="{pad_l}" y="30" fill="#e6edf6" font-family="Inter, sans-serif" font-size="17" font-weight="700">{title}</text>',
        f'<text x="{pad_l}" y="50" fill="#8ea0b8" font-family="Inter, sans-serif" font-size="12">{subtitle}</text>',
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{width - pad_r}" y2="{pad_t + plot_h}" stroke="#334155" stroke-width="1.5"/>',
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" stroke="#334155" stroke-width="1.5"/>',
    ]

    for idx, (lbl, val) in enumerate(zip(labels, values)):
        bh = (val / max_v) * plot_h
        bx = pad_l + idx * bar_w + bar_w * 0.18
        bw = bar_w * 0.64
        by = pad_t + plot_h - bh
        lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{color}" rx="4"/>')
        lines.append(
            f'<text x="{bx + bw/2:.1f}" y="{by - 7:.1f}" text-anchor="middle" fill="#e6edf6" '
            f'font-family="monospace" font-size="12">{val:.3f}{unit}</text>'
        )
        lines.append(
            f'<text x="{bx + bw/2:.1f}" y="{pad_t + plot_h + 22}" text-anchor="middle" fill="#cbd5e1" '
            f'font-family="Inter, sans-serif" font-size="11">{lbl}</text>'
        )

    lines.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def analyze_acceptance(acc_dir: Path, out_dir: Path) -> dict[str, object]:
    g02 = json.loads((acc_dir / "g02_training_report.json").read_text(encoding="utf-8"))
    g03 = json.loads((acc_dir / "g03_latency_bench.json").read_text(encoding="utf-8"))
    g05 = json.loads((acc_dir / "g05_multilingual_report.json").read_text(encoding="utf-8"))

    fluency_mrrs = np.array([s["test_mrr"] for s in g02["fluency_seeds"]], dtype=float)
    reranker_mrrs = np.array([s["test_mrr"] for s in g02["reranker_seeds"]], dtype=float)

    f_mean = float(np.mean(fluency_mrrs))
    f_std = float(np.std(fluency_mrrs, ddof=1)) if len(fluency_mrrs) > 1 else 0.0
    r_mean = float(np.mean(reranker_mrrs))
    r_std = float(np.std(reranker_mrrs, ddof=1)) if len(reranker_mrrs) > 1 else 0.0

    # One-sample t-check comparing 3-seed reranker MRR vs frequency baseline
    t_stat, p_val = stats.ttest_1samp(reranker_mrrs, popmean=g02["freq_baseline_mrr"])

    svg_bar_chart(
        title="Held-Out Mean Reciprocal Rank: Prefix Pilot vs Baselines (G02)",
        subtitle="Frozen author and chronological test split; simulated policy isolated from demo credit",
        labels=["Frequency", "N-gram", "Fluency (3-seed)", "Reranker (3-seed)", "Pipeline Sim"],
        values=[
            float(g02["freq_baseline_mrr"]),
            float(g02["ngram_baseline_mrr"]),
            f_mean,
            r_mean,
            float(g02["prefix_pilot_sim_mrr"]),
        ],
        unit="",
        out_path=out_dir / "g02_mrr_comparison.svg",
        color="#38bdf8",
    )

    svg_bar_chart(
        title="Online Prediction Latency Profile (G03)",
        subtitle=f"Rapid entry & long-file ({g03['long_file_graphemes']} graphemes) p50/p95 in microseconds",
        labels=["Rapid p50", "Rapid p95", "Long-File p50", "Long-File p95"],
        values=[
            float(g03["p50_latency_us"]),
            float(g03["p95_latency_us"]),
            float(g03["long_file_p50_us"]),
            float(g03["long_file_p95_us"]),
        ],
        unit="us",
        out_path=out_dir / "g03_latency_profile.svg",
        color="#34d399",
    )

    domain_labels = [f"{d['mode']}/{d['language']}" for d in g05["domain_metrics"]]
    domain_mrrs = [float(d["mrr"]) for d in g05["domain_metrics"]]
    svg_bar_chart(
        title="Multilingual and Domain Slice MRR (G05)",
        subtitle="Evaluated across Prose, Code, Email/Form, Technical, French, Spanish, and German",
        labels=domain_labels[:8],
        values=domain_mrrs[:8],
        unit="",
        out_path=out_dir / "g05_domain_mrr.svg",
        color="#a78bfa",
    )

    summary = {
        "fluency_3seed_mean_mrr": f_mean,
        "fluency_3seed_std_mrr": f_std,
        "reranker_3seed_mean_mrr": r_mean,
        "reranker_3seed_std_mrr": r_std,
        "reranker_vs_freq_t_stat": float(t_stat) if np.isfinite(t_stat) else 0.0,
        "reranker_vs_freq_p_value": float(p_val) if np.isfinite(p_val) else 1.0,
        "observed_demo_savings_ratio": float(g02["observed_demo_savings_ratio"]),
        "simulated_test_savings_ratio": float(g02["simulated_test_savings_ratio"]),
        "kv_cache_hit_ratio": float(g03["kv_cache_hit_ratio"]),
    }
    (out_dir / "statistical_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--acceptance-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    analyze_acceptance(args.acceptance_dir, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
