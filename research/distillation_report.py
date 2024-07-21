#!/usr/bin/env python3
"""Render teacher-student knowledge distillation convergence SVG chart from evidence JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from xml.sax.saxutils import escape


def build_svg(report: dict) -> str:
    width, height = 760, 380
    pad_l, pad_r, pad_t, pad_b = 70, 30, 50, 60
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    gru = report.get("gru_distillation", {})
    conv = report.get("conv_distillation", {})
    gru_pts = gru.get("telemetry", [])
    conv_pts = conv.get("telemetry", [])

    all_losses = [p["kl_loss"] for p in gru_pts + conv_pts] or [1.0]
    max_kl = max(all_losses) * 1.15 or 1.0
    max_step = max([p["step"] for p in gru_pts + conv_pts] or [1])

    def to_xy(step: int, kl: float) -> tuple[float, float]:
        x = pad_l + (step / max_step) * plot_w
        y = pad_t + plot_h - (kl / max_kl) * plot_h
        return x, y

    gru_poly = " ".join(f"{to_xy(p['step'], p['kl_loss'])[0]:.1f},{to_xy(p['step'], p['kl_loss'])[1]:.1f}" for p in gru_pts)
    conv_poly = " ".join(f"{to_xy(p['step'], p['kl_loss'])[0]:.1f},{to_xy(p['step'], p['kl_loss'])[1]:.1f}" for p in conv_pts)

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        f'<rect width="{width}" height="{height}" fill="#0f172a" rx="10"/>',
        '<text x="70" y="30" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="16" font-weight="600">Teacher-to-Student Knowledge Distillation KL Convergence</text>',
        f'<rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" fill="#1e293b" stroke="#334155"/>',
    ]

    if gru_poly:
        lines.append(f'<polyline fill="none" stroke="#38bdf8" stroke-width="2.5" points="{escape(gru_poly)}"/>')
    if conv_poly:
        lines.append(f'<polyline fill="none" stroke="#34d399" stroke-width="2.5" points="{escape(conv_poly)}"/>')

    g_ratio = gru.get("compression_ratio", 1.0)
    c_ratio = conv.get("compression_ratio", 1.0)
    lines.extend([
        f'<text x="{pad_l}" y="{height - 20}" fill="#38bdf8" font-family="system-ui,sans-serif" font-size="12">GRU Student (ratio={g_ratio:.2f}x)</text>',
        f'<text x="{pad_l + 240}" y="{height - 20}" fill="#34d399" font-family="system-ui,sans-serif" font-size="12">CharConv Student (ratio={c_ratio:.2f}x)</text>',
        "</svg>",
    ])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("evidence/charts/distillation.svg"))
    args = parser.parse_args()

    data = json.loads(args.input.read_text(encoding="utf-8"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(build_svg(data), encoding="utf-8")
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
