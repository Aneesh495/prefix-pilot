#!/usr/bin/env python3
"""
Profiles incremental prefix KV cache reuse vs full recomputation across
sequential typing and mid-document cursor edits from acceptance telemetry.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def profile_kv_from_acceptance(acc_dir: Path) -> dict[str, object]:
    g03 = json.loads((acc_dir / "g03_latency_bench.json").read_text(encoding="utf-8"))
    hit_ratio = float(g03.get("kv_cache_hit_ratio", 0.0))
    recompute_fraction = max(0.0, 1.0 - hit_ratio)
    return {
        "kv_cache_hit_ratio": hit_ratio,
        "estimated_recompute_fraction": recompute_fraction,
        "estimated_compute_speedup": 1.0 / max(recompute_fraction, 0.05),
        "kv_bytes_allocated": int(g03.get("kv_bytes_allocated", 0)),
        "cache_bytes_allocated": int(g03.get("cache_bytes_allocated", 0)),
        "long_file_graphemes": int(g03.get("long_file_graphemes", 0)),
        "long_file_p95_us": int(g03.get("long_file_p95_us", 0)),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--acceptance-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(profile_kv_from_acceptance(args.acceptance_dir), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
