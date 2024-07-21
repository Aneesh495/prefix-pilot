#!/usr/bin/env python3
"""Analyze undo-regret trajectories and candidate calibration across saved traces."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def compute_regret_curve(trace: dict) -> dict:
    events = trace.get("events", [])
    cumulative_manual = 0
    cumulative_saved = 0
    undone_count = 0
    points = []

    pending_savings = {}
    for ev in events:
        payload = ev.get("payload", {})
        kind = payload.get("kind")
        if kind == "insert":
            cumulative_manual += len(payload.get("text", ""))
        elif kind == "accept":
            bid = payload.get("batch_id", "")
            g = int(payload.get("accepted_graphemes", 0))
            pending_savings[bid] = g
            cumulative_saved += max(0, g - 1)
        elif kind == "undo":
            undone_count += 1
        points.append({
            "seq": ev.get("seq", 0),
            "manual_cumulative": cumulative_manual,
            "net_saved_cumulative": cumulative_saved,
            "undone_total": undone_count,
        })

    return {
        "session_id": trace.get("session_id", "unknown"),
        "events_analyzed": len(events),
        "manual_graphemes": cumulative_manual,
        "gross_accepted_savings": cumulative_saved,
        "undo_count": undone_count,
        "trajectory_points": points,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    trace = json.loads(args.trace.read_text(encoding="utf-8"))
    summary = compute_regret_curve(trace)
    rendered = json.dumps(summary, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
