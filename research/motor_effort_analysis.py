#!/usr/bin/env python3
"""
Computes Keystroke-Level Model (KLM) net motor effort savings across exported
Prefix Pilot trace sessions, separating live operator sessions from simulated runs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def compute_klm_effort(trace_path: Path) -> dict[str, object]:
    session = json.loads(trace_path.read_text(encoding="utf-8"))
    summary = session.get("reported_summary") or {}
    attributions = summary.get("attributions", [])
    manual = int(summary.get("manual_graphemes_typed", 0))
    raw_saved = 0
    motor_cost = 0

    for att in attributions:
        if att.get("undone"):
            motor_cost += 3
        else:
            raw_saved += int(att.get("net_graphemes_saved", 0))
            cid = att.get("candidate_id", "")
            motor_cost += 1 if cid == "c_1" else 2

    for ev in session.get("events", []):
        if ev.get("payload", {}).get("kind") == "reject":
            motor_cost += 1

    net_saved = raw_saved - motor_cost
    denom = max(manual + raw_saved, 1)
    return {
        "session_id": session.get("session_id"),
        "is_simulated": bool(summary.get("is_simulated", False)),
        "raw_graphemes_saved": raw_saved,
        "motor_keystroke_cost": motor_cost,
        "net_motor_keystrokes_saved": net_saved,
        "net_effort_reduction_ratio": net_saved / denom,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(compute_klm_effort(args.trace), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
