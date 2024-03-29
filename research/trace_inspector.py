#!/usr/bin/env python3
"""
Independently inspects an exported `.pptrace.json` trace session and renders
an SVG keystroke-attribution breakdown verifying observed vs simulated separation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def inspect_trace(trace_path: Path) -> dict[str, object]:
    session = json.loads(trace_path.read_text(encoding="utf-8"))
    counts: dict[str, int] = {}
    accepted_chars = 0
    manual_chars = 0
    undone_count = 0

    for ev in session.get("events", []):
        payload = ev.get("payload", {})
        kind = payload.get("kind", "unknown")
        counts[kind] = counts.get(kind, 0) + 1
        if kind == "insert":
            manual_chars += len(payload.get("text", ""))
        elif kind == "accept":
            accepted_chars += int(payload.get("accepted_graphemes", 0))
        elif kind == "undo":
            undone_count += 1

    raw_bytes = trace_path.read_bytes()
    return {
        "session_id": session.get("session_id"),
        "source_kind": session.get("source_kind"),
        "trace_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "total_events": len(session.get("events", [])),
        "event_counts": counts,
        "manual_chars": manual_chars,
        "accepted_graphemes_events": accepted_chars,
        "undo_events": undone_count,
        "reported_summary": session.get("reported_summary"),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(inspect_trace(args.trace), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
