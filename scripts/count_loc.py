#!/usr/bin/env python3
"""
Counts substantive original production source lines across Rust, TypeScript/React,
and Python production modules, excluding tests, docs, fixtures, vendors,
generated outputs, and blank/comment-only lines, and updates `.private/ledger.json`.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PRIVATE_DIR = ROOT / ".private"
LEDGER_PATH = PRIVATE_DIR / "ledger.json"

EXCLUDE_DIR_NAMES = {
    "target",
    "node_modules",
    "dist",
    "build",
    "evidence",
    "data",
    "models",
    ".git",
    ".private",
    ".venv",
    "__pycache__",
    "tests",
    "fixtures",
    "docs",
    "dist_pkg",
    "upload_assets",
    "release_assets",
}

PROD_EXTS = {".rs", ".ts", ".tsx", ".css", ".py"}


def is_excluded(path: Path) -> bool:
    rel = path.relative_to(ROOT)
    for part in rel.parts:
        if part in EXCLUDE_DIR_NAMES:
            return True
    name = path.name
    if name.endswith("_test.rs") or name.endswith(".test.ts") or name.endswith(".test.tsx"):
        return True
    if name.startswith("test_"):
        return True
    return False


def count_substantive_lines(path: Path) -> tuple[int, int]:
    """Returns (total_lines, substantive_non_test_lines)."""
    text = path.read_text(encoding="utf-8", errors="ignore")
    lines = text.splitlines()
    total = len(lines)
    sub = 0
    in_rust_cfg_test = False
    brace_depth = 0
    for line in lines:
        s = line.strip()
        if path.suffix == ".rs":
            if s.startswith("#[cfg(test)]"):
                in_rust_cfg_test = True
                brace_depth = 0
                continue
            if in_rust_cfg_test:
                brace_depth += s.count("{") - s.count("}")
                if brace_depth <= 0 and "}" in s:
                    in_rust_cfg_test = False
                continue
        if not s:
            continue
        if s.startswith("//") or s.startswith("/*") or s.startswith("*"):
            continue
        if path.suffix == ".py" and s.startswith("#"):
            continue
        sub += 1
    return total, sub


def main() -> None:
    PRIVATE_DIR.mkdir(parents=True, exist_ok=True)
    by_area: dict[str, dict[str, int]] = {}
    total_raw = 0
    total_sub = 0
    files_counted = 0

    for p in sorted(ROOT.rglob("*")):
        if not p.is_file() or p.suffix not in PROD_EXTS:
            continue
        if is_excluded(p):
            continue
        raw, sub = count_substantive_lines(p)
        rel = p.relative_to(ROOT)
        area = rel.parts[0] if len(rel.parts) > 1 else "root"
        if area == "crates" and len(rel.parts) >= 2:
            area = f"crates/{rel.parts[1]}"
        entry = by_area.setdefault(area, {"files": 0, "raw_lines": 0, "substantive_lines": 0})
        entry["files"] += 1
        entry["raw_lines"] += raw
        entry["substantive_lines"] += sub
        total_raw += raw
        total_sub += sub
        files_counted += 1

    ledger = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "files_counted": files_counted,
        "total_raw_lines": total_raw,
        "total_substantive_lines": total_sub,
        "target_substantive_lines": 30000,
        "by_area": by_area,
    }
    LEDGER_PATH.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
    print(f"Production files: {files_counted}, raw lines: {total_raw}, substantive lines: {total_sub}")
    for k, v in sorted(by_area.items()):
        print(f"  {k:28s} files={v['files']:3d}  substantive={v['substantive_lines']:6d}")


if __name__ == "__main__":
    main()
