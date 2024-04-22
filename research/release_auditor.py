#!/usr/bin/env python3
"""
Verifies release bundle artifact SHA-256 manifests and streams check sums
against `release_manifest.json` or `SHA256SUMS.txt`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


def audit_release_dir(release_dir: Path) -> dict[str, object]:
    manifest_path = release_dir / "release_manifest.json"
    if not manifest_path.exists():
        return {"ok": False, "error": f"missing {manifest_path}"}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    mismatches = []
    checked = 0
    for entry in manifest.get("artifact_hashes", []):
        target = release_dir / entry["relative_path"]
        if not target.exists():
            mismatches.append(f"missing:{entry['relative_path']}")
            continue
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual != entry["sha256"]:
            mismatches.append(f"hash_mismatch:{entry['relative_path']}")
        checked += 1
    return {
        "ok": len(mismatches) == 0 and len(manifest.get("open_gates", [])) == 0,
        "tag": manifest.get("tag"),
        "source_revision": manifest.get("source_revision"),
        "artifacts_checked": checked,
        "open_gates": manifest.get("open_gates", []),
        "mismatches": mismatches,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--release-dir", type=Path, required=True)
    args = parser.parse_args()
    res = audit_release_dir(args.release_dir)
    print(json.dumps(res, indent=2))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
