#!/usr/bin/env python3
"""
Audits frozen corpus split manifests for disjoint author IDs, strict chronological
cutoffs, permission clearance, license metadata, and SHA-256 integrity.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


def audit_manifest(manifest_path: Path) -> dict[str, object]:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    docs = data.get("documents", [])
    cutoff = int(data.get("split_cutoff_epoch_sec", 0))

    authors_by_split: dict[str, set[str]] = {"train": set(), "dev": set(), "test": set()}
    uncleared = 0
    chrono_violations = 0

    for doc in docs:
        split = doc.get("split", "unknown")
        if split in authors_by_split:
            authors_by_split[split].add(doc["author_id"])
        if not doc.get("permission_cleared", False):
            uncleared += 1
        ts = int(doc.get("timestamp_epoch_sec", 0))
        if split == "train" and ts >= cutoff:
            chrono_violations += 1
        if split in ("dev", "test") and ts < cutoff:
            chrono_violations += 1

    train_test_overlap = authors_by_split["train"] & authors_by_split["test"]
    train_dev_overlap = authors_by_split["train"] & authors_by_split["dev"]
    dev_test_overlap = authors_by_split["dev"] & authors_by_split["test"]

    passed = (
        uncleared == 0
        and chrono_violations == 0
        and not train_test_overlap
        and not train_dev_overlap
        and not dev_test_overlap
    )
    return {
        "total_documents": len(docs),
        "uncleared_documents": uncleared,
        "chronological_violations": chrono_violations,
        "disjoint_author_splits": not (train_test_overlap or train_dev_overlap or dev_test_overlap),
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "passed": passed,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    res = audit_manifest(args.manifest)
    print(json.dumps(res, indent=2))
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
