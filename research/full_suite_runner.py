#!/usr/bin/env python3
"""Run local Python oracle, evaluation plots, calibration, and release audits together."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def run_step(cmd: list[str], cwd: Path) -> None:
    print(f"[run] {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=cwd, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Step failed ({proc.returncode}): {' '.join(cmd)}")


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    run_step([sys.executable, "research/unicode_oracle.py", "--self-test"], root)
    run_step([sys.executable, "research/unicode_fuzz_cross_check.py", "--ops", "2000"], root)

    acc = root / "evidence" / "acceptance"
    if acc.exists():
        run_step(
            [
                sys.executable,
                "research/evaluation.py",
                "--bundle-dir",
                str(acc),
                "--out-dir",
                str(root / "evidence" / "charts"),
            ],
            root,
        )
        run_step(
            [
                sys.executable,
                "research/release_auditor.py",
                "--bundle-dir",
                str(acc),
            ],
            root,
        )
    print("Python research suite checks complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
