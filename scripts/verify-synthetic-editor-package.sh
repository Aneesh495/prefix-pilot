#!/usr/bin/env bash
# Build the actual CLI from a detached, reproducible public source archive.
# Run only deliberately synthetic editor inputs, not any personal data or service.
set -euo pipefail

repo="$(git rev-parse --show-toplevel)"
revision="$(git -C "$repo" rev-parse HEAD)"
out="${1:?provide output directory}"
mkdir -p "$out"
out="$(cd "$out" && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

git -C "$repo" archive --format=tar --prefix=prefix-pilot/ "$revision" | gzip -n > "$out/source.tar.gz"
git -C "$repo" archive --format=tar --prefix=prefix-pilot/ "$revision" | gzip -n > "$work/repeat.tar.gz"
cmp "$out/source.tar.gz" "$work/repeat.tar.gz"
printf '%s\n' "$revision" > "$out/SOURCE-REVISION"
mkdir "$work/unpacked" "$work/bin" "$work/empty"
tar -xzf "$out/source.tar.gz" -C "$work/unpacked"
source="$work/unpacked/prefix-pilot"
# Resolve only the archived lockfile; the usual CI dependency cache may be used.
cargo build --locked --release -p pp-cli --manifest-path "$source/Cargo.toml" --target-dir "$work/target"
install -m 0755 "$work/target/release/prefix-pilot" "$work/bin/prefix-pilot"
install -m 0755 "$work/bin/prefix-pilot" "$out/prefix-pilot"
cd "$work/empty"
"$work/bin/prefix-pilot" --version
"$work/bin/prefix-pilot" edit-bench > "$out/editor-report.json"
"$work/bin/prefix-pilot" edit-bench --verify-report "$out/editor-report.json"

python3 "$source/scripts/verify_synthetic_edit_receipts.py" "$out/editor-report.json"
python3 - "$out/editor-report.json" <<'PY'
import copy
import json
from pathlib import Path
import sys

report = json.loads(Path(sys.argv[1]).read_text())
assert len(report["rows"]) == 9
assert sum(r["evidence"]["edits"] for r in report["rows"]) == 72
assert sum(r["evidence"]["undo_redo_pairs"] for r in report["rows"]) == 18
for kind in ["timing", "coordinates", "hash"]:
    altered = copy.deepcopy(report)
    if kind == "timing":
        altered["rows"][0]["edit"]["p95_ns"] += 1
    elif kind == "coordinates":
        altered["rows"][0]["evidence"]["coordinates_checked"] += 1
    else:
        altered["rows"][0]["evidence"]["final_sha256"] = "0" * 64
    Path(f"altered-{kind}.json").write_text(json.dumps(altered))
PY
for altered in altered-{timing,coordinates,hash}.json; do
  if "$work/bin/prefix-pilot" edit-bench --verify-report "$altered"; then
    echo "altered native receipt was accepted: $altered" >&2
    exit 1
  fi
  if python3 "$source/scripts/verify_synthetic_edit_receipts.py" "$altered"; then
    echo "altered literal receipt was accepted: $altered" >&2
    exit 1
  fi
done
(cd "$out" && sha256sum SOURCE-REVISION source.tar.gz prefix-pilot editor-report.json > SHA256SUMS && sha256sum -c SHA256SUMS)
