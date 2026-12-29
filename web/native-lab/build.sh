#!/bin/sh
set -eu
cd "$(dirname "$0")"
test -f Cargo.lock
cargo build --locked --release --target wasm32-unknown-unknown
rm -rf site
mkdir -p site/pkg
cp index.html style.css app.js site/
wasm-bindgen --target web --out-dir site/pkg target/wasm32-unknown-unknown/release/prefix_pilot_browser.wasm
python3 - <<'PY'
import json, os
from pathlib import Path
Path('site/source.json').write_text(json.dumps({"revision": os.environ["GITHUB_SHA"]})+"\n")
Path('site/.nojekyll').touch()
PY
