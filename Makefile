.PHONY: build test bootstrap demo train oracle bench acceptance verify neg-controls research diagrams lint serve release clean

RUN_ID ?= first-demo
EVIDENCE ?= evidence/$(RUN_ID)
PORT ?= 8787

build:
	cargo build --workspace --release

test:
	cargo test --workspace

bootstrap:
	cargo run --release -p pp-cli -- bootstrap --out-dir data/bootstrap

demo:
	cargo run --release -p pp-cli -- demo --run-id $(RUN_ID) --out-dir $(EVIDENCE)

train:
	cargo run --release -p pp-cli -- train --data-dir data/bootstrap --out-dir models/trained

oracle:
	cargo run --release -p pp-cli -- oracle --streams 50000 --out-dir evidence/oracle
	python3 research/unicode_oracle.py --report evidence/oracle/oracle_streams_sample.json

bench:
	cargo run --release -p pp-cli -- bench --out-dir evidence/bench

acceptance:
	cargo run --release -p pp-cli -- acceptance --data-dir data/bootstrap --model-dir models/trained --out-dir evidence/acceptance

verify:
	cargo run --release -p pp-cli -- verify --bundle $(EVIDENCE) --out $(EVIDENCE)/verification_report.json

neg-controls:
	cargo run --release -p pp-cli -- neg-controls --bundle evidence/acceptance --out evidence/negative_controls.json

research:
	python3 research/unicode_oracle.py --self-test
	python3 research/evaluation.py --acceptance-dir evidence/acceptance --out-dir docs/figures

diagrams:
	python3 scripts/render_diagrams.py

lint:
	python3 scripts/lint_docs.py
	cargo clippy --workspace --all-targets -- -D warnings

serve:
	cargo run --release -p pp-cli -- serve --data-dir data/bootstrap --model-dir models/trained --web-dir web/dist --port $(PORT)

release:
	cargo run --release -p pp-cli -- release --tag v0.1.0 --out-dir dist_pkg/release

clean:
	cargo clean
	rm -rf evidence dist_pkg upload_assets release_assets
