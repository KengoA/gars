lint:
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy python/ examples/
	cargo fmt --check
	cargo clippy --workspace --all-targets -- -D warnings

format:
	uv run ruff format .
	cargo fmt

build:
	uv run maturin develop --release

test:
	cargo test --workspace
	uv run pytest --cov=gars --cov-report=term-missing --cov-fail-under=100 tests/

bench: build
	uv run maturin develop --release -m scripts/bench_capsules/Cargo.toml
	uv run --no-sync --with deap --with pymoo --with radiate --with pygad --with scipy --with optuna --with optunahub --with cmaes python scripts/benchmark.py --problem all --n-pop 500 --n-gen 32 --runs 5

.PHONY: docs-build docs-serve

docs-build:
	uv run --no-project --with "zensical>=0.0.20" --with "mkdocstrings-python>=2.0.1" zensical build --clean

docs-serve:
	uv run --no-project --with "zensical>=0.0.20" --with "mkdocstrings-python>=2.0.1" zensical serve
