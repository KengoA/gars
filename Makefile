lint:
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy python/
	cargo fmt --check
	cargo clippy --workspace --all-targets -- -D warnings

format:
	uv run ruff format .
	cargo fmt

build:
	uv run maturin develop --release

test:
	uv run pytest --cov=gars --cov-report=term-missing --cov-fail-under=100 tests/
