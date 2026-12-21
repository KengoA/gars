lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff format .

build:
	uv run maturin develop --release

test:
	uv run pytest --cov=fast_ga --cov-report=term-missing --cov-fail-under=100 tests/
