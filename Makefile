.PHONY: gate historical-env test test-unit lint build

gate:
	uv run python experiments/check_gate.py

historical-env:
	bash experiments/setup_historical_env.sh

test:
	uv run pytest

test-unit:
	uv run pytest -m "not live"

lint:
	uv run ruff check .

build:
	uv build
