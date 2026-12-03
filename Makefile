.PHONY: setup check lint format typecheck test dev eval

setup:
	uv sync
	uv run pre-commit install

check: lint typecheck test

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff format .
	uv run ruff check --fix .

typecheck:
	uv run pyright

test:
	uv run pytest

# make dev ARGS=--record saves your test calls to recordings/; ARGS=--verbose shows debug logs.
dev:
	uv run python -m voice_agent $(ARGS)

eval:
	@echo "Phase 3: the evaluation suite is not implemented yet."
