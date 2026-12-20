.PHONY: check format lint mypy ty test

check: format lint mypy ty test

format:
	uv run --locked ruff format --check .

lint:
	uv run --locked ruff check .

mypy:
	uv run --locked mypy .

ty:
	uv run --locked ty check .

test:
	uv run --locked pytest
