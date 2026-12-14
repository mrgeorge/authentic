# Assemble data/train/{train,val}.parquet from the cached training pool and generations.
# Upstream steps (fetching sources, selecting the pool, briefs, generation) are listed in docs/data.md;
# generation is resumable and append-only, so rerun `make data` whenever more generations land.
.PHONY: data test lint format

data:
	uv run python -m authentic.data.trainset

test:
	uv run pytest -q

lint:
	uv run ruff check src tests
	uv run ruff format --check src tests

format:
	uv run ruff format src tests
