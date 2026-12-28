.PHONY: setup pipeline api test up down

setup:
	uv sync

pipeline:
	uv run python -m sme_forecast.ingest
	uv run python -m sme_forecast.clean
	uv run python -m sme_forecast.features
	uv run python -m sme_forecast.evaluate
	uv run python -m sme_forecast.train
	uv run python -m sme_forecast.predict

api:
	uv run uvicorn sme_forecast.api:app --port 8000

test:
	uv run ruff check .
	uv run ruff format --check .
	uv run pytest

up:
	docker compose up --build

down:
	docker compose down
