.PHONY: install lint test eval eval-search eval-live run up down

install:
	pip install -e ".[dev,embeddings,otel]"

lint:
	ruff check . && mypy ara evals tests

test:
	pytest -q

eval:
	python -m evals.run_eval

eval-search:  ## downloads two small local models once
	python -m evals.retrieval_eval --compare

eval-live:  ## costs money: real Claude calls
	python -m evals.run_eval --live --out evals/results/live.json

run:
	uvicorn ara.main:app --reload

up:
	docker compose up --build -d

down:
	docker compose down -v
