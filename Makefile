# Developer shortcuts. Works in Git Bash, WSL, macOS and Linux.
# On Windows PowerShell without make, run the same commands shown in README.md.
#
# Override the interpreter if needed:  make test PY=.venv/Scripts/python
PY ?= python
DATASET ?= 1
API_URL ?= http://127.0.0.1:8000

.PHONY: help install lint test test-unit test-int test-ui run-api run-ui demo \
        docker-build docker-up docker-down

help:  ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-14s %s\n", $$1, $$2}'

install:  ## Install Python dependencies
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt

lint:  ## Run ruff (lint only)
	$(PY) -m ruff check .

test: test-unit test-int  ## Unit + integration tests (needs .env for integration)

test-unit:  ## Fast tests, no database needed
	$(PY) -m pytest tests/unit -q

test-int:  ## Integration tests against the database in .env
	$(PY) -m pytest tests/integration -q

test-ui:  ## Dashboard tests (start the API on port 8000 first)
	$(PY) -m pytest tests/ui -q

run-api:  ## Start the FastAPI server with auto-reload
	$(PY) -m uvicorn app.main:app --reload --port 8000

run-ui:  ## Start the Streamlit dashboard
	$(PY) -m streamlit run ui/app.py --server.port 8501

demo:  ## Full self-healing story against the running API (set DATASET=<id>)
	$(PY) -m scripts.simulate_traffic --dataset-id $(DATASET) --demo

docker-build:  ## Build the production image
	docker build -t recalibra:latest .

docker-up:  ## Start API and dashboard with docker compose
	docker compose up --build -d

docker-down:  ## Stop the stack (volumes are kept)
	docker compose down
