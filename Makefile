# finops-agent — common dev tasks
# Run `make help` for the menu.

.PHONY: help install install-dev install-quant install-vllm test test-fast smoke cis api ui clean format lint typecheck

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}'

install: ## Install runtime deps only
	pip install -e .

install-dev: ## Install dev deps (pytest, ruff, mypy, jupyter)
	pip install -e ".[dev,ui]"

install-quant: ## Install quantization extras (Phase 4)
	pip install -e ".[quant]"

install-vllm: ## Install vLLM extras (Linux/CUDA only)
	pip install -e ".[vllm]"

test: ## Run pytest (full suite, incl. slow model-download tests)
	pytest tests/ -v

test-fast: ## Run the fast profile only (deselects @pytest.mark.slow)
	pytest tests/ -m "not slow"

smoke: ## End-to-end smoke: ingest → chunk → BM25 → extract (mock) → eval
	python scripts/run_extraction_smoke.py

cis: ## Confidence intervals for the CPU-measured headlines (reads docs/results/*.json)
	python scripts/compute_cis.py

api: ## Run FastAPI dev server (http://localhost:8000/docs)
	uvicorn finops.api.main:app --reload

ui: ## Run Streamlit dashboard (http://localhost:8501)
	streamlit run dashboard/app.py

format: ## Auto-format with ruff
	ruff format src tests scripts dashboard

lint: ## Lint with ruff
	ruff check src tests scripts dashboard

typecheck: ## Type-check with mypy
	mypy src

clean: ## Remove build/cache artifacts
	rm -rf build dist *.egg-info .pytest_cache .ruff_cache .mypy_cache
	find . -type d -name __pycache__ -exec rm -rf {} +
