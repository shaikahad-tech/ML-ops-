UV ?= uv
UV_RUN = $(UV) run --frozen
DEV_RUN = $(UV) run --frozen --extra dev
ALIAS ?= champion

.PHONY: help install lock data train evaluate promote export drift test serve lint format clean

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

install:  ## Install locked runtime and development dependencies
	$(UV) sync --frozen --extra dev

lock:  ## Regenerate the canonical uv lockfile
	$(UV) lock

data:  ## Generate synthetic data
	$(UV_RUN) mlops data --config configs/default.yaml

train:  ## Run the full training pipeline
	$(UV_RUN) mlops train --config configs/default.yaml

evaluate:  ## Evaluate a registered model (set DATA and MODEL_URI)
	$(UV_RUN) mlops evaluate --data $(DATA) --model-uri $(MODEL_URI)

promote:  ## Promote a candidate after evaluation gates
	$(UV_RUN) mlops promote --data $(DATA) --source-alias candidate --target-alias $(ALIAS)

export:  ## Export a registered model locally (set MODEL_URI and OUTPUT_DIR)
	$(UV_RUN) mlops export --model-uri $(MODEL_URI) --output $(OUTPUT_DIR)

drift:  ## Compare reference and current datasets
	$(UV_RUN) mlops drift --reference $(REFERENCE) --current $(CURRENT)

test:  ## Run the test suite
	$(DEV_RUN) pytest -v

serve:  ## Start the API server
	$(UV_RUN) mlops serve --host 0.0.0.0 --port 8000 --reload

lint:  ## Lint
	$(DEV_RUN) ruff check .

format:  ## Format code
	$(DEV_RUN) ruff format .

clean:  ## Remove generated artifacts
	rm -rf mlruns data/*.csv outputs exported *.log metrics.json evaluation.json drift-report.json .pytest_cache __pycache__ .ruff_cache
