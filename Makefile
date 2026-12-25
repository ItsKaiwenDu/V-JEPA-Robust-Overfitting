.DEFAULT_GOAL := help

PYTHON ?= .venv/bin/python
SYS_PYTHON ?= python3.11
GPU_HOURLY_USD ?= 0.60
SEED ?= 0
PANEL ?= exploration
ARCHIVE ?= data/raw/UCF101.rar

.PHONY: help setup verify check-torch test smoke prepare-data benchmark \
        train-explore train-confirm eval-test eval-clean-probe analyze paper clean

help: ## Show available commands for setup, verification, replication, and paper build
	@printf "V-JEPA 2 Robust Overfitting — Common Commands\n\n"
	@awk 'BEGIN {FS = ":.*## "} /^[a-zA-Z0-9_-]+:.*## / {printf "  make %-18s %s\n", $$1, $$2}' $(MAKEFILE_LIST)
	@printf "\nOverrides: PYTHON=$(PYTHON)  SEED=$(SEED)  PANEL=$(PANEL)  GPU_HOURLY_USD=$(GPU_HOURLY_USD)\n"

setup: ## Create .venv and install core dependencies (install PyTorch separately for your GPU)
	$(SYS_PYTHON) -m venv .venv
	.venv/bin/python -m pip install --upgrade pip
	.venv/bin/python -m pip install -r requirements-smoke.txt

verify: ## Verify repository scaffold, YAML configs, and Python syntax (matches CI)
	$(PYTHON) scripts/verify_setup.py
	$(PYTHON) -m compileall -q models scripts tests attacks datasets

check-torch: ## Inspect installed PyTorch version and CUDA/MPS availability
	$(PYTHON) scripts/verify_setup.py --check-torch

test: ## Run the automated CPU/unit test suite
	$(PYTHON) -m pytest -q

smoke: ## Run a fast 2-epoch CPU end-to-end smoke test in /tmp/vjepa_smoke
	$(PYTHON) scripts/run_experiment.py --tiny-smoke --device cpu --epochs 2 --output-root /tmp/vjepa_smoke

prepare-data: ## Decode staged UCF-101 clips (PANEL=exploration|confirmation|test)
	$(PYTHON) scripts/prepare_staged_clips.py \
		--manifests data/manifests/ucf101-staged-20x5-v1 \
		--archive $(ARCHIVE) \
		--output data/processed/staged-exploration-v1 \
		--panel $(PANEL)

benchmark: ## Benchmark GPU throughput and project 30-epoch run cost before training
	./scripts/launch_training.sh benchmark $(GPU_HOURLY_USD)

train-explore: ## Run Stage 1 clean & adversarial exploration fine-tuning (default SEED=0)
	./scripts/launch_training.sh explore $(SEED)

train-confirm: ## Run Stage 2 multi-seed confirmation (seeds 11, 22, 33; both regimes)
	./scripts/launch_confirmation.sh

eval-test: ## Run Stage 3 locked held-out test evaluation across saved checkpoints
	./scripts/launch_test_eval.sh

eval-clean-probe: ## Run local clean linear-probe evaluation across unique test checkpoints
	$(PYTHON) scripts/score_clean_probe.py

analyze: ## Recompute paired statistics, summary tables, and publication SVG figures
	$(PYTHON) scripts/analyze_paper_results.py

paper: ## Compile report/main.tex into report/paper.pdf (uses tectonic or latexmk)
	@if command -v tectonic >/dev/null 2>&1; then \
		cd report && tectonic -X compile main.tex && mv main.pdf paper.pdf; \
	elif command -v latexmk >/dev/null 2>&1; then \
		cd report && latexmk -pdf -interaction=nonstopmode main.tex && cp main.pdf paper.pdf; \
	else \
		echo "Install tectonic (brew install tectonic) or TeX Live (latexmk) to compile report/paper.pdf."; \
		exit 1; \
	fi

clean: ## Remove Python caches and temporary smoke-test outputs
	find attacks datasets models scripts tests -type d -name __pycache__ -exec rm -rf {} +
	rm -rf .pytest_cache /tmp/vjepa_smoke
