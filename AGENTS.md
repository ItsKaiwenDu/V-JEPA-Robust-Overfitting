# Project Guidance (`AGENTS.md`)

> **Maintenance rule:** Keep this file under 150 lines so it is never truncated in agent context.
> Update `## Current status` **in place** — never prepend historical logs here (use `progress.md`).

## Research scope

- **Research question:** During adversarial fine-tuning of V-JEPA 2's native masked prediction loss, does performance on unseen videos deteriorate after initially improving, even while adversarial training loss continues to decrease?
- **Model:** V-JEPA 2 ViT-L/16 (`checkpoints/vitl.pt`), pinned upstream commit `204698b45b3712590f06245fbfba32d3be539812` in `external/vjepa2/`.
- **Protocol:** Fixed clean `target_encoder` (`requires_grad=False`, `eval()`). Update `encoder` and `predictor` only. Do not silently introduce EMA, a reinitialized predictor, a classifier training loss, or V-JEPA 2.1.
- **Data hygiene:** Preserve source-group-disjoint splits (`data/manifests/ucf101-staged-20x5-v1/`). Never tune hyperparameters or select checkpoints on `confirmation_validation` or `test`. Keep `confirmation_validation` and `test` unopened until exploration is finished and explicitly unlocked.
- **Attacks & precision:** Generate fresh adversaries per checkpoint, measure epsilon in raw `[0, 1]` pixel space (`4/255`), and use independent attack vs. scoring mask banks. Standard PyTorch `bfloat16` autocast + TF32 with fixed seeds and atomic resume checkpoints is the approved reproducibility standard.
- **Anti-spiral rule:** Do NOT create documentary-admission validators, file-ownership domain reviews, bitwise cross-process CUDA determinism harnesses, or unexecuted provenance stubs. Focus strictly on V-JEPA 2 training, evaluation, and scientific analysis.

## Repository conventions

- Keep the root layout: `attacks/`, `configs/`, `data/`, `datasets/`, `docs/`, `models/`, `notes/`, `report/`, `scripts/`, `tests/`.
- Reusable ML logic belongs in `models/`, `attacks/`, and `datasets/`; keep CLI scripts in `scripts/` thin.
- Production experiment config lives in `configs/experiment_v1.yaml` and runs via `scripts/run_experiment.py`.
- Do NOT modify checksummed historical proposal files (`configs/study.yaml`, `configs/budget_study_plan.yaml`, `data/manifests/**`, or `report/checks/2026-10-17-data-preparation.json` / `2026-10-19-runpod-5090-*` / `2026-10-20-staged-study-projection.json`).
- Keep weights, decoded clips, raw logs, and run artifacts out of Git (`.gitignore` covers `checkpoints/`, `data/raw/`, `data/processed/`, `runs/`, `run_logs/`).
- Preserve existing upstream licenses and attribution (`external/vjepa2/`).

## Verification

- Scaffold and YAML check: `.venv/bin/python scripts/verify_setup.py`
- Syntax check: `.venv/bin/python -m compileall -q models scripts tests attacks datasets`
- Full CPU test suite: `.venv/bin/pytest -q`
- End-to-end CLI smoke check: `.venv/bin/python scripts/run_experiment.py --tiny-smoke --device cpu --epochs 2 --output-root /tmp/vjepa_smoke`

## Compute budget

- Total project budget cap: **$200** (**$160** compute, **$40** overhead/reserve).
- Always run `--benchmark-only --gpu-hourly-usd <rate>` on any rented GPU before launching 30-epoch runs to verify projected cost fits comfortably inside the **$160** compute budget.

## Current status

- **Updated:** 2026-11-28
- **Repository reset:** Pre-reset governance/provenance scaffolding archived under git tag `archive/nov28-pre-reset` and cleaned from `main`.
- **Ready locally:**
  - `checkpoints/vitl.pt` (4.8 GB) verified.
  - `data/processed/staged-exploration-v1/` (100 `train` + 20 `exploration_validation` decoded `.pt` clips) verified.
  - Production `bfloat16`/FP32 training, evaluation, checkpoint-resume, and plotting pipeline implemented (`models/experiment.py`, `scripts/run_experiment.py`, `scripts/plot_results.py`, `scripts/launch_training.sh`) and tested on CPU.
- **Training status:** 0 epochs of full V-JEPA 2 fine-tuning run so far.
- **Immediate next step:** Rent a 24–48 GB CUDA GPU (e.g., RunPod A40 / RTX 3090 / RTX 5090 or Lambda Labs), run `./scripts/launch_training.sh benchmark <hourly_usd>`, confirm budget fit, and run `./scripts/launch_training.sh explore 0` for `clean-finetune` and `adversarial-finetune`.
