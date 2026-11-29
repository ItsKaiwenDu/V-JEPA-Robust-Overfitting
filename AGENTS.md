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

- **Updated:** 2026-11-29
- **Stage 1 Exploration (`seed-0` on `exploration_validation`) complete:**
  - Baseline `lr=1e-5`/30ep (`configs/experiment_v1.yaml`): zero robust overfitting (`clean`: `0.6859 -> 0.6584`, `adv`: `0.6910 -> 0.5951`, both `best_epoch=30`, gap `0.0000`); full final diagnostics pass (PGD-50/EOT-8 `0.6040` adv vs `0.7082` clean, ridge probe `85%` adv transfer vs `65%`).
  - Stress `lr=5e-5`/50ep (`configs/experiment_v1_stress_lr5e5.yaml`): `adv` deteriorates post-Ep 20 (`0.5914 -> 0.6001`, `+0.0086`) while paired `clean` also overfits `val_clean` (`0.5669 -> 0.5834`, `val_adv` `+0.0043`), keeping `val_adv - val_clean` flat (`+0.0098 -> +0.0093`).
  - Exported all `runs/`, `run_logs/`, `report/figures/exploration/`, and all 4 SHA-256-verified `best.pt` weights locally; RunPod RTX 4090 pod terminated (settled bill pending invoice).
- **Data gate:** `confirmation_validation` and `test` remain **unopened**.
- **Immediate next step:** Lock the Stage 2 Confirmation regime (`lr=1e-5` vs `lr=5e-5` or both across `seeds 11, 22, 33`), decode `confirmation_validation`, and run Stage 2 before final held-out `test`.
