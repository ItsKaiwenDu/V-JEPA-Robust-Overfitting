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

- **Updated:** 2026-12-19
- **Research study complete, reconciled under budget & weights published** (`seeds 0, 11, 22, 33`; all 13 RunPod pods deleted; **total settled cloud compute: `$155.34`** [`$8.44` Oct pilots + `$20.25` Nov Stage 1 + `$126.65` Dec Stage 2 & 3], `$4.66` under the `$160` compute cap / `$44.66` under the `$200` total budget; no post-Dec 14 charges):
  - **Stage 2 Confirmation (`seeds 11, 22, 33`, `confirmation_validation` 20 clips):** Baseline `1e-5`/30ep replicates zero robust overfitting (`val_p20`: `0.5933 ± 0.0002 -> 0.5937 ± 0.0001`, gap `+0.0004 ± 0.0002`); Stress `5e-5`/50ep replicates post-peak `val_p20` deterioration (`0.5895 ± 0.0012 -> 0.5998 ± 0.0007`, gap `+0.0103 ± 0.0016`) driven by clean drift (`+0.0164 ± 0.0004`) while perturbation gap `val_adv - val_clean` stays flat (`+0.0111 -> +0.0106`).
  - **Stage 3 Held-Out `test` (`25/25` checkpoints, 60 clips) + MPS Clean Probe + Paired Stats:** Replicates the exact two-regime mechanism (`adv 1e-5` final-best: `Δ_adv = -0.0000 ± 0.0001`, `p = 0.61`; `adv 5e-5` final-best: `Δ_adv = +0.0096` [95% CI `+0.0081, +0.0112`, `p < 0.0001`], `Δ_clean = +0.0105` [`60/60` clips, `p < 0.0001`], `Δ_gap = -0.0009` [`p = 0.14`], direct probe `46.7% -> 54.4%`, clean probe `87.2% -> 88.3%`, embed L2 `0.408 -> 0.317`).
  - **Publication & Hugging Face release complete:** [main.tex](report/main.tex), [references.bib](report/references.bib), [2026-12-12_novelty-refresh.md](notes/2026-12-12_novelty-refresh.md), [paper_summary.md](report/tables/test_eval/paper_summary.md), [paired_stats.md](report/tables/test_eval/paired_stats.md), 4 SVG + 3× PNG figures in `report/figures/paper/`, and public HF repo `KaiwenDu/vjepa2-ucf101-robust-overfitting` (16/16 runs, `68.01 GiB`, `.pt` + `.safetensors`, `SHA256SUMS.txt` verified).
- **Immediate next step:** Commit and push updated local docs/code (`README.md`, `AGENTS.md`, `report/main.tex`, `models/hf_publish.py`, `scripts/publish_hf.py`, `tests/test_hf_publish.py`), then compile `report/main.tex` to PDF (Overleaf / TeX Live) for final layout proofread.
