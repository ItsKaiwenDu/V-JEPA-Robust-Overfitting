# Command-Line Scripts

Reusable model, attack, and dataset logic lives in `models/`, `attacks/`, and `datasets/`; CLI scripts here stay thin.

## Production Workflow

- [`verify_setup.py`](verify_setup.py): Check repository scaffold, YAML syntax, and optional `--check-torch` / `--require-cuda` / `--require-mps`.
- [`run_experiment.py`](run_experiment.py): Main training, evaluation, checkpoint-resume, final-diagnostics, and `--benchmark-only` CLI driven by `configs/experiment_v1.yaml` (includes `--tiny-smoke` for fast CPU verification).
- [`launch_training.sh`](launch_training.sh): Turnkey CUDA helper for running `--benchmark-only` and launching `clean-finetune` + `adversarial-finetune` exploration runs.
- [`plot_results.py`](plot_results.py): Summarize completed runs into `summary_table.md`, `summary_table.csv`, `training_curves.svg`, and `overfitting_gap.svg`.
- [`prepare_staged_clips.py`](prepare_staged_clips.py): Deterministic two-decode clip preparation (`--panel exploration | confirmation | test`).

## Diagnostic & Data Preparation Utilities

- [`prepare_data.py`](prepare_data.py) / [`prepare_clips.py`](prepare_clips.py) / [`export_staged_manifests.py`](export_staged_manifests.py): Build group-separated UCF-101 split manifests and pilot clips.
- [`smoke_test.py`](smoke_test.py) / [`check_attacks.py`](check_attacks.py) / [`check_mps.py`](check_mps.py) / [`check_patch_embedding.py`](check_patch_embedding.py): Pretrained model and attack sanity checks.
- [`pilot.py`](pilot.py) / [`estimate_compute.py`](estimate_compute.py) / [`estimate_staged_study.py`](estimate_staged_study.py) / [`estimate_measured_study.py`](estimate_measured_study.py): Historical FP32 feasibility pilots and cost calculators.
