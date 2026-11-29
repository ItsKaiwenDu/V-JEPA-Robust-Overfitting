# Experiment Configurations

- [`experiment_v1.yaml`](experiment_v1.yaml): Production configuration consumed by `scripts/run_experiment.py` (`bfloat16` + TF32, microbatch 4, effective batch 8, staged 20-class split, periodic PGD-20/EOT-4 evaluation, and final diagnostic baselines).
- [`study.yaml`](study.yaml): Original full 101-class draft specification (historical reference; checksummed).
- [`budget_study_plan.yaml`](budget_study_plan.yaml): Staged 20×5 FP32 proposal consumed by `scripts/estimate_staged_study.py` and `datasets/staged_files.py` (historical reference; checksummed — do not edit).
- [`compute_plan.yaml`](compute_plan.yaml): Initial Oct 19 cloud pricing and compute calculator input.
- [`local.example.yaml`](local.example.yaml): Template for machine-specific paths (`local.yaml` is gitignored).

Every run launched via `scripts/run_experiment.py` writes its resolved settings to `runs/<condition>/<run-name>/config_resolved.json`.
