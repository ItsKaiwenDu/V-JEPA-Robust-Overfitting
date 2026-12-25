# Experiment Configurations

- [`experiment_v1.yaml`](experiment_v1.yaml): Baseline production configuration consumed by `scripts/run_experiment.py` (`encoder_lr=1e-5`, 30 epochs, `bfloat16` + TF32, microbatch 4, effective batch 8, staged 20-class split, periodic PGD-20/EOT-4 evaluation, and final diagnostic baselines).
- [`experiment_v1_stress_lr5e5.yaml`](experiment_v1_stress_lr5e5.yaml): High-LR extended stress configuration (`encoder_lr=5e-5`, 50 epochs, single decay after epoch 30).
- [`study.yaml`](study.yaml): Original full 101-class specification (checksum-pinned provenance reference — do not edit).
- [`budget_study_plan.yaml`](budget_study_plan.yaml): Staged 20×5 split specification verified by `scripts/estimate_staged_study.py` and `datasets/staged_files.py` (checksum-pinned — do not edit).
- [`local.example.yaml`](local.example.yaml): Template for machine-specific paths (`local.yaml` is gitignored).

Every run launched via `scripts/run_experiment.py` writes its resolved settings to `runs/<condition>/<run-name>/config_resolved.json`.
