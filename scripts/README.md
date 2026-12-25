# Command-Line Scripts

Reusable model, attack, and dataset logic lives in `models/`, `attacks/`, and `datasets/`; CLI scripts here stay thin. See `make help` in the repository root for shorthand targets.

## Training, Evaluation & Analysis

- [`verify_setup.py`](verify_setup.py): Check repository scaffold, YAML syntax, and optional `--check-torch` / `--require-cuda` / `--require-mps`.
- [`run_experiment.py`](run_experiment.py): Main training, periodic PGD evaluation, atomic resume checkpointing, final diagnostics, and `--benchmark-only` CLI driven by `configs/experiment_v1.yaml` (supports `--tiny-smoke` for fast CPU verification).
- [`launch_training.sh`](launch_training.sh): Turnkey CUDA helper for running `--benchmark-only` and launching Stage 1 exploration (`clean-finetune` + `adversarial-finetune`).
- [`launch_confirmation.sh`](launch_confirmation.sh): Run Stage 2 multi-seed confirmation (`seeds 11, 22, 33`) across baseline (`1e-5`/30ep) and stress (`5e-5`/50ep) regimes.
- [`evaluate_test.py`](evaluate_test.py) & [`launch_test_eval.sh`](launch_test_eval.sh): Stage 3 locked held-out `test` evaluation with checkpoint deduplication and PGD-50/EOT-8 convergence audits.
- [`score_clean_probe.py`](score_clean_probe.py): Evaluate clean ridge linear-probe accuracy across unique saved checkpoints.
- [`analyze_paper_results.py`](analyze_paper_results.py): Compute paired bootstrap CIs, sign-flip permutation tests, unified summary tables, and publication SVG figures.
- [`plot_results.py`](plot_results.py): Summarize exploration/confirmation runs into `summary_table.{md,csv}`, `training_curves.svg`, and `overfitting_gap.svg`.
- [`publish_hf.py`](publish_hf.py): Stage, verify, checksum, and upload `.pt` + `.safetensors` checkpoints to Hugging Face Hub.

## Data Preparation & Sanity Checks

- [`prepare_staged_clips.py`](prepare_staged_clips.py): Deterministic two-decode clip preparation (`--panel exploration | confirmation | test`).
- [`prepare_data.py`](prepare_data.py) / [`prepare_clips.py`](prepare_clips.py) / [`export_staged_manifests.py`](export_staged_manifests.py) / [`estimate_staged_study.py`](estimate_staged_study.py): Build and verify source-group-disjoint UCF-101 split manifests and staged subsets.
- [`smoke_test.py`](smoke_test.py) / [`check_attacks.py`](check_attacks.py): Pretrained checkpoint loading, native-loss parity, and single-clip FGSM/PGD sanity checks.
