# V-JEPA 2 Robust Overfitting

**Research question:** During adversarial fine-tuning of V-JEPA 2's native masked prediction loss, does performance on unseen videos deteriorate after initially improving, even while adversarial training loss continues to decrease?

This project extends our [previous robust-overfitting study](https://github.com/ItsKaiwenDu/Robust-Overfitting) from image classifiers to self-supervised latent video prediction.

## Current Status

- **Study complete & reconciled under budget (2026-12-14):** All three experimental stages (`seeds 0, 11, 22, 33`) are finished, all 13 RunPod instances are deleted, and total settled cloud compute spend is **`$155.34`** (`$4.66` under the `$160` compute cap / `$44.66` under the `$200` total budget; no post-Dec 14 charges).
- **Key finding (held-out `test`, 60 clips, 3 seeds):**
  - Under standard fine-tuning (`lr=1e-5`, 30 epochs), **no robust overfitting occurs** (`Δ_adv = -0.0000`, 95% CI `[-0.0002, +0.0001]`, `p = 0.6119`), cutting PGD-20 loss from `0.6774` to `0.5980` and lifting clean ridge-probe accuracy from `86.7%` to `91.7%` (transfer `61.7% → 86.7%`).
  - Under aggressive stress optimization (`lr=5e-5`, 50 epochs), post-peak adversarial loss increases (`Δ_adv = +0.0096`, `p < 0.0001`), **driven entirely by clean target-alignment drift** (`Δ_clean = +0.0105`, `60/60` clips, `p < 0.0001`), while the perturbation gap `val_adv - val_clean` stays flat/slightly contracting (`Δ_gap = -0.0009`, `p = 0.1373`), direct PGD-20 linear-probe accuracy improves (`46.7% → 54.4%`), and embedding L2 drift tightens (`0.408 → 0.317`).
- **Artifacts & weights:**
  - **Paper source:** [`report/main.tex`](report/main.tex) + [`report/references.bib`](report/references.bib)
  - **Tables & stats:** [`paper_summary.md`](report/tables/test_eval/paper_summary.md), [`paired_stats.md`](report/tables/test_eval/paired_stats.md)
  - **Figures:** [`report/figures/paper/`](report/figures/paper/), [`report/figures/confirmation/`](report/figures/confirmation/), [`report/figures/exploration/`](report/figures/exploration/)
  - **Checkpoints (`.pt` + `.safetensors`, public):** [`KaiwenDu/vjepa2-ucf101-robust-overfitting`](https://huggingface.co/KaiwenDu/vjepa2-ucf101-robust-overfitting) (all Stage 1 `seed-0` `best` and Stage 2 `seed-{11,22,33}` `best` + `final` weights, with `SHA256SUMS.txt`).
  - See [progress.md](progress.md) for the full chronological log.

## Project Overview

V-JEPA 2 predicts representations of masked video regions from visible context. We attack that native masked latent L1 objective directly in raw `[0, 1]` pixel space and study the generalization dynamics of clean versus adversarial fine-tuning.

- **Fixed target encoder:** The context `encoder` and `predictor` are updated while `target_encoder` stays frozen (clean inputs, `requires_grad=False`) so target representations remain comparable across checkpoints. Findings apply to this fixed-target adaptation protocol rather than moving-target EMA pretraining.
- **Empirical stance:** Robust overfitting is treated as a hypothesis to test, not an assumed result.

## Experiment Design

The production configuration lives in [`configs/experiment_v1.yaml`](configs/experiment_v1.yaml) (using the staged 20-class UCF-101 split from [`configs/budget_study_plan.yaml`](configs/budget_study_plan.yaml) to fit within the $200 project budget; the original 101-class draft is preserved in [`configs/study.yaml`](configs/study.yaml)).

| Setting | Production Config (`configs/experiment_v1.yaml`) |
| --- | --- |
| Model | Official V-JEPA 2 ViT-L/16 + released predictor |
| Target encoder | Frozen, clean-input, gradient-stopped |
| Dataset | UCF-101 official split 1, source-group-disjoint 20-class staged subset |
| Subset | 100 train / 20 exploration val / 20 confirmation val / 60 test |
| Input | Deterministic 16-frame, 256×256 clips in `[0, 1]` RGB |
| Conditions | `clean-finetune`, `adversarial-finetune` |
| Precision & batching | `bfloat16` autocast + TF32, microbatch 4, effective batch 8 |
| Optimizer | AdamW (`encoder_lr=1e-5`, `predictor_lr=1e-4`, `wd=0.04` excluding 1D/bias/mask tokens) |
| Schedule | 30 epochs, 1-epoch warmup, 0.1× LR decay after epochs 15 and 23 |
| Training attack | PGD-5, L-infinity ε = 4/255, step size 1/255, 1 mask draw |
| Evaluation | Routine PGD-5 every epoch; Primary PGD-20 (R=2, EOT=4, separate scoring masks) at key epochs; final convergence (PGD-50/EOT-8), FGSM, random, ε-sweep, embedding PGD, and linear-probe checks |
| Seeds | Exploration: seed `0`; Confirmation: seeds `11`, `22`, `33` |
| Budget cap | $200 total ($160 compute + $40 reserve) |

See [the experimental protocol](docs/experimental_protocol.md) for full details and controls.

## Quickstart

### 1. Environment setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-smoke.txt
# Plus PyTorch matching your CUDA/MPS platform
python scripts/verify_setup.py --check-torch
```

### 2. Data & checkpoint verification

Staged exploration clips (`data/processed/staged-exploration-v1/`) and weights (`checkpoints/vitl.pt`) are verified at startup. If setting up a fresh machine:

```bash
python scripts/prepare_staged_clips.py \
  --manifests data/manifests/ucf101-staged-20x5-v1 \
  --archive data/raw/UCF101.rar \
  --output data/processed/staged-exploration-v1
```

### 3. Benchmark throughput & cost before training

```bash
./scripts/launch_training.sh benchmark 0.60
# Or directly:
python scripts/run_experiment.py --config configs/experiment_v1.yaml \
  --device cuda --precision bfloat16 --micro-batch-size 4 \
  --benchmark-only --gpu-hourly-usd 0.60
```

### 4. Run clean and adversarial fine-tuning

```bash
./scripts/launch_training.sh explore 0
```

Or run conditions individually (supports `--resume` from `latest.pt`):

```bash
python scripts/run_experiment.py --condition clean-finetune --seed 0 --device cuda --run-final-diagnostics
python scripts/run_experiment.py --condition adversarial-finetune --seed 0 --device cuda --run-final-diagnostics
```

### 5. Summarize and plot results

```bash
python scripts/plot_results.py \
  --runs runs/clean-finetune/seed-0 runs/adversarial-finetune/seed-0 \
  --output report/figures/exploration
```

## Key Entry Points

| Script | Purpose |
| --- | --- |
| [`scripts/verify_setup.py`](scripts/verify_setup.py) | Verify repository scaffold, YAML syntax, and optional PyTorch device |
| [`scripts/run_experiment.py`](scripts/run_experiment.py) | Production training, periodic PGD evaluation, checkpointing, final diagnostics, and GPU cost benchmark |
| [`scripts/launch_training.sh`](scripts/launch_training.sh) | Turnkey CUDA benchmark and exploration launch helper |
| [`scripts/launch_confirmation.sh`](scripts/launch_confirmation.sh) | Run Stage 2 confirmation across `seeds 11, 22, 33` (`1e-5`/30ep & `5e-5`/50ep) |
| [`scripts/evaluate_test.py`](scripts/evaluate_test.py) | Stage 3 locked held-out `test` evaluation with deduplication & convergence audits |
| [`scripts/score_clean_probe.py`](scripts/score_clean_probe.py) | Local Apple MPS clean ridge-probe backfill across unique checkpoints |
| [`scripts/analyze_paper_results.py`](scripts/analyze_paper_results.py) | Bootstrap CIs, sign-flip permutation tests, summary tables, and paper figures |
| [`scripts/publish_hf.py`](scripts/publish_hf.py) | Stage, verify, checksum, and publish `.pt` + `.safetensors` weights to Hugging Face Hub |
| [`scripts/plot_results.py`](scripts/plot_results.py) | Generate Markdown/CSV summary tables and SVG loss/gap curves |
| [`scripts/prepare_staged_clips.py`](scripts/prepare_staged_clips.py) | Deterministic two-decode clip preparation (`exploration`, `confirmation`, `test`) |
| [`scripts/smoke_test.py`](scripts/smoke_test.py) | Pretrained checkpoint loading and native-loss parity check |
| [`scripts/check_attacks.py`](scripts/check_attacks.py) | Single-clip FGSM/PGD attack sanity check |
| [`scripts/pilot.py`](scripts/pilot.py) | Short FP32 batch-8 update and attack timing pilot |

## Project Directory Structure

```text
vjepa2-robust-overfitting/
├── .github/                 # CI checks and PR/issue templates
├── assets/                  # Documentation visuals
├── attacks/                 # PGD/FGSM, sequential EOT, embedding & probe attacks
├── checkpoints/             # Ignored model weights and training checkpoints
├── configs/                 # Production (experiment_v1.yaml) and draft study configs
├── data/                    # Tracked split manifests; ignored raw/processed clips
│   ├── manifests/
│   ├── raw/                 # Ignored
│   ├── processed/           # Ignored
│   └── features/            # Ignored
├── datasets/                # UCF-101 split parser and deterministic video decoder
├── docs/                    # Protocol, setup, decisions, reproducibility guides
├── external/                # Ignored pinned Meta V-JEPA 2 checkout
├── models/                  # V-JEPA 2 adapter, training/eval engine, probes, checkpointing
├── notes/                   # Literature notes and dated novelty audits
├── report/                  # LaTeX paper source, verified checks, figures, tables
├── run_logs/                # Ignored console/job logs
├── runs/                    # Ignored run metrics and artifacts
├── scripts/                 # CLI entry points and launch helpers
├── tests/                   # Unit and integration test suite (`pytest`)
├── AGENTS.md                # Concise standing rules and current status for AI agents
├── goals.md                 # Milestone checklist
├── progress.md              # Chronological research log
├── pytest.ini               # Pytest scope configuration
├── requirements.txt         # Minimal scaffold dependencies
├── requirements-smoke.txt   # Core model/test dependencies
├── requirements-pilot-offline.txt  # Pinned non-torch wheels for offline/Pod setup
└── setup_lambda_labs.md     # Cloud GPU rental and execution guide
```

## Results & Diagnostics Summary

- **Correctness & parity:** Pretrained checkpoint loading, native masked L1 parity, target freezing, and FGSM/PGD sanity checks pass on CPU, MPS, and CUDA ([smoke check](report/checks/2026-10-17-pretrained-smoke.json), [attack check](report/checks/2026-10-17-real-clip-attacks.json)).
- **Hardware feasibility:** Batch-8 FP32 pilots ran on M4 Max MPS ([Mac report](report/checks/2026-10-19-mac-feasibility.md)) and RunPod RTX 5090 ([5090 report](report/checks/2026-10-19-runpod-5090-feasibility.md)); university RTX 3070 (8 GB) OOM'd on full-model AdamW at 7.30 GiB, confirming 24–48 GB GPUs are needed for full fine-tuning.
- **Attack sensitivity:** On the pretrained 10-clip/2-bank university diagnostic panel ([panel analysis](report/checks/2026-10-28-complete-panel-analysis.md)), increasing EOT draws from 4 to 8 raised independent-scoring L1 loss by +3.54–4.15%, and increasing steps from 20 to 50 raised loss by +1.53–2.49%.
- **Completed study results:** Strict monotonic attack-strength ordering held on `25/25` held-out test checkpoints. See [`report/tables/test_eval/paper_summary.md`](report/tables/test_eval/paper_summary.md), [`report/tables/test_eval/paired_stats.md`](report/tables/test_eval/paired_stats.md), and [`report/main.tex`](report/main.tex) for complete numbers, confidence intervals, and compute accounting (`$155.34` settled RunPod spend).
- **Pretrained & fine-tuned weights:** Publicly available on Hugging Face at [`KaiwenDu/vjepa2-ucf101-robust-overfitting`](https://huggingface.co/KaiwenDu/vjepa2-ucf101-robust-overfitting) (Stage 1 & Stage 2 `best` and `final` checkpoints in both `.pt` and `.safetensors` formats).

## Documentation & Tracking

- [Weekly goals and milestones](goals.md)
- [Chronological progress log](progress.md)
- [Decision log](docs/decisions.md)
- [Experimental protocol](docs/experimental_protocol.md)
- [Setup guide](docs/setup.md) & [Cloud GPU guide](setup_lambda_labs.md)
- [Repository structure](docs/repository_structure.md) & [Reproducibility guide](docs/reproducibility.md)

## Researcher & License

Researcher: **Kaiwen Du**. Original repository code is released under the [MIT License](LICENSE). Upstream Meta V-JEPA 2 code, weights, and UCF-101 retain their respective licenses.

## References

- [Assran et al. — V-JEPA 2](https://arxiv.org/abs/2506.09985)
- [Rice, Wong, and Kolter — Overfitting in adversarially robust deep learning](https://proceedings.mlr.press/v119/rice20a.html)
- [Robust CLIP](https://arxiv.org/abs/2402.12336) and [ASTrA](https://proceedings.iclr.cc/paper_files/paper/2025/hash/17b08a9de93e2accf13429643e7eafdc-Abstract-Conference.html)
- [Literature map and novelty limits](notes/2026-10-16_novelty-audit.md)
