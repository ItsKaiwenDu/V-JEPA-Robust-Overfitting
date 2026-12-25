![Banner](assets/banner.jpg)

# V-JEPA 2 Robust Overfitting

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](report/paper.pdf)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25620540.svg)](https://doi.org/10.5281/zenodo.25620540)
[![Hugging Face Checkpoints](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Checkpoints-yellow.svg)](https://huggingface.co/KaiwenDu/vjepa2-ucf101-robust-overfitting)
[![Repository Checks](https://github.com/ItsKaiwenDu/vjepa2-robust-overfitting/actions/workflows/repository-checks.yml/badge.svg)](https://github.com/ItsKaiwenDu/vjepa2-robust-overfitting/actions/workflows/repository-checks.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776ab.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Research question:** During adversarial fine-tuning of V-JEPA 2's native masked latent prediction loss, does performance on unseen videos deteriorate after initially improving, even while adversarial training loss continues to decrease?

This project extends our [previous robust-overfitting study](https://github.com/ItsKaiwenDu/Robust-Overfitting) from supervised image classifiers to self-supervised latent video prediction.

> **Read the paper:** [`report/paper.pdf`](report/paper.pdf) (LaTeX source: [`report/main.tex`](report/main.tex))
>
> **Download fine-tuned checkpoints:** [`KaiwenDu/vjepa2-ucf101-robust-overfitting`](https://huggingface.co/KaiwenDu/vjepa2-ucf101-robust-overfitting) (all Stage 1 & Stage 2 `best` and `final` weights in `.pt` and `.safetensors` with `SHA256SUMS.txt`)

## Key Findings

Across source-group-disjoint UCF-101 splits, three confirmation seeds (`11, 22, 33`), and a locked 60-clip held-out test set under $\ell_\infty$ pixel attacks ($\epsilon = 4/255$), we observe a clear two-regime behavior:

- **Standard fine-tuning (`encoder_lr = 1e-5`, 30 epochs) — no robust overfitting:** Held-out PGD-20 test loss drops from `0.6774` to `0.5980` and remains flat between best and final checkpoints ($\Delta_{\text{adv}} = 0.0000$, 95% CI `[-0.0002, +0.0001]`, $p = 0.6119$), while downstream clean linear-probe accuracy improves from `86.7%` to `91.7%` (transfer `61.7% -> 86.7%`).
- **High-LR extended fine-tuning (`encoder_lr = 5e-5`, 50 epochs) — clean drift masks continuing robustness gains:** Held-out PGD-20 loss rises after peaking ($\Delta_{\text{adv}} = +0.0096$, $p < 0.0001$, `58/60` clips) even as adversarial training loss keeps falling. Decomposing $\mathcal{L}_{\text{adv}} = \mathcal{L}_{\text{clean}} + (\mathcal{L}_{\text{adv}} - \mathcal{L}_{\text{clean}})$ shows the rise is driven entirely by **clean target-alignment drift** ($\Delta_{\text{clean}} = +0.0105$, `60/60` clips, $p < 0.0001$), matching paired clean fine-tuning ($\Delta_{\text{clean}} = +0.0081$). Meanwhile, the perturbation gap slightly contracts ($\Delta_{\text{gap}} = -0.0009$, $p = 0.1373$), direct embedding $L_2$ drift tightens (`0.408 -> 0.317`, ~21× below pretrained `6.573`), and direct PGD-20 linear-probe accuracy rises (`46.7% -> 54.4%`).
- **Attack validity:** Strict monotonic ordering (`Clean < FGSM < PGD-20 < PGD-50/EOT-8`, `Random <= FGSM`) holds across all `25/25` evaluated checkpoints.

Complete numerical results and figures are tracked in [`report/tables/test_eval/paper_summary.md`](report/tables/test_eval/paper_summary.md), [`report/tables/test_eval/paired_stats.md`](report/tables/test_eval/paired_stats.md), and [`report/figures/paper/`](report/figures/paper/).

![Held-out test loss decomposition](report/figures/paper/fig2_decomposition_heldout.png)
*Held-out test loss decomposition (60 unseen clips, 3 seeds): under high-LR extended optimization (`5e-5`), post-peak adversarial loss increases (`+0.0096`) track ordinary clean target-alignment drift (`+0.0105`), while the perturbation gap (`Adv - Clean`) slightly narrows (`-0.0009`).*

## Experimental Protocol

| Setting | Production Config ([`configs/experiment_v1.yaml`](configs/experiment_v1.yaml)) |
| --- | --- |
| Model | Official V-JEPA 2 ViT-L/16 + released 12-layer predictor |
| Target encoder | Frozen, clean-input (`requires_grad=False`, `eval()`) |
| Dataset | UCF-101 official split 1, source-group-disjoint 20-class subset |
| Splits | 100 train / 20 exploration val / 20 confirmation val / 60 held-out test |
| Input | Deterministic 16-frame, 256×256 clips in `[0, 1]` RGB |
| Conditions | `clean-finetune`, `adversarial-finetune` |
| Precision & batching | `bfloat16` autocast + TF32, microbatch 4, effective batch 8 |
| Regimes | Baseline: `encoder_lr=1e-5`, 30 epochs ([`experiment_v1.yaml`](configs/experiment_v1.yaml)) · Stress: `encoder_lr=5e-5`, 50 epochs ([`experiment_v1_stress_lr5e5.yaml`](configs/experiment_v1_stress_lr5e5.yaml)) |
| Training attack | PGD-5, $\ell_\infty$ $\epsilon = 4/255$, step size $1/255$, 1 mask draw |
| Evaluation | Routine PGD-5 per epoch; Primary PGD-20 (`R=2`, `EOT=4`, independent scoring masks); PGD-50/EOT-8 convergence, FGSM, random, embedding PGD, and ridge linear probes |
| Seeds | Stage 1 exploration: `0` · Stage 2 confirmation: `11`, `22`, `33` |

See [`docs/experimental_protocol.md`](docs/experimental_protocol.md) and [`docs/reproducibility.md`](docs/reproducibility.md) for full details.

## Quickstart

> **Hardware & compute:** Full ViT-L/16 fine-tuning (`bfloat16` + TF32, microbatch 4, effective batch 8) ran on 24 GB NVIDIA RTX 4090 GPUs for 151 active GPU-hours total (~$155 cloud spend across all stages and pilots).

Run `make help` to see all common setup, verification, replication, and paper-build targets:

```bash
make help
```

### 1. Environment setup & verification

```bash
make setup
# Install PyTorch/torchvision matching your CUDA or MPS platform, then verify:
make verify
make check-torch
make test
make smoke
```

### 2. Prepare deterministic UCF-101 clips & weights

Place the official V-JEPA 2 ViT-L/16 weights at `checkpoints/vitl.pt`, Meta's pinned V-JEPA 2 repo at `external/vjepa2/` (see [`external/README.md`](external/README.md)), and `UCF101.rar` at `data/raw/UCF101.rar`, then decode clips:

```bash
make prepare-data PANEL=exploration
make prepare-data PANEL=confirmation
make prepare-data PANEL=test
```

### 3. Benchmark & reproduce training, evaluation, and analysis

```bash
# Benchmark GPU throughput & projected cost before training
make benchmark GPU_HOURLY_USD=0.60

# Stage 1 exploration (seed 0) and Stage 2 confirmation (seeds 11, 22, 33)
make train-explore SEED=0
make train-confirm

# Stage 3 locked held-out test evaluation + clean linear-probe evaluation
make eval-test
make eval-clean-probe

# Recompute paired bootstrap/permutation stats, summary tables, and paper SVGs
make analyze

# Recompile report/paper.pdf (requires tectonic or latexmk)
make paper
```

## Key Entry Points

| Script / Target | Purpose |
| --- | --- |
| [`Makefile`](Makefile) | Shorthand targets for setup, tests, smoke check, training, evaluation, analysis, and paper compilation (`make help`) |
| [`scripts/verify_setup.py`](scripts/verify_setup.py) | Verify repository scaffold, YAML syntax, and optional PyTorch device |
| [`scripts/run_experiment.py`](scripts/run_experiment.py) | Training, periodic PGD evaluation, atomic resume checkpointing, final diagnostics, and GPU cost benchmark |
| [`scripts/launch_training.sh`](scripts/launch_training.sh) | Turnkey CUDA benchmark and Stage 1 exploration launch helper |
| [`scripts/launch_confirmation.sh`](scripts/launch_confirmation.sh) | Stage 2 confirmation across `seeds 11, 22, 33` (`1e-5`/30ep & `5e-5`/50ep) |
| [`scripts/evaluate_test.py`](scripts/evaluate_test.py) | Stage 3 locked held-out `test` evaluation with deduplication & PGD-50/EOT-8 audits |
| [`scripts/score_clean_probe.py`](scripts/score_clean_probe.py) | Clean ridge-probe evaluation across unique test checkpoints |
| [`scripts/analyze_paper_results.py`](scripts/analyze_paper_results.py) | Paired bootstrap CIs, sign-flip permutation tests, summary tables, and paper SVG figures |
| [`scripts/plot_results.py`](scripts/plot_results.py) | Exploration/confirmation summary tables and SVG loss/gap curves |
| [`scripts/publish_hf.py`](scripts/publish_hf.py) | Stage, verify, checksum, and publish `.pt` + `.safetensors` weights to Hugging Face Hub |
| [`scripts/prepare_staged_clips.py`](scripts/prepare_staged_clips.py) | Deterministic two-decode clip preparation (`exploration`, `confirmation`, `test`) |
| [`scripts/smoke_test.py`](scripts/smoke_test.py) | Pretrained checkpoint loading and native-loss parity check |
| [`scripts/check_attacks.py`](scripts/check_attacks.py) | Single-clip FGSM/PGD attack sanity check |

## Repository Layout

```text
vjepa2-robust-overfitting/
├── .github/workflows/       # CI scaffold and syntax checks
├── assets/                  # Repository banner image
├── attacks/                 # Raw-pixel FGSM/PGD, sequential EOT, embedding & probe attacks
├── checkpoints/             # Ignored model weights and training checkpoints
├── configs/                 # Production configs (experiment_v1*.yaml) & checksummed manifest specs
├── data/                    # Tracked split manifests; ignored raw/processed clips
│   └── manifests/
├── datasets/                # UCF-101 split parser, deterministic decoder, staged clip verification
├── docs/                    # Protocol, setup, repository structure, and reproducibility guides
├── external/                # Ignored pinned Meta V-JEPA 2 checkout
├── models/                  # V-JEPA 2 adapter, training/eval engine, probes, checkpointing, HF publishing
├── report/                  # Compiled paper (paper.pdf), LaTeX source, figures, tables, provenance JSONs
├── run_logs/                # Ignored console/job logs
├── runs/                    # Ignored per-run metrics and per-checkpoint JSONs
├── scripts/                 # CLI entry points and launch helpers
├── tests/                   # Automated unit and integration test suite (pytest)
├── Makefile                 # Common researcher commands (`make help`)
├── pytest.ini               # Pytest discovery configuration
├── requirements.txt         # Minimal scaffold dependencies (CI)
└── requirements-smoke.txt   # Core model/test dependencies (excluding platform PyTorch)
```

> **Archival note:** This `main` branch is curated for external researchers. Complete chronological lab logs, preliminary hardware diagnostics, and pre-cleanup scripts are preserved on the [`raw`](https://github.com/ItsKaiwenDu/vjepa2-robust-overfitting/tree/raw) branch.

## Citation

If you build on this study, code, or checkpoints, please cite:

```bibtex
@misc{du2026vjepa2robustoverfitting,
  title        = {Robust Overfitting in Adversarial Fine-Tuning of V-JEPA 2},
  author       = {Kaiwen Du},
  year         = {2026},
  doi          = {10.5281/zenodo.25620540},
  howpublished = {\url{https://doi.org/10.5281/zenodo.25620540}}
}
```

## Researcher & License

Researcher: **Kaiwen Du**. Original repository code is released under the [MIT License](LICENSE). Upstream Meta V-JEPA 2 code, weights, and UCF-101 retain their respective licenses.

## References

- [Assran et al. — V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning](https://arxiv.org/abs/2506.09985)
- [Rice, Wong, and Kolter — Overfitting in Adversarially Robust Deep Learning](https://proceedings.mlr.press/v119/rice20a.html)
- [Schlarmann et al. — Robust CLIP](https://arxiv.org/abs/2402.12336) and [Chhipa et al. — ASTrA](https://proceedings.iclr.cc/paper_files/paper/2025/hash/17b08a9de93e2accf13429643e7eafdc-Abstract-Conference.html)
