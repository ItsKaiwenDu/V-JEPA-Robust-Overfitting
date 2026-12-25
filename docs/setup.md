# Development and GPU Setup

## Python Environment

Python 3.11 is the target environment for verification, tests, and GPU execution.

From the repository root:

```bash
make setup
# Or manually:
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-smoke.txt
```

Next, install a PyTorch + torchvision build matching your hardware (CUDA on Linux/cloud GPUs or Apple Silicon MPS on macOS) from the [official PyTorch installation selector](https://pytorch.org/get-started/locally/).

Verify the repository scaffold, syntax, and PyTorch runtime:

```bash
make verify
make check-torch
make test
make smoke
```

For CUDA servers, you can require CUDA explicitly:

```bash
.venv/bin/python scripts/verify_setup.py --require-cuda
```

## Upstream Model and Dataset

1. **Meta V-JEPA 2 source:** Clone Meta's repository at the pinned commit `204698b45b3712590f06245fbfba32d3be539812` into `external/vjepa2/` (see [`external/README.md`](../external/README.md)).
2. **Pretrained weights:** Place the official V-JEPA 2 ViT-L/16 checkpoint at `checkpoints/vitl.pt` (`checkpoints/` is gitignored). Fine-tuned Stage 1 and Stage 2 checkpoints are also hosted on Hugging Face at [`KaiwenDu/vjepa2-ucf101-robust-overfitting`](https://huggingface.co/KaiwenDu/vjepa2-ucf101-robust-overfitting).
3. **UCF-101 archive:** Place `UCF101.rar` at `data/raw/UCF101.rar` (see [`data/README.md`](../data/README.md)), then decode deterministic 16-frame 256×256 clips with:

```bash
make prepare-data PANEL=exploration
make prepare-data PANEL=confirmation
make prepare-data PANEL=test
```

4. **Pretrained sanity checks:** Confirm strict checkpoint loading, native masked L1 parity, target freezing, and FGSM/PGD bounds:

```bash
.venv/bin/python scripts/smoke_test.py --device cuda
.venv/bin/python scripts/check_attacks.py --device cuda
```

## GPU Requirements & Benchmarking

Full fine-tuning of ViT-L/16 (`bfloat16` autocast + TF32, microbatch 4, effective batch 8) was executed on 24 GB NVIDIA RTX 4090 GPUs. Before launching multi-epoch runs on a rented GPU, measure throughput and projected cost with:

```bash
make benchmark GPU_HOURLY_USD=0.60
```

## Paper Compilation (Optional)

A TeX installation is optional for running code or tests. To recompile [`report/paper.pdf`](../report/paper.pdf) from [`report/main.tex`](../report/main.tex), install [Tectonic](https://tectonic-typesetting.github.io/) (`brew install tectonic`) or TeX Live (`latexmk`) and run:

```bash
make paper
```
