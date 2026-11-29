# Cloud GPU Setup & Launch Guide (RunPod / Lambda Labs)

Use this guide when running V-JEPA 2 fine-tuning on a rented 24–48 GB CUDA GPU (e.g., RunPod RTX A40 / RTX 3090 / RTX 5090 or Lambda Labs) within the **$200 total ($160 compute)** project budget.

## 1. Before Launching an Instance

- Prefer a 24–48 GB GPU (`A40`, `RTX 3090`, `RTX 4090`, or `RTX 5090`). The university RTX 3070 (8 GB) runs out of memory on full ViT-L/16 AdamW updates.
- Confirm live hourly pricing and set a spending alert/auto-stop threshold in your provider dashboard.
- Keep `checkpoints/vitl.pt` (4.8 GB) and `data/processed/staged-exploration-v1/` (1.5 GB) ready to sync to the pod's persistent or local scratch volume.

## 2. Environment Setup on the Pod

```bash
git clone https://github.com/ItsKaiwenDu/V-JEPA-Robust-Overfitting.git
cd V-JEPA-Robust-Overfitting
git clone https://github.com/facebookresearch/vjepa2.git external/vjepa2
git -C external/vjepa2 checkout 204698b45b3712590f06245fbfba32d3be539812

python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-smoke.txt
# Install CUDA PyTorch wheel if not preinstalled in the base image

python scripts/verify_setup.py --require-cuda
```

Place `checkpoints/vitl.pt` and `data/processed/staged-exploration-v1/` in their respective folders (via `scp` / `rsync`), or decode clips on the pod from `data/raw/UCF101.rar` using `scripts/prepare_staged_clips.py`.

## 3. Benchmark Throughput & Cost First (1 Minute)

Before starting any 30-epoch run, measure actual `bfloat16` throughput and VRAM on your rented GPU and verify the projected cost fits inside the **$160** compute cap:

```bash
./scripts/launch_training.sh benchmark 0.60
```

Replace `0.60` with the actual hourly USD rate of your pod. Adjust `--micro-batch-size` (e.g. `4` on 24 GB, `8` on 48 GB) in `configs/experiment_v1.yaml` or via CLI flags if desired.

## 4. Launch Training Inside `tmux`

Keep long runs attached inside `tmux` with logs saved to `run_logs/`:

```bash
tmux new -s vjepa
./scripts/launch_training.sh explore 0
```

If interrupted, resume cleanly from the last completed epoch (`checkpoints/<condition>/seed-0/latest.pt`):

```bash
.venv/bin/python scripts/run_experiment.py \
  --condition adversarial-finetune --seed 0 --device cuda --resume --run-final-diagnostics
```

## 5. Export Results & Terminate the Pod

1. Sync `runs/`, `checkpoints/<condition>/<run>/best.pt`, `report/figures/`, and `run_logs/` back to your local machine.
2. Verify the exported `summary.json` and `metrics.jsonl` locally.
3. **Terminate (do not merely pause)** the cloud pod immediately once exports are verified, and record the billed amount in `progress.md`.
