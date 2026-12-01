#!/usr/bin/env bash
set -euo pipefail

# Stage 2 Two-Regime Confirmation launcher across seeds 11, 22, 33.
# Automatically parallelizes across 3 GPUs (1 seed suite per GPU), or falls back
# to 2-GPU / 1-GPU execution when fewer GPUs are attached.
# Usage:
#   ./scripts/launch_confirmation.sh

PYTHON="${PYTHON:-.venv/bin/python}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export PYTHONUNBUFFERED=1

mkdir -p run_logs

"$PYTHON" scripts/verify_setup.py --require-cuda
GPU_COUNT=$("$PYTHON" -c 'import torch; print(torch.cuda.device_count())')
echo "Detected CUDA GPUs: ${GPU_COUNT}"

if [[ "$GPU_COUNT" -lt 1 ]]; then
  echo "At least 1 CUDA GPU is required." >&2
  exit 1
fi

is_complete() {
  local summary_path="$1"
  "$PYTHON" - "$summary_path" <<'PY'
import json
from pathlib import Path
import sys

p = Path(sys.argv[1])
if not p.is_file():
    raise SystemExit(1)
try:
    data = json.loads(p.read_text(encoding="utf-8"))
except Exception:
    raise SystemExit(1)
raise SystemExit(0 if data.get("complete") is True else 1)
PY
}

run_one() {
  local gpu_id="$1"
  local config="$2"
  local condition="$3"
  local seed="$4"
  local run_name="$5"
  local summary_path="runs/${condition}/${run_name}/summary.json"
  local latest_ckpt="checkpoints/${condition}/${run_name}/latest.pt"
  local log_path="run_logs/confirm-${condition}-${run_name}.log"

  if is_complete "$summary_path"; then
    echo "[GPU ${gpu_id}] SKIP (already complete): ${condition}/${run_name}"
    return 0
  fi

  local resume_flag=()
  if [[ -f "$latest_ckpt" ]]; then
    echo "[GPU ${gpu_id}] RESUME: ${condition}/${run_name}"
    resume_flag=(--resume)
  else
    echo "[GPU ${gpu_id}] START: ${condition}/${run_name} (${config})"
  fi

  CUDA_VISIBLE_DEVICES="$gpu_id" "$PYTHON" scripts/run_experiment.py \
    --config "$config" \
    --condition "$condition" \
    --seed "$seed" \
    --run-name "$run_name" \
    --val-panel confirmation_validation \
    --allow-confirmation \
    --device cuda \
    --precision bfloat16 \
    --micro-batch-size 4 \
    --no-intermediate-anchors \
    "${resume_flag[@]}" \
    2>&1 | tee -a "$log_path"
}

run_seed_suite() {
  local gpu_id="$1"
  local seed="$2"
  run_one "$gpu_id" "configs/experiment_v1.yaml" "clean-finetune" "$seed" "seed-${seed}"
  run_one "$gpu_id" "configs/experiment_v1.yaml" "adversarial-finetune" "$seed" "seed-${seed}"
  run_one "$gpu_id" "configs/experiment_v1_stress_lr5e5.yaml" "clean-finetune" "$seed" "seed-${seed}-stress-lr5e5"
  run_one "$gpu_id" "configs/experiment_v1_stress_lr5e5.yaml" "adversarial-finetune" "$seed" "seed-${seed}-stress-lr5e5"
  echo "[GPU ${gpu_id}] Seed ${seed} suite finished!"
}

if [[ "$GPU_COUNT" -ge 3 ]]; then
  echo "Launching seeds 11, 22, 33 in parallel on GPUs 0, 1, 2..."
  run_seed_suite 0 11 & pid11=$!
  run_seed_suite 1 22 & pid22=$!
  run_seed_suite 2 33 & pid33=$!
  fail=0
  for pid in "$pid11" "$pid22" "$pid33"; do
    if ! wait "$pid"; then
      fail=1
    fi
  done
  if [[ "$fail" -ne 0 ]]; then
    echo "One or more parallel seed suites failed. Re-run ./scripts/launch_confirmation.sh to resume." >&2
    exit 1
  fi
elif [[ "$GPU_COUNT" -eq 2 ]]; then
  echo "Launching seeds 11 & 22 on GPUs 0, 1, then seed 33 on GPU 0..."
  run_seed_suite 0 11 & pid11=$!
  run_seed_suite 1 22 & pid22=$!
  fail=0
  for pid in "$pid11" "$pid22"; do
    if ! wait "$pid"; then
      fail=1
    fi
  done
  if [[ "$fail" -ne 0 ]]; then
    echo "Initial 2-GPU batch failed. Re-run ./scripts/launch_confirmation.sh to resume." >&2
    exit 1
  fi
  run_seed_suite 0 33
else
  echo "Running seeds 11, 22, 33 sequentially on GPU 0..."
  run_seed_suite 0 11
  run_seed_suite 0 22
  run_seed_suite 0 33
fi

echo "Generating Stage 2 confirmation summary tables and curves..."
"$PYTHON" scripts/plot_results.py \
  --runs \
    "runs/clean-finetune/seed-11" \
    "runs/adversarial-finetune/seed-11" \
    "runs/clean-finetune/seed-11-stress-lr5e5" \
    "runs/adversarial-finetune/seed-11-stress-lr5e5" \
    "runs/clean-finetune/seed-22" \
    "runs/adversarial-finetune/seed-22" \
    "runs/clean-finetune/seed-22-stress-lr5e5" \
    "runs/adversarial-finetune/seed-22-stress-lr5e5" \
    "runs/clean-finetune/seed-33" \
    "runs/adversarial-finetune/seed-33" \
    "runs/clean-finetune/seed-33-stress-lr5e5" \
    "runs/adversarial-finetune/seed-33-stress-lr5e5" \
  --output report/figures/confirmation

echo "Stage 2 confirmation complete!"
