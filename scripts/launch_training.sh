#!/usr/bin/env bash
set -euo pipefail

# Production GPU launch helper for RunPod / Lambda Labs / university CUDA hosts.
# Usage:
#   ./scripts/launch_training.sh benchmark [hourly_usd]
#   ./scripts/launch_training.sh explore [seed]

MODE="${1:-benchmark}"
ARG="${2:-0.60}"
PYTHON="${PYTHON:-.venv/bin/python}"

mkdir -p run_logs

"$PYTHON" scripts/verify_setup.py --require-cuda

if [[ "$MODE" == "benchmark" ]]; then
  echo "Running 1-minute throughput and cost benchmark (hourly rate: \$${ARG}/hr)..."
  "$PYTHON" scripts/run_experiment.py \
    --config configs/experiment_v1.yaml \
    --device cuda \
    --precision bfloat16 \
    --micro-batch-size 4 \
    --benchmark-only \
    --gpu-hourly-usd "$ARG"
elif [[ "$MODE" == "explore" ]]; then
  SEED="$ARG"
  echo "Launching clean-finetune and adversarial-finetune for seed=${SEED}..."
  "$PYTHON" scripts/run_experiment.py \
    --config configs/experiment_v1.yaml \
    --condition clean-finetune \
    --seed "$SEED" \
    --run-name "seed-${SEED}" \
    --device cuda \
    --precision bfloat16 \
    --micro-batch-size 4 \
    --run-final-diagnostics 2>&1 | tee "run_logs/clean-seed-${SEED}.log"

  "$PYTHON" scripts/run_experiment.py \
    --config configs/experiment_v1.yaml \
    --condition adversarial-finetune \
    --seed "$SEED" \
    --run-name "seed-${SEED}" \
    --device cuda \
    --precision bfloat16 \
    --micro-batch-size 4 \
    --run-final-diagnostics 2>&1 | tee "run_logs/adv-seed-${SEED}.log"

  "$PYTHON" scripts/plot_results.py \
    --runs "runs/clean-finetune/seed-${SEED}" "runs/adversarial-finetune/seed-${SEED}" \
    --output report/figures/exploration
else
  echo "Unknown mode '$MODE'. Use 'benchmark [hourly_usd]' or 'explore [seed]'." >&2
  exit 1
fi
