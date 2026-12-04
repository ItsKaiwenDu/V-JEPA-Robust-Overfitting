#!/usr/bin/env bash
set -euo pipefail

# Stage 3 Final Held-Out Test Evaluation launcher.
# Requires that data/processed/staged-exploration-v1/test/ has been explicitly
# prepared via:
#   .venv/bin/python scripts/prepare_staged_clips.py \
#     --manifests data/manifests/ucf101-staged-20x5-v1 \
#     --archive data/raw/UCF101.rar \
#     --output data/processed/staged-exploration-v1 \
#     --panel test
#
# Optional overrides:
#   CONVERGENCE_LABELS="pretrained,adversarial-finetune__seed-11__best,adversarial-finetune__seed-11-stress-lr5e5__final"
#   EPS_SWEEP_LABELS=""

PYTHON="${PYTHON:-.venv/bin/python}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export PYTHONUNBUFFERED=1

TEST_INDEX="data/processed/staged-exploration-v1/test/index.json"
if [[ ! -f "$TEST_INDEX" ]]; then
  echo "Missing ${TEST_INDEX}. Decode the held-out test split only after Stage 2 is locked:" >&2
  echo "  .venv/bin/python scripts/prepare_staged_clips.py --manifests data/manifests/ucf101-staged-20x5-v1 --archive data/raw/UCF101.rar --output data/processed/staged-exploration-v1 --panel test" >&2
  exit 1
fi

mkdir -p run_logs
"$PYTHON" scripts/verify_setup.py --require-cuda

CONVERGENCE_LABELS="${CONVERGENCE_LABELS:-pretrained,adversarial-finetune__seed-11__best,adversarial-finetune__seed-11-stress-lr5e5__final}"
EPS_SWEEP_LABELS="${EPS_SWEEP_LABELS:-}"

"$PYTHON" scripts/evaluate_test.py \
  --config configs/experiment_v1.yaml \
  --eval-panel test \
  --allow-test \
  --auto-stage2 \
  --seeds "11,22,33" \
  --convergence-labels "$CONVERGENCE_LABELS" \
  --eps-sweep-labels "$EPS_SWEEP_LABELS" \
  --device cuda \
  --precision bfloat16 \
  2>&1 | tee -a run_logs/test-eval.log
