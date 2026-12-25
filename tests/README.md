# Automated Test Suite

Run the full suite from the repository root with:

```bash
make test
# or directly:
.venv/bin/python -m pytest -q
```

(`pytest.ini` restricts discovery to `tests/` so `runs/` and `external/` are not crawled.)

## Test Coverage

- `test_experiment.py`: Production `ExperimentRunner` (clean & adversarial, `float32` & `bfloat16`, microbatch accumulation, resume consistency, `best.pt` selection), sequential EOT `loss_and_grad` parity, `restarts > 1` validation, `embedding_distance_objective`, `probe_attack_objective`, upstream-matched `weight_decay` parameter groups, `scripts/run_experiment.py --tiny-smoke`, `scripts/evaluate_test.py`, and `scripts/plot_results.py`.
- `test_vjepa2.py`, `test_attacks.py`, `test_patch_embed.py`, `test_cuda_reproducibility.py`: Upstream V-JEPA 2 adapter, target freezing, native masked L1 parity, PGD/FGSM bounds, linear patch projection, and CUDA reproducibility settings.
- `test_ucf101.py`, `test_video.py`, `test_staged_files.py`, `test_staged_study.py`: Source-group-disjoint splits, deterministic video decoding, staged manifest integrity, and panel isolation.
- `test_training.py`, `test_evaluation.py`, `test_features.py`, `test_checkpoint_locking.py`, `test_hf_publish.py`: Training/evaluation state recovery, ridge probes, atomic file locking, and Hugging Face checkpoint staging/verification.
