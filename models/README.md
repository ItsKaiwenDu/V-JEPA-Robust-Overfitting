# Model Integration & Training Modules

This package wraps Meta's pinned V-JEPA 2 implementation (`external/vjepa2/`) and implements training, evaluation, probing, checkpointing, and Hugging Face publishing.

## Core Modules

- [`vjepa2.py`](vjepa2.py): `FixedTargetVJEPA` wrapper, strict checkpoint loader (`encoder`, `target_encoder`, `predictor`), target freezing, RGB normalization, and native masked L1 loss.
- [`experiment.py`](experiment.py): Production `bfloat16`/FP32 training and evaluation engine (`ExperimentRunner`, `InMemoryClipDataset`, `build_param_groups`, `precompute_clean_targets`, `train_epoch`, `evaluate_split`, `run_final_diagnostics`, `run_benchmark`).
- [`features.py`](features.py): Clean context feature extraction, raw covariance/effective-rank diagnostics, and training-only FP64 ridge probes.
- [`checkpointing.py`](checkpointing.py): Atomic fsynced checkpoint writes and file locking.
- [`hf_publish.py`](hf_publish.py): Checkpoint verification, `.safetensors` conversion, SHA-256 manifest generation, and Hugging Face Hub publishing.
- [`evaluation.py`](evaluation.py) / [`evaluation_store.py`](evaluation_store.py): Deterministic evaluation seed schema (`SEED_SCHEMA`) and per-clip resumable evaluation helpers.
- [`training.py`](training.py) / [`pilot.py`](pilot.py): Deterministic epoch ordering, upstream `TrainingMaskSampler`, and gradient-accumulation helpers.
- [`patch_embed.py`](patch_embed.py) / [`native_patch.py`](native_patch.py) / [`precision_patch.py`](precision_patch.py) / [`execution.py`](execution.py): Alternative patch projection (`LinearPatchEmbed3D` for Apple MPS) and execution-policy helpers.
- [`diagnostics.py`](diagnostics.py) / [`runtime.py`](runtime.py): Upstream loss parity checks, state digests, and device synchronization helpers.
