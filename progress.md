# Research Progress Log

> Chronological lab notebook recording verified milestones, hardware pilots, and next steps.
> For pre-reset Oct 29–Nov 28 diagnostic logs, inspect git tag `archive/nov28-pre-reset`.

## 2026-10-16 — Repository Initialization & Literature Audit

- Initialized `V-JEPA-Robust-Overfitting` with `main` branch, `models/`, `scripts/`, `attacks/`, `datasets/`, `configs/`, `notes/`, `report/`, and `tests/`.
- Recorded initial scope (`docs/decisions.md`): V-JEPA 2 ViT-L/16, fixed clean target encoder, native masked latent L1 loss, UCF-101 split 1, 3 seeds, and $200 total budget ($160 compute / $40 reserve).
- Completed initial literature and novelty audit (`notes/2026-10-16_novelty-audit.md`): no exact prior study of robust overfitting under native V-JEPA masked prediction fine-tuning.

## 2026-10-17 — Model Integration, Pretrained Smoke Checks & Data Splits

- Pinned Meta V-JEPA 2 at commit `204698b45b3712590f06245fbfba32d3be539812` and verified `checkpoints/vitl.pt` (`5,127,726,842` bytes, SHA-256 `5346856e...`).
- Verified native-loss parity against upstream `app/vjepa/train.py`, target-encoder freezing, input/parameter gradients, and FGSM/PGD-5 loss ascent on CPU (`report/checks/2026-10-17-pretrained-smoke.json`, `report/checks/2026-10-17-real-clip-attacks.json`).
- Built source-group-disjoint UCF-101 split-1 manifests (`data/manifests/ucf101-split1-v1/`) and deterministic 16-frame 256×256 clip decoding.

## 2026-10-19 — Apple MPS & RunPod RTX 5090 Feasibility Pilots

- **Apple M4 Max MPS** (`report/checks/2026-10-19-mac-feasibility.md`): verified CPU/MPS parity and implemented `LinearPatchEmbed3D` (`models/patch_embed.py`), cutting single-clip PGD-5 on MPS from 121.29s to 4.84s. Batch-8 update took 9.09s clean / 49.33s adv.
- **RunPod RTX 5090 (32 GB)** (`report/checks/2026-10-19-runpod-5090-feasibility.md`): batch-8 FP32 update took 4.03s clean / 24.42s adv, primary PGD-20/R2/EOT-4 took 73.44s/clip, peak VRAM 7.55 GiB.
- **University RTX 3070 (8 GB)**: hit OOM at 7.30 GiB on the 2nd clean AdamW update, establishing that 24–48 GB GPUs are needed for full ViT-L/16 fine-tuning.

## 2026-10-20 — Staged 20×5 Subset, Resumable Training & Evaluation Modules

- Proposed narrowed 20-class staged split (`configs/budget_study_plan.yaml`) and exported `data/manifests/ucf101-staged-20x5-v1/` (100 train, 20 exploration val, 20 confirmation val, 60 test).
- Decoded and verified 100 training + 20 exploration validation clips (`data/processed/staged-exploration-v1/`), leaving confirmation and test clips closed.
- Implemented resumable training (`models/training.py`), atomic checkpointing (`models/checkpointing.py`), per-clip EOT evaluation (`models/evaluation.py`, `models/evaluation_store.py`), ridge probes (`models/features.py`), calibration (`models/calibration.py`), and epoch orchestration (`models/schedule.py`).

## 2026-10-22 — Shared-Forward CUDA Control & Budget Screen

- Investigated CUDA split-resume determinism: strict `torch.use_deterministic_algorithms(True)` caused a 16.01× slowdown (`report/checks/2026-10-21-cuda-workflow.md`), while `shared-fp64-native` passed 2-update exact recovery on RTX 5090 at ~1.8× slower than default FP32 (`report/checks/2026-10-22-shared-forward-cuda-workflow.md`), projecting $304–$307 for 8 runs (`report/checks/2026-10-22-measured-budget-review.md`).
- Refresh of novelty audit (`notes/2026-10-22_novelty-refresh.md`) confirmed gap remains open.

## 2026-10-23 — A40 Cost Screen

- Benchmarked RunPod A40 (`report/checks/2026-10-23-a40-controls-completion.md`, `report/checks/2026-10-23-offline-a40-review.md`): 509 CUDA tests passed; FP32 `shared-fp64-native` projected $222–$224 (exceeding the $200 cap primarily because ~85% of runtime was spent in FP32 microbatch-1 PGD evaluation).

## 2026-10-28 — Complete 20-Case University Attack-Sensitivity Panel

- Completed all 20 pretrained attack-sensitivity diagnostic cases across 10 training-monitor clips × 2 banks on university RTX 3070s (`report/checks/2026-10-28-complete-panel-analysis.md`).
- Increasing attack mask draws from 4 to 8 raised independent-scoring L1 loss by +3.54–4.15% (positive on 10/10 clips across all 3 scoring banks); increasing PGD steps from 20 to 50 raised loss by +1.53–2.49%.

## 2026-10-29 to 2026-11-28 — Diagnostic Hiatus & Repository Reset (Post-Mortem)

- **What happened:** Attempting to fit FP32 microbatch-1 + strict bitwise cross-process CUDA determinism under the $200 budget led into SDPA custom-VJP debugging, remote SSH/XFS supervisor wrappers, micro-optimization dead ends, and finally pure meta-governance (documentary admission validators and file-ownership-domain reviews), with zero epochs of fine-tuning run and `AGENTS.md` truncated at 1.23 MB.
- **Resolution (2026-11-28):** Archived the entire pre-reset state under git tag `archive/nov28-pre-reset`, pruned 1,903 post-Oct-22 meta-scaffolding files from `main`, and restored a clean, focused research repository.

## 2026-11-28 — Production `bfloat16` Training, Evaluation & Plotting Pipeline

- Fixed `attacks/pgd.py`: rejected invalid `restarts > 1` with `random_start=False`, added sequential per-draw `loss_and_grad` to cut EOT VRAM by ~8×, added `autocast_dtype` support, and implemented `embedding_distance_objective` and `probe_attack_objective`.
- Built `configs/experiment_v1.yaml` and `models/experiment.py`: RAM-cached clips, precomputed clean targets, `bfloat16` + TF32 training/eval, `micro_batch_size >= 1` gradient accumulation, upstream-matched AdamW weight decay (`0.0` for 1D/bias/`mask_tokens`), atomic `latest.pt`/`best.pt`/anchor checkpoints, and full final diagnostics (PGD-50/EOT-8, FGSM, random, ε-sweep, embedding PGD, linear probe + direct probe attack).
- Added `scripts/run_experiment.py` (including `--benchmark-only` and `--tiny-smoke`), `scripts/plot_results.py` (CSV/Markdown tables + SVG curves), `scripts/launch_training.sh`, and opt-in `--panel {exploration,confirmation,test}` in `scripts/prepare_staged_clips.py`.
- Overhauled `AGENTS.md`, `README.md`, `goals.md`, `progress.md`, `setup_lambda_labs.md`, and `docs/decisions.md`.
- **Next:** Run `./scripts/launch_training.sh benchmark <hourly_usd>` on a 24–48 GB CUDA GPU and launch `clean-finetune` and `adversarial-finetune` for exploration seed `0`.

## Progress entry template

```text
## YYYY-MM-DD — Short descriptive title

- Scope: what changed or ran.
- Evidence: command, device, metrics, and report path.
- Next: immediate next step.
```
