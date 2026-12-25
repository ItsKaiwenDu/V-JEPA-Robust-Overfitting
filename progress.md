# Research Progress Log

> Chronological lab notebook recording verified milestones, hardware pilots, and next steps.
> For pre-reset Oct 29–Nov 28 diagnostic logs, inspect git tag `archive/nov28-pre-reset`.

## 2026-10-16 — Repository Initialization & Literature Audit

- Initialized `vjepa2-robust-overfitting` with `main` branch, `models/`, `scripts/`, `attacks/`, `datasets/`, `configs/`, `notes/`, `report/`, and `tests/`.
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

## 2026-11-29 — Stage 1 Exploration Complete on RunPod RTX 4090 (Seed 0)

- **Benchmark (`configs/experiment_v1.yaml`, `bfloat16` + TF32, `micro_batch_size=4`, `\$0.91/hr`):** Measured `7.77 GiB` peak VRAM, `1.24s` clean update, `5.64s` adversarial PGD-5 update, and `62.38s/clip` primary PGD-20/R2/EOT-4 eval; projected 8-run core study `\$37.41` (`fits_compute_cap_160_usd: true`). Fixed `checkpoint_sha256` in `configs/experiment_v1.yaml` (`3ecc9c6`) and batched upstream mask sampling in `models/training.py` / `models/experiment.py` (`59fad85`).
- **Baseline pair (`lr=1e-5`, 30 epochs, `--run-final-diagnostics`, `exploration_validation` 20 clips):**
  - `clean-finetune/seed-0` (`26,019.5s`): `val_p20` `0.6859 -> 0.6584` (`best_epoch=30`, gap `0.0000`), `PGD-50/EOT-8=0.7082`, embedding L2 shift `7.008`, ridge probe `90.0%` clean / `65.0%` native transfer / `0.0%` direct PGD-20 (`runs/clean-finetune/seed-0/summary.json`).
  - `adversarial-finetune/seed-0` (`27,543.6s`): `val_p20` `0.6910 -> 0.5951` (`best_epoch=30`, gap `0.0000`), `PGD-50/EOT-8=0.6040`, embedding L2 shift `0.531`, ridge probe `85.0%` clean / `85.0%` native transfer / `20.0%` direct PGD-20, strict monotonic attack & ε-sweep ordering, full centered feature rank (`runs/adversarial-finetune/seed-0/summary.json`).
- **High-LR stress pair (`configs/experiment_v1_stress_lr5e5.yaml`, `lr=5e-5`, 50 epochs, Ep-30 decay, `d6cc3ea`):**
  - `adversarial-finetune/seed-0-stress-lr5e5` (`11,129.3s`): `val_p20` `0.6857 -> 0.5914` (`best_epoch=20`) `-> 0.6001` (Ep 50, gap `+0.0086`), while `val_clean` rose `0.5816 -> 0.5907` (`+0.0091`) and perturbation penalty `val_adv - val_clean` stayed flat (`+0.0098 -> +0.0093`).
  - `clean-finetune/seed-0-stress-lr5e5` (`9,257.1s`): `val_p20` `0.6878 -> 0.6470` (`best_epoch=30`) `-> 0.6513` (Ep 50, gap `+0.0043`), while `val_clean` overfit from `0.5669` (Ep 10) to `0.5834` (Ep 50, `+0.0165`).
- **Exports & pod status:** Exported `runs/`, `report/figures/exploration/` (4-run tables/SVGs), `run_logs/`, and all 4 SHA-256-verified `best.pt` weights locally; RunPod RTX 4090 pods terminated (settled November RunPod debit: `$20.25` = `$20.0062` `vjepa-training-02` + `$0.2409` `vjepa-training-01`; `confirmation_validation` and `test` remained unopened).
- **Next:** Lock Stage 2 confirmation design (`seeds 11, 22, 33`) before unlocking `confirmation_validation`.

## 2026-12-01 to 2026-12-04 — Stage 2 Confirmation Complete Across Seeds 11, 22, 33

- **Scope:** Decoded `confirmation_validation` (20 clips, 0 duplicates), implemented `scripts/launch_confirmation.sh` (`65c7c04`), and completed all 12 confirmation runs (`clean-finetune` and `adversarial-finetune` × `1e-5`/30ep and `5e-5`/50ep across `seeds 11, 22, 33`) across RunPod RTX 4090 pods (`70.38` GPU-hours at `\$0.92/hr` = `\$64.75`).
- **Evidence:** Exported `runs/`, `run_logs/confirm-*`, and `report/figures/confirmation/` locally (`summary_table.md`, `training_curves.svg`, `overfitting_gap.svg`).
  - Baseline `1e-5`/30ep: `adversarial-finetune` showed near-zero robust overfitting (`0.5933 ± 0.0002 -> 0.5937 ± 0.0001`, gap `+0.0004 ± 0.0002`).
  - Stress `5e-5`/50ep: all 3 adversarial seeds reproduced post-peak `val_p20` deterioration (`0.5895 ± 0.0012 -> 0.5998 ± 0.0007`, gap `+0.0103 ± 0.0016`) while training loss dropped steeply (`0.5662 -> 0.5309`), driven by clean drift (`val_clean`: `0.5783 -> 0.5892`) with flat perturbation gap (`+0.0111 -> +0.0106`).

## 2026-12-04 to 2026-12-12 — Stage 3 Held-Out Test, Clean Probe Backfill, Paired Stats & Paper Figures

- **Held-out `test` evaluation (`scripts/evaluate_test.py`, `d44441a`):** Unlocked and double-decoded all 60 `test` clips (`60/60` `source_sha256` match, 0 duplicates) and evaluated all 25 checkpoints (`pretrained` + 22 unique deduplicated Stage 2 `best`/`final` checkpoints) on RunPod RTX 4090 (`EXIT=0`), including PGD-50/EOT-8 convergence audits. Exported all Stage 3 JSONs, tables, and all 24 SHA-256-verified Stage 2 `best.pt`/`final.pt` checkpoints (`29.15 GiB`) locally, then terminated all pods.
- **MPS clean probe backfill (`scripts/score_clean_probe.py`):** Enabled opt-in `allow_confirmation`/`allow_test` flags on `models/features.py:score_ridge_probe` and evaluated all 23 unique checkpoints on local Apple M4 Max MPS (`runs/test_eval/clean_probe_mps.json`), confirming `adversarial-finetune` (`1e-5`) lifts clean probe accuracy to `91.7 ± 0.0%` (`best`) / `91.1 ± 1.0%` (`final`) vs `86.7%` pretrained and `87.2%` clean-finetuned.
- **Paired statistics, publication figures & paper (`scripts/analyze_paper_results.py`, `report/main.tex`):** Computed 10,000-resample bootstrap CIs and sign-flip permutation tests across all `N = 60` test clips (`report/tables/test_eval/paired_stats.{json,md}`, `paper_summary.{csv,md}`), confirming strict attack monotonicity on `25/25` checkpoints and clean-drift mechanism on `adv 5e-5` (`Δ_adv = +0.0096`, `Δ_clean = +0.0105`, `Δ_gap = -0.0009` [`p = 0.1373`], direct probe `46.7% -> 54.4%`, embed L2 `0.408 -> 0.317`). Generated 4 visually inspected SVG + 3× PNG figures (`report/figures/paper/`), completed the pre-paper novelty refresh (`notes/2026-12-12_novelty-refresh.md`), and drafted `report/main.tex` + `report/references.bib` (`816d146`).

## 2026-12-14 — Final Settled RunPod Spend Reconciled Under Budget

- **Settled cloud compute totals (13 RunPod pods across Oct–Dec 2026, all deleted):**
  - **October 2026 feasibility pilots & cost screens (9 pods — RTX 5090, A40, RTX PRO 4500 SE, RTX 3090):** `$8.44` (`$8.4371` raw sum).
  - **November 2026 Stage 1 exploration (2 RTX 4090 pods — `vjepa-training-01` `$0.2409`, `vjepa-training-02` `$20.0062`):** `$20.25` (`$20.2471` raw sum).
  - **December 2026 Stage 2 confirmation + Stage 3 held-out test (2 RTX 4090 pods — `vjepa_evaluation_01` `$36.3674`, `vjepa_evaluation_01-migration` `$90.2789`):** `$126.65` (`$126.6463` raw sum).
  - **Grand total settled compute:** **`$155.34`** (sum of monthly RunPod debits; `$155.3305` raw sum) — **`$4.66` under the `$160.00` compute cap** (`97.1%`) and **`$44.66` under the `$200.00` total budget** (`$0.00` non-compute reserve spent; local Apple M4 Max MPS used at `$0` cloud cost for clean-probe backfill and analysis).
- **Next:** Compile `report/main.tex` to PDF (e.g., Overleaf / `pdflatex` + `bibtex`) for final layout proofread and optionally publish Stage 2 weights to Hugging Face via `scripts/publish_hf.py`.

## Progress entry template

```text
## YYYY-MM-DD — Short descriptive title

- Scope: what changed or ran.
- Evidence: command, device, metrics, and report path.
- Next: immediate next step.
```
