# Research Goals & Milestones

Track planned work here and completed work in [progress.md](progress.md).

## Current status — November 28

The Week 1 core ML stack (V-JEPA 2 ViT-L/16 adapter, UCF-101 staged manifests, 120 decoded exploration clips, PGD/FGSM/EOT attacks, training, evaluation, probes) and the production `bfloat16`/FP32 experiment pipeline (`configs/experiment_v1.yaml`, `scripts/run_experiment.py`, `scripts/plot_results.py`, `scripts/launch_training.sh`) are complete and verified on CPU.

After an October 29–November 28 hiatus spent in diagnostic/provenance/documentary-admission spirals (archived under git tag `archive/nov28-pre-reset`), the repository has been reset back to core V-JEPA 2 robust overfitting research. Zero full training trajectories have been launched yet; the immediate next step is benchmarking throughput on a 24–48 GB CUDA GPU and running the seed-0 exploration trajectories within the $200 total ($160 compute) budget.

## Repository setup

- [x] Initialize the `main` branch, research scaffold, and GitHub remote (`ItsKaiwenDu/V-JEPA-Robust-Overfitting`).
- [x] Record the research scope, literature map, novelty audit, and budget limits.
- [x] Reset repository out of Nov diagnostic/governance bloat while archiving history (`archive/nov28-pre-reset`).

## Phase 1 — Correctness, data, and production pipeline

- [x] Pin upstream V-JEPA 2 source (`204698b`) and verify official ViT-L/16 checkpoint (`checkpoints/vitl.pt`).
- [x] Verify clean loss, target freezing, masks, input gradients, and pixel projection on CPU, MPS, and CUDA.
- [x] Prepare source-group-disjoint UCF-101 split-1 and staged 20×5 manifests (`data/manifests/ucf101-staged-20x5-v1/`).
- [x] Decode and verify 100 training clips + 20 exploration validation clips (`data/processed/staged-exploration-v1/`).
- [x] Complete pretrained attack-sensitivity diagnostic panel on university GPUs (20/20 cases).
- [x] Implement production `bfloat16`/FP32 runner (`scripts/run_experiment.py`), sequential EOT PGD, embedding-distance & probe-attack baselines, and SVG/table plotting (`scripts/plot_results.py`).
- [ ] Run 1-minute `--benchmark-only` check on a rented 24–48 GB CUDA GPU to confirm throughput and budget fit under $160 compute.

## Phase 2 — Exploration & confirmation training trajectories

- [ ] Run exploration `clean-finetune` and `adversarial-finetune` trajectories (seed `0`, 30 epochs) and inspect curves/overfitting gaps.
- [ ] Prepare `confirmation_validation` clips (`scripts/prepare_staged_clips.py --panel confirmation`) if exploration justifies confirmation.
- [ ] Run confirmation trajectories across seeds `11`, `22`, `33` (`clean-finetune` and `adversarial-finetune`).
- [ ] Select checkpoints strictly by lowest primary validation adversarial loss (`best.pt`).
- [ ] Reconcile actual compute spend against the $200 cap.

## Phase 3 — Final evaluation and research report

- [ ] Run final diagnostics (PGD-50/EOT-8 convergence, FGSM, random noise, ε-sweep, embedding PGD, linear probe + direct probe attack).
- [ ] Prepare and open `test` clips (`scripts/prepare_staged_clips.py --panel test`) only after confirmation choices are locked.
- [ ] Summarize best-versus-final robust overfitting gaps across seeds and conditions (`scripts/plot_results.py`).
- [ ] Refresh novelty audit and write the final research report (`report/main.tex`) with limitations and negative findings.
