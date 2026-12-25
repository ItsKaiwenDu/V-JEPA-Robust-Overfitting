# Reproducibility and Artifacts

## Provenance & Controls

Every training run records its resolved configuration, upstream commit pin (`204698b45b3712590f06245fbfba32d3be539812`), checkpoint paths, data manifest hashes, random seeds, precision policy (`bfloat16` autocast + TF32), and per-epoch metrics.

- **Fixed-target protocol:** `target_encoder` stays frozen (`requires_grad=False`, `eval()`, clean inputs) across all training and evaluation runs. Only `encoder` and `predictor` are updated.
- **Checksum-pinned manifests:** Source-group-disjoint UCF-101 split manifests under `data/manifests/ucf101-staged-20x5-v1/` are verified against deterministic proposal replay and SHA-256 checksums (`datasets/staged_files.py`, `datasets/staged_preparation.py`).
- **Fresh adversaries & separate mask banks:** Evaluation generates fresh PGD adversaries per checkpoint on attack masks ($K_a = 4$, or $K_a = 8$ for convergence audits) and scores loss on independent unseen scoring masks ($K_s = 4$).

## Directory Contract

```text
checkpoints/<condition>/<run-name>/   # latest.pt, best.pt, final.pt (gitignored)
runs/<condition>/<run-name>/          # config_resolved.json, metrics.jsonl, summary.json (gitignored)
runs/test_eval/                       # test_summary.json, clean_probe_mps.json, per_checkpoint/*.json (gitignored)
report/figures/<phase>/               # summary_table.{md,csv}, training_curves.svg, overfitting_gap.svg
report/figures/paper/                 # fig1–fig4 SVGs and 3× PNGs
report/tables/test_eval/              # paper_summary.{md,csv}, paired_stats.{md,json}, test_summary.{md,csv}
```

Use `--resume` to continue an interrupted run from atomic `latest.pt` checkpoints, or choose a distinct `--run-name` so existing runs are never overwritten.

## Split & Selection Discipline

1. **Stage 1 (Exploration):** Seed `0` on `exploration_validation` (20 clips) to lock optimization settings and identify the high-LR stress regime (`5e-5`, 50 epochs).
2. **Stage 2 (Confirmation):** Seeds `11, 22, 33` on the previously unopened `confirmation_validation` split (20 clips), saving both `best.pt` (minimum validation PGD-20 loss) and `final.pt`.
3. **Stage 3 (Locked Test):** Single pass over all 25 unique checkpoints on the previously unopened `test` split (60 clips), followed by paired bootstrap/permutation testing (`scripts/analyze_paper_results.py`, fixed RNG seed `20261212`).

## Published Checkpoints

All Stage 1 (`seed-0` `best`) and Stage 2 (`seed-{11,22,33}` `best` and `final`) weights are archived in both `.pt` and `.safetensors` formats with `SHA256SUMS.txt` at [`KaiwenDu/vjepa2-ucf101-robust-overfitting`](https://huggingface.co/KaiwenDu/vjepa2-ucf101-robust-overfitting).
