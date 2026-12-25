# Repository Structure

The repository keeps reusable model, attack, and dataset code in packages while keeping CLI scripts thin. Run `make help` in the root directory for shorthand commands.

| Location | Role |
| --- | --- |
| `README.md` | Project overview, key findings, experiment design, and quickstart |
| `Makefile` | Shorthand targets for setup, verification, tests, training, evaluation, analysis, and paper build |
| `attacks/` | Raw-pixel FGSM/PGD, sequential EOT, embedding-distance, and probe attacks |
| `configs/` | Production configs (`experiment_v1*.yaml`) and checksum-pinned manifest specs |
| `data/` | Tracked split manifests (`data/manifests/`); ignored raw/processed clips |
| `datasets/` | UCF-101 split parser, deterministic decoder, and staged clip preparation |
| `docs/` | Experimental protocol, setup, repository structure, and reproducibility guides |
| `external/` | Pinned Meta V-JEPA 2 checkout (`external/vjepa2/`, gitignored) |
| `models/` | V-JEPA 2 adapter, training/eval engine (`experiment.py`), probes, checkpointing, HF publishing |
| `report/` | Compiled paper (`paper.pdf`), LaTeX source (`main.tex`), figures, tables, provenance JSONs |
| `scripts/` | Production runner (`run_experiment.py`), Stage 3 test eval, analysis, plotting, data prep |
| `tests/` | Automated CPU/unit test suite (`make test` / `pytest`) |
| `checkpoints/`, `runs/`, `run_logs/` | Local weights, run metrics, checkpoints, and logs (gitignored) |

## Run & Result Organization

Experiments follow a `<condition>/<run-name>` layout matching [reproducibility conventions](reproducibility.md):

```text
checkpoints/<condition>/<run-name>/   # latest.pt, best.pt, final.pt
runs/<condition>/<run-name>/          # config_resolved.json, metrics.jsonl, summary.json
runs/test_eval/                       # test_summary.json, clean_probe_mps.json, per_checkpoint/*.json
report/figures/<phase>/               # summary_table.{md,csv}, training_curves.svg, overfitting_gap.svg
report/figures/paper/                 # fig1–fig4 publication SVGs and 3× PNGs
report/tables/test_eval/              # paper_summary.{md,csv}, paired_stats.{md,json}, test_summary.{md,csv}
```

Conditions are `pretrained`, `clean-finetune`, and `adversarial-finetune`. Never overwrite an existing run directory; use `--resume` to continue an interrupted run or pick a distinct `--run-name`.
