# Repository Structure

The repository keeps reusable model, attack, and dataset code in packages while keeping CLI scripts thin.

| Location | Role |
| --- | --- |
| `README.md` | Project overview, experiment design, setup, and quickstart commands |
| `AGENTS.md` | Concise standing rules and current status for AI coding assistants (< 150 lines) |
| `goals.md` | Research milestones and completion checklist |
| `progress.md` | Chronological lab notebook with verified evidence and next steps |
| `setup_lambda_labs.md` | Cloud GPU setup, benchmarking, and launch workflow |
| `attacks/` | Raw-pixel FGSM/PGD, sequential EOT, embedding-distance, and probe attacks |
| `configs/` | Production config (`experiment_v1.yaml`) and historical study proposals |
| `data/` | Tracked split manifests (`data/manifests/`); ignored raw/processed clips |
| `datasets/` | UCF-101 split parser, deterministic decoder, and staged clip preparation |
| `docs/` | Experimental protocol, setup, decisions, and reproducibility guides |
| `external/` | Pinned Meta V-JEPA 2 checkout (`external/vjepa2/`, gitignored) |
| `models/` | V-JEPA 2 adapter, production training/eval engine (`experiment.py`), probes, checkpointing |
| `notes/` | Literature summaries and dated novelty audits |
| `report/` | Paper LaTeX source (`main.tex`), verified check reports, figures, and tables |
| `scripts/` | Production runner (`run_experiment.py`), plotting (`plot_results.py`), setup & data prep |
| `tests/` | Automated CPU/GPU test suite (`pytest`) |
| `checkpoints/`, `runs/`, `run_logs/` | Local weights, run metrics, checkpoints, and logs (gitignored) |

## Run & Result Organization

Experiments follow a `<condition>/<run-name>` layout matching [reproducibility conventions](reproducibility.md):

```text
checkpoints/<condition>/<run-name>/   # latest.pt, best.pt, epoch_XXX.pt
runs/<condition>/<run-name>/          # config_resolved.json, metrics.jsonl, summary.json
report/figures/<phase>/               # summary_table.md/csv, training_curves.svg, overfitting_gap.svg
```

Conditions are `pretrained`, `clean-finetune`, and `adversarial-finetune`. Never overwrite an existing run directory; use `--resume` to continue an interrupted run or pick a distinct `--run-name`.
