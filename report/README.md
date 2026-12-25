# Paper, Figures, and Tables

This directory contains the compiled research paper, LaTeX source, publication figures, statistical tables, and checksum-pinned data-provenance records.

## Contents

- [`paper.pdf`](paper.pdf): Compiled research paper (*Robust Overfitting in Adversarial Fine-Tuning of V-JEPA 2*).
- [`main.tex`](main.tex) & [`references.bib`](references.bib): LaTeX manuscript and BibTeX bibliography.
- [`figures/paper/`](figures/paper/): Publication SVG and 3× PNG figures included in `main.tex` (regenerated via `scripts/analyze_paper_results.py`).
- [`figures/exploration/`](figures/exploration/) & [`figures/confirmation/`](figures/confirmation/): Stage 1 and Stage 2 training/validation curves and summary tables (regenerated via `scripts/plot_results.py`).
- [`tables/test_eval/`](tables/test_eval/): Complete Stage 3 held-out test metrics ([`paper_summary.md`](tables/test_eval/paper_summary.md), [`paper_summary.csv`](tables/test_eval/paper_summary.csv), [`test_summary.md`](tables/test_eval/test_summary.md)) and paired bootstrap/permutation statistics ([`paired_stats.md`](tables/test_eval/paired_stats.md), [`paired_stats.json`](tables/test_eval/paired_stats.json)).
- [`checks/`](checks/): Checksum-pinned dataset and staged-manifest provenance JSON files verified at runtime by `datasets/staged_files.py` and `datasets/staged_preparation.py` (do not modify).

## Rebuilding the Paper

From the repository root:

```bash
make paper
```

Or directly inside `report/` with Tectonic or TeX Live:

```bash
tectonic -X compile main.tex && mv main.pdf paper.pdf
# or:
latexmk -pdf main.tex && cp main.pdf paper.pdf
```
