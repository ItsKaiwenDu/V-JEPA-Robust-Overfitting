"""Export, document, checksum, and publish fine-tuned V-JEPA 2 weights to Hugging Face Hub."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import tempfile
from typing import Any

import torch

from models.checkpointing import file_sha256

DEFAULT_REPO_NAME = "vjepa2-ucf101-robust-overfitting"
BASE_CHECKPOINT_SHA256 = "5346856ec9df69487fe72a25bf2632aaa8112df33fb67708e3f7374edc1f7012"
UPSTREAM_COMMIT = "204698b45b3712590f06245fbfba32d3be539812"
DEFAULT_CONFIGS = (
    "configs/experiment_v1.yaml",
    "configs/experiment_v1_stress_lr5e5.yaml",
)
DEFAULT_FIGURES_DIR = "report/figures/exploration"
DEFAULT_EXTRA_FIGURE_DIRS = (
    "report/figures/confirmation",
    "report/figures/paper",
)
DEFAULT_TABLES_DIR = "report/tables/test_eval"


@dataclass(frozen=True)
class RunArtifactSpec:
    """Verified local artifacts for one completed fine-tuning run."""

    condition: str
    run_name: str
    best_pt: Path
    final_pt: Path | None
    summary_json: Path
    config_resolved_json: Path
    metrics_jsonl: Path
    best_pt_sha256: str
    best_pt_bytes: int
    summary: dict[str, Any]
    config_resolved: dict[str, Any]
    metrics_count: int
    init_val_adv_loss: float | None
    final_pt_sha256: str | None = None
    final_pt_bytes: int | None = None
    best_equals_final: bool = False

    @property
    def run_id(self) -> str:
        return f"{self.condition}/{self.run_name}"


def _torch_load_cpu(path: Path) -> dict[str, Any]:
    try:
        return torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except TypeError:
        return torch.load(path, map_location="cpu", weights_only=True)


def _extract_init_val_adv(records: list[dict[str, Any]]) -> float | None:
    for rec in records:
        if int(rec.get("epoch", -1)) == 0 and "val_primary" in rec:
            return float(rec["val_primary"]["adversarial_loss"])
    for rec in records:
        if "val_primary" in rec:
            return float(rec["val_primary"]["adversarial_loss"])
    return None


def _parse_run_spec(spec: str) -> tuple[str, str]:
    parts = Path(spec).parts
    if len(parts) != 2 or any(p in ("", ".", "..") for p in parts):
        raise ValueError(f"Expected <condition>/<run_name> run spec, got: {spec!r}")
    return parts[0], parts[1]


def _states_equal(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> bool:
    if set(a) != set(b):
        return False
    return all(torch.equal(a[k], b[k]) for k in a)


def discover_runs(
    root: Path,
    run_specs: Sequence[str] | None = None,
    *,
    include_final: bool = True,
) -> list[RunArtifactSpec]:
    """Locate and validate completed fine-tuning runs under checkpoints/ and runs/."""
    root = Path(root).resolve()
    if run_specs:
        pairs = [_parse_run_spec(spec) for spec in run_specs]
    else:
        ckpt_root = root / "checkpoints"
        pairs = []
        for pt_path in sorted(ckpt_root.glob("*/*/best.pt")):
            condition = pt_path.parent.parent.name
            run_name = pt_path.parent.name
            if condition.startswith(".") or run_name.startswith(".") or condition == "pretrained":
                continue
            pairs.append((condition, run_name))

    if not pairs:
        raise FileNotFoundError(f"No completed checkpoints (*/*/best.pt) found under {root / 'checkpoints'}.")

    discovered: list[RunArtifactSpec] = []
    for condition, run_name in pairs:
        best_pt = root / "checkpoints" / condition / run_name / "best.pt"
        candidate_final_pt = root / "checkpoints" / condition / run_name / "final.pt"
        final_pt = candidate_final_pt if (include_final and candidate_final_pt.is_file()) else None
        run_dir = root / "runs" / condition / run_name
        summary_json = run_dir / "summary.json"
        config_resolved_json = run_dir / "config_resolved.json"
        metrics_jsonl = run_dir / "metrics.jsonl"

        for required in (best_pt, summary_json, config_resolved_json, metrics_jsonl):
            if not required.is_file():
                raise FileNotFoundError(f"Missing required artifact for {condition}/{run_name}: {required}")

        summary = json.loads(summary_json.read_text(encoding="utf-8"))
        config_resolved = json.loads(config_resolved_json.read_text(encoding="utf-8"))
        records = [
            json.loads(line)
            for line in metrics_jsonl.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if summary.get("complete") is not True:
            raise ValueError(f"Run {condition}/{run_name} is incomplete (summary.complete != True).")
        if summary.get("condition") != condition:
            raise ValueError(
                f"Condition mismatch for {condition}/{run_name}: summary has {summary.get('condition')!r}."
            )
        target_sha = summary.get("target_sha256")
        if not target_sha or target_sha != config_resolved.get("target_sha256"):
            raise ValueError(f"Target SHA-256 mismatch between summary.json and config_resolved.json in {condition}/{run_name}.")

        ckpt = _torch_load_cpu(best_pt)
        if ckpt.get("target_sha256") != target_sha:
            raise ValueError(
                f"Target SHA-256 mismatch in {best_pt}: expected {target_sha}, got {ckpt.get('target_sha256')}."
            )
        for comp in ("encoder", "predictor"):
            if comp not in ckpt or not isinstance(ckpt[comp], dict):
                raise ValueError(f"Checkpoint {best_pt} is missing {comp} state_dict.")

        final_sha: str | None = None
        final_bytes: int | None = None
        best_equals_final = False
        if final_pt is not None:
            final_ckpt = _torch_load_cpu(final_pt)
            if final_ckpt.get("target_sha256") != target_sha:
                raise ValueError(
                    f"Target SHA-256 mismatch in {final_pt}: expected {target_sha}, got {final_ckpt.get('target_sha256')}."
                )
            for comp in ("encoder", "predictor"):
                if comp not in final_ckpt or not isinstance(final_ckpt[comp], dict):
                    raise ValueError(f"Checkpoint {final_pt} is missing {comp} state_dict.")
            best_equals_final = (
                _states_equal(ckpt["encoder"], final_ckpt["encoder"])
                and _states_equal(ckpt["predictor"], final_ckpt["predictor"])
            )
            final_sha = file_sha256(final_pt)
            final_bytes = final_pt.stat().st_size

        discovered.append(
            RunArtifactSpec(
                condition=condition,
                run_name=run_name,
                best_pt=best_pt,
                final_pt=final_pt,
                summary_json=summary_json,
                config_resolved_json=config_resolved_json,
                metrics_jsonl=metrics_jsonl,
                best_pt_sha256=file_sha256(best_pt),
                best_pt_bytes=best_pt.stat().st_size,
                summary=summary,
                config_resolved=config_resolved,
                metrics_count=len(records),
                init_val_adv_loss=_extract_init_val_adv(records),
                final_pt_sha256=final_sha,
                final_pt_bytes=final_bytes,
                best_equals_final=best_equals_final,
            )
        )
    return discovered


def _export_safetensors_pair(
    pt_path: Path,
    pt_sha256: str,
    out_dir: Path,
    spec: RunArtifactSpec,
    *,
    checkpoint_role: str,
    verify_safetensors: bool = True,
) -> list[Path]:
    from safetensors import safe_open
    from safetensors.torch import save_file

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(pt_path, map_location="cpu", weights_only=True)
    base_meta = {
        "condition": str(spec.condition),
        "run_name": str(spec.run_name),
        "checkpoint_role": checkpoint_role,
        "seed": str(ckpt.get("seed", spec.summary.get("seed", ""))),
        "epoch": str(ckpt.get("epoch", "")),
        "step": str(ckpt.get("step", "")),
        "best_epoch": str(ckpt.get("best_epoch", spec.summary.get("best_epoch", ""))),
        "best_val_adv_loss": str(ckpt.get("best_val_adv_loss", spec.summary.get("best_val_adv_loss", ""))),
        "target_sha256": str(ckpt["target_sha256"]),
        "source_pt_sha256": pt_sha256,
        "base_checkpoint_sha256": BASE_CHECKPOINT_SHA256,
        "upstream_commit": UPSTREAM_COMMIT,
    }
    exported: list[Path] = []
    for comp in ("encoder", "predictor"):
        state = {k: v.detach().cpu().contiguous() for k, v in ckpt[comp].items()}
        out_path = out_dir / f"{comp}.safetensors"
        save_file(state, str(out_path), metadata={**base_meta, "component": comp})
        if verify_safetensors:
            with safe_open(str(out_path), framework="pt", device="cpu") as handle:
                keys = set(handle.keys())
                if keys != set(state):
                    raise ValueError(f"Safetensors key mismatch in {out_path}.")
                for key, expected_tensor in state.items():
                    loaded_tensor = handle.get_tensor(key)
                    if not torch.equal(loaded_tensor, expected_tensor):
                        raise ValueError(f"Safetensors value mismatch at {comp}.{key} in {out_path}.")
        exported.append(out_path)
    return exported


def export_run_bundle(
    spec: RunArtifactSpec,
    dest_root: Path,
    *,
    export_safetensors: bool = True,
    verify_safetensors: bool = True,
    include_final: bool = True,
) -> list[Path]:
    """Copy best.pt (+ optional final.pt) and logs, optionally exporting lossless .safetensors files."""
    run_dest = dest_root / "runs" / spec.condition / spec.run_name
    run_dest.mkdir(parents=True, exist_ok=True)

    exported: list[Path] = []
    sources = [spec.best_pt, spec.config_resolved_json, spec.metrics_jsonl, spec.summary_json]
    if include_final and spec.final_pt is not None:
        sources.append(spec.final_pt)
    for src in sources:
        dst = run_dest / src.name
        shutil.copy2(src, dst)
        exported.append(dst)

    if export_safetensors:
        exported.extend(
            _export_safetensors_pair(
                spec.best_pt,
                spec.best_pt_sha256,
                run_dest,
                spec,
                checkpoint_role="best",
                verify_safetensors=verify_safetensors,
            )
        )
        if include_final and spec.final_pt is not None and spec.final_pt_sha256 is not None:
            exported.extend(
                _export_safetensors_pair(
                    spec.final_pt,
                    spec.final_pt_sha256,
                    run_dest / "final",
                    spec,
                    checkpoint_role="final",
                    verify_safetensors=verify_safetensors,
                )
            )

    return exported


def _fmt_float(val: float | None, digits: int = 4) -> str:
    return f"{val:.{digits}f}" if val is not None else "—"


def _format_run_table(specs: Sequence[RunArtifactSpec]) -> str:
    rows: list[str] = []
    for spec in specs:
        s = spec.summary
        settings = spec.config_resolved.get("settings", {})
        enc_lr = settings.get("encoder_lr")
        lr_str = f"{enc_lr:.0e}" if isinstance(enc_lr, (int, float)) else "—"
        diag = s.get("final_diagnostics") or {}
        conv_adv = (diag.get("convergence") or {}).get("adversarial_loss")
        probe = diag.get("linear_probe") or {}
        probe_clean = probe.get("clean_val_accuracy")
        probe_nat = probe.get("native_transfer_val_accuracy")
        probe_str = (
            f"{probe_clean * 100:.0f}% / {probe_nat * 100:.0f}%"
            if probe_clean is not None and probe_nat is not None
            else "—"
        )
        ckpts = ["`best`"]
        if spec.final_pt is not None:
            ckpts.append("`final` (= `best`)" if spec.best_equals_final else "`final`")
        ckpt_str = ", ".join(ckpts)
        rows.append(
            f"| `{spec.run_id}` | {s.get('seed', '—')} | `{lr_str}` | {s.get('epochs_target', '—')} | "
            f"{_fmt_float(spec.init_val_adv_loss)} | {s.get('best_epoch', '—')} | "
            f"{_fmt_float(s.get('best_val_adv_loss'))} | {_fmt_float(s.get('final_val_adv_loss'))} | "
            f"{_fmt_float(s.get('best_vs_final_gap'))} | {_fmt_float(conv_adv)} | {probe_str} | {ckpt_str} |"
        )
    return "\n".join(
        [
            "| Run | Seed | Enc LR | Epochs | Init Val Adv | Best Ep | Best Val Adv | Final Val Adv | Gap | PGD-50/EOT-8 | Probe (Clean / Adv) | Weights |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
            *rows,
        ]
    )


def render_model_card(
    specs: Sequence[RunArtifactSpec],
    *,
    repo_id: str,
    include_figures: bool = True,
    include_safetensors: bool = True,
    repo_root: Path | None = None,
) -> str:
    """Render a Hugging Face Model Card with YAML metadata, verified Stage 1–3 metrics, and usage."""
    stage1_specs = [s for s in specs if int(s.summary.get("seed", -1)) == 0]
    stage2_specs = [s for s in specs if int(s.summary.get("seed", -1)) != 0]

    sections: list[str] = []
    if stage1_specs:
        sections.append(
            "## Stage 1 Exploration Results (`exploration_validation`, 20 clips)\n\n"
            + _format_run_table(stage1_specs)
        )
    if stage2_specs:
        dedup_runs = [f"`{s.run_id}` (epoch {s.summary.get('best_epoch')})" for s in stage2_specs if s.best_equals_final]
        dedup_note = ""
        if dedup_runs:
            dedup_note = (
                "\n\n> **Deduplication note:** "
                + ", ".join(dedup_runs)
                + " reached minimum validation adversarial loss at the final epoch, so `best` and `final` contain identical `encoder` and `predictor` tensors. Both layouts are provided for loading uniformity; Hugging Face deduplicates identical blobs automatically."
            )
        sections.append(
            "## Stage 2 Confirmation Results (`confirmation_validation`, 20 clips)\n\n"
            + _format_run_table(stage2_specs)
            + dedup_note
        )
    if not stage1_specs and not stage2_specs:
        sections.append("## Included Runs\n\n" + _format_run_table(specs))

    # Optional Stage 3 held-out test tables & paper figures when present locally
    stage3_section = ""
    if repo_root is not None:
        paper_summary_path = repo_root / "report" / "tables" / "test_eval" / "paper_summary.md"
        paired_stats_path = repo_root / "report" / "tables" / "test_eval" / "paired_stats.md"
        if paper_summary_path.is_file():
            body = paper_summary_path.read_text(encoding="utf-8").strip()
            body = body.replace("# Complete Held-Out Test Summary (Stage 3 CUDA + Clean Probe MPS Backfill)", "## Stage 3 Held-Out Test Results (`test`, 60 clips, 3 seeds)")
            stage3_section += "\n" + body + "\n"
        if paired_stats_path.is_file():
            paired_body = paired_stats_path.read_text(encoding="utf-8").strip()
            paired_body = paired_body.replace("# Held-Out Test Paired Statistical Analysis (N = 60 Clips, Seed-Averaged)", "### Paired Statistical Comparisons (`N = 60` clips)")
            paired_body = paired_body.replace("## Clean Probe Accuracy Comparisons", "### Clean Probe Accuracy Comparisons")
            stage3_section += "\n" + paired_body + "\n"

    figures_section = ""
    if include_figures:
        parts = []
        if repo_root is not None and (repo_root / "report" / "figures" / "paper" / "fig1_two_regime_trajectories.png").is_file():
            parts.extend(
                [
                    "## Publication Figures",
                    "![Two-Regime Trajectories](figures/paper/fig1_two_regime_trajectories.png)",
                    "![Loss Decomposition on Held-Out Test](figures/paper/fig2_decomposition_heldout.png)",
                    "![Linear Probe and Embedding Stability](figures/paper/fig3_probe_and_embedding.png)",
                    "![Attack Hierarchy and Per-Clip Mechanism](figures/paper/fig4_attack_hierarchy_and_per_clip.png)",
                ]
            )
        if repo_root is None or (repo_root / "report" / "figures" / "exploration" / "training_curves.svg").is_file():
            parts.extend(
                [
                    "## Exploration Curves",
                    "![Training Curves](figures/exploration/training_curves.svg)",
                    "![Overfitting Gap](figures/exploration/overfitting_gap.svg)",
                ]
            )
        if repo_root is not None and (repo_root / "report" / "figures" / "confirmation" / "training_curves.svg").is_file():
            parts.extend(
                [
                    "## Confirmation Curves",
                    "![Confirmation Training Curves](figures/confirmation/training_curves.svg)",
                    "![Confirmation Overfitting Gap](figures/confirmation/overfitting_gap.svg)",
                ]
            )
        if parts:
            figures_section = "\n" + "\n\n".join(parts) + "\n"

    weight_format_note = (
        "Both exact PyTorch checkpoints (`best.pt`, plus `final.pt` for Stage 2) and lossless `safetensors` weights "
        "(`encoder.safetensors`, `predictor.safetensors` for `best`; `final/encoder.safetensors`, `final/predictor.safetensors` for `final`) are included per run."
        if include_safetensors
        else "Exact PyTorch checkpoints (`best.pt`, plus `final.pt` for Stage 2) are included per run."
    )

    first_run = specs[0].run_id
    sample_stage2 = next((s.run_id for s in stage2_specs if s.final_pt is not None), None)
    final_load_snippet = ""
    if sample_stage2:
        final_load_snippet = f"""
For Stage 2 runs, load the `final` checkpoint from the `final/` subdirectory:

```python
local_run_dir = Path(
    snapshot_download(
        repo_id="{repo_id}",
        allow_patterns=["runs/{sample_stage2}/*"],
    )
) / "runs" / "{sample_stage2}"

# Best validation checkpoint (root of run directory)
load_finetuned_weights(model, local_run_dir)
# Final epoch checkpoint (final/ subdirectory)
load_finetuned_weights(model, local_run_dir / "final")
```
"""

    results_block = "\n\n".join(sections)
    return f"""---
license: mit
library_name: pytorch
tags:
  - vjepa2
  - video
  - self-supervised-learning
  - adversarial-robustness
  - robust-overfitting
  - ucf101
---

# V-JEPA 2 Robust Overfitting Checkpoints (`{repo_id}`)

Fine-tuned **V-JEPA 2 ViT-L/16** context `encoder` and `predictor` checkpoints from the
[V-JEPA-Robust-Overfitting](https://github.com/ItsKaiwenDu/V-JEPA-Robust-Overfitting) study.

## Research Scope & Fixed-Target Protocol

- **Research question:** During adversarial fine-tuning of V-JEPA 2's native masked latent L1 prediction loss, does validation robustness on unseen videos deteriorate after initially improving, even as adversarial training loss continues to decrease?
- **Key finding:** Under standard fine-tuning (`lr=1e-5`, 30 epochs), **no robust overfitting occurs** (`Δ_adv = -0.0000`, `p = 0.6119` on held-out test). Under aggressive stress optimization (`lr=5e-5`, 50 epochs), adversarial validation and test loss degrade post-peak (`Δ_adv = +0.0096`, `p < 0.0001`), **driven entirely by clean target-alignment drift** (`Δ_clean = +0.0105`, `60/60` clips) while the perturbation gap stays flat/slightly contracting (`Δ_gap = -0.0009`, `p = 0.1373`), direct PGD-20 linear-probe accuracy improves (`46.7% -> 54.4%`), and embedding `L2` drift tightens (`0.408 -> 0.317`).
- **Fixed teacher:** The `target_encoder` stays **frozen** (`requires_grad=False`, `eval()`, clean inputs only) using Meta's official V-JEPA 2 ViT-L/16 weights (`vitl.pt`, SHA-256 `{BASE_CHECKPOINT_SHA256}`). Only the context `encoder` and `predictor` are updated and stored in these checkpoints.
- **Upstream base:** Meta V-JEPA 2 commit `{UPSTREAM_COMMIT}`.
- **Dataset:** Source-group-disjoint staged 20-class subset of **UCF-101** official split 1 (`100` train, `20` exploration val, `20` confirmation val, `60` held-out test; 16-frame 256×256 RGB clips in `[0, 1]`).
- **Training attack:** L-infinity PGD-5 (`epsilon = 4/255`, step size `1/255`) in raw `[0, 1]` pixel space; primary validation/test evaluation uses PGD-20 with `R=2` restarts, `EOT=4` attack masks, and `4` independent scoring masks (plus PGD-50/EOT-8 convergence audits).
- **Format:** {weight_format_note}
- **Compute:** Settled RunPod cloud compute totaled `$155.34` across 13 deleted pods (Oct–Dec 2026); local Apple M4 Max MPS was used for clean-probe backfill and statistical analysis.

{results_block}
{stage3_section}{figures_section}
## How to Load

Because `target_encoder` stays frozen at Meta's official `vitl.pt` weights, initialize `FixedTargetVJEPA` from `vitl.pt` first and then overlay the fine-tuned `encoder` and `predictor`:

```python
from pathlib import Path
from huggingface_hub import snapshot_download
from models.vjepa2 import build_vitl, load_checkpoint, load_finetuned_weights

local_run_dir = Path(
    snapshot_download(
        repo_id="{repo_id}",
        allow_patterns=["runs/{first_run}/*"],
    )
) / "runs" / "{first_run}"

model = build_vitl("external/vjepa2")
load_checkpoint(
    model,
    "checkpoints/vitl.pt",
    expected_sha256="{BASE_CHECKPOINT_SHA256}",
)
info = load_finetuned_weights(model, local_run_dir)
print(info)
```
{final_load_snippet}
Verify file integrity against `SHA256SUMS.txt`:

```bash
shasum -a 256 -c SHA256SUMS.txt
```

## License & Attribution

- **Fine-tuned weights & repository code:** MIT License (Kaiwen Du).
- **Base architecture & weights:** Meta V-JEPA 2 (`external/vjepa2/LICENSE`), MIT License (Meta Platforms, Inc. and affiliates).
- **Dataset:** UCF-101 Action Recognition Dataset (Soomro et al., 2012); please follow UCF-101 terms when using derived models.
"""


def write_sha256_manifest(staging_dir: Path) -> tuple[Path, list[dict[str, Any]]]:
    """Compute SHA-256 digests for every file in staging_dir and write SHA256SUMS.txt."""
    entries: list[dict[str, Any]] = []
    for path in sorted(p for p in staging_dir.rglob("*") if p.is_file() and p.name != "SHA256SUMS.txt"):
        rel = path.relative_to(staging_dir).as_posix()
        entries.append(
            {
                "path": rel,
                "bytes": path.stat().st_size,
                "sha256": file_sha256(path),
            }
        )
    manifest_path = staging_dir / "SHA256SUMS.txt"
    manifest_path.write_text(
        "".join(f"{item['sha256']}  {item['path']}\n" for item in entries),
        encoding="utf-8",
    )
    return manifest_path, entries


def _copy_static_metadata(
    repo_root: Path,
    staging_dir: Path,
    *,
    configs: Sequence[str] = DEFAULT_CONFIGS,
    figures_dir: str | Path | None = DEFAULT_FIGURES_DIR,
    extra_figure_dirs: Sequence[str | Path] = DEFAULT_EXTRA_FIGURE_DIRS,
    tables_dir: str | Path | None = DEFAULT_TABLES_DIR,
) -> bool:
    for rel_cfg in configs:
        src_cfg = repo_root / rel_cfg
        if src_cfg.is_file():
            dst_cfg = staging_dir / "configs" / src_cfg.name
            dst_cfg.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_cfg, dst_cfg)

    copied_figures = False
    all_fig_dirs: list[str | Path] = []
    if figures_dir is not None:
        all_fig_dirs.append(figures_dir)
    all_fig_dirs.extend(extra_figure_dirs)
    for fig_dir in all_fig_dirs:
        src_figs = (repo_root / fig_dir) if not Path(fig_dir).is_absolute() else Path(fig_dir)
        if src_figs.is_dir():
            dst_figs = staging_dir / "figures" / src_figs.name
            dst_figs.mkdir(parents=True, exist_ok=True)
            for item in sorted(src_figs.iterdir()):
                if item.is_file() and not item.name.startswith("."):
                    shutil.copy2(item, dst_figs / item.name)
                    copied_figures = True

    if tables_dir is not None:
        src_tables = (repo_root / tables_dir) if not Path(tables_dir).is_absolute() else Path(tables_dir)
        if src_tables.is_dir():
            dst_tables = staging_dir / "tables" / src_tables.name
            dst_tables.mkdir(parents=True, exist_ok=True)
            for item in sorted(src_tables.iterdir()):
                if item.is_file() and not item.name.startswith("."):
                    shutil.copy2(item, dst_tables / item.name)
    return copied_figures


def _entries_for_dir(base_dir: Path, prefix: str = "") -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for path in sorted(p for p in base_dir.rglob("*") if p.is_file() and p.name != "SHA256SUMS.txt"):
        rel = path.relative_to(base_dir).as_posix()
        if prefix:
            rel = f"{prefix.rstrip('/')}/{rel}"
        entries.append(
            {
                "path": rel,
                "bytes": path.stat().st_size,
                "sha256": file_sha256(path),
            }
        )
    return entries


def _write_sha256_entries(staging_dir: Path, entries: Sequence[dict[str, Any]]) -> Path:
    sorted_entries = sorted(entries, key=lambda item: item["path"])
    manifest_path = staging_dir / "SHA256SUMS.txt"
    manifest_path.write_text(
        "".join(f"{item['sha256']}  {item['path']}\n" for item in sorted_entries),
        encoding="utf-8",
    )
    return manifest_path


def stage_hub_bundle(
    repo_root: Path,
    staging_dir: Path,
    *,
    repo_id: str,
    run_specs: Sequence[str] | None = None,
    configs: Sequence[str] = DEFAULT_CONFIGS,
    figures_dir: str | Path | None = DEFAULT_FIGURES_DIR,
    extra_figure_dirs: Sequence[str | Path] = DEFAULT_EXTRA_FIGURE_DIRS,
    tables_dir: str | Path | None = DEFAULT_TABLES_DIR,
    export_safetensors: bool = True,
    verify_safetensors: bool = True,
    include_final: bool = True,
) -> dict[str, Any]:
    """Assemble a complete, checksummed Hugging Face staging directory."""
    repo_root = Path(repo_root).resolve()
    staging_dir = Path(staging_dir).resolve()
    staging_dir.mkdir(parents=True, exist_ok=True)

    specs = discover_runs(repo_root, run_specs=run_specs, include_final=include_final)
    for spec in specs:
        export_run_bundle(
            spec,
            staging_dir,
            export_safetensors=export_safetensors,
            verify_safetensors=verify_safetensors,
            include_final=include_final,
        )

    copied_figures = _copy_static_metadata(
        repo_root,
        staging_dir,
        configs=configs,
        figures_dir=figures_dir,
        extra_figure_dirs=extra_figure_dirs,
        tables_dir=tables_dir,
    )

    card = render_model_card(
        specs,
        repo_id=repo_id,
        include_figures=copied_figures,
        include_safetensors=export_safetensors,
        repo_root=repo_root,
    )
    (staging_dir / "README.md").write_text(card, encoding="utf-8")

    manifest_path, entries = write_sha256_manifest(staging_dir)
    total_bytes = sum(item["bytes"] for item in entries) + manifest_path.stat().st_size
    return {
        "repo_id": repo_id,
        "staging_dir": str(staging_dir),
        "runs": [spec.run_id for spec in specs],
        "file_count": len(entries) + 1,
        "total_bytes": total_bytes,
        "sha256sums_path": str(manifest_path),
        "files": entries,
    }


def _resolve_repo_id(api: Any, repo_id: str | None, *, dry_run: bool) -> str:
    if repo_id:
        if "/" not in repo_id:
            raise ValueError(f"Expected <owner>/<repo_name> repo_id, got: {repo_id!r}")
        return repo_id
    if dry_run:
        return f"local-preview/{DEFAULT_REPO_NAME}"
    user_info = api.whoami()
    username = user_info.get("name")
    if not username:
        raise RuntimeError("Could not determine Hugging Face username from HfApi.whoami().")
    return f"{username}/{DEFAULT_REPO_NAME}"


def _format_root_commit(manifest: dict[str, Any]) -> tuple[str, str]:
    title = "Commit: Add Model Card, Configs, Figures, & Checksums"
    body = "\n".join(
        [
            f"1. Add Hugging Face Model Card (README.md) documenting {len(manifest['runs'])} fine-tuned V-JEPA 2 runs.",
            "2. Include experiment YAML configs, exploration figures, and SHA256SUMS.txt manifest.",
        ]
    )
    return title, body


def _format_run_commit(spec: RunArtifactSpec, *, export_safetensors: bool, include_final: bool = True) -> tuple[str, str]:
    cond_label = " ".join(part.capitalize() for part in spec.condition.replace("-", " ").split())
    run_label = " ".join(part.capitalize() for part in spec.run_name.replace("-", " ").split())
    title = f"Commit: Upload {cond_label} {run_label}"
    if len(title) >= 70:
        title = title[:67].rstrip() + "..."
    has_final = include_final and spec.final_pt is not None
    if export_safetensors:
        weights_desc = (
            "best.pt, final.pt, and encoder/predictor .safetensors (best + final/)"
            if has_final
            else "best.pt, encoder.safetensors, and predictor.safetensors"
        )
    else:
        weights_desc = "best.pt and final.pt" if has_final else "best.pt"
    body = "\n".join(
        [
            f"1. Upload {spec.run_id} fine-tuned weights ({weights_desc}, best epoch {spec.summary.get('best_epoch')}).",
            "2. Archive config_resolved.json, metrics.jsonl, and summary.json alongside weights.",
        ]
    )
    return title, body


def _load_existing_sha256sums(api: Any, repo_id: str) -> dict[str, str]:
    """Fetch existing SHA256SUMS.txt mapping from an existing Hub repo, if available."""
    try:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(repo_id=repo_id, filename="SHA256SUMS.txt", repo_type="model")
    except Exception:
        return {}
    result: dict[str, str] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if "  " in line:
            digest, rel = line.split("  ", 1)
            result[rel.strip()] = digest.strip()
    return result


def _get_existing_repo_metadata(api: Any, repo_id: str) -> tuple[set[str], dict[str, str], dict[str, int]]:
    """Return (rfilenames, lfs_sha256_by_path, sizes_by_path) for an existing Hub repo."""
    try:
        info = api.model_info(repo_id=repo_id, files_metadata=True)
    except Exception:
        return set(), {}, {}
    files: set[str] = set()
    lfs_sha: dict[str, str] = {}
    sizes: dict[str, int] = {}
    for s in getattr(info, "siblings", None) or []:
        files.add(s.rfilename)
        if getattr(s, "size", None) is not None:
            sizes[s.rfilename] = int(s.size)
        lfs = getattr(s, "lfs", None)
        if lfs is not None and getattr(lfs, "sha256", None):
            lfs_sha[s.rfilename] = str(lfs.sha256)
    return files, lfs_sha, sizes


def publish_to_hub(
    repo_root: Path,
    *,
    repo_id: str | None = None,
    private: bool = True,
    run_specs: Sequence[str] | None = None,
    configs: Sequence[str] = DEFAULT_CONFIGS,
    figures_dir: str | Path | None = DEFAULT_FIGURES_DIR,
    extra_figure_dirs: Sequence[str | Path] = DEFAULT_EXTRA_FIGURE_DIRS,
    tables_dir: str | Path | None = DEFAULT_TABLES_DIR,
    export_safetensors: bool = True,
    include_final: bool = True,
    skip_existing_runs: bool = False,
    staging_dir: Path | None = None,
    dry_run: bool = False,
    api: Any | None = None,
) -> dict[str, Any]:
    """Stage artifacts and upload them incrementally (one run at a time) to Hugging Face Hub."""
    repo_root = Path(repo_root).resolve()
    if not dry_run and api is None:
        from huggingface_hub import HfApi

        api = HfApi()

    resolved_repo_id = _resolve_repo_id(api, repo_id, dry_run=dry_run)

    def _run_in_dir(stage_path: Path) -> dict[str, Any]:
        if dry_run:
            manifest = stage_hub_bundle(
                repo_root,
                stage_path,
                repo_id=resolved_repo_id,
                run_specs=run_specs,
                configs=configs,
                figures_dir=figures_dir,
                extra_figure_dirs=extra_figure_dirs,
                tables_dir=tables_dir,
                export_safetensors=export_safetensors,
                include_final=include_final,
            )
            manifest["private"] = private
            manifest["dry_run"] = True
            return manifest

        specs = discover_runs(repo_root, run_specs=run_specs, include_final=include_final)
        api.create_repo(
            repo_id=resolved_repo_id,
            repo_type="model",
            private=private,
            exist_ok=True,
        )

        existing_files: set[str] = set()
        remote_lfs_sha: dict[str, str] = {}
        remote_sizes: dict[str, int] = {}
        checksums_by_path: dict[str, dict[str, Any]] = {}
        if skip_existing_runs:
            existing_files, remote_lfs_sha, remote_sizes = _get_existing_repo_metadata(api, resolved_repo_id)
            for rel, digest in _load_existing_sha256sums(api, resolved_repo_id).items():
                if rel.startswith("runs/"):
                    checksums_by_path[rel] = {"path": rel, "bytes": remote_sizes.get(rel, 0), "sha256": digest}

        commits: list[dict[str, str]] = []
        uploaded_runs: list[str] = []
        skipped_runs: list[str] = []
        for spec in specs:
            expected_run_files = {
                f"runs/{spec.run_id}/best.pt",
                f"runs/{spec.run_id}/config_resolved.json",
                f"runs/{spec.run_id}/metrics.jsonl",
                f"runs/{spec.run_id}/summary.json",
            }
            if export_safetensors:
                expected_run_files.update(
                    {
                        f"runs/{spec.run_id}/encoder.safetensors",
                        f"runs/{spec.run_id}/predictor.safetensors",
                    }
                )
            if include_final and spec.final_pt is not None:
                expected_run_files.add(f"runs/{spec.run_id}/final.pt")
                if export_safetensors:
                    expected_run_files.update(
                        {
                            f"runs/{spec.run_id}/final/encoder.safetensors",
                            f"runs/{spec.run_id}/final/predictor.safetensors",
                        }
                    )

            if skip_existing_runs and expected_run_files.issubset(existing_files):
                # Fill missing checksums from Hub LFS SHA-256 metadata (weights) and local files (logs).
                local_meta = {
                    f"runs/{spec.run_id}/config_resolved.json": spec.config_resolved_json,
                    f"runs/{spec.run_id}/metrics.jsonl": spec.metrics_jsonl,
                    f"runs/{spec.run_id}/summary.json": spec.summary_json,
                }
                complete_checksums = True
                for rel in sorted(expected_run_files):
                    if rel in checksums_by_path:
                        continue
                    if rel in remote_lfs_sha:
                        # Cross-check .pt digests against local verified SHA-256 when applicable.
                        if rel.endswith("/best.pt") and remote_lfs_sha[rel] != spec.best_pt_sha256:
                            complete_checksums = False
                            break
                        if rel.endswith("/final.pt") and spec.final_pt_sha256 and remote_lfs_sha[rel] != spec.final_pt_sha256:
                            complete_checksums = False
                            break
                        checksums_by_path[rel] = {
                            "path": rel,
                            "bytes": remote_sizes.get(rel, 0),
                            "sha256": remote_lfs_sha[rel],
                        }
                    elif rel in local_meta and local_meta[rel].stat().st_size == remote_sizes.get(rel):
                        checksums_by_path[rel] = {
                            "path": rel,
                            "bytes": local_meta[rel].stat().st_size,
                            "sha256": file_sha256(local_meta[rel]),
                        }
                    else:
                        complete_checksums = False
                        break
                if complete_checksums:
                    skipped_runs.append(spec.run_id)
                    print(f"[SKIP] {spec.run_id} already uploaded and checksummed on Hub.", flush=True)
                    continue

            print(f"[STAGE] {spec.run_id}...", flush=True)
            run_folder = stage_path / "runs" / spec.run_id
            if run_folder.exists():
                shutil.rmtree(run_folder)
            export_run_bundle(
                spec,
                stage_path,
                export_safetensors=export_safetensors,
                verify_safetensors=True,
                include_final=include_final,
            )
            for item in _entries_for_dir(run_folder, prefix=f"runs/{spec.run_id}"):
                checksums_by_path[item["path"]] = item

            run_title, run_desc = _format_run_commit(
                spec,
                export_safetensors=export_safetensors,
                include_final=include_final,
            )
            print(f"[UPLOAD] {spec.run_id}...", flush=True)
            run_commit = api.upload_folder(
                repo_id=resolved_repo_id,
                repo_type="model",
                folder_path=str(run_folder),
                path_in_repo=f"runs/{spec.run_id}",
                commit_message=run_title,
                commit_description=run_desc,
            )
            commits.append(
                {
                    "scope": spec.run_id,
                    "commit_message": run_title,
                    "commit_url": str(getattr(run_commit, "commit_url", "")),
                }
            )
            uploaded_runs.append(spec.run_id)
            if staging_dir is None:
                shutil.rmtree(run_folder, ignore_errors=True)

        # Build and upload root metadata (README.md, configs, figures, tables, SHA256SUMS.txt)
        copied_figures = _copy_static_metadata(
            repo_root,
            stage_path,
            configs=configs,
            figures_dir=figures_dir,
            extra_figure_dirs=extra_figure_dirs,
            tables_dir=tables_dir,
        )
        card = render_model_card(
            specs,
            repo_id=resolved_repo_id,
            include_figures=copied_figures,
            include_safetensors=export_safetensors,
            repo_root=repo_root,
        )
        (stage_path / "README.md").write_text(card, encoding="utf-8")

        for item in _entries_for_dir(stage_path):
            if not item["path"].startswith("runs/"):
                checksums_by_path[item["path"]] = item

        entries = sorted(checksums_by_path.values(), key=lambda item: item["path"])
        manifest_path = _write_sha256_entries(stage_path, entries)
        total_bytes = sum(item["bytes"] for item in entries) + manifest_path.stat().st_size

        manifest = {
            "repo_id": resolved_repo_id,
            "staging_dir": str(stage_path),
            "runs": [spec.run_id for spec in specs],
            "uploaded_runs": uploaded_runs,
            "skipped_runs": skipped_runs,
            "file_count": len(entries) + 1,
            "total_bytes": total_bytes,
            "sha256sums_path": str(manifest_path),
            "files": entries,
            "private": private,
            "dry_run": False,
        }

        root_title, root_desc = _format_root_commit(manifest)
        print("[UPLOAD] root metadata (README.md, configs, figures, tables, SHA256SUMS.txt)...", flush=True)
        root_commit = api.upload_folder(
            repo_id=resolved_repo_id,
            repo_type="model",
            folder_path=str(stage_path),
            ignore_patterns=["runs/**"],
            commit_message=root_title,
            commit_description=root_desc,
        )
        commits.append(
            {
                "scope": "root",
                "commit_message": root_title,
                "commit_url": str(getattr(root_commit, "commit_url", "")),
            }
        )

        # Ensure existing repos match requested visibility (create_repo with exist_ok=True does not toggle it).
        if hasattr(api, "update_repo_settings"):
            api.update_repo_settings(
                repo_id=resolved_repo_id,
                repo_type="model",
                private=private,
            )

        manifest["commits"] = commits
        manifest["repo_url"] = f"https://huggingface.co/{resolved_repo_id}"
        return manifest

    if staging_dir is not None:
        return _run_in_dir(Path(staging_dir))

    with tempfile.TemporaryDirectory(prefix="vjepa2_hf_stage_") as tmp_dir:
        return _run_in_dir(Path(tmp_dir))
