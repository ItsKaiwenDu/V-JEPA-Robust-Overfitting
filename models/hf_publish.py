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


@dataclass(frozen=True)
class RunArtifactSpec:
    """Verified local artifacts for one completed fine-tuning run."""

    condition: str
    run_name: str
    best_pt: Path
    summary_json: Path
    config_resolved_json: Path
    metrics_jsonl: Path
    best_pt_sha256: str
    best_pt_bytes: int
    summary: dict[str, Any]
    config_resolved: dict[str, Any]
    metrics_count: int
    init_val_adv_loss: float | None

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


def discover_runs(root: Path, run_specs: Sequence[str] | None = None) -> list[RunArtifactSpec]:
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

        discovered.append(
            RunArtifactSpec(
                condition=condition,
                run_name=run_name,
                best_pt=best_pt,
                summary_json=summary_json,
                config_resolved_json=config_resolved_json,
                metrics_jsonl=metrics_jsonl,
                best_pt_sha256=file_sha256(best_pt),
                best_pt_bytes=best_pt.stat().st_size,
                summary=summary,
                config_resolved=config_resolved,
                metrics_count=len(records),
                init_val_adv_loss=_extract_init_val_adv(records),
            )
        )
    return discovered


def export_run_bundle(
    spec: RunArtifactSpec,
    dest_root: Path,
    *,
    export_safetensors: bool = True,
    verify_safetensors: bool = True,
) -> list[Path]:
    """Copy exact best.pt + run logs and optionally export lossless .safetensors files."""
    run_dest = dest_root / "runs" / spec.condition / spec.run_name
    run_dest.mkdir(parents=True, exist_ok=True)

    exported: list[Path] = []
    for src in (spec.best_pt, spec.config_resolved_json, spec.metrics_jsonl, spec.summary_json):
        dst = run_dest / src.name
        shutil.copy2(src, dst)
        exported.append(dst)

    if export_safetensors:
        from safetensors import safe_open
        from safetensors.torch import save_file

        ckpt = torch.load(spec.best_pt, map_location="cpu", weights_only=True)
        base_meta = {
            "condition": str(spec.condition),
            "run_name": str(spec.run_name),
            "seed": str(ckpt.get("seed", spec.summary.get("seed", ""))),
            "epoch": str(ckpt.get("epoch", "")),
            "step": str(ckpt.get("step", "")),
            "best_epoch": str(ckpt.get("best_epoch", "")),
            "best_val_adv_loss": str(ckpt.get("best_val_adv_loss", "")),
            "target_sha256": str(ckpt["target_sha256"]),
            "source_pt_sha256": spec.best_pt_sha256,
            "base_checkpoint_sha256": BASE_CHECKPOINT_SHA256,
            "upstream_commit": UPSTREAM_COMMIT,
        }
        for comp in ("encoder", "predictor"):
            state = {k: v.detach().cpu().contiguous() for k, v in ckpt[comp].items()}
            out_path = run_dest / f"{comp}.safetensors"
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


def _fmt_float(val: float | None, digits: int = 4) -> str:
    return f"{val:.{digits}f}" if val is not None else "—"


def render_model_card(
    specs: Sequence[RunArtifactSpec],
    *,
    repo_id: str,
    include_figures: bool = True,
    include_safetensors: bool = True,
) -> str:
    """Render a Hugging Face Model Card with YAML metadata, verified Stage 1 metrics, and usage."""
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
        rows.append(
            f"| `{spec.run_id}` | {s.get('seed', '—')} | `{lr_str}` | {s.get('epochs_target', '—')} | "
            f"{_fmt_float(spec.init_val_adv_loss)} | {s.get('best_epoch', '—')} | "
            f"{_fmt_float(s.get('best_val_adv_loss'))} | {_fmt_float(s.get('final_val_adv_loss'))} | "
            f"{_fmt_float(s.get('best_vs_final_gap'))} | {_fmt_float(conv_adv)} | {probe_str} |"
        )

    table = "\n".join(
        [
            "| Run | Seed | Enc LR | Epochs | Init Val Adv | Best Ep | Best Val Adv | Final Val Adv | Gap | PGD-50/EOT-8 | Probe (Clean / Adv) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            *rows,
        ]
    )

    figures_section = ""
    if include_figures:
        figures_section = (
            "\n## Exploration Curves\n\n"
            "![Training Curves](figures/exploration/training_curves.svg)\n\n"
            "![Overfitting Gap](figures/exploration/overfitting_gap.svg)\n"
        )

    weight_format_note = (
        "Both exact PyTorch checkpoints (`best.pt`) and lossless `safetensors` weights "
        "(`encoder.safetensors`, `predictor.safetensors`) are included per run."
        if include_safetensors
        else "Exact PyTorch checkpoints (`best.pt`) are included per run."
    )

    first_run = specs[0].run_id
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
- **Fixed teacher:** The `target_encoder` stays **frozen** (`requires_grad=False`, `eval()`, clean inputs only) using Meta's official V-JEPA 2 ViT-L/16 weights (`vitl.pt`, SHA-256 `{BASE_CHECKPOINT_SHA256}`). Only the context `encoder` and `predictor` are updated and stored in these checkpoints.
- **Upstream base:** Meta V-JEPA 2 commit `{UPSTREAM_COMMIT}`.
- **Dataset:** Source-group-disjoint staged 20-class subset of **UCF-101** official split 1 (`100` training clips, `20` exploration validation clips; 16-frame 256x256 RGB clips in `[0, 1]`). Confirmation validation and test splits remain held out.
- **Training attack:** L-infinity PGD-5 (`epsilon = 4/255`, step size `1/255`) in raw `[0, 1]` pixel space; primary validation uses PGD-20 with `R=2` restarts, `EOT=4` attack masks, and `4` independent scoring masks.
- **Format:** {weight_format_note}

## Stage 1 Exploration Results (`exploration_validation`, 20 clips)

{table}
{figures_section}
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


def stage_hub_bundle(
    repo_root: Path,
    staging_dir: Path,
    *,
    repo_id: str,
    run_specs: Sequence[str] | None = None,
    configs: Sequence[str] = DEFAULT_CONFIGS,
    figures_dir: str | Path | None = DEFAULT_FIGURES_DIR,
    export_safetensors: bool = True,
    verify_safetensors: bool = True,
) -> dict[str, Any]:
    """Assemble a complete, checksummed Hugging Face staging directory."""
    repo_root = Path(repo_root).resolve()
    staging_dir = Path(staging_dir).resolve()
    staging_dir.mkdir(parents=True, exist_ok=True)

    specs = discover_runs(repo_root, run_specs=run_specs)
    for spec in specs:
        export_run_bundle(
            spec,
            staging_dir,
            export_safetensors=export_safetensors,
            verify_safetensors=verify_safetensors,
        )

    for rel_cfg in configs:
        src_cfg = repo_root / rel_cfg
        if src_cfg.is_file():
            dst_cfg = staging_dir / "configs" / src_cfg.name
            dst_cfg.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_cfg, dst_cfg)

    copied_figures = False
    if figures_dir is not None:
        src_figs = (repo_root / figures_dir) if not Path(figures_dir).is_absolute() else Path(figures_dir)
        if src_figs.is_dir():
            dst_figs = staging_dir / "figures" / src_figs.name
            dst_figs.mkdir(parents=True, exist_ok=True)
            for item in sorted(src_figs.iterdir()):
                if item.is_file() and not item.name.startswith("."):
                    shutil.copy2(item, dst_figs / item.name)
                    copied_figures = True

    card = render_model_card(
        specs,
        repo_id=repo_id,
        include_figures=copied_figures,
        include_safetensors=export_safetensors,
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


def _format_run_commit(spec: RunArtifactSpec, *, export_safetensors: bool) -> tuple[str, str]:
    cond_label = " ".join(part.capitalize() for part in spec.condition.replace("-", " ").split())
    run_label = " ".join(part.capitalize() for part in spec.run_name.replace("-", " ").split())
    title = f"Commit: Upload {cond_label} {run_label}"
    if len(title) >= 70:
        title = title[:67].rstrip() + "..."
    weights_desc = "best.pt, encoder.safetensors, and predictor.safetensors" if export_safetensors else "best.pt"
    body = "\n".join(
        [
            f"1. Upload {spec.run_id} fine-tuned weights ({weights_desc}, epoch {spec.summary.get('best_epoch')}).",
            "2. Archive config_resolved.json, metrics.jsonl, and summary.json alongside weights.",
        ]
    )
    return title, body


def publish_to_hub(
    repo_root: Path,
    *,
    repo_id: str | None = None,
    private: bool = True,
    run_specs: Sequence[str] | None = None,
    configs: Sequence[str] = DEFAULT_CONFIGS,
    figures_dir: str | Path | None = DEFAULT_FIGURES_DIR,
    export_safetensors: bool = True,
    staging_dir: Path | None = None,
    dry_run: bool = False,
    api: Any | None = None,
) -> dict[str, Any]:
    """Stage artifacts and upload them incrementally to Hugging Face Hub."""
    if not dry_run and api is None:
        from huggingface_hub import HfApi

        api = HfApi()

    resolved_repo_id = _resolve_repo_id(api, repo_id, dry_run=dry_run)

    def _run_in_dir(stage_path: Path) -> dict[str, Any]:
        specs = discover_runs(repo_root, run_specs=run_specs)
        manifest = stage_hub_bundle(
            repo_root,
            stage_path,
            repo_id=resolved_repo_id,
            run_specs=run_specs,
            configs=configs,
            figures_dir=figures_dir,
            export_safetensors=export_safetensors,
        )
        manifest["private"] = private
        manifest["dry_run"] = dry_run
        if dry_run:
            return manifest

        api.create_repo(
            repo_id=resolved_repo_id,
            repo_type="model",
            private=private,
            exist_ok=True,
        )
        commits: list[dict[str, str]] = []
        root_title, root_desc = _format_root_commit(manifest)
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

        for spec in specs:
            run_folder = stage_path / "runs" / spec.run_id
            run_title, run_desc = _format_run_commit(spec, export_safetensors=export_safetensors)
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

        manifest["commits"] = commits
        manifest["repo_url"] = f"https://huggingface.co/{resolved_repo_id}"
        return manifest

    if staging_dir is not None:
        return _run_in_dir(Path(staging_dir))

    with tempfile.TemporaryDirectory(prefix="vjepa2_hf_stage_") as tmp_dir:
        return _run_in_dir(Path(tmp_dir))
