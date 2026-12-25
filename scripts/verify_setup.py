#!/usr/bin/env python3
"""Check the repository scaffold; optionally inspect an installed PyTorch runtime.

No downloads, file writes, model loads, or training are performed.
"""

from __future__ import annotations

import argparse
import importlib
import platform
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
REQUIRED_FILES = (
    "README.md",
    "LICENSE",
    "Makefile",
    "AGENTS.md",
    "goals.md",
    "progress.md",
    "setup_lambda_labs.md",
    ".gitignore",
    "pytest.ini",
    "requirements.txt",
    "requirements-smoke.txt",
    "configs/experiment_v1.yaml",
    "configs/experiment_v1_stress_lr5e5.yaml",
    "configs/study.yaml",
    "configs/budget_study_plan.yaml",
    "configs/local.example.yaml",
    "docs/experimental_protocol.md",
    "docs/setup.md",
    "docs/repository_structure.md",
    "docs/reproducibility.md",
    "docs/decisions.md",
    "notes/README.md",
    "notes/2026-12-12_novelty-refresh.md",
    "attacks/__init__.py",
    "attacks/pgd.py",
    "datasets/__init__.py",
    "datasets/ucf101.py",
    "datasets/video.py",
    "datasets/staged_subset.py",
    "datasets/staged_files.py",
    "datasets/staged_preparation.py",
    "models/__init__.py",
    "models/README.md",
    "models/vjepa2.py",
    "models/experiment.py",
    "models/training.py",
    "models/evaluation.py",
    "models/features.py",
    "models/checkpointing.py",
    "models/diagnostics.py",
    "models/runtime.py",
    "models/patch_embed.py",
    "models/hf_publish.py",
    "scripts/README.md",
    "scripts/verify_setup.py",
    "scripts/run_experiment.py",
    "scripts/evaluate_test.py",
    "scripts/score_clean_probe.py",
    "scripts/analyze_paper_results.py",
    "scripts/plot_results.py",
    "scripts/publish_hf.py",
    "scripts/prepare_staged_clips.py",
    "scripts/prepare_data.py",
    "scripts/prepare_clips.py",
    "scripts/export_staged_manifests.py",
    "scripts/estimate_staged_study.py",
    "scripts/smoke_test.py",
    "scripts/check_attacks.py",
    "tests/README.md",
    "tests/test_vjepa2.py",
    "tests/test_experiment.py",
    "tests/test_attacks.py",
    "tests/test_patch_embed.py",
    "tests/test_ucf101.py",
    "tests/test_video.py",
    "tests/test_staged_files.py",
    "tests/test_hf_publish.py",
    "data/manifests/README.md",
    "data/manifests/ucf101-staged-20x5-v1/metadata.json",
    "external/README.md",
    "report/README.md",
    "report/main.tex",
    "report/references.bib",
    "report/paper.pdf",
    "report/tables/test_eval/paper_summary.md",
    "report/tables/test_eval/paired_stats.md",
    ".github/workflows/repository-checks.yml",
)
REQUIRED_DIRS = (
    "data/raw",
    "data/processed",
    "data/features",
    "checkpoints",
    "runs",
    "run_logs",
    "report/checks",
    "report/figures/paper",
    "report/tables/test_eval",
)
YAML_CONFIGS = (
    "configs/experiment_v1.yaml",
    "configs/experiment_v1_stress_lr5e5.yaml",
    "configs/study.yaml",
    "configs/budget_study_plan.yaml",
    "configs/local.example.yaml",
)


def check_scaffold() -> list[str]:
    errors = []
    for name in REQUIRED_FILES:
        path = ROOT / name
        if not path.is_file() or path.stat().st_size == 0:
            errors.append(f"Missing or empty file: {name}")
    for name in REQUIRED_DIRS:
        if not (ROOT / name).is_dir():
            errors.append(f"Missing directory: {name}")
    try:
        yaml = importlib.import_module("yaml")
    except ImportError:
        errors.append("PyYAML is missing. Install requirements.txt in your environment.")
        return errors

    for name in YAML_CONFIGS:
        try:
            value = yaml.safe_load((ROOT / name).read_text(encoding="utf-8"))
            if not isinstance(value, dict):
                errors.append(f"{name} must contain a YAML mapping.")
        except (OSError, yaml.YAMLError) as exc:
            errors.append(f"Cannot read {name}: {exc}")
    return errors


def check_torch(require_cuda: bool, require_mps: bool = False) -> list[str]:
    try:
        torch = importlib.import_module("torch")
        print(f"PyTorch: {torch.__version__}")
        cuda_available = torch.cuda.is_available()
        mps_backend = getattr(torch.backends, "mps", None)
        mps_available = bool(mps_backend and mps_backend.is_available())
        print(f"CUDA available: {cuda_available}")
        print(f"MPS available: {mps_available}")
        print(f"PyTorch CUDA build: {torch.version.cuda}")
        if cuda_available:
            for index in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(index)
                print(f"GPU {index}: {props.name}, {props.total_memory / 2**30:.1f} GiB")
        if require_cuda and not cuda_available:
            return ["CUDA is required for this check but is unavailable."]
        if require_mps and not mps_available:
            return ["MPS is required but unavailable in this runtime; compare access from a normal macOS Terminal."]
    except Exception as exc:
        return [f"PyTorch inspection failed: {type(exc).__name__}: {exc}"]
    return []


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-torch", action="store_true", help="Inspect installed PyTorch.")
    device = parser.add_mutually_exclusive_group()
    device.add_argument("--require-cuda", action="store_true", help="Inspect PyTorch and require CUDA.")
    device.add_argument("--require-mps", action="store_true", help="Inspect PyTorch and require Apple GPU access.")
    args = parser.parse_args()

    print(f"Repository: {ROOT}")
    print(f"Python: {platform.python_version()} ({platform.machine()})")
    if sys.version_info < (3, 11):
        print("FAIL: Use Python 3.11 or newer for the scaffold checker.")
        return 1
    errors = check_scaffold()
    if args.check_torch or args.require_cuda or args.require_mps:
        errors.extend(check_torch(args.require_cuda, args.require_mps))
    else:
        print("PyTorch: not checked; use --check-torch, --require-cuda, or --require-mps explicitly.")
    for error in errors:
        print(f"FAIL: {error}")
    if errors:
        return 1
    print("PASS: Scaffold files and YAML syntax are valid.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
