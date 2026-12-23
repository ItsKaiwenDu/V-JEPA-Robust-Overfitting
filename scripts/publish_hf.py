#!/usr/bin/env python3
"""Stage and upload fine-tuned V-JEPA 2 weights and metrics to Hugging Face Hub."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-id",
        type=str,
        default=None,
        help="Target Hugging Face model repo (<owner>/<name>). Defaults to <whoami>/vjepa2-ucf101-robust-overfitting.",
    )
    visibility = parser.add_mutually_exclusive_group()
    visibility.add_argument("--private", action="store_true", default=True, help="Create a private repository (default).")
    visibility.add_argument("--public", action="store_true", help="Create a public repository.")
    parser.add_argument(
        "--runs",
        nargs="+",
        default=None,
        help="Optional list of <condition>/<run_name> pairs (default: all completed runs in checkpoints/).",
    )
    parser.add_argument("--skip-safetensors", action="store_true", help="Upload .pt checkpoints without .safetensors export.")
    parser.add_argument("--skip-final", action="store_true", help="Upload only best.pt (omit final.pt).")
    parser.add_argument("--skip-existing-runs", action="store_true", help="Skip runs already completely uploaded and checksummed on Hub.")
    parser.add_argument("--staging-dir", type=Path, default=None, help="Optional directory to keep staged files.")
    parser.add_argument("--dry-run", action="store_true", help="Stage files and print manifest without uploading.")
    args = parser.parse_args()

    from models.hf_publish import publish_to_hub

    private = not args.public
    result = publish_to_hub(
        ROOT,
        repo_id=args.repo_id,
        private=private,
        run_specs=args.runs,
        export_safetensors=not args.skip_safetensors,
        include_final=not args.skip_final,
        skip_existing_runs=args.skip_existing_runs,
        staging_dir=args.staging_dir,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
