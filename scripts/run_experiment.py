#!/usr/bin/env python3
"""Production CLI for V-JEPA 2 clean/adversarial fine-tuning, evaluation, and benchmarking."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _load_settings(cfg: dict, args):
    from models.experiment import ExperimentSettings

    tr = cfg["training"]
    atk = tr["training_attack"]
    micro = args.micro_batch_size if args.micro_batch_size is not None else int(tr["micro_batch_size"])
    if args.device in ("cpu", "mps") and args.micro_batch_size is None:
        micro = 1
    precision = args.precision or tr["precision"]
    epochs = args.epochs if args.epochs is not None else int(tr["epochs"])
    return ExperimentSettings(
        epochs=epochs,
        effective_batch_size=int(tr["effective_batch_size"]),
        micro_batch_size=micro,
        warmup_epochs=int(tr["warmup_epochs"]),
        decay_after_epochs=tuple(int(e) for e in tr["lr_decay_after_epochs"]),
        decay_factor=float(tr["lr_decay_factor"]),
        encoder_lr=float(tr["encoder_lr"]),
        predictor_lr=float(tr["predictor_lr"]),
        betas=(float(tr["betas"][0]), float(tr["betas"][1])),
        eps=float(tr["eps"]),
        weight_decay=float(tr["weight_decay"]),
        exclude_1d_and_bias_from_wd=bool(tr.get("exclude_1d_and_bias_from_wd", True)),
        precision=precision,
        attack_steps=int(atk["steps"]),
        attack_restarts=int(atk["restarts"]),
        attack_masks=int(atk["attack_masks"]),
        epsilon_255=float(atk["epsilon_255"]),
        step_size_255=float(atk["step_size_255"]),
    )


def _format_epoch(rec: dict, total_epochs: int) -> str:
    ep = rec["epoch"]
    parts = [f"Epoch {ep:02d}/{total_epochs:02d}"]
    if "train" in rec:
        tr = rec["train"]
        parts.append(f"train_loss={tr['mean_loss']:.4f} ({tr['seconds']:.1f}s)")
    if "val_routine" in rec:
        vr = rec["val_routine"]
        parts.append(f"val_r5={vr['clean_loss']:.4f}/{vr['adversarial_loss']:.4f}")
    if "val_primary" in rec:
        vp = rec["val_primary"]
        parts.append(f"val_p20={vp['clean_loss']:.4f}/{vp['adversarial_loss']:.4f}")
    return " | ".join(parts)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/experiment_v1.yaml")
    parser.add_argument("--condition", choices=("clean-finetune", "adversarial-finetune"), default="adversarial-finetune")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run-name", type=str, default=None, help="Run directory name (default: seed-<seed>).")
    parser.add_argument("--device", choices=("cuda", "mps", "cpu"), default="cuda")
    parser.add_argument("--precision", choices=("bfloat16", "float32"), default=None)
    parser.add_argument("--micro-batch-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-clips", type=int, default=None, help="Optional cap on loaded clips for quick smoke tests.")
    parser.add_argument("--val-panel", choices=("exploration_validation", "confirmation_validation", "test"), default="exploration_validation")
    parser.add_argument("--allow-confirmation", action="store_true")
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--benchmark-only", action="store_true")
    parser.add_argument("--gpu-hourly-usd", type=float, default=0.60)
    parser.add_argument("--run-final-diagnostics", action="store_true")
    parser.add_argument("--output-root", type=Path, default=ROOT, help="Base repo/output root for runs/ and checkpoints/.")
    parser.add_argument("--no-intermediate-anchors", action="store_true", help="Save only latest.pt, best.pt, and final.pt instead of intermediate epoch_XXX.pt files.")
    parser.add_argument("--tiny-smoke", action="store_true", help="Run on a tiny in-memory 2-layer V-JEPA model (for local verification).")
    args = parser.parse_args()

    import torch
    import yaml

    from models.experiment import (
        ExperimentRunner,
        InMemoryClipDataset,
        build_tiny_vjepa,
        run_benchmark,
    )
    from models.runtime import require_device
    from models.training import TrainingMaskSampler
    from models.vjepa2 import build_vitl, load_checkpoint

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    settings = _load_settings(cfg, args)
    require_device(args.device)
    if args.device == "cuda" and cfg["training"].get("tf32", True):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    upstream_dir = (ROOT / cfg["model"]["upstream_dir"]).resolve()
    if args.tiny_smoke:
        model, masks_for, train_ds, val_ds = build_tiny_vjepa(upstream_dir, seed=args.seed)
    else:
        model = build_vitl(
            upstream_dir,
            activation_checkpointing=bool(cfg["model"].get("activation_checkpointing", True)),
            patch_embedding=cfg["model"].get("patch_embedding", "conv3d"),
        )
        load_checkpoint(
            model,
            (ROOT / cfg["model"]["checkpoint"]).resolve(),
            expected_sha256=cfg["model"].get("checkpoint_sha256"),
        )
        masks_for = TrainingMaskSampler(upstream_dir)
        manifests_dir = (ROOT / cfg["data"]["manifests_dir"]).resolve()
        prepared_dir = (ROOT / cfg["data"]["prepared_dir"]).resolve()
        train_ds = InMemoryClipDataset.from_staged(
            ROOT, manifests_dir, prepared_dir, "train", max_clips=args.max_clips
        )
        val_ds = InMemoryClipDataset.from_staged(
            ROOT,
            manifests_dir,
            prepared_dir,
            args.val_panel,
            allow_confirmation=args.allow_confirmation,
            allow_test=args.allow_test,
            max_clips=args.max_clips,
        )

    if args.benchmark_only:
        bench = run_benchmark(
            model,
            train_ds,
            val_ds,
            masks_for,
            settings,
            cfg["evaluation"],
            device=args.device,
            gpu_hourly_usd=args.gpu_hourly_usd,
        )
        print(json.dumps(bench, indent=2))
        return 0

    run_name = args.run_name or f"seed-{args.seed}"
    out_root = args.output_root.resolve()
    run_dir = out_root / "runs" / args.condition / run_name
    ckpt_dir = out_root / "checkpoints" / args.condition / run_name

    print(
        f"Starting {args.condition} ({run_name}) on {args.device} [{settings.precision}] "
        f"| train={len(train_ds)} val={len(val_ds)} epochs={settings.epochs}",
        flush=True,
    )
    started = time.monotonic()
    runner = ExperimentRunner(
        model,
        train_ds,
        val_ds,
        masks_for,
        settings,
        cfg["evaluation"],
        condition=args.condition,
        seed=args.seed,
        run_dir=run_dir,
        checkpoint_dir=ckpt_dir,
        device=args.device,
        resume=args.resume,
        save_intermediate_anchors=not args.no_intermediate_anchors,
    )
    summary = runner.run(
        run_final_diag=args.run_final_diagnostics,
        on_epoch=lambda rec: print(_format_epoch(rec, settings.epochs), flush=True),
    )
    elapsed = time.monotonic() - started
    print(f"Completed in {elapsed:.1f}s -> {run_dir / 'summary.json'}", flush=True)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
