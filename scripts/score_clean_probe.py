#!/usr/bin/env python3
"""Backfill clean linear-probe accuracy on held-out test across Stage 3 checkpoints.

Reads `runs/test_eval/per_checkpoint/*.json` (without modifying them), verifies each
loaded checkpoint's `encoder_sha256` matches the Stage 3 CUDA evaluation, fits the
fixed ridge probe on `train` (100 clips) and scores `test` (60 clips) with
`allow_test=True`, and writes results atomically to `runs/test_eval/clean_probe_mps.json`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.diagnostics import state_digest
from models.experiment import (
    InMemoryClipDataset,
    _atomic_write_json,
    _extract_in_memory_features,
    load_finetuned_weights,
)
from models.features import fit_ridge_probe, score_ridge_probe
from models.runtime import require_device
from models.vjepa2 import build_vitl, load_checkpoint
from scripts.evaluate_test import _build_stage2_specs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/experiment_v1.yaml")
    parser.add_argument("--device", choices=("mps", "cpu", "cuda"), default="mps")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seeds", type=str, default="11,22,33")
    parser.add_argument("--runs-root", type=Path, default=ROOT / "runs")
    parser.add_argument("--checkpoints-root", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--per-checkpoint-dir", type=Path, default=ROOT / "runs/test_eval/per_checkpoint")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/test_eval/clean_probe_mps.json")
    args = parser.parse_args()

    require_device(args.device)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    upstream_dir = (ROOT / cfg["model"]["upstream_dir"]).resolve()
    patch_embed = "linear" if args.device == "mps" else cfg["model"].get("patch_embedding", "conv3d")

    model = build_vitl(
        upstream_dir,
        activation_checkpointing=False,
        patch_embedding=patch_embed,
    )
    load_checkpoint(
        model,
        (ROOT / cfg["model"]["checkpoint"]).resolve(),
        expected_sha256=cfg["model"].get("checkpoint_sha256"),
    )
    model.to(args.device)
    model.eval()
    model.target_encoder.requires_grad_(False).eval()

    pretrained_enc = {k: v.detach().cpu().clone() for k, v in model.encoder.state_dict().items()}
    pretrained_pred = {k: v.detach().cpu().clone() for k, v in model.predictor.state_dict().items()}

    manifests_dir = (ROOT / cfg["data"]["manifests_dir"]).resolve()
    prepared_dir = (ROOT / cfg["data"]["prepared_dir"]).resolve()
    train_ds = InMemoryClipDataset.from_staged(ROOT, manifests_dir, prepared_dir, "train")
    test_ds = InMemoryClipDataset.from_staged(ROOT, manifests_dir, prepared_dir, "test", allow_test=True)

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    specs = _build_stage2_specs(args.runs_root, args.checkpoints_root, seeds)
    prov = {"scope": "clean_probe_backfill", "device": args.device, "patch_embedding": patch_embed, "dtype": "float32"}

    seen_by_encoder: dict[str, tuple[str, dict]] = {}
    checkpoints_out: dict[str, dict] = {}
    t_all = time.perf_counter()

    for idx, spec in enumerate(specs, start=1):
        label = spec["label"]
        ref_path = args.per_checkpoint_dir / f"{label}.json"
        if not ref_path.is_file():
            raise FileNotFoundError(f"Missing Stage 3 reference JSON: {ref_path}")
        ref_data = json.loads(ref_path.read_text(encoding="utf-8"))
        expected_enc_sha = ref_data["encoder_sha256"]

        if expected_enc_sha in seen_by_encoder:
            donor_label, donor_rec = seen_by_encoder[expected_enc_sha]
            rec = {**donor_rec, "label": label, "deduplicated_from": donor_label, "seconds": 0.0}
            checkpoints_out[label] = rec
            print(f"[{idx:02d}/{len(specs)}] [DEDUP] {label} == {donor_label} (acc={rec['clean_val_accuracy']:.4f})", flush=True)
            continue

        if spec["path"] is None:
            model.encoder.load_state_dict(pretrained_enc, strict=True)
            model.predictor.load_state_dict(pretrained_pred, strict=True)
        else:
            ckpt_path = Path(spec["path"])
            if not ckpt_path.is_file():
                raise FileNotFoundError(f"Missing checkpoint for {label}: {ckpt_path}")
            load_finetuned_weights(model, ckpt_path)

        actual_enc_sha = state_digest(model.encoder)
        if actual_enc_sha != expected_enc_sha:
            raise ValueError(
                f"Encoder SHA-256 mismatch for {label}: got {actual_enc_sha}, Stage 3 expected {expected_enc_sha}"
            )

        t0 = time.perf_counter()
        train_bundle = _extract_in_memory_features(
            model, train_ds, args.device, autocast_dtype=None, provenance=prov, batch_size=args.batch_size
        )
        test_bundle = _extract_in_memory_features(
            model, test_ds, args.device, autocast_dtype=None, provenance=prov, batch_size=args.batch_size
        )
        probe = fit_ridge_probe(train_bundle)
        scored = score_ridge_probe(probe, test_bundle, allow_test=True)
        elapsed = time.perf_counter() - t0

        labels_list = [int(r["class_id"]) for r in test_ds.rows]
        per_clip_correct = [int(p) == int(y) for p, y in zip(scored["predictions"], labels_list)]
        rec = {
            "label": label,
            "condition": spec["condition"],
            "regime": spec["regime"],
            "seed": spec["seed"],
            "ckpt_type": spec["ckpt_type"],
            "encoder_sha256": actual_enc_sha,
            "clean_val_accuracy": float(scored["accuracy"]),
            "balanced_accuracy": float(scored["balanced_accuracy_over_present_classes"]),
            "correct": int(scored["correct"]),
            "total": int(scored["examples"]),
            "per_clip_correct": per_clip_correct,
            "predictions": scored["predictions"],
            "video_ids": scored["video_ids"],
            "raw_val_diagnostics": scored["raw_feature_diagnostics"],
            "raw_train_diagnostics": probe["raw_training_diagnostics"],
            "deduplicated_from": None,
            "seconds": elapsed,
        }
        seen_by_encoder[actual_enc_sha] = (label, rec)
        checkpoints_out[label] = rec
        print(
            f"[{idx:02d}/{len(specs)}] {label}: clean_acc={rec['clean_val_accuracy']:.4f} "
            f"({rec['correct']}/{rec['total']}), eff_rank={rec['raw_val_diagnostics']['covariance_entropy_effective_rank']:.2f} "
            f"({elapsed:.1f}s)",
            flush=True,
        )

    payload = {
        "schema_version": 1,
        "panel": "test",
        "device": args.device,
        "patch_embedding": patch_embed,
        "dtype": "float32",
        "batch_size": args.batch_size,
        "total_seconds": time.perf_counter() - t_all,
        "checkpoints": checkpoints_out,
    }
    _atomic_write_json(args.output, payload)
    print(f"Saved clean probe backfill ({len(checkpoints_out)} checkpoints) -> {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
