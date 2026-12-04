#!/usr/bin/env python3
"""Evaluate pretrained and Stage 2 checkpoints on held-out test (or validation) splits."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _csv_labels(raw: str) -> set[str]:
    return {item.strip() for item in raw.split(",") if item.strip()}


def _mean_std(values: list[float]) -> tuple[float, float]:
    n = len(values)
    mean = math.fsum(values) / n
    if n < 2:
        return mean, 0.0
    var = math.fsum((v - mean) ** 2 for v in values) / (n - 1)
    return mean, math.sqrt(var)


def _fmt(val: float | None, digits: int = 4) -> str:
    return "—" if val is None else f"{val:.{digits}f}"


def _extract_row(spec: dict, payload: dict) -> dict:
    p = payload["primary"]
    d = payload["diagnostics"]
    probe = d.get("linear_probe", {})
    emb = d.get("embedding_distance_pgd", {})
    conv = d.get("convergence", {})
    raw_eval = probe.get("raw_val_diagnostics", {})
    clean_loss = float(p["clean_loss"])
    adv_loss = float(p["adversarial_loss"])
    return {
        "label": spec["label"],
        "condition": spec["condition"],
        "regime": spec["regime"],
        "seed": spec["seed"],
        "ckpt_type": spec["ckpt_type"],
        "clean_loss": clean_loss,
        "adv_loss": adv_loss,
        "adv_minus_clean": adv_loss - clean_loss,
        "fgsm_adv_loss": float(d["fgsm"]["adversarial_loss"]) if "fgsm" in d else None,
        "random_adv_loss": float(d["random"]["adversarial_loss"]) if "random" in d else None,
        "embedding_l2_shift": float(emb["mean_embedding_distance"]) if "mean_embedding_distance" in emb else None,
        "probe_clean_acc": probe.get("clean_val_accuracy"),
        "probe_native_acc": probe.get("native_transfer_val_accuracy"),
        "probe_direct_acc": probe.get("direct_attack_val_accuracy"),
        "val_effective_rank": raw_eval.get("covariance_entropy_effective_rank"),
        "convergence_adv_loss": float(conv["adversarial_loss"]) if "adversarial_loss" in conv else None,
        "deduplicated_from": payload.get("deduplicated_from"),
    }


def _build_stage2_specs(runs_root: Path, ckpt_root: Path, seeds: list[int]) -> list[dict]:
    specs: list[dict] = [
        {
            "label": "pretrained",
            "condition": "pretrained",
            "regime": "pretrained",
            "seed": None,
            "ckpt_type": "pretrained",
            "path": None,
            "summary_path": None,
        }
    ]
    regimes = [("lr1e5", ""), ("lr5e5", "-stress-lr5e5")]
    for seed in seeds:
        for regime_name, suffix in regimes:
            run_name = f"seed-{seed}{suffix}"
            for condition in ("clean-finetune", "adversarial-finetune"):
                summary_path = runs_root / condition / run_name / "summary.json"
                ckpt_dir = ckpt_root / condition / run_name
                for ckpt_type, fname in (("best", "best.pt"), ("final", "final.pt")):
                    specs.append(
                        {
                            "label": f"{condition}__{run_name}__{ckpt_type}",
                            "condition": condition,
                            "regime": regime_name,
                            "seed": seed,
                            "ckpt_type": ckpt_type,
                            "path": ckpt_dir / fname,
                            "summary_path": summary_path,
                        }
                    )
    return specs


def _parse_custom_specs(raw_items: list[str]) -> list[dict]:
    specs = []
    for item in raw_items:
        if "=" not in item:
            raise ValueError(f"Expected label=path for --checkpoint, got '{item}'.")
        label, path_str = item.split("=", 1)
        specs.append(
            {
                "label": label.strip(),
                "condition": "custom",
                "regime": "custom",
                "seed": None,
                "ckpt_type": "custom",
                "path": Path(path_str.strip()),
                "summary_path": None,
            }
        )
    return specs


def _write_reports(report_dir: Path, rows: list[dict]) -> dict[str, str]:
    report_dir.mkdir(parents=True, exist_ok=True)
    csv_path = report_dir / "test_summary.csv"
    md_path = report_dir / "test_summary.md"

    fieldnames = [
        "label",
        "condition",
        "regime",
        "seed",
        "ckpt_type",
        "clean_loss",
        "adv_loss",
        "adv_minus_clean",
        "fgsm_adv_loss",
        "random_adv_loss",
        "embedding_l2_shift",
        "probe_clean_acc",
        "probe_native_acc",
        "probe_direct_acc",
        "val_effective_rank",
        "convergence_adv_loss",
        "deduplicated_from",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    lines = [
        "# Held-Out Test Evaluation Summary",
        "",
        "## Per-Checkpoint Results",
        "",
        "| Label | Clean | PGD-20 Adv | Adv - Clean | FGSM | Embed L2 | Probe Clean | Probe Transfer | Probe Direct | PGD-50/EOT-8 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r['label']} | {_fmt(r['clean_loss'])} | {_fmt(r['adv_loss'])} | {r['adv_minus_clean']:+.4f} "
            f"| {_fmt(r['fgsm_adv_loss'])} | {_fmt(r['embedding_l2_shift'])} "
            f"| {_fmt(r['probe_clean_acc'], 3)} | {_fmt(r['probe_native_acc'], 3)} | {_fmt(r['probe_direct_acc'], 3)} "
            f"| {_fmt(r['convergence_adv_loss'])} |"
        )

    # Multi-seed mean ± std aggregation
    groups: dict[tuple[str, str, str], list[dict]] = {}
    paired_seeds: dict[tuple[str, str, int], dict[str, dict]] = {}
    for r in rows:
        groups.setdefault((r["condition"], r["regime"], r["ckpt_type"]), []).append(r)
        if r["seed"] is not None and r["ckpt_type"] in ("best", "final"):
            paired_seeds.setdefault((r["condition"], r["regime"], int(r["seed"])), {})[r["ckpt_type"]] = r

    lines.extend(
        [
            "",
            "## Multi-Seed Mean +/- Std",
            "",
            "| Condition | Regime | Ckpt | N | Clean | PGD-20 Adv | Adv - Clean | Probe Clean | Probe Transfer | Probe Direct |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for (cond, regime, ckpt_type), grp in groups.items():
        if cond == "pretrained" or len(grp) == 0:
            continue
        c_m, c_s = _mean_std([x["clean_loss"] for x in grp])
        a_m, a_s = _mean_std([x["adv_loss"] for x in grp])
        g_m, g_s = _mean_std([x["adv_minus_clean"] for x in grp])
        pc_vals = [x["probe_clean_acc"] for x in grp if x["probe_clean_acc"] is not None]
        pn_vals = [x["probe_native_acc"] for x in grp if x["probe_native_acc"] is not None]
        pd_vals = [x["probe_direct_acc"] for x in grp if x["probe_direct_acc"] is not None]
        pc_str = f"{_mean_std(pc_vals)[0]:.3f} +/- {_mean_std(pc_vals)[1]:.3f}" if pc_vals else "—"
        pn_str = f"{_mean_std(pn_vals)[0]:.3f} +/- {_mean_std(pn_vals)[1]:.3f}" if pn_vals else "—"
        pd_str = f"{_mean_std(pd_vals)[0]:.3f} +/- {_mean_std(pd_vals)[1]:.3f}" if pd_vals else "—"
        lines.append(
            f"| {cond} | {regime} | {ckpt_type} | {len(grp)} "
            f"| {c_m:.4f} +/- {c_s:.4f} | {a_m:.4f} +/- {a_s:.4f} | {g_m:+.4f} +/- {g_s:.4f} "
            f"| {pc_str} | {pn_str} | {pd_str} |"
        )

    gap_groups: dict[tuple[str, str], list[tuple[float, float]]] = {}
    for (cond, regime, _seed), pair in paired_seeds.items():
        if "best" in pair and "final" in pair:
            adv_gap = pair["final"]["adv_loss"] - pair["best"]["adv_loss"]
            clean_gap = pair["final"]["clean_loss"] - pair["best"]["clean_loss"]
            gap_groups.setdefault((cond, regime), []).append((clean_gap, adv_gap))

    if gap_groups:
        lines.extend(
            [
                "",
                "## Paired Final - Best Held-Out Gap",
                "",
                "| Condition | Regime | N | Final - Best Clean | Final - Best PGD-20 Adv |",
                "| --- | --- | ---: | ---: | ---: |",
            ]
        )
        for (cond, regime), deltas in gap_groups.items():
            cm, cs = _mean_std([d[0] for d in deltas])
            am, as_ = _mean_std([d[1] for d in deltas])
            lines.append(f"| {cond} | {regime} | {len(deltas)} | {cm:+.4f} +/- {cs:.4f} | {am:+.4f} +/- {as_:.4f} |")

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"csv": str(csv_path), "markdown": str(md_path)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/experiment_v1.yaml")
    parser.add_argument("--eval-panel", choices=("test", "confirmation_validation", "exploration_validation"), default="test")
    parser.add_argument("--allow-confirmation", action="store_true")
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--device", choices=("cuda", "mps", "cpu"), default="cuda")
    parser.add_argument("--precision", choices=("bfloat16", "float32"), default=None)
    parser.add_argument("--auto-stage2", action="store_true", help="Evaluate pretrained + Stage 2 best/final checkpoints across --seeds.")
    parser.add_argument("--seeds", type=str, default="11,22,33")
    parser.add_argument("--checkpoint", action="append", default=[], help="Custom label=path checkpoint entry (repeatable).")
    parser.add_argument("--convergence-labels", type=str, default="", help="Comma-separated labels for PGD-50/EOT-8 convergence audit.")
    parser.add_argument("--eps-sweep-labels", type=str, default="", help="Comma-separated labels for epsilon sweep [0,1,2,4,8].")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs/test_eval")
    parser.add_argument("--report-dir", type=Path, default=ROOT / "report/tables/test_eval")
    parser.add_argument("--runs-root", type=Path, default=ROOT / "runs")
    parser.add_argument("--checkpoints-root", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--max-clips", type=int, default=None)
    parser.add_argument("--tiny-smoke", action="store_true")
    args = parser.parse_args()

    if not args.tiny_smoke:
        if args.eval_panel == "confirmation_validation" and not args.allow_confirmation:
            raise ValueError("confirmation_validation requires explicit --allow-confirmation.")
        if args.eval_panel == "test" and not args.allow_test:
            raise ValueError("test panel requires explicit --allow-test.")

    import torch

    from models.diagnostics import state_digest
    from models.experiment import (
        InMemoryClipDataset,
        _atomic_write_json,
        build_tiny_vjepa,
        evaluate_checkpoint_on_split,
        load_finetuned_weights,
        precompute_clean_targets,
        resolve_autocast_dtype,
    )
    from models.runtime import require_device
    from models.training import TrainingMaskSampler
    from models.vjepa2 import build_vitl, load_checkpoint

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    precision = args.precision or cfg["training"]["precision"]
    require_device(args.device)
    if args.device == "cuda" and cfg["training"].get("tf32", True):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    upstream_dir = (ROOT / cfg["model"]["upstream_dir"]).resolve()
    if args.tiny_smoke:
        model, masks_for, train_ds, eval_ds = build_tiny_vjepa(upstream_dir, seed=0)
        eval_cfg = {
            "mask_seed": 20261020,
            "primary_attack": {"steps": 2, "restarts": 1, "attack_masks": 2, "scoring_masks": 2, "epsilon_255": 4, "step_size_255": 1},
            "final_diagnostics": {
                "convergence_attack": {"steps": 3, "restarts": 1, "attack_masks": 2, "scoring_masks": 2, "epsilon_255": 4, "step_size_255": 1},
                "fgsm": {"attack_masks": 2, "scoring_masks": 2, "epsilon_255": 4},
                "random": {"attack_masks": 2, "scoring_masks": 2, "epsilon_255": 4},
                "epsilon_sweep_255": [0, 1, 2, 4, 8],
                "embedding_distance_pgd": {"steps": 2, "restarts": 1, "epsilon_255": 4, "step_size_255": 1, "metric": "l2"},
                "linear_probe": {"ridge_lambda": 1.0, "direct_attack_steps": 2, "direct_attack_restarts": 1, "epsilon_255": 4, "step_size_255": 1},
            },
        }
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
        train_ds = InMemoryClipDataset.from_staged(ROOT, manifests_dir, prepared_dir, "train", max_clips=args.max_clips)
        eval_ds = InMemoryClipDataset.from_staged(
            ROOT,
            manifests_dir,
            prepared_dir,
            args.eval_panel,
            allow_confirmation=args.allow_confirmation,
            allow_test=args.allow_test,
            max_clips=args.max_clips,
        )
        eval_cfg = cfg["evaluation"]

    specs: list[dict] = []
    if args.auto_stage2:
        seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        specs.extend(_build_stage2_specs(args.runs_root, args.checkpoints_root, seeds))
    specs.extend(_parse_custom_specs(args.checkpoint))
    if not specs:
        if args.tiny_smoke:
            specs.append(
                {
                    "label": "pretrained",
                    "condition": "pretrained",
                    "regime": "pretrained",
                    "seed": None,
                    "ckpt_type": "pretrained",
                    "path": None,
                    "summary_path": None,
                }
            )
        else:
            raise ValueError("Specify --auto-stage2 and/or --checkpoint label=path.")

    autocast_dtype = resolve_autocast_dtype(precision, args.device)
    model.to(args.device)
    model.target_encoder.requires_grad_(False).eval()
    eval_targets = precompute_clean_targets(model, eval_ds, args.device, autocast_dtype=autocast_dtype)
    pretrained_enc = {k: v.detach().cpu().clone() for k, v in model.encoder.state_dict().items()}
    pretrained_pred = {k: v.detach().cpu().clone() for k, v in model.predictor.state_dict().items()}

    conv_labels = _csv_labels(args.convergence_labels)
    eps_labels = _csv_labels(args.eps_sweep_labels)
    out_dir = args.output_dir.resolve()
    per_ckpt_dir = out_dir / "per_checkpoint"
    per_ckpt_dir.mkdir(parents=True, exist_ok=True)
    base_seed = int(eval_cfg.get("mask_seed", 20261020))

    completed_by_label: dict[str, dict] = {}
    results_ordered: list[tuple[dict, dict]] = []

    for spec in specs:
        label = spec["label"]
        need_conv = label in conv_labels
        need_eps = label in eps_labels
        cache_file = per_ckpt_dir / f"{label}.json"

        if cache_file.is_file():
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            diag = cached.get("diagnostics", {})
            if (not need_conv or "convergence" in diag) and (not need_eps or "epsilon_sweep" in diag):
                print(f"[SKIP] {label} already evaluated ({cache_file.name})", flush=True)
                completed_by_label[label] = cached
                results_ordered.append((spec, cached))
                continue

        if spec["path"] is None:
            model.encoder.load_state_dict(pretrained_enc, strict=True)
            model.predictor.load_state_dict(pretrained_pred, strict=True)
            ckpt_meta = {"epoch": 0, "best_epoch": None}
        else:
            ckpt_path = Path(spec["path"])
            if not ckpt_path.is_file():
                raise FileNotFoundError(f"Missing checkpoint for {label}: {ckpt_path}")
            ckpt_meta = load_finetuned_weights(model, ckpt_path)

        enc_digest = state_digest(model.encoder)
        pred_digest = state_digest(model.predictor)

        # Deduplicate identical final vs best weights (e.g. when best_epoch == epochs_target).
        dedup_payload = None
        if spec["ckpt_type"] == "final" and spec["seed"] is not None:
            best_label = f"{spec['condition']}__seed-{spec['seed']}{'-stress-lr5e5' if spec['regime'] == 'lr5e5' else ''}__best"
            best_res = completed_by_label.get(best_label)
            if best_res is not None:
                best_diag = best_res.get("diagnostics", {})
                has_needed_diag = (not need_conv or "convergence" in best_diag) and (not need_eps or "epsilon_sweep" in best_diag)
                same_weights = (
                    best_res.get("encoder_sha256") == enc_digest
                    and best_res.get("predictor_sha256") == pred_digest
                )
                if same_weights and has_needed_diag:
                    dedup_payload = dict(best_res)
                    dedup_payload["label"] = label
                    dedup_payload["checkpoint_meta"] = ckpt_meta
                    dedup_payload["deduplicated_from"] = best_label

        if dedup_payload is not None:
            print(f"[DEDUP] {label} == {dedup_payload['deduplicated_from']} (identical weights)", flush=True)
            payload = dedup_payload
        else:
            print(f"[EVAL] {label} on {eval_ds.panel} ({len(eval_ds)} clips) [conv={need_conv}, eps={need_eps}]...", flush=True)
            payload = evaluate_checkpoint_on_split(
                model,
                train_ds,
                eval_ds,
                eval_targets,
                masks_for,
                eval_cfg,
                base_seed=base_seed,
                device=args.device,
                autocast_dtype=autocast_dtype,
                include_convergence=need_conv,
                include_eps_sweep=need_eps,
            )
            payload["label"] = label
            payload["predictor_sha256"] = pred_digest
            payload["checkpoint_meta"] = ckpt_meta

        _atomic_write_json(cache_file, payload)
        completed_by_label[label] = payload
        results_ordered.append((spec, payload))

    rows = [_extract_row(spec, payload) for spec, payload in results_ordered]
    reports = _write_reports(args.report_dir.resolve(), rows)
    summary_payload = {
        "eval_panel": eval_ds.panel,
        "clips": len(eval_ds),
        "precision": precision,
        "checkpoints_evaluated": len(rows),
        "rows": rows,
        "reports": reports,
    }
    _atomic_write_json(out_dir / "test_summary.json", summary_payload)
    print(f"Completed held-out evaluation ({len(rows)} checkpoints) -> {out_dir / 'test_summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
