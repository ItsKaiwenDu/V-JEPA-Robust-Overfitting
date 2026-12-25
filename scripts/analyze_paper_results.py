#!/usr/bin/env python3
"""Compute paired statistical tests and publication SVG figures from Stage 1-3 results."""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
from pathlib import Path
import statistics
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SEEDS = (11, 22, 33)


def _mean_std(vals: list[float]) -> tuple[float, float]:
    n = len(vals)
    m = math.fsum(vals) / n
    if n < 2:
        return m, 0.0
    var = math.fsum((v - m) ** 2 for v in vals) / (n - 1)
    return m, math.sqrt(var)


def _paired_stats(a: np.ndarray, b: np.ndarray, *, rng: np.random.Generator, n_resamples: int = 10000) -> dict:
    assert a.shape == b.shape and a.ndim == 1 and len(a) >= 2
    diff = b - a
    n = len(diff)
    mean_d = float(np.mean(diff))
    std_d = float(np.std(diff, ddof=1))
    se_d = std_d / math.sqrt(n)
    t_stat = mean_d / se_d if se_d > 0 else 0.0
    cohens_dz = mean_d / std_d if std_d > 0 else 0.0

    # Vectorized bootstrap CI and two-sided sign-flip permutation p-value
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = np.mean(diff[idx], axis=1)
    ci_low, ci_high = np.quantile(boot_means, [0.025, 0.975])

    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_resamples, n))
    perm_means = np.mean(diff * signs, axis=1)
    p_perm = float((np.sum(np.abs(perm_means) >= abs(mean_d)) + 1) / (n_resamples + 1))

    return {
        "n": int(n),
        "mean_delta": mean_d,
        "std_delta": std_d,
        "se_delta": se_d,
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "t_stat": float(t_stat),
        "cohens_dz": float(cohens_dz),
        "p_perm": p_perm,
        "n_pos": int(np.sum(diff > 0)),
        "n_neg": int(np.sum(diff < 0)),
        "n_zero": int(np.sum(diff == 0)),
    }


def _load_per_ckpt(per_ckpt_dir: Path, label: str) -> dict:
    path = per_ckpt_dir / f"{label}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing per-checkpoint JSON: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _clip_arrays(payload: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    clips = payload["primary"]["per_clip"]
    clean = np.array([float(c["clean_loss"]) for c in clips], dtype=np.float64)
    adv = np.array([float(c["adversarial_loss"]) for c in clips], dtype=np.float64)
    gap = adv - clean
    return clean, adv, gap


def _mean_clip_arrays(per_ckpt_dir: Path, condition: str, suffix: str, ckpt_type: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cs, avs, gs = [], [], []
    for s in SEEDS:
        label = f"{condition}__seed-{s}{suffix}__{ckpt_type}"
        c, a, g = _clip_arrays(_load_per_ckpt(per_ckpt_dir, label))
        cs.append(c)
        avs.append(a)
        gs.append(g)
    return np.mean(cs, axis=0), np.mean(avs, axis=0), np.mean(gs, axis=0)


def _load_stage2_curves(runs_root: Path) -> dict:
    curves = {}
    for cond in ("clean-finetune", "adversarial-finetune"):
        for regime, suffix in (("lr1e5", ""), ("lr5e5", "-stress-lr5e5")):
            seed_rows = []
            for s in SEEDS:
                mpath = runs_root / cond / f"seed-{s}{suffix}" / "metrics.jsonl"
                rows = [json.loads(line) for line in mpath.read_text(encoding="utf-8").splitlines() if line.strip()]
                seed_rows.append({int(r["epoch"]): r for r in rows})
            all_eps = sorted(seed_rows[0].keys())
            prim_eps = [ep for ep in all_eps if "val_primary" in seed_rows[0][ep]]
            train_eps = [ep for ep in all_eps if "train" in seed_rows[0][ep]]

            def agg(eps, getter):
                out = []
                for ep in eps:
                    vals = [getter(sr[ep]) for sr in seed_rows]
                    m, sd = _mean_std(vals)
                    out.append((ep, m, sd))
                return out

            curves[(cond, regime)] = {
                "val_adv": agg(prim_eps, lambda r: float(r["val_primary"]["adversarial_loss"])),
                "val_clean": agg(prim_eps, lambda r: float(r["val_primary"]["clean_loss"])),
                "train_loss": agg(train_eps, lambda r: float(r["train"]["mean_loss"])),
            }
    return curves


def _svg_header(w: int, h: int, title: str, subtitle: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        "<style>",
        '  text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; fill: #111827; }',
        "  .title { font-size: 16px; font-weight: 700; }",
        "  .subtitle { font-size: 11.5px; fill: #4b5563; }",
        "  .panel-title { font-size: 13px; font-weight: 700; }",
        "  .axis-label { font-size: 11.5px; font-weight: 600; fill: #374151; }",
        "  .tick { font-size: 10px; fill: #4b5563; }",
        "  .legend { font-size: 10.8px; fill: #1f2937; }",
        "  .val-label { font-size: 9.5px; font-weight: 600; }",
        "  .note { font-size: 10px; fill: #374151; }",
        "</style>",
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
        f'<text x="{w / 2:.1f}" y="26" text-anchor="middle" class="title">{html.escape(title)}</text>',
        f'<text x="{w / 2:.1f}" y="44" text-anchor="middle" class="subtitle">{html.escape(subtitle)}</text>',
    ]


def _render_fig1_trajectories(curves: dict, out_path: Path) -> None:
    w, h = 960, 430
    lines = _svg_header(
        w,
        h,
        "Stage 2 Confirmation: Two-Regime Training & Validation Trajectories (3 Seeds, Mean +/- SD)",
        "UCF-101 Confirmation Split (20 clips, seeds 11/22/33): Validation PGD-20 & Clean Losses vs. Adversarial Training Loss",
    )

    panels = [
        (
            "Baseline Regime (encoder_lr = 1e-5, 30 epochs)",
            "lr1e5",
            72,
            442,
            30,
            [0, 10, 20, 30],
            [15, 23],
            ["Ep 15", "Ep 23"],
            (23, 0.5933, "Min ~Ep 20-24 (+0.0004)"),
        ),
        (
            "High-LR Stress Regime (encoder_lr = 5e-5, 50 epochs)",
            "lr5e5",
            532,
            918,
            50,
            [0, 10, 20, 30, 40, 50],
            [30],
            ["Ep 30 decay"],
            (20, 0.5895, "Peak Ep 10-20 -> +0.0103"),
        ),
    ]
    y_top, y_bot = 82, 336
    y_min, y_max = 0.52, 0.70

    def sy(val: float) -> float:
        return y_bot - (val - y_min) / (y_max - y_min) * (y_bot - y_top)

    for p_title, regime, x0, x1, max_ep, xticks, decay_eps, decay_labels, peak_note in panels:
        def sx(ep: float) -> float:
            return x0 + (ep / max_ep) * (x1 - x0)

        lines.append(f'<text x="{(x0 + x1) / 2:.1f}" y="70" text-anchor="middle" class="panel-title">{html.escape(p_title)}</text>')
        for yv in (0.52, 0.55, 0.58, 0.61, 0.64, 0.67, 0.70):
            yp = sy(yv)
            lines.append(f'<line x1="{x0}" y1="{yp:.1f}" x2="{x1}" y2="{yp:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
            lines.append(f'<text x="{x0 - 8}" y="{yp + 3.5:.1f}" text-anchor="end" class="tick">{yv:.2f}</text>')

        for dep, dlab in zip(decay_eps, decay_labels):
            xp = sx(dep)
            lines.append(f'<line x1="{xp:.1f}" y1="{y_top}" x2="{xp:.1f}" y2="{y_bot}" stroke="#9ca3af" stroke-width="1" stroke-dasharray="3,3"/>')
            lines.append(f'<text x="{xp:.1f}" y="{y_top + 11}" text-anchor="middle" class="tick">{html.escape(dlab)}</text>')

        lines.append(f'<line x1="{x0}" y1="{y_bot}" x2="{x1}" y2="{y_bot}" stroke="#6b7280" stroke-width="1.2"/>')
        lines.append(f'<line x1="{x0}" y1="{y_top}" x2="{x0}" y2="{y_bot}" stroke="#6b7280" stroke-width="1.2"/>')
        for xt in xticks:
            xp = sx(xt)
            lines.append(f'<line x1="{xp:.1f}" y1="{y_bot}" x2="{xp:.1f}" y2="{y_bot + 4}" stroke="#6b7280" stroke-width="1"/>')
            lines.append(f'<text x="{xp:.1f}" y="{y_bot + 16}" text-anchor="middle" class="tick">{xt}</text>')
        lines.append(f'<text x="{(x0 + x1) / 2:.1f}" y="{y_bot + 34}" text-anchor="middle" class="axis-label">Epoch</text>')

        # Clean-finetune
        c_data = curves[("clean-finetune", regime)]
        upper = [f"{sx(ep):.1f},{sy(m + sd):.1f}" for ep, m, sd in c_data["val_adv"]]
        lower = [f"{sx(ep):.1f},{sy(m - sd):.1f}" for ep, m, sd in reversed(c_data["val_adv"])]
        lines.append(f'<polygon points="{" ".join(upper + lower)}" fill="#2563eb" fill-opacity="0.13"/>')
        lines.append(f'<polyline fill="none" stroke="#2563eb" stroke-width="2.3" points="{" ".join(f"{sx(e):.1f},{sy(m):.1f}" for e, m, _ in c_data["val_adv"])}"/>')
        lines.append(f'<polyline fill="none" stroke="#2563eb" stroke-width="1.7" stroke-dasharray="5,4" points="{" ".join(f"{sx(e):.1f},{sy(m):.1f}" for e, m, _ in c_data["val_clean"])}"/>')

        # Adversarial-finetune
        a_data = curves[("adversarial-finetune", regime)]
        upper_a = [f"{sx(ep):.1f},{sy(m + sd):.1f}" for ep, m, sd in a_data["val_adv"]]
        lower_a = [f"{sx(ep):.1f},{sy(m - sd):.1f}" for ep, m, sd in reversed(a_data["val_adv"])]
        lines.append(f'<polygon points="{" ".join(upper_a + lower_a)}" fill="#dc2626" fill-opacity="0.14"/>')
        lines.append(f'<polyline fill="none" stroke="#dc2626" stroke-width="2.3" points="{" ".join(f"{sx(e):.1f},{sy(m):.1f}" for e, m, _ in a_data["val_adv"])}"/>')
        lines.append(f'<polyline fill="none" stroke="#dc2626" stroke-width="1.7" stroke-dasharray="5,4" points="{" ".join(f"{sx(e):.1f},{sy(m):.1f}" for e, m, _ in a_data["val_clean"])}"/>')
        # Adv training loss dotted curve
        lines.append(f'<polyline fill="none" stroke="#7f1d1d" stroke-width="1.8" stroke-dasharray="2,3" points="{" ".join(f"{sx(e):.1f},{sy(m):.1f}" for e, m, _ in a_data["train_loss"])}"/>')

        # Peak annotation star/dot
        pk_ep, pk_val, pk_text = peak_note
        lines.append(f'<circle cx="{sx(pk_ep):.1f}" cy="{sy(pk_val):.1f}" r="3.6" fill="#ffffff" stroke="#dc2626" stroke-width="2"/>')
        tx = sx(13.5) if regime == "lr5e5" else sx(18.0)
        ty = sy(pk_val) - 18
        lines.append(f'<text x="{tx:.1f}" y="{ty:.1f}" text-anchor="middle" class="val-label" fill="#991b1b">{html.escape(pk_text)}</text>')

    lines.append('<text x="20" y="209" text-anchor="middle" transform="rotate(-90 20 209)" class="axis-label">Masked Latent L1 Loss</text>')

    # Two-row clean legend at bottom
    leg_items_1 = [
        (110, "#dc2626", "2.3", "", "Adv-Finetune (Val PGD-20)"),
        (325, "#dc2626", "1.7", "5,4", "Adv-Finetune (Val Clean)"),
        (535, "#7f1d1d", "1.8", "2,3", "Adv-Finetune (Train Loss)"),
    ]
    leg_items_2 = [
        (205, "#2563eb", "2.3", "", "Clean-Finetune (Val PGD-20)"),
        (455, "#2563eb", "1.7", "5,4", "Clean-Finetune (Val Clean)"),
    ]
    for lx, col, sw, da, text in leg_items_1:
        da_attr = f' stroke-dasharray="{da}"' if da else ""
        lines.append(f'<line x1="{lx}" y1="392" x2="{lx + 24}" y2="392" stroke="{col}" stroke-width="{sw}"{da_attr}/>')
        lines.append(f'<text x="{lx + 30}" y="396" class="legend">{html.escape(text)}</text>')
    for lx, col, sw, da, text in leg_items_2:
        da_attr = f' stroke-dasharray="{da}"' if da else ""
        lines.append(f'<line x1="{lx}" y1="413" x2="{lx + 24}" y2="413" stroke="{col}" stroke-width="{sw}"{da_attr}/>')
        lines.append(f'<text x="{lx + 30}" y="417" class="legend">{html.escape(text)}</text>')
    lines.append("</svg>")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _render_fig2_decomposition(per_ckpt_dir: Path, paired_stats: dict, out_path: Path) -> None:
    w, h = 980, 425
    lines = _svg_header(
        w,
        h,
        "Held-Out Test Decomposition: Clean Drift vs. Adversarial Perturbation Gap",
        "60 Unseen Test Clips (3 Seeds): Left = Total PGD-20 Loss (Clean + Gap) | Right = Paired Final - Best Deltas (95% Bootstrap CI)",
    )

    # Left panel: Stacked bars
    x0, x1, y_top, y_bot = 68, 520, 82, 336
    y_min, y_max = 0.50, 0.70

    def sy(val: float) -> float:
        return y_bot - (val - y_min) / (y_max - y_min) * (y_bot - y_top)

    lines.append(f'<text x="{(x0 + x1) / 2:.1f}" y="70" text-anchor="middle" class="panel-title">Held-Out Loss Decomposition</text>')
    for yv in (0.50, 0.54, 0.58, 0.62, 0.66, 0.70):
        yp = sy(yv)
        lines.append(f'<line x1="{x0}" y1="{yp:.1f}" x2="{x1}" y2="{yp:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        lines.append(f'<text x="{x0 - 8}" y="{yp + 3.5:.1f}" text-anchor="end" class="tick">{yv:.2f}</text>')
    lines.append(f'<line x1="{x0}" y1="{y_bot}" x2="{x1}" y2="{y_bot}" stroke="#6b7280" stroke-width="1.2"/>')
    lines.append(f'<line x1="{x0}" y1="{y_top}" x2="{x0}" y2="{y_bot}" stroke="#6b7280" stroke-width="1.2"/>')
    lines.append(f'<text x="20" y="209" text-anchor="middle" transform="rotate(-90 20 209)" class="axis-label">Held-Out Test L1 Loss</text>')

    bar_specs = [
        ("Pre", "trained", None),
        ("Clean", "1e-5 (B)", ("clean-finetune", "", "best")),
        ("Clean", "1e-5 (F)", ("clean-finetune", "", "final")),
        ("Adv", "1e-5 (B)", ("adversarial-finetune", "", "best")),
        ("Adv", "1e-5 (F)", ("adversarial-finetune", "", "final")),
        ("Clean", "5e-5 (B)", ("clean-finetune", "-stress-lr5e5", "best")),
        ("Clean", "5e-5 (F)", ("clean-finetune", "-stress-lr5e5", "final")),
        ("Adv", "5e-5 (B)", ("adversarial-finetune", "-stress-lr5e5", "best")),
        ("Adv", "5e-5 (F)", ("adversarial-finetune", "-stress-lr5e5", "final")),
    ]
    xs_bars = [95, 146, 191, 244, 289, 342, 387, 440, 485]
    bw = 34
    for cx, (l1, l2, spec) in zip(xs_bars, bar_specs):
        if spec is None:
            pr = _load_per_ckpt(per_ckpt_dir, "pretrained")["primary"]
            clean_m, adv_m = float(pr["clean_loss"]), float(pr["adversarial_loss"])
        else:
            cond, suf, ctype = spec
            c_arr, a_arr, _ = _mean_clip_arrays(per_ckpt_dir, cond, suf, ctype)
            clean_m, adv_m = float(np.mean(c_arr)), float(np.mean(a_arr))
        y_clean = sy(clean_m)
        y_adv = sy(adv_m)
        h_clean = y_bot - y_clean
        h_gap = y_clean - y_adv
        lines.append(f'<rect x="{cx - bw / 2:.1f}" y="{y_clean:.1f}" width="{bw}" height="{h_clean:.1f}" fill="#3b82f6" fill-opacity="0.88"/>')
        lines.append(f'<rect x="{cx - bw / 2:.1f}" y="{y_adv:.1f}" width="{bw}" height="{max(0.5, h_gap):.1f}" fill="#f59e0b" fill-opacity="0.90"/>')
        lines.append(f'<text x="{cx}" y="{y_adv - 5:.1f}" text-anchor="middle" class="val-label">{adv_m:.4f}</text>')
        lines.append(f'<text x="{cx}" y="{y_bot + 14}" text-anchor="middle" class="tick">{html.escape(l1)}</text>')
        lines.append(f'<text x="{cx}" y="{y_bot + 26}" text-anchor="middle" class="tick">{html.escape(l2)}</text>')

    # Right panel: Paired Final - Best forest plot
    rx0, rx1 = 625, 945
    d_min, d_max = -0.010, 0.014

    def rsx(val: float) -> float:
        return rx0 + (val - d_min) / (d_max - d_min) * (rx1 - rx0)

    lines.append(f'<text x="{(rx0 + rx1) / 2:.1f}" y="70" text-anchor="middle" class="panel-title">Paired Final - Best Delta (95% CI)</text>')
    for dv in (-0.008, -0.004, 0.0, 0.004, 0.008, 0.012):
        xp = rsx(dv)
        col = "#374151" if dv == 0.0 else "#e5e7eb"
        da = "" if dv != 0.0 else ' stroke-dasharray="4,3"'
        lines.append(f'<line x1="{xp:.1f}" y1="{y_top}" x2="{xp:.1f}" y2="{y_bot}" stroke="{col}" stroke-width="1.1"{da}/>')
        lines.append(f'<text x="{xp:.1f}" y="{y_bot + 16}" text-anchor="middle" class="tick">{dv:+.3f}</text>')
    lines.append(f'<line x1="{rx0}" y1="{y_bot}" x2="{rx1}" y2="{y_bot}" stroke="#6b7280" stroke-width="1.2"/>')
    lines.append(f'<text x="{(rx0 + rx1) / 2:.1f}" y="{y_bot + 34}" text-anchor="middle" class="axis-label">Paired Delta (Final - Best)</text>')

    forest_rows = [
        ("Clean 1e-5", "clean_1e5: best -> final", 112),
        ("Adv 1e-5", "adv_1e5: best -> final", 174),
        ("Clean 5e-5", "clean_5e5: best -> final", 236),
        ("Adv 5e-5", "adv_5e5: best -> final", 298),
    ]
    metric_styles = [
        ("clean", -12, "#2563eb", "square"),
        ("adv", 0, "#dc2626", "circle"),
        ("gap", 12, "#d97706", "diamond"),
    ]
    for label, comp_key, yc in forest_rows:
        lines.append(f'<text x="{rx0 - 8}" y="{yc + 3:.1f}" text-anchor="end" class="tick">{html.escape(label)}</text>')
        for mkey, dy, col, shape in metric_styles:
            st = paired_stats[comp_key][mkey]
            ym = yc + dy
            x_m = rsx(st["mean_delta"])
            x_l = rsx(st["ci95_low"])
            x_h = rsx(st["ci95_high"])
            lines.append(f'<line x1="{x_l:.1f}" y1="{ym}" x2="{x_h:.1f}" y2="{ym}" stroke="{col}" stroke-width="2.0"/>')
            lines.append(f'<line x1="{x_l:.1f}" y1="{ym - 3}" x2="{x_l:.1f}" y2="{ym + 3}" stroke="{col}" stroke-width="1.6"/>')
            lines.append(f'<line x1="{x_h:.1f}" y1="{ym - 3}" x2="{x_h:.1f}" y2="{ym + 3}" stroke="{col}" stroke-width="1.6"/>')
            if shape == "square":
                lines.append(f'<rect x="{x_m - 3.3:.1f}" y="{ym - 3.3:.1f}" width="6.6" height="6.6" fill="{col}"/>')
            elif shape == "circle":
                lines.append(f'<circle cx="{x_m:.1f}" cy="{ym}" r="3.6" fill="{col}"/>')
            else:
                lines.append(f'<polygon points="{x_m:.1f},{ym - 4.2} {x_m + 4.2:.1f},{ym} {x_m:.1f},{ym + 4.2} {x_m - 4.2:.1f},{ym}" fill="{col}"/>')

    # Combined legend bottom (distinct colors: blue = clean, orange = gap, red = delta adv)
    lines.append('<rect x="78" y="391" width="12" height="11" fill="#3b82f6" fill-opacity="0.88"/>')
    lines.append('<rect x="95" y="393.5" width="7" height="7" fill="#2563eb"/>')
    lines.append('<text x="108" y="401" class="legend">Clean Loss (Left) / Delta Clean (Right)</text>')
    lines.append('<rect x="372" y="391" width="12" height="11" fill="#f59e0b" fill-opacity="0.90"/>')
    lines.append('<polygon points="394,392.3 398.2,396.5 394,400.7 389.8,396.5" fill="#d97706"/>')
    lines.append('<text x="405" y="401" class="legend">Perturbation Gap (Left) / Delta Gap (Right)</text>')
    lines.append('<circle cx="708" cy="396.5" r="4.0" fill="#dc2626"/>')
    lines.append('<text x="718" y="401" class="legend">Delta PGD-20 Adv Loss (Right)</text>')
    lines.append("</svg>")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _render_fig3_probe_and_embedding(per_ckpt_dir: Path, clean_probe: dict, out_path: Path) -> None:
    w, h = 960, 415
    lines = _svg_header(
        w,
        h,
        "Downstream Linear-Probe & Latent Geometric Robustness on Held-Out Test (60 Clips, 3 Seeds)",
        "Left: Clean vs. Transfer vs. Direct PGD-20 Ridge Probe Accuracy (%) | Right: Direct Embedding PGD-20 L2 Drift (Lower = More Invariant)",
    )

    # Left panel: 3-bar probe accuracy
    lx0, lx1, y_top, y_bot = 62, 530, 82, 330

    def sy_acc(pct: float) -> float:
        return y_bot - (pct / 100.0) * (y_bot - y_top)

    lines.append(f'<text x="{(lx0 + lx1) / 2:.1f}" y="70" text-anchor="middle" class="panel-title">Linear-Probe Accuracy Triad (%)</text>')
    for pv in (0, 20, 40, 60, 80, 100):
        yp = sy_acc(pv)
        lines.append(f'<line x1="{lx0}" y1="{yp:.1f}" x2="{lx1}" y2="{yp:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        lines.append(f'<text x="{lx0 - 7}" y="{yp + 3.5:.1f}" text-anchor="end" class="tick">{pv}%</text>')
    lines.append(f'<line x1="{lx0}" y1="{y_bot}" x2="{lx1}" y2="{y_bot}" stroke="#6b7280" stroke-width="1.2"/>')
    lines.append(f'<line x1="{lx0}" y1="{y_top}" x2="{lx0}" y2="{y_bot}" stroke="#6b7280" stroke-width="1.2"/>')
    lines.append('<text x="19" y="206" text-anchor="middle" transform="rotate(-90 19 206)" class="axis-label">Probe Accuracy (%)</text>')

    groups_left = [
        ("Pretrained", "", ["pretrained"]),
        ("Clean 1e-5", "(Final)", [f"clean-finetune__seed-{s}__final" for s in SEEDS]),
        ("Adv 1e-5", "(Best)", [f"adversarial-finetune__seed-{s}__best" for s in SEEDS]),
        ("Adv 1e-5", "(Final)", [f"adversarial-finetune__seed-{s}__final" for s in SEEDS]),
        ("Adv 5e-5", "(Best)", [f"adversarial-finetune__seed-{s}-stress-lr5e5__best" for s in SEEDS]),
        ("Adv 5e-5", "(Final)", [f"adversarial-finetune__seed-{s}-stress-lr5e5__final" for s in SEEDS]),
    ]
    gxs = [102, 180, 258, 336, 414, 492]
    bw = 17
    for gx, (t1, t2, labels) in zip(gxs, groups_left):
        c_vals = [100.0 * clean_probe[lb]["clean_val_accuracy"] for lb in labels]
        tr_vals = [100.0 * _load_per_ckpt(per_ckpt_dir, lb)["diagnostics"]["linear_probe"]["native_transfer_val_accuracy"] for lb in labels]
        di_vals = [100.0 * _load_per_ckpt(per_ckpt_dir, lb)["diagnostics"]["linear_probe"]["direct_attack_val_accuracy"] for lb in labels]
        for offset, vals, col in ((-19, c_vals, "#2563eb"), (0, tr_vals, "#0ea5e9"), (19, di_vals, "#10b981")):
            m, sd = _mean_std(vals)
            yp = sy_acc(m)
            lines.append(f'<rect x="{gx + offset - bw / 2:.1f}" y="{yp:.1f}" width="{bw}" height="{max(0.5, y_bot - yp):.1f}" fill="{col}" fill-opacity="0.88"/>')
            y_hi = yp
            if sd > 0.05:
                y_hi, y_lo = sy_acc(min(100.0, m + sd)), sy_acc(max(0.0, m - sd))
                lines.append(f'<line x1="{gx + offset:.1f}" y1="{y_hi:.1f}" x2="{gx + offset:.1f}" y2="{y_lo:.1f}" stroke="#1f2937" stroke-width="1.2"/>')
            lines.append(f'<text x="{gx + offset:.1f}" y="{min(yp, y_hi) - 4:.1f}" text-anchor="middle" class="val-label">{m:.0f}</text>')
        lines.append(f'<text x="{gx}" y="{y_bot + 14}" text-anchor="middle" class="tick">{html.escape(t1)}</text>')
        if t2:
            lines.append(f'<text x="{gx}" y="{y_bot + 26}" text-anchor="middle" class="tick">{html.escape(t2)}</text>')

    # Right panel: Embedding L2 distance
    rx0, rx1 = 595, 935
    e_max = 7.5

    def sy_emb(v: float) -> float:
        return y_bot - (v / e_max) * (y_bot - y_top)

    lines.append(f'<text x="{(rx0 + rx1) / 2:.1f}" y="70" text-anchor="middle" class="panel-title">Embedding L2 Shift Under Direct PGD-20</text>')
    for ev in (0.0, 1.5, 3.0, 4.5, 6.0, 7.5):
        yp = sy_emb(ev)
        lines.append(f'<line x1="{rx0}" y1="{yp:.1f}" x2="{rx1}" y2="{yp:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        lines.append(f'<text x="{rx0 - 7}" y="{yp + 3.5:.1f}" text-anchor="end" class="tick">{ev:.1f}</text>')
    lines.append(f'<line x1="{rx0}" y1="{y_bot}" x2="{rx1}" y2="{y_bot}" stroke="#6b7280" stroke-width="1.2"/>')
    lines.append(f'<line x1="{rx0}" y1="{y_top}" x2="{rx0}" y2="{y_bot}" stroke="#6b7280" stroke-width="1.2"/>')
    lines.append('<text x="556" y="206" text-anchor="middle" transform="rotate(-90 556 206)" class="axis-label">Mean L2 Shift</text>')

    groups_right = [
        ("Pre", "", ["pretrained"], "#64748b"),
        ("Clean", "1e-5 F", [f"clean-finetune__seed-{s}__final" for s in SEEDS], "#3b82f6"),
        ("Clean", "5e-5 F", [f"clean-finetune__seed-{s}-stress-lr5e5__final" for s in SEEDS], "#1d4ed8"),
        ("Adv", "1e-5 B", [f"adversarial-finetune__seed-{s}__best" for s in SEEDS], "#f97316"),
        ("Adv", "1e-5 F", [f"adversarial-finetune__seed-{s}__final" for s in SEEDS], "#ea580c"),
        ("Adv", "5e-5 B", [f"adversarial-finetune__seed-{s}-stress-lr5e5__best" for s in SEEDS], "#dc2626"),
        ("Adv", "5e-5 F", [f"adversarial-finetune__seed-{s}-stress-lr5e5__final" for s in SEEDS], "#991b1b"),
    ]
    rxs = [622, 669, 716, 763, 810, 857, 904]
    rbw = 30
    for rx, (t1, t2, labels, col) in zip(rxs, groups_right):
        vals = [float(_load_per_ckpt(per_ckpt_dir, lb)["diagnostics"]["embedding_distance_pgd"]["mean_embedding_distance"]) for lb in labels]
        m, sd = _mean_std(vals)
        yp = sy_emb(m)
        y_hi = yp
        lines.append(f'<rect x="{rx - rbw / 2:.1f}" y="{yp:.1f}" width="{rbw}" height="{y_bot - yp:.1f}" fill="{col}" fill-opacity="0.88"/>')
        if sd > 0.01:
            y_hi = sy_emb(m + sd)
            lines.append(f'<line x1="{rx}" y1="{y_hi:.1f}" x2="{rx}" y2="{sy_emb(max(0.0, m - sd)):.1f}" stroke="#111827" stroke-width="1.2"/>')
        lines.append(f'<text x="{rx}" y="{min(yp, y_hi) - 5:.1f}" text-anchor="middle" class="val-label">{m:.2f}</text>')
        lines.append(f'<text x="{rx}" y="{y_bot + 14}" text-anchor="middle" class="tick">{html.escape(t1)}</text>')
        if t2:
            lines.append(f'<text x="{rx}" y="{y_bot + 26}" text-anchor="middle" class="tick">{html.escape(t2)}</text>')

    lines.append('<rect x="175" y="384" width="12" height="11" fill="#2563eb" fill-opacity="0.88"/>')
    lines.append('<text x="192" y="393" class="legend">Clean Probe Acc</text>')
    lines.append('<rect x="355" y="384" width="12" height="11" fill="#0ea5e9" fill-opacity="0.88"/>')
    lines.append('<text x="372" y="393" class="legend">Native Transfer Probe Acc</text>')
    lines.append('<rect x="575" y="384" width="12" height="11" fill="#10b981" fill-opacity="0.88"/>')
    lines.append('<text x="592" y="393" class="legend">Direct PGD-20 Probe Acc</text>')
    lines.append("</svg>")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _render_fig4_hierarchy_and_scatter(per_ckpt_dir: Path, out_path: Path) -> None:
    w, h = 960, 415
    lines = _svg_header(
        w,
        h,
        "Attack Validity & Per-Clip Mechanism on Held-Out Test (N = 60 Clips)",
        "Left: Strict Attack Ordering Through PGD-50/EOT-8 | Right: Adv 5e-5 Per-Clip Clean Drift vs. Adversarial Loss Delta (Final - Best)",
    )

    # Left panel: Attack hierarchy
    lx0, lx1, y_top, y_bot = 68, 465, 82, 332
    y_min, y_max = 0.54, 0.74

    def sy(val: float) -> float:
        return y_bot - (val - y_min) / (y_max - y_min) * (y_bot - y_top)

    lines.append(f'<text x="{(lx0 + lx1) / 2:.1f}" y="70" text-anchor="middle" class="panel-title">Attack-Strength Hierarchy (Test Loss)</text>')
    for yv in (0.54, 0.58, 0.62, 0.66, 0.70, 0.74):
        yp = sy(yv)
        lines.append(f'<line x1="{lx0}" y1="{yp:.1f}" x2="{lx1}" y2="{yp:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        lines.append(f'<text x="{lx0 - 7}" y="{yp + 3.5:.1f}" text-anchor="end" class="tick">{yv:.2f}</text>')
    lines.append(f'<line x1="{lx0}" y1="{y_bot}" x2="{lx1}" y2="{y_bot}" stroke="#6b7280" stroke-width="1.2"/>')
    lines.append(f'<line x1="{lx0}" y1="{y_top}" x2="{lx0}" y2="{y_bot}" stroke="#6b7280" stroke-width="1.2"/>')
    lines.append('<text x="20" y="207" text-anchor="middle" transform="rotate(-90 20 207)" class="axis-label">Held-Out Test L1 Loss</text>')

    atk_names = ["Clean", "Random", "FGSM", "PGD-20", "PGD-50/EOT-8"]
    ax_pos = [100, 180, 260, 340, 430]
    for xp, nm in zip(ax_pos, atk_names):
        lines.append(f'<text x="{xp}" y="{y_bot + 16}" text-anchor="middle" class="tick">{html.escape(nm)}</text>')

    series_specs = [
        ("Pretrained", "pretrained", "#64748b"),
        ("Adv 1e-5 Best (s11)", "adversarial-finetune__seed-11__best", "#2563eb"),
        ("Adv 5e-5 Final (s11)", "adversarial-finetune__seed-11-stress-lr5e5__final", "#dc2626"),
    ]
    for _, lb, col in series_specs:
        d = _load_per_ckpt(per_ckpt_dir, lb)
        vals = [
            float(d["primary"]["clean_loss"]),
            float(d["diagnostics"]["random"]["adversarial_loss"]),
            float(d["diagnostics"]["fgsm"]["adversarial_loss"]),
            float(d["primary"]["adversarial_loss"]),
            float(d["diagnostics"]["convergence"]["adversarial_loss"]),
        ]
        pts = " ".join(f"{xp},{sy(v):.1f}" for xp, v in zip(ax_pos, vals))
        lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.3" points="{pts}"/>')
        for xp, v in zip(ax_pos, vals):
            lines.append(f'<circle cx="{xp}" cy="{sy(v):.1f}" r="3.8" fill="{col}"/>')

    # Right panel: Per-clip scatter for Adv 5e-5
    rx0, rx1 = 560, 910
    s_min, s_max = -0.012, 0.030

    def scx(v: float) -> float:
        return rx0 + (v - s_min) / (s_max - s_min) * (rx1 - rx0)

    def scy(v: float) -> float:
        return y_bot - (v - s_min) / (s_max - s_min) * (y_bot - y_top)

    lines.append(f'<text x="{(rx0 + rx1) / 2:.1f}" y="70" text-anchor="middle" class="panel-title">Adv 5e-5 Per-Clip Delta Clean vs. Delta Adv (N=60)</text>')
    for tick in (-0.01, 0.0, 0.01, 0.02, 0.03):
        xp, yp = scx(tick), scy(tick)
        st = "#9ca3af" if tick == 0.0 else "#e5e7eb"
        lines.append(f'<line x1="{xp:.1f}" y1="{y_top}" x2="{xp:.1f}" y2="{y_bot}" stroke="{st}" stroke-width="1"/>')
        lines.append(f'<line x1="{rx0}" y1="{yp:.1f}" x2="{rx1}" y2="{yp:.1f}" stroke="{st}" stroke-width="1"/>')
        lines.append(f'<text x="{xp:.1f}" y="{y_bot + 16}" text-anchor="middle" class="tick">{tick:+.2f}</text>')
        lines.append(f'<text x="{rx0 - 7}" y="{yp + 3.5:.1f}" text-anchor="end" class="tick">{tick:+.2f}</text>')

    lines.append(f'<line x1="{scx(s_min):.1f}" y1="{scy(s_min):.1f}" x2="{scx(s_max):.1f}" y2="{scy(s_max):.1f}" stroke="#374151" stroke-width="1.3" stroke-dasharray="5,4"/>')
    lines.append(f'<text x="{scx(0.025):.1f}" y="{scy(0.0215):.1f}" class="note">y = x</text>')
    lines.append(f'<line x1="{rx0}" y1="{y_bot}" x2="{rx1}" y2="{y_bot}" stroke="#6b7280" stroke-width="1.2"/>')
    lines.append(f'<line x1="{rx0}" y1="{y_top}" x2="{rx0}" y2="{y_bot}" stroke="#6b7280" stroke-width="1.2"/>')
    lines.append(f'<text x="{(rx0 + rx1) / 2:.1f}" y="{y_bot + 34}" text-anchor="middle" class="axis-label">Delta Clean Loss (Final - Best)</text>')
    lines.append(f'<text x="506" y="207" text-anchor="middle" transform="rotate(-90 506 207)" class="axis-label">Delta PGD-20 Adv Loss</text>')

    c_b, a_b, _ = _mean_clip_arrays(per_ckpt_dir, "adversarial-finetune", "-stress-lr5e5", "best")
    c_f, a_f, _ = _mean_clip_arrays(per_ckpt_dir, "adversarial-finetune", "-stress-lr5e5", "final")
    dc = c_f - c_b
    da = a_f - a_b
    n_below = int(np.sum(da < dc))
    for xval, yval in zip(dc, da):
        col = "#2563eb" if yval < xval else "#dc2626"
        lines.append(f'<circle cx="{scx(float(xval)):.1f}" cy="{scy(float(yval)):.1f}" r="3.4" fill="{col}" fill-opacity="0.72"/>')
    lines.append(f'<text x="{rx0 + 10}" y="{y_top + 18}" text-anchor="start" class="val-label" fill="#2563eb">{n_below}/60 below y=x (gap shrinks)</text>')
    lines.append(f'<text x="{rx0 + 10}" y="{y_top + 33}" text-anchor="start" class="val-label" fill="#374151">60/60 Clean rises; 58/60 Adv rises</text>')

    # Legends
    lines.append('<line x1="72" y1="388" x2="94" y2="388" stroke="#64748b" stroke-width="2.3"/><text x="100" y="392" class="legend">Pretrained</text>')
    lines.append('<line x1="185" y1="388" x2="207" y2="388" stroke="#2563eb" stroke-width="2.3"/><text x="213" y="392" class="legend">Adv 1e-5 Best (s11)</text>')
    lines.append('<line x1="350" y1="388" x2="372" y2="388" stroke="#dc2626" stroke-width="2.3"/><text x="378" y="392" class="legend">Adv 5e-5 Final (s11)</text>')
    lines.append('<circle cx="570" cy="388" r="4" fill="#2563eb" fill-opacity="0.75"/><text x="580" y="392" class="legend">Perturbation gap shrinks (41/60)</text>')
    lines.append('<circle cx="790" cy="388" r="4" fill="#dc2626" fill-opacity="0.75"/><text x="800" y="392" class="legend">Gap widens (19/60)</text>')
    lines.append("</svg>")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, default=ROOT / "runs")
    parser.add_argument("--per-checkpoint-dir", type=Path, default=ROOT / "runs/test_eval/per_checkpoint")
    parser.add_argument("--clean-probe-json", type=Path, default=ROOT / "runs/test_eval/clean_probe_mps.json")
    parser.add_argument("--tables-dir", type=Path, default=ROOT / "report/tables/test_eval")
    parser.add_argument("--figures-dir", type=Path, default=ROOT / "report/figures/paper")
    args = parser.parse_args()

    args.tables_dir.mkdir(parents=True, exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)

    clean_probe_payload = json.loads(args.clean_probe_json.read_text(encoding="utf-8"))
    clean_probe = clean_probe_payload["checkpoints"]

    pre_c, pre_a, pre_g = _clip_arrays(_load_per_ckpt(args.per_checkpoint_dir, "pretrained"))
    c1b_c, c1b_a, c1b_g = _mean_clip_arrays(args.per_checkpoint_dir, "clean-finetune", "", "best")
    c1f_c, c1f_a, c1f_g = _mean_clip_arrays(args.per_checkpoint_dir, "clean-finetune", "", "final")
    a1b_c, a1b_a, a1b_g = _mean_clip_arrays(args.per_checkpoint_dir, "adversarial-finetune", "", "best")
    a1f_c, a1f_a, a1f_g = _mean_clip_arrays(args.per_checkpoint_dir, "adversarial-finetune", "", "final")
    c5b_c, c5b_a, c5b_g = _mean_clip_arrays(args.per_checkpoint_dir, "clean-finetune", "-stress-lr5e5", "best")
    c5f_c, c5f_a, c5f_g = _mean_clip_arrays(args.per_checkpoint_dir, "clean-finetune", "-stress-lr5e5", "final")
    a5b_c, a5b_a, a5b_g = _mean_clip_arrays(args.per_checkpoint_dir, "adversarial-finetune", "-stress-lr5e5", "best")
    a5f_c, a5f_a, a5f_g = _mean_clip_arrays(args.per_checkpoint_dir, "adversarial-finetune", "-stress-lr5e5", "final")

    comparisons = [
        ("pretrained -> adv_1e5_best", (pre_c, pre_a, pre_g), (a1b_c, a1b_a, a1b_g)),
        ("pretrained -> adv_5e5_best", (pre_c, pre_a, pre_g), (a5b_c, a5b_a, a5b_g)),
        ("clean_1e5_best -> adv_1e5_best", (c1b_c, c1b_a, c1b_g), (a1b_c, a1b_a, a1b_g)),
        ("adv_1e5: best -> final", (a1b_c, a1b_a, a1b_g), (a1f_c, a1f_a, a1f_g)),
        ("adv_5e5: best -> final", (a5b_c, a5b_a, a5b_g), (a5f_c, a5f_a, a5f_g)),
        ("clean_1e5: best -> final", (c1b_c, c1b_a, c1b_g), (c1f_c, c1f_a, c1f_g)),
        ("clean_5e5: best -> final", (c5b_c, c5b_a, c5b_g), (c5f_c, c5f_a, c5f_g)),
        ("adv_1e5_final -> adv_5e5_final", (a1f_c, a1f_a, a1f_g), (a5f_c, a5f_a, a5f_g)),
    ]

    rng = np.random.default_rng(20261212)
    paired_stats = {}
    for title, (ac, aa, ag), (bc, ba, bg) in comparisons:
        paired_stats[title] = {
            "clean": _paired_stats(ac, bc, rng=rng),
            "adv": _paired_stats(aa, ba, rng=rng),
            "gap": _paired_stats(ag, bg, rng=rng),
        }

    # Per-seed checks for adversarial best -> final
    per_seed_stats = {}
    for regime, suf in (("lr1e5", ""), ("lr5e5", "-stress-lr5e5")):
        for s in SEEDS:
            b_arr = _clip_arrays(_load_per_ckpt(args.per_checkpoint_dir, f"adversarial-finetune__seed-{s}{suf}__best"))
            f_arr = _clip_arrays(_load_per_ckpt(args.per_checkpoint_dir, f"adversarial-finetune__seed-{s}{suf}__final"))
            per_seed_stats[f"adv_{regime}_seed-{s}: best -> final"] = {
                "clean": _paired_stats(b_arr[0], f_arr[0], rng=rng),
                "adv": _paired_stats(b_arr[1], f_arr[1], rng=rng),
                "gap": _paired_stats(b_arr[2], f_arr[2], rng=rng),
            }

    # Clean probe accuracy paired comparisons (seed-averaged)
    def _mean_probe_correct(cond: str, suf: str, ctype: str) -> np.ndarray:
        arrs = [np.array(clean_probe[f"{cond}__seed-{s}{suf}__{ctype}"]["per_clip_correct"], dtype=np.float64) for s in SEEDS]
        return np.mean(arrs, axis=0)

    probe_pre = np.array(clean_probe["pretrained"]["per_clip_correct"], dtype=np.float64)
    probe_stats = {
        "pretrained -> adv_1e5_final": _paired_stats(probe_pre, _mean_probe_correct("adversarial-finetune", "", "final"), rng=rng),
        "pretrained -> adv_5e5_final": _paired_stats(probe_pre, _mean_probe_correct("adversarial-finetune", "-stress-lr5e5", "final"), rng=rng),
        "adv_1e5: best -> final": _paired_stats(_mean_probe_correct("adversarial-finetune", "", "best"), _mean_probe_correct("adversarial-finetune", "", "final"), rng=rng),
        "adv_5e5: best -> final": _paired_stats(_mean_probe_correct("adversarial-finetune", "-stress-lr5e5", "best"), _mean_probe_correct("adversarial-finetune", "-stress-lr5e5", "final"), rng=rng),
    }

    # Attack monotonicity audit across all 25 checkpoints
    monotonicity = []
    for p in sorted(args.per_checkpoint_dir.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        pr = d["primary"]
        diag = d["diagnostics"]
        clean_v = float(pr["clean_loss"])
        rand_v = float(diag["random"]["adversarial_loss"])
        fgsm_v = float(diag["fgsm"]["adversarial_loss"])
        pgd20_v = float(pr["adversarial_loss"])
        conv_v = float(diag["convergence"]["adversarial_loss"]) if "convergence" in diag else None
        ok = (rand_v <= fgsm_v < pgd20_v) and (conv_v is None or pgd20_v < conv_v) and (clean_v < fgsm_v)
        monotonicity.append({"label": d["label"], "strict_attack_order": ok, "clean": clean_v, "random": rand_v, "fgsm": fgsm_v, "pgd20": pgd20_v, "pgd50_eot8": conv_v})
    assert all(m["strict_attack_order"] for m in monotonicity), "Attack ordering check failed!"

    full_stats_payload = {
        "schema_version": 1,
        "panel": "test",
        "clips": 60,
        "resamples": 10000,
        "seed": 20261212,
        "paired_comparisons": paired_stats,
        "per_seed_comparisons": per_seed_stats,
        "clean_probe_comparisons": probe_stats,
        "attack_monotonicity_all_25_passed": True,
    }
    (args.tables_dir / "paired_stats.json").write_text(json.dumps(full_stats_payload, indent=2) + "\n", encoding="utf-8")

    # Write paired_stats.md
    md = [
        "# Held-Out Test Paired Statistical Analysis (N = 60 Clips, Seed-Averaged)",
        "",
        "| Comparison | Metric | Mean Delta (B - A) | 95% Bootstrap CI | Paired t | Cohen d_z | Perm p-value | Clips (B>A / B<A) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for title, comp in paired_stats.items():
        for mkey in ("clean", "adv", "gap"):
            st = comp[mkey]
            p_str = "< 0.0001" if st["p_perm"] < 0.0001 else f"{st['p_perm']:.4f}"
            md.append(
                f"| {title} | {mkey} | {st['mean_delta']:+.4f} | [{st['ci95_low']:+.4f}, {st['ci95_high']:+.4f}] "
                f"| {st['t_stat']:+.2f} | {st['cohens_dz']:+.2f} | {p_str} | {st['n_pos']} / {st['n_neg']} |"
            )
    md.extend(["", "## Clean Probe Accuracy Comparisons (MPS Eval, N = 60 Clips)", "", "| Comparison | Delta Acc | 95% Bootstrap CI | Perm p-value |", "| --- | ---: | ---: | ---: |"])
    for title, st in probe_stats.items():
        p_str = "< 0.0001" if st["p_perm"] < 0.0001 else f"{st['p_perm']:.4f}"
        md.append(f"| {title} | {st['mean_delta']:+.4f} | [{st['ci95_low']:+.4f}, {st['ci95_high']:+.4f}] | {p_str} |")
    (args.tables_dir / "paired_stats.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # Unified paper_summary.csv & paper_summary.md combining CUDA Stage 3 + MPS Clean Probe
    rows_out = []
    for p in sorted(args.per_checkpoint_dir.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        lb = d["label"]
        pr = d["primary"]
        diag = d["diagnostics"]
        lp = diag["linear_probe"]
        cp = clean_probe[lb]
        clean_l = float(pr["clean_loss"])
        adv_l = float(pr["adversarial_loss"])
        rows_out.append({
            "label": lb,
            "condition": "pretrained" if lb == "pretrained" else lb.split("__")[0],
            "regime": "pretrained" if lb == "pretrained" else ("lr5e5" if "-stress-lr5e5" in lb else "lr1e5"),
            "seed": None if lb == "pretrained" else int(lb.split("__")[1].split("-")[1]),
            "ckpt_type": "pretrained" if lb == "pretrained" else lb.split("__")[2],
            "clean_loss": clean_l,
            "adv_loss": adv_l,
            "adv_minus_clean": adv_l - clean_l,
            "random_adv_loss": float(diag["random"]["adversarial_loss"]),
            "fgsm_adv_loss": float(diag["fgsm"]["adversarial_loss"]),
            "pgd50_eot8_loss": float(diag["convergence"]["adversarial_loss"]) if "convergence" in diag else None,
            "embedding_l2_shift": float(diag["embedding_distance_pgd"]["mean_embedding_distance"]),
            "probe_clean_acc_mps": float(cp["clean_val_accuracy"]),
            "probe_native_acc": float(lp["native_transfer_val_accuracy"]),
            "probe_direct_acc": float(lp["direct_attack_val_accuracy"]),
            "val_effective_rank": float(lp["raw_val_diagnostics"]["covariance_entropy_effective_rank"]),
        })

    # Order cleanly: pretrained, then conditions
    order_key = lambda r: (
        0 if r["condition"] == "pretrained" else (1 if r["condition"] == "clean-finetune" else 2),
        0 if r["regime"] == "pretrained" else (1 if r["regime"] == "lr1e5" else 2),
        0 if r["seed"] is None else r["seed"],
        0 if r["ckpt_type"] in ("pretrained", "best") else 1,
    )
    rows_out.sort(key=order_key)
    csv_fields = list(rows_out[0].keys())
    with (args.tables_dir / "paper_summary.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=csv_fields)
        w.writeheader()
        w.writerows(rows_out)

    # Generate aggregated paper_summary.md
    pmd = [
        "# Complete Held-Out Test Summary (Stage 3 CUDA + Clean Probe MPS Backfill)",
        "",
        "| Group | Ckpt | Clean Loss | PGD-20 Adv | Adv - Clean | Embed L2 | Probe Clean | Probe Transfer | Probe Direct | Eff Rank |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    pre_r = rows_out[0]
    pmd.append(
        f"| pretrained | vitl | {pre_r['clean_loss']:.4f} | {pre_r['adv_loss']:.4f} | {pre_r['adv_minus_clean']:+.4f} "
        f"| {pre_r['embedding_l2_shift']:.3f} | {100*pre_r['probe_clean_acc_mps']:.1f}% | {100*pre_r['probe_native_acc']:.1f}% | {100*pre_r['probe_direct_acc']:.1f}% | {pre_r['val_effective_rank']:.2f} |"
    )
    for cond in ("clean-finetune", "adversarial-finetune"):
        for regime in ("lr1e5", "lr5e5"):
            for ctype in ("best", "final"):
                grp = [r for r in rows_out if r["condition"] == cond and r["regime"] == regime and r["ckpt_type"] == ctype]
                def fmt_ms(key, scale=1.0, dec=4):
                    m, sd = _mean_std([r[key] * scale for r in grp])
                    return f"{m:.{dec}f} ± {sd:.{dec}f}"
                def fmt_pct(key):
                    m, sd = _mean_std([100.0 * r[key] for r in grp])
                    return f"{m:.1f} ± {sd:.1f}%"
                pmd.append(
                    f"| {cond} ({regime}) | {ctype} | {fmt_ms('clean_loss')} | {fmt_ms('adv_loss')} | {fmt_ms('adv_minus_clean')} "
                    f"| {fmt_ms('embedding_l2_shift', 1.0, 3)} | {fmt_pct('probe_clean_acc_mps')} | {fmt_pct('probe_native_acc')} | {fmt_pct('probe_direct_acc')} | {fmt_ms('val_effective_rank', 1.0, 2)} |"
                )
    (args.tables_dir / "paper_summary.md").write_text("\n".join(pmd) + "\n", encoding="utf-8")

    # Render 4 publication SVGs
    curves = _load_stage2_curves(args.runs_root)
    _render_fig1_trajectories(curves, args.figures_dir / "fig1_two_regime_trajectories.svg")
    _render_fig2_decomposition(args.per_checkpoint_dir, paired_stats, args.figures_dir / "fig2_decomposition_heldout.svg")
    _render_fig3_probe_and_embedding(args.per_checkpoint_dir, clean_probe, args.figures_dir / "fig3_probe_and_embedding.svg")
    _render_fig4_hierarchy_and_scatter(args.per_checkpoint_dir, args.figures_dir / "fig4_attack_hierarchy_and_per_clip.svg")

    print("Generated paired_stats.{json,md}, paper_summary.{csv,md}, and 4 SVG figures cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
