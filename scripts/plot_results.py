#!/usr/bin/env python3
"""Summarize completed training runs into Markdown/CSV tables and SVG curves."""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
from pathlib import Path


def _load_run(run_dir: Path) -> tuple[dict, list[dict]]:
    summary_path = run_dir / "summary.json"
    metrics_path = run_dir / "metrics.jsonl"
    if not summary_path.is_file() or not metrics_path.is_file():
        raise FileNotFoundError(f"Expected summary.json and metrics.jsonl inside {run_dir}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    records = [
        json.loads(line)
        for line in metrics_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return summary, records


def _extract_series(records: list[dict]) -> dict[str, list[tuple[int, float]]]:
    train_loss: list[tuple[int, float]] = []
    val_clean: list[tuple[int, float]] = []
    val_adv: list[tuple[int, float]] = []
    val_primary_adv: list[tuple[int, float]] = []
    for rec in records:
        ep = int(rec["epoch"])
        if "train" in rec:
            train_loss.append((ep, float(rec["train"]["mean_loss"])))
        if "val_routine" in rec:
            val_clean.append((ep, float(rec["val_routine"]["clean_loss"])))
            val_adv.append((ep, float(rec["val_routine"]["adversarial_loss"])))
        if "val_primary" in rec:
            val_primary_adv.append((ep, float(rec["val_primary"]["adversarial_loss"])))
    return {
        "train_loss": train_loss,
        "val_routine_clean": val_clean,
        "val_routine_adv": val_adv,
        "val_primary_adv": val_primary_adv,
    }


def _render_svg_chart(
    title: str,
    y_label: str,
    series: list[tuple[str, str, list[tuple[int, float]]]],
    width: int = 760,
    height: int = 420,
) -> str:
    pad_l, base_pad_r, pad_t, pad_b = 70, 220, 48, 56
    legend_gap = 16
    swatch_w = 24
    legend_font_size = 11
    legend_row_h = 22 if len(series) <= 16 else 18
    legend_y = pad_t + 10
    max_label_len = max((len(label) for label, _, pts in series if pts), default=0)
    # Use a conservative per-character width (6.2 px at 11px sans-serif) so wide fallback fonts never clip.
    est_label_w = math.ceil(max_label_len * 6.2)
    pad_r = max(base_pad_r, legend_gap + swatch_w + est_label_w + 16)
    plot_w = width - pad_l - base_pad_r
    svg_width = pad_l + plot_w + pad_r
    needed_height = legend_y + max(0, len(series) - 1) * legend_row_h + 24
    svg_height = max(height, needed_height)
    plot_h = svg_height - pad_t - pad_b
    all_pts = [pt for _, _, pts in series for pt in pts]
    if not all_pts:
        return f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}"><text x="20" y="40">No data</text></svg>'

    xs = [p[0] for p in all_pts]
    ys = [p[1] for p in all_pts]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    if max_x == min_x:
        max_x = min_x + 1
    if max_y == min_y:
        max_y = min_y + 1e-3
    pad_y = 0.08 * (max_y - min_y)
    min_y -= pad_y
    max_y += pad_y

    def sx(x: float) -> float:
        return pad_l + (x - min_x) / (max_x - min_x) * plot_w

    def sy(y: float) -> float:
        return pad_t + (1.0 - (y - min_y) / (max_y - min_y)) * plot_h

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{svg_width}" height="{svg_height}" viewBox="0 0 {svg_width} {svg_height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{pad_l}" y="28" font-family="sans-serif" font-size="16" font-weight="bold" fill="#111827">{html.escape(title)}</text>',
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" stroke="#374151" stroke-width="1.5"/>',
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{pad_l + plot_w}" y2="{pad_t + plot_h}" stroke="#374151" stroke-width="1.5"/>',
    ]

    for i in range(5):
        frac = i / 4.0
        yv = min_y + frac * (max_y - min_y)
        yp = sy(yv)
        lines.append(f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{pad_l + plot_w}" y2="{yp:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        lines.append(f'<text x="{pad_l - 8}" y="{yp + 4:.1f}" text-anchor="end" font-family="monospace" font-size="11" fill="#4b5563">{yv:.3f}</text>')

    for tick_x in sorted({min_x, (min_x + max_x) // 2, max_x}):
        xp = sx(tick_x)
        lines.append(f'<text x="{xp:.1f}" y="{pad_t + plot_h + 20}" text-anchor="middle" font-family="monospace" font-size="11" fill="#4b5563">{tick_x}</text>')

    lines.append(f'<text x="{pad_l + plot_w / 2:.1f}" y="{svg_height - 12}" text-anchor="middle" font-family="sans-serif" font-size="12" fill="#374151">Epoch</text>')
    lines.append(f'<text x="18" y="{pad_t + plot_h / 2:.1f}" text-anchor="middle" font-family="sans-serif" font-size="12" fill="#374151" transform="rotate(-90 18 {pad_t + plot_h / 2:.1f})">{html.escape(y_label)}</text>')

    legend_x = pad_l + plot_w + legend_gap
    for idx, (label, color, pts) in enumerate(series):
        if not pts:
            continue
        coords = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in pts)
        lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.2" points="{coords}"/>')
        for x, y in pts:
            lines.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="3" fill="{color}"/>')
        ly = legend_y + idx * legend_row_h
        lines.append(f'<line x1="{legend_x}" y1="{ly}" x2="{legend_x + 18}" y2="{ly}" stroke="{color}" stroke-width="2.5"/>')
        lines.append(f'<text x="{legend_x + swatch_w}" y="{ly + 4}" font-family="sans-serif" font-size="{legend_font_size}" fill="#1f2937">{html.escape(label)}</text>')

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def generate_report(run_dirs: list[Path], output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    palette = ["#2563eb", "#dc2626", "#059669", "#d97706", "#7c3aed", "#0891b2"]
    rows = []
    curve_series = []
    gap_series = []

    for idx, rdir in enumerate(run_dirs):
        summary, records = _load_run(rdir)
        label = f"{summary['condition']}/{rdir.name}"
        series = _extract_series(records)
        c1 = palette[(2 * idx) % len(palette)]
        c2 = palette[(2 * idx + 1) % len(palette)]
        if series["val_primary_adv"]:
            curve_series.append((f"{label} val_p20", c1, series["val_primary_adv"]))
        if series["val_routine_adv"]:
            curve_series.append((f"{label} val_r5", c2, series["val_routine_adv"]))
        if series["train_loss"] and series["val_routine_adv"]:
            by_ep = dict(series["train_loss"])
            gap_pts = [(ep, val - by_ep[ep]) for ep, val in series["val_routine_adv"] if ep in by_ep]
            if gap_pts:
                gap_series.append((f"{label} (val-train)", c1, gap_pts))

        init_adv = next((r["val_primary"]["adversarial_loss"] for r in records if r["epoch"] == 0 and "val_primary" in r), None)
        rows.append({
            "run": label,
            "seed": summary["seed"],
            "epochs_done": summary["last_completed_epoch"],
            "init_val_adv": init_adv,
            "best_epoch": summary["best_epoch"],
            "best_val_adv": summary["best_val_adv_loss"],
            "final_val_adv": summary["final_val_adv_loss"],
            "best_vs_final_gap": summary["best_vs_final_gap"],
        })

    csv_path = output_dir / "summary_table.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    md_lines = [
        "# Robust Overfitting Summary",
        "",
        "| Run | Seed | Epochs | Init Val Adv | Best Epoch | Best Val Adv | Final Val Adv | Final - Best Gap |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        fmt = lambda v: f"{v:.4f}" if isinstance(v, float) else str(v)
        md_lines.append(
            f"| {row['run']} | {row['seed']} | {row['epochs_done']} | {fmt(row['init_val_adv'])} | "
            f"{row['best_epoch']} | {fmt(row['best_val_adv'])} | {fmt(row['final_val_adv'])} | {fmt(row['best_vs_final_gap'])} |"
        )
    md_path = output_dir / "summary_table.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    curves_svg = output_dir / "training_curves.svg"
    curves_svg.write_text(_render_svg_chart("Validation Adversarial L1 Loss Across Epochs", "Native L1 Loss", curve_series), encoding="utf-8")
    gap_svg = output_dir / "overfitting_gap.svg"
    gap_svg.write_text(_render_svg_chart("Validation Minus Training Adversarial Loss", "Loss Gap", gap_series), encoding="utf-8")

    return {
        "csv": str(csv_path),
        "markdown": str(md_path),
        "training_curves_svg": str(curves_svg),
        "overfitting_gap_svg": str(gap_svg),
        "runs": len(rows),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True, help="Run directories containing summary.json and metrics.jsonl.")
    parser.add_argument("--output", type=Path, required=True, help="Output directory for summary tables and SVG figures.")
    args = parser.parse_args()
    result = generate_report([p.resolve() for p in args.runs], args.output.resolve())
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
