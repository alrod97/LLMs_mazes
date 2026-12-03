"""Accuracy by maze size on the 2D benchmark, from results/mazebench_2d_results.csv.

One row per current model at its best complete setting (most mazes solved over all 110,
ties to fewer output tokens). No API calls: python3 paper/generate_2d_by_size.py
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
SIZES = [("5-6", "5×5–6×6"), ("7-8", "7×7–8×8"), ("9-10", "9×9–10×10"), ("11-12", "11×11–12×12"), ("13", "13×13"), ("20", "20×20")]
COLORS = {"openai": "#2563eb", "anthropic": "#e53935", "google": "#ef6c00", "qwen": "#6b7280"}


def main() -> None:
    rows = list(csv.DictReader(open(ROOT / "results/mazebench_2d_results.csv")))
    full = [r for r in rows if r["latest_generation"] == "True" and r["core_solved"] and r["ultra_solved"]]
    best: dict[str, dict] = {}
    for r in full:
        score = (int(r["core_solved"]) + int(r["ultra_solved"]), -int(r["core_output_tokens"]) - int(r["ultra_output_tokens"]))
        if r["model_id"] not in best or score > best[r["model_id"]][0]:
            best[r["model_id"]] = (score, r)
    picked = sorted((r for _, r in best.values()), key=lambda r: -(int(r["core_solved"]) + int(r["ultra_solved"])))
    # A grid, not lines: most models sit at 100% for small mazes and lines would hide each other.
    grid = [[100 * int(r[f"size_{k}_solved"]) / int(r[f"size_{k}_n"]) for k, _ in SIZES] for r in picked]
    counts = [[f"{r[f'size_{k}_solved']}/{r[f'size_{k}_n']}" for k, _ in SIZES] for r in picked]
    fig, ax = plt.subplots(figsize=(11, .62 * len(picked) + 2.3))
    ax.imshow(grid, cmap="Blues", vmin=-15, vmax=115, aspect="auto")
    ax.set_xticks([x - .5 for x in range(1, len(SIZES))], minor=True)
    ax.set_yticks([y - .5 for y in range(1, len(picked))], minor=True)
    ax.grid(which="minor", color="white", lw=3)
    ax.tick_params(which="minor", length=0)
    for i, row in enumerate(grid):
        for j, v in enumerate(row):
            ax.text(j, i, counts[i][j], ha="center", va="center", fontsize=10.5, fontweight="bold" if v == 100 else "normal", color="white" if v >= 60 else "#1f2937")
    ax.set_xticks(range(len(SIZES)), [lab for _, lab in SIZES], fontsize=10.5)
    ax.set_yticks(range(len(picked)), [f"{r['model']} ({r['effort']})" for r in picked], fontsize=10.5)
    for t, r in zip(ax.get_yticklabels(), picked):
        t.set_color(COLORS[r["family"]])
    ax.tick_params(length=0)
    ax.xaxis.set_ticks_position("top")
    ax2 = ax.secondary_yaxis("right")
    ax2.set_yticks(range(len(picked)), [f"{int(r['core_solved']) + int(r['ultra_solved'])}/110" for r in picked], fontsize=10.5, fontweight="bold")
    ax2.tick_params(length=0)
    for spine in (*ax.spines.values(), *ax2.spines.values()):
        spine.set_visible(False)
    ax.set_title("MazeBench 2D · mazes solved by size", fontsize=15, fontweight="bold", pad=34)
    fig.text(.01, .012, "Exact shortest path required. Each model at its best complete setting over all 110 mazes. "
             "Output limits differ (GPT 8,192 tokens; Claude 5.5 and Gemini 4 32,768; Qwen 4,096).", fontsize=8.5, color="#555")
    fig.tight_layout(rect=(0, .035, 1, 1))
    for ext in ("png", "svg", "pdf"):
        fig.savefig(ROOT / f"paper/fig_2d_by_size.{ext}", dpi=180 if ext == "png" else None)
    print("Wrote paper/fig_2d_by_size.{png,svg,pdf}:", ", ".join(r["model"] for r in picked))


if __name__ == "__main__":
    main()
