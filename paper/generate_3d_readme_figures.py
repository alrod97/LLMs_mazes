"""README figures for the two-floor (3D) MazeBench, in the same style as the 2D figures.

Reads results/mazebench_3d_results.csv and the images in two_floor_mazes/. No API calls:
    python3 paper/generate_3d_readme_figures.py

Writes:
    paper/fig_3d_examples.png      one cropped two-floor maze per size
    paper/fig_3d_efficiency.*      solved vs output tokens, complete 62-maze runs
    paper/fig_3d_by_size.*         mazes solved by size, best complete setting per model
    paper/fig_3d_hero.png          examples (top) + efficiency plot (bottom)
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from matplotlib.transforms import Bbox
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper"
MAZES = ROOT / "two_floor_mazes"
SIZES = [("5x5", "5×5"), ("7x7", "7×7"), ("11x11", "11×11"), ("15x15", "15×15"), ("20x20", "20×20")]
# One reachable maze per size with many floor changes.
EXAMPLES = [("5x5", "005"), ("7x7", "014"), ("11x11", "012"), ("15x15", "013"), ("20x20", "006")]
PROVIDERS = {"OpenAI": "#2563eb", "Anthropic": "#e53935", "Google": "#ef6c00", "Moonshot AI": "#7c3aed",
             "xAI": "#6b7280", "Zhipu AI": "#6b7280"}
# Same family tiers as the 2D plot: bubble size is a tier, not a parameter count.
TIERS = {"Small": 110, "Mid": 230, "Large": 440}
FRONTIER = ("gpt-6-astra", "gpt-6.1-sol", "gpt-6-sol", "claude-fable-5-2", "claude-opus-5-5",
            "gemini-4-argon", "kimi-k3.1-pro")
EFFORT_ORDER = {"none": 0, "low": 1, "medium": 2, "high": 3, "xhigh": 4, "max": 5}
LINE_STYLES = ("--", "-.", ":", "-")
SHORT = {"Claude Fable 5.2": "Fable 5.2", "Claude Opus 5.5": "Opus 5.5", "Claude Sonnet 5.5": "Sonnet 5.5",
         "Claude Haiku 5.5": "Haiku 5.5"}


def tier(model: str) -> str:
    if any(s in model for s in ("haiku", "luna")):
        return "Small"
    if "sonnet" in model or model in ("gpt-6-sol", "gpt-6.1-sol"):
        return "Mid"
    return "Large"


def load() -> list[dict]:
    rows = list(csv.DictReader(open(ROOT / "results/mazebench_3d_results.csv")))
    for r in rows:
        r["complete_62"] = r["complete_62"] == "True"
        r["latest_generation"] = r["latest_generation"] == "True"
    return rows


def label(r: dict) -> str:
    effort = {"medium": "med."}.get(r["effort"], r["effort"])
    return f"{SHORT.get(r['model'], r['model'])} ({effort}, {int(r['output_limit']) // 1024}k)"


# ---------------------------------------------------------------- examples strip
def crop_maze(path: Path) -> Image.Image:
    """Drop the heading, legend and side labels; keep the two floors and ladders."""
    image = Image.open(path).convert("RGB")
    pixels = np.asarray(image).astype(int)
    height = pixels.shape[0]
    tall = height > 2000  # 15x15 and 20x20 renders put less text above the floors.
    top, bottom = int(height * (0.085 if tall else 0.13)), int(height * (0.915 if tall else 0.87))
    content = np.abs(pixels[top:bottom] - pixels[5, 5]).sum(2) > 30
    cols = np.where(content.mean(0) > 0.06)[0]
    rows = np.where(content[:, cols[0]:cols[-1]].mean(1) > 0.02)[0]
    pad = 10
    return image.crop((max(cols[0] - pad, 0), top + max(rows[0] - pad, 0),
                       min(cols[-1] + pad, pixels.shape[1]), top + rows[-1] + pad))


def examples_figure() -> Path:
    crops, labels = [], []
    for size, number in EXAMPLES:
        case = f"maze_3d_{size}_{number}"
        ann = json.loads((MAZES / size / "annotations.json").read_text())[case]
        crops.append(crop_maze(MAZES / size / f"{case}.png"))
        n = size.split("x")[0]
        labels.append((f"{n}×{n} · {len(ann['example_path'])} moves",
                       f"{ann['minimum_floor_transitions']} floor changes · {len(ann['ladders'])} ladders"))
    ratios = [c.width / c.height for c in crops]
    fig, axes = plt.subplots(1, len(crops), figsize=(16, 16 / (sum(ratios) * 1.05) + .75),
                             gridspec_kw={"width_ratios": ratios, "wspace": .05})
    for ax, crop, (head, sub) in zip(axes, crops, labels):
        ax.imshow(crop)
        ax.set_xticks([]), ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("#d0d0d0")
        ax.text(0, -.04, head, transform=ax.transAxes, fontsize=11, fontweight="bold", va="top")
        ax.text(0, -.115, sub, transform=ax.transAxes, fontsize=9.5, color="#555", va="top")
    path = OUT / "fig_3d_examples.png"
    fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight", pad_inches=.15)
    plt.close(fig)
    return path


# ---------------------------------------------------------------- efficiency scatter
def annotate(ax, points, fontsize=13):
    """Greedy label placement that avoids bubbles, other labels and the axes edge."""
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = ax.get_window_extent().padded(-7)
    xy = [(int(p["output_tokens"]) / 1000, 100 * int(p["solved"]) / 62) for p in points]
    centers = [ax.transData.transform(v) for v in xy]
    bubbles = [Bbox.from_bounds(x - 14, y - 14, 28, 28) for x, y in centers]
    occupied = []
    for i in sorted(range(len(points)), key=lambda i: (-int(points[i]["solved"]), int(points[i]["output_tokens"]))):
        x, y = centers[i]
        text = ax.text(0, 0, label(points[i]), fontsize=fontsize, fontweight="semibold")
        box = text.get_window_extent(renderer)
        text.remove()
        w, h = box.width + 8, box.height + 6
        best = None
        for dy in (18, -28, 40, -50, 62, -72, 84, -94, 106, -116, 128, -138, 150, -160):
            for dx in (15, -15, 45, -45, 90, -90, 145, -145, 210, -210):
                left = x + dx if dx > 0 else x + dx - w
                b = Bbox.from_bounds(left, y + dy, w, h)
                outside = max(bounds.x0 - b.x0, 0) + max(b.x1 - bounds.x1, 0) + max(bounds.y0 - b.y0, 0) + max(b.y1 - bounds.y1, 0)
                cost = (outside + sum(b.overlaps(o) for o in occupied)) * 1e5 + sum(b.overlaps(o) for o in bubbles) * 1e4 + abs(dx) * .5 + abs(dy)
                if best is None or cost < best[0]:
                    best = (cost, b)
        occupied.append(best[1])
        pos = ax.transData.inverted().transform((best[1].x0 + 4, best[1].y0 + 3))
        ax.annotate(label(points[i]), xy[i], xytext=pos, fontsize=fontsize, fontweight="semibold", ha="left", va="bottom", color="#222",
                    arrowprops={"arrowstyle": "-", "lw": .65, "color": "#b7b7b7"},
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": .9, "pad": .5}, zorder=6)


def efficiency_figure(rows: list[dict]) -> Path:
    points = [r for r in rows if r["complete_62"] and r["model_id"] in FRONTIER]
    fig, ax = plt.subplots(figsize=(15.5, 10))
    ax.set_facecolor("#fafafa")
    ax.set_xscale("log")
    ax.set_xlim(3, 2500)
    ax.set_ylim(-5, 115)
    ax.set_xticks([3, 10, 30, 100, 300, 1000])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}K"))
    ax.set_yticks(range(0, 101, 20))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}%"))
    ax.grid(color="#e8e8e8", alpha=.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color("#aaa")
    ax.tick_params(labelsize=14)
    by_model: dict[str, list[dict]] = {}
    for p in points:
        by_model.setdefault(p["model_id"], []).append(p)
    for k, (model, pts) in enumerate(sorted(by_model.items())):
        pts.sort(key=lambda p: EFFORT_ORDER[p["effort"]])
        color = PROVIDERS[pts[0]["family"]]
        if len(pts) > 1:
            ax.plot([int(p["output_tokens"]) / 1000 for p in pts], [100 * int(p["solved"]) / 62 for p in pts],
                    LINE_STYLES[k % 4], color=color, alpha=.3, lw=2.5, zorder=2)
        for p in pts:
            capped = int(p["capped_answers"]) > 0
            ax.scatter(int(p["output_tokens"]) / 1000, 100 * int(p["solved"]) / 62, s=TIERS[tier(model)],
                       facecolor="white" if capped else color, edgecolor=color, lw=2 if capped else 1.2, zorder=4)
    annotate(ax, points)
    ax.set_xlabel("Output tokens across the 62 mazes (thinking + answer)", fontsize=13, fontweight="bold", labelpad=10)
    ax.set_ylabel("Mazes solved (legal route or correct “no route”)", fontsize=14, fontweight="bold", labelpad=10)
    handles = [Line2D([], [], marker="o", ls="", ms=11, color=c, label=f) for f, c in PROVIDERS.items()
               if f in {p["family"] for p in points}]
    handles += [Line2D([], [], marker="o", ls="", ms=ms, color="#8a8a8a", label=f"{t} tier")
                for t, ms in (("Small", 7), ("Mid", 10), ("Large", 13))]
    handles.append(Line2D([], [], marker="o", ls="", ms=11, mfc="white", mec="#555", label="Some answers hit the limit"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .935), ncol=len(handles), fontsize=11.5,
               frameon=True, edgecolor="#ccc", handletextpad=.4, columnspacing=1.4)
    fig.suptitle("Two-Floor Mazes · Reasoning Token Efficiency · 62 Mazes", fontsize=22, fontweight="bold", y=.985)
    fig.text(.065, .03, "One point per complete 62-maze run at one effort and output limit · any legal route counts, "
             "shortest not required · output includes hidden reasoning.", fontsize=10.5, color="#555")
    fig.text(.065, .008, "Efforts are provider-specific. Bubble size is the family tier, not parameter count. "
             "GPT-6 Luna, Sonnet 5.5, Haiku 5.5 and Grok 4.7 are in the results table.", fontsize=10.5, color="#555")
    fig.subplots_adjust(left=.065, right=.98, top=.86, bottom=.12)
    for ext in ("png", "svg", "pdf"):
        fig.savefig(OUT / f"fig_3d_efficiency.{ext}", dpi=150 if ext == "png" else None, facecolor="white")
    plt.close(fig)
    return OUT / "fig_3d_efficiency.png"


# ---------------------------------------------------------------- by-size grid
def by_size_figure(rows: list[dict]) -> list[str]:
    best: dict[str, tuple] = {}
    for r in rows:
        if not (r["complete_62"] and r["latest_generation"]):
            continue
        score = (int(r["solved"]), -int(r["output_tokens"]))
        if r["model_id"] not in best or score > best[r["model_id"]][0]:
            best[r["model_id"]] = (score, r)
    picked = sorted((r for _, r in best.values()), key=lambda r: (-int(r["solved"]), int(r["output_tokens"])))
    grid = [[100 * int(r[f"size_{k}_solved"]) / int(r[f"size_{k}_n"]) for k, _ in SIZES] for r in picked]
    counts = [[f"{r[f'size_{k}_solved']}/{r[f'size_{k}_n']}" for k, _ in SIZES] for r in picked]
    fig, ax = plt.subplots(figsize=(12, .66 * len(picked) + 2.4))
    ax.imshow(grid, cmap="Blues", vmin=-15, vmax=115, aspect="auto")
    ax.set_xticks([x - .5 for x in range(1, len(SIZES))], minor=True)
    ax.set_yticks([y - .5 for y in range(1, len(picked))], minor=True)
    ax.grid(which="minor", color="white", lw=3)
    ax.tick_params(which="minor", length=0)
    for i, row in enumerate(grid):
        for j, v in enumerate(row):
            ax.text(j, i, counts[i][j], ha="center", va="center", fontsize=12.5,
                    fontweight="bold" if v == 100 else "normal", color="white" if v >= 60 else "#1f2937")
    ax.set_xticks(range(len(SIZES)), [f"{lab}\n{picked[0][f'size_{k}_n']} mazes" for k, lab in SIZES], fontsize=12.5)
    ax.set_yticks(range(len(picked)), [f"{r['model']} ({r['effort']}, {int(r['output_limit']) // 1024}k)" for r in picked],
                  fontsize=12.5)
    for t, r in zip(ax.get_yticklabels(), picked):
        t.set_color(PROVIDERS[r["family"]])
    ax.tick_params(length=0)
    ax.xaxis.set_ticks_position("top")
    ax2 = ax.secondary_yaxis("right")
    ax2.set_yticks(range(len(picked)), [f"{r['solved']}/62" for r in picked], fontsize=12.5, fontweight="bold")
    ax2.tick_params(length=0)
    for spine in (*ax.spines.values(), *ax2.spines.values()):
        spine.set_visible(False)
    ax.set_title("MazeBench two-floor (3D) · mazes solved by size", fontsize=15, fontweight="bold", pad=44)
    fig.text(.01, .012, "Any legal route counts. Each model at its best complete 62-maze setting "
             "(most solved, then fewest tokens). Output limits differ (GPT-6 Astra and Luna 8k; others 32k).",
             fontsize=8.5, color="#555")
    fig.tight_layout(rect=(0, .035, 1, 1))
    for ext in ("png", "svg", "pdf"):
        fig.savefig(OUT / f"fig_3d_by_size.{ext}", dpi=180 if ext == "png" else None)
    plt.close(fig)
    return [label(r) for r in picked]


def hero(examples: Path, scatter: Path) -> None:
    top, bottom = Image.open(examples).convert("RGB"), Image.open(scatter).convert("RGB")
    width = 1600
    top = top.resize((width, round(top.height * width / top.width)), Image.Resampling.LANCZOS)
    bottom = bottom.resize((width, round(bottom.height * width / bottom.width)), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (width, top.height + 40 + bottom.height), "white")
    canvas.paste(top, (0, 0))
    canvas.paste(bottom, (0, top.height + 40))
    canvas.save(OUT / "fig_3d_hero.png", optimize=True)


def main() -> None:
    rows = load()
    ex = examples_figure()
    sc = efficiency_figure(rows)
    picked = by_size_figure(rows)
    hero(ex, sc)
    print("Wrote fig_3d_examples, fig_3d_efficiency, fig_3d_by_size, fig_3d_hero. By size:", "; ".join(picked))


if __name__ == "__main__":
    main()
