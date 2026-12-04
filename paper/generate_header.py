"""README header: 2D MazeBench (left) next to two-floor MazeBench (right).

Each column shows three example mazes over a plot of mazes solved against output tokens
per maze, on the same axes, so the two benchmarks can be compared directly.
Reads results/mazebench_2d_results.csv, results/mazebench_3d_results.csv, the 2D images
in generated_mazes/ (download from Hugging Face, see README) and two_floor_mazes/.
No API calls:  python3 paper/generate_header.py
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from matplotlib.transforms import Bbox
from PIL import Image

from generate_3d_readme_figures import crop_maze

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper"
PROVIDERS = {"OpenAI": "#2563eb", "Anthropic": "#e53935", "Google": "#ef6c00", "Moonshot AI": "#7c3aed"}
EFFORT_ORDER = {"none": 0, "low": 1, "medium": 2, "high": 3, "xhigh": 4, "max": 5}
SHORT = {"Claude Opus 5.5": "Opus 5.5", "Claude Fable 5.2": "Fable 5.2"}
# Same five models on both sides; the 3D side adds the two models with no complete 2D run.
MODELS_2D = ("gpt-6-astra", "gpt-6-sol", "gpt-6-luna", "claude-opus-5-5", "gemini-4-argon")
MODELS_3D = MODELS_2D + ("claude-fable-5-2", "kimi-k3.1-pro")
LINE = {"gpt-6-astra": "-", "gpt-6-sol": "--", "gpt-6-luna": ":", "claude-opus-5-5": "--",
        "claude-fable-5-2": "-", "gemini-4-argon": "-.", "kimi-k3.1-pro": ":"}
EX_2D = [("gen_maze_001", "5×5"), ("gen_maze_088", "13×13 · traps"), ("gen_maze_101", "20×20 · ultra-hard")]
EX_3D = [("5x5", "005", "5×5"), ("11x11", "012", "11×11"), ("20x20", "006", "20×20")]
INK, MUTED = "#1f2328", "#59636e"


def points_2d() -> list[dict]:
    out = []
    for r in csv.DictReader(open(ROOT / "results/mazebench_2d_results.csv")):
        if r["model_id"] in MODELS_2D and r["core_solved"] and r["ultra_solved"]:
            n = int(r["core_n"]) + int(r["ultra_n"])
            out.append({"model_id": r["model_id"], "model": r["model"], "family": r["family"], "effort": r["effort"],
                        "solved": int(r["core_solved"]) + int(r["ultra_solved"]), "n": n,
                        "tok": (int(r["core_output_tokens"]) + int(r["ultra_output_tokens"])) / n,
                        "capped": int(r["core_capped"] or 0) + int(r["ultra_capped"] or 0) > 0})
    return out


def points_3d() -> list[dict]:
    out = []
    for r in csv.DictReader(open(ROOT / "results/mazebench_3d_results.csv")):
        if r["model_id"] in MODELS_3D and r["complete_62"] == "True":
            out.append({"model_id": r["model_id"], "model": r["model"], "family": r["family"], "effort": r["effort"],
                        "solved": int(r["solved"]), "n": 62, "tok": int(r["output_tokens"]) / 62,
                        "capped": int(r["capped_answers"]) > 0})
    return out


def family(fam: str) -> str:
    return {"openai": "OpenAI", "anthropic": "Anthropic", "google": "Google"}.get(fam, fam)


def place_labels(ax, items, fontsize):
    """items: (x, y, text, color). Greedy placement away from points, labels and the axes edge."""
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = ax.get_window_extent().padded(-6)
    marks = [ax.transData.transform((x, y)) for x, y, *_ in ax._header_points]
    dots = [Bbox.from_bounds(px - 11, py - 11, 22, 22) for px, py in marks]
    lines = ax._header_lines  # list of sampled pixel points along every line
    taken = []
    for x, y, text, color in sorted(items, key=lambda t: -t[1]):
        px, py = ax.transData.transform((x, y))
        t = ax.text(0, 0, text, fontsize=fontsize, fontweight="bold")
        bb = t.get_window_extent(renderer)
        t.remove()
        w, h = bb.width + 6, bb.height + 4
        best = None
        for dy in (14, -14 - h, 34, -34 - h, 56, -56 - h, -h / 2):
            for dx in (12, -12 - w, 40, -40 - w, -w / 2, 80, -80 - w):
                b = Bbox.from_bounds(px + dx, py + dy, w, h)
                out = max(bounds.x0 - b.x0, 0) + max(b.x1 - bounds.x1, 0) + max(bounds.y0 - b.y0, 0) + max(b.y1 - bounds.y1, 0)
                cost = (out + sum(b.overlaps(o) for o in taken) * 50) * 1e4 + sum(b.overlaps(d) for d in dots) * 3e3 \
                    + sum(b.contains(lx, ly) for lx, ly in lines) * 40 + abs(dx) * .4 + abs(dy)
                if best is None or cost < best[0]:
                    best = (cost, b)
        b = best[1]
        taken.append(b)
        tx, ty = ax.transData.inverted().transform((b.x0 + 3, b.y0 + 2))
        ax.annotate(text, (x, y), xytext=(tx, ty), fontsize=fontsize, fontweight="bold", color=color,
                    ha="left", va="bottom", zorder=7,
                    arrowprops={"arrowstyle": "-", "lw": 1, "color": color, "alpha": .45, "shrinkA": 0, "shrinkB": 6},
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": .85, "pad": .6})


def scatter(ax, pts: list[dict]) -> None:
    ax.set_facecolor("#fafafa")
    ax.set_xscale("log")
    ax.set_xlim(60, 60000)
    ax.set_ylim(-4, 108)
    ax.set_xticks([100, 300, 1000, 3000, 10000, 30000])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:g}K" if v >= 1000 else f"{v:g}"))
    ax.set_yticks(range(0, 101, 25))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}%"))
    ax.grid(color="#e6e6e6")
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_color("#bbb")
    ax.tick_params(labelsize=15, colors=INK, length=0, pad=6)
    ax._header_points, ax._header_lines = [], []
    labels = []
    by_model: dict[str, list[dict]] = {}
    for p in pts:
        by_model.setdefault(p["model_id"], []).append(p)
    for model, ps in by_model.items():
        ps.sort(key=lambda p: EFFORT_ORDER[p["effort"]])
        color = PROVIDERS[family(ps[0]["family"])]
        xs, ys = [p["tok"] for p in ps], [100 * p["solved"] / p["n"] for p in ps]
        if len(ps) > 1:
            ax.plot(xs, ys, LINE[model], color=color, lw=2.6, alpha=.45, zorder=2)
            for a, b in zip(zip(xs, ys), zip(xs[1:], ys[1:])):
                for f in (.25, .5, .75):
                    lx = a[0] ** (1 - f) * b[0] ** f
                    ax._header_lines.append(ax.transData.transform((lx, a[1] + (b[1] - a[1]) * f)))
        for p, x, y in zip(ps, xs, ys):
            ax.scatter(x, y, s=150, facecolor="white" if p["capped"] else color, edgecolor=color,
                       lw=2.4 if p["capped"] else 1.2, zorder=4)
            ax._header_points.append((x, y))
        top = max(range(len(ps)), key=lambda i: (ps[i]["solved"], -ps[i]["tok"]))
        labels.append((xs[top], ys[top], SHORT.get(ps[0]["model"], ps[0]["model"]), color))
    place_labels(ax, labels, 15)
    ax.set_xlabel("Output tokens per maze (thinking + answer, log scale)", fontsize=15, color=INK, labelpad=8)


def strip(fig, rect, images: list[tuple[Image.Image, str]]) -> None:
    x0, y0, w, h = rect
    gap = .012
    ratios = [im.width / im.height for im, _ in images]
    # Fit every tile to the strip height unless the row would overflow the width.
    th = min(h - .03, (w - gap * (len(images) - 1)) / sum(ratios) * fig.get_figwidth() / fig.get_figheight())
    tw = [r * th * fig.get_figheight() / fig.get_figwidth() for r in ratios]
    x = x0 + (w - sum(tw) - gap * (len(images) - 1)) / 2
    for (im, cap), wi in zip(images, tw):
        ax = fig.add_axes((x, y0 + h - th, wi, th))
        ax.imshow(im)
        ax.set_xticks([]), ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#d0d7de")
        fig.text(x + wi / 2, y0 + h - th - .008, cap, ha="center", va="top", fontsize=14, color=MUTED)
        x += wi + gap


def main() -> None:
    fig = plt.figure(figsize=(20, 10.6))
    cols = [(.055, .425), (.56, .425)]
    heads = [("2D MazeBench", "110 flat mazes · shortest route required"),
             ("Two-floor MazeBench (3D)", "62 mazes on two floors joined by ladders · any legal route")]
    ex2 = [(Image.open(ROOT / f"generated_mazes/{m}.png").convert("RGB"), c) for m, c in EX_2D]
    ex3 = [(crop_maze(ROOT / f"two_floor_mazes/{s}/maze_3d_{s}_{n}.png"), c) for s, n, c in EX_3D]
    for (x0, w), (title, sub), ex, pts in zip(cols, heads, (ex2, ex3), (points_2d(), points_3d())):
        fig.text(x0, .965, title, fontsize=27, fontweight="bold", color=INK, va="top")
        fig.text(x0, .912, sub, fontsize=16, color=MUTED, va="top")
        strip(fig, (x0, .59, w, .285), ex)
        ax = fig.add_axes((x0, .15, w, .385))
        scatter(ax, pts)
        ax.text(0, 1.025, "Mazes solved", transform=ax.transAxes, fontsize=15, fontweight="bold", color=INK, va="bottom")
    fig.add_artist(Line2D([.5, .5], [.13, .965], color="#d0d7de", lw=1.2))
    handles = [Line2D([], [], marker="o", ls="", ms=12, color=c, label=f) for f, c in PROVIDERS.items()]
    handles += [Line2D([], [], color="#888", lw=2.6, alpha=.6, label="one model, thinking low → high"),
                Line2D([], [], marker="o", ls="", ms=12, mfc="white", mec="#666", mew=2.2,
                       label="some answers hit the output limit")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .005), ncol=6, fontsize=14.5,
               frameon=False, handletextpad=.4, columnspacing=1.6)
    fig.savefig(OUT / "fig_header.png", dpi=110, facecolor="white")
    print("Wrote paper/fig_header.png")


if __name__ == "__main__":
    main()
