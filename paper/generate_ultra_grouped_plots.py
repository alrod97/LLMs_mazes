"""Grouped plots for the ten ultra-hard MazeBench images (101–110)."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

try:
    from .generate_grouped_plots import (
        COLORS, NAMES, LATEST, EFFORT_ORDER, EFFORT_MARKERS, EFFORT_TAGS,
        base_axes, effort_name, save, prefer_matched_opus_cap,
    )
except ImportError:
    from generate_grouped_plots import (
        COLORS, NAMES, LATEST, EFFORT_ORDER, EFFORT_MARKERS, EFFORT_TAGS,
        base_axes, effort_name, save, prefer_matched_opus_cap,
    )

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "paper"
PREVIOUS = (
    "gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna",
    "claude-opus-5", "claude-opus-4-8", "gemini-3-flash-preview",
)


def collect() -> list[dict]:
    page = (ROOT / "path-viewer/index.html").read_text()
    viewer = json.loads(page.split('<script id="maze-data" type="application/json">')[1].split('</script>')[0])
    mazes = {m["id"]: m for m in viewer["mazes"] if 101 <= m["number"] <= 110}
    assert len(mazes) == 10 and sum(m["distance"] is not None for m in mazes.values()) == 7
    summaries: dict[str, dict] = {}
    points, excluded = [], []
    for config in viewer["models"]:
        if config["protocol"] != "Image benchmark":
            continue
        records = {name: attempts[0] for name, attempts in config["results"].items()
                   if name in mazes}
        if not records:
            continue
        successful = sum(r["transport_ok"] for r in records.values())
        capped = sum(not r["transport_ok"] and r.get("output_tokens") == 8192
                     for r in records.values())
        if len(records) != 10 or successful + capped != 10:
            excluded.append({"model": config["name"], "effort": config["effort"],
                             "saved_ultra": len(records), "successful_ultra": successful})
            continue
        output_tokens = 0
        sources = set()
        for maze, record in records.items():
            source = record["source"]
            sources.add(source)
            if source not in summaries:
                summaries[source] = {row["maze_name"]: row for row in
                                     map(json.loads, (ROOT / source).read_text().splitlines())}
            usage = summaries[source][maze]["usage"]
            usage = json.loads(usage) if isinstance(usage, str) else usage
            assert isinstance(usage, dict), (config["name"], maze)
            tokens = usage.get("output_tokens", usage.get("completion_tokens"))
            if tokens is None:
                tokens = usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0)
            output_tokens += tokens
        valid = sum(r["answer_valid"] for r in records.values())
        path_valid = sum(r["answer_valid"] for n, r in records.items()
                         if mazes[n]["distance"] is not None)
        no_path_valid = sum(r["answer_valid"] for n, r in records.items()
                            if mazes[n]["distance"] is None)
        points.append({
            "model": config["name"], "name": NAMES.get(config["name"], config["name"]),
            "effort": effort_name(config["effort"]), "raw_effort": config["effort"],
            "audited_solved": valid, "path_valid": path_valid,
            "no_path_valid": no_path_valid, "output_tokens": output_tokens,
            "mean_latency_seconds": statistics.mean(float(r["latency"]) for r in records.values()),
            "ultra_responses": 10, "cap": config["cap"], "cap_limited": capped,
            "sources": sorted(sources),
        })
    points = prefer_matched_opus_cap(points, excluded)
    assert len(points) == len({(p["model"], p["effort"]) for p in points})
    assert {(p["effort"], p["audited_solved"]) for p in points
            if p["model"] == "claude-opus-5-5" and p["cap"] == 16384} in (set(), {("low", 7), ("medium", 10), ("high", 10)})
    artifact = {
        "score": "Independent image-grid audit; 10 recorded ultra-hard responses required. Cap-limited unfinished responses count incorrect and use open plot markers; other request errors exclude a configuration",
        "groups": {"all": 10, "path_exists": 7, "no_path": 3},
        "tokens": "Provider output including reasoning; Gemini candidate plus thought tokens",
        "latency": "Mean final saved API-request latency, not cumulative outer parse retries",
        "points": points, "excluded": excluded,
        "cohorts": {"latest": list(LATEST), "previous": list(PREVIOUS)},
    }
    (OUT / "fig_ultra_grouped_data.json").write_text(json.dumps(artifact, indent=2) + "\n")
    return points


def cohort_plot(points: list[dict], models: tuple[str, ...], stem: str, title: str, note: str, heading: str | None = None):
    selected = [p for p in points if p["model"] in models]
    assert {p["model"] for p in selected} == set(models), (stem, {p["model"] for p in selected})
    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    fig.patch.set_facecolor("white")
    base_axes(ax)
    ax.set_xscale("log")
    ax.set_xlim(0.9, 110)
    ax.set_ylim(-0.2, 10.8)
    ax.set_xticks([1, 2, 5, 10, 20, 50, 100])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{int(x)}K"))
    ax.set_yticks(range(0, 11, 2))
    ax.set_xlabel("Output tokens across 10 mazes (thousands, log scale)", labelpad=16, fontsize=12)
    ax.set_ylabel("Valid answers / 10", labelpad=16, fontsize=12)
    heading = heading or ("10 Ultra-Hard Mazes · " + ("Current Models" if models == LATEST else "Recent Predecessors"))
    fig.text(0.07, 0.945, heading, fontsize=19, fontweight="bold", color="#242523")
    fig.text(0.93, 0.945, "Accuracy vs Output Tokens", ha="right", fontsize=13, color="#626561")
    handles = []
    for model in models:
        pp = sorted((p for p in selected if p["model"] == model),
                    key=lambda p: EFFORT_ORDER[p["effort"]])
        color = COLORS[model]
        if len(pp) > 1:
            ax.plot([p["output_tokens"] / 1000 for p in pp],
                    [p["audited_solved"] for p in pp], color=color,
                    linewidth=2.4, zorder=2)
        for p in pp:
            x, y = p["output_tokens"] / 1000, p["audited_solved"]
            ax.scatter(x, y, s=120, marker="o",
                       facecolor="white" if p["cap_limited"] else color,
                       edgecolor=color if p["cap_limited"] else "#292b29",
                       linewidth=2 if p["cap_limited"] else 0.85, zorder=4)
            dx, dy = {
                ("claude-opus-5-5", "low"): (8, -17),
                ("claude-opus-5-5", "medium"): (-10, -18),
                ("claude-opus-5-5", "high"): (10, -18),
                ("gpt-6-astra", "low"): (-6, -18),
                ("qwen3.5-plus", "budget 2048"): (8, 8),
                ("qwen3.5-flash", "budget 2048"): (8, -17),
                ("gpt-6-sol", "medium"): (8, -17),
                ("gpt-5.5", "none"): (10, -17),
                ("gemini-3-flash-preview", "default"): (-70, 12),
                ("gemini-3.1-pro-preview", "default"): (-70, 29),
                ("gemini-4-argon", "low"): (8, -17),
                ("gemini-4-argon", "medium"): (8, 10),
                ("gemini-4-argon", "high"): (8, 10),
            }.get((model, p["effort"]), (7, 9))
            tag = {"medium": "med", "default": "default", "budget 2048": "2k"}.get(p["effort"], p["effort"])
            ax.annotate(tag, (x, y), xytext=(dx, dy),
                        textcoords="offset points", color="#292b29", fontsize=9,
                        zorder=5, bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.25})
        handles.append(Line2D([], [], color=color, marker="o", markersize=6,
                              linewidth=0, label=NAMES[model]))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.89),
               ncol=4, frameon=False, fontsize=10.5, columnspacing=1.6,
               handletextpad=0.35)
    fig.subplots_adjust(left=0.09, right=0.95, top=0.74, bottom=0.18)
    fig.text(0.09, 0.045,
             "Independent path audit · 7 path + 3 no-path mazes · open points include cap-limited responses. " + note,
             color="#626561", fontsize=9)
    save(fig, stem)


def latest_effort_plot(points: list[dict]):
    models = ("gpt-6-astra", "gpt-6-sol", "gpt-6-luna", "claude-opus-5-5", "gemini-4-argon")
    selected = [p for p in points if p["model"] in models]
    groups = (("All 10", "audited_solved", 10),
              ("Path exists · 7", "path_valid", 7),
              ("No path · 3", "no_path_valid", 3))
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 5.0))
    fig.patch.set_facecolor("white")
    offsets = {"gpt-6-astra": -0.14, "gpt-6-sol": -0.07,
               "gpt-6-luna": 0, "claude-opus-5-5": 0.07, "gemini-4-argon": 0.14}
    for ax, (title, field, maximum) in zip(axes, groups):
        base_axes(ax)
        ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
        ax.set_xlim(-0.25, 4.25)
        ax.set_ylim(-0.15, maximum + 0.65)
        ax.set_xticks(range(5), ["None", "Low", "Med.", "High", "XH"])
        ax.set_yticks(range(maximum + 1) if maximum <= 3 else range(0, maximum + 1, 2))
        for model in models:
            pp = sorted((p for p in selected if p["model"] == model),
                        key=lambda p: EFFORT_ORDER[p["effort"]])
            xx = [EFFORT_ORDER[p["effort"]] + offsets[model] for p in pp]
            yy = [p[field] for p in pp]
            ax.plot(xx, yy, color=COLORS[model], linewidth=2, marker="o",
                    markersize=6, markeredgecolor="white", zorder=3)
            for p, x, y in zip(pp, xx, yy):
                if p["cap_limited"]:
                    ax.scatter(x, y, s=75, facecolor="white",
                               edgecolor=COLORS[model], linewidth=2, zorder=4)
        if field == "audited_solved":
            ax.set_ylabel("Audited valid answers")
    handles = [Line2D([], [], color=COLORS[m], linewidth=2, marker="o", label=NAMES[m])
               for m in models]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.91),
               ncol=5, frameon=False, fontsize=9)
    fig.suptitle("Ultra-Hard Mazes · Accuracy by Reasoning Effort", fontsize=17,
                 fontweight="bold", x=0.055, ha="left", y=1.03)
    fig.subplots_adjust(left=0.055, right=0.99, top=0.75, bottom=0.19, wspace=0.19)
    fig.text(0.055, 0.035, "Ten responses per setting; open points count capped answers incorrect. Provider-specific effort; caps: GPT 8192, Opus 32768, Gemini 4 32768.",
             color="#57677c", fontsize=9)
    save(fig, "fig_ultra_latest_effort")


def gpt_family_plot(points: list[dict]):
    panels = (
        ("GPT-5.4", ("gpt-5.4", "gpt-5.4-mini")),
        ("GPT-5.5", ("gpt-5.5",)),
        ("GPT-5.6", ("gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna")),
        ("GPT-6", ("gpt-6-astra", "gpt-6-sol", "gpt-6-luna")),
    )
    fig, axes = plt.subplots(1, 4, figsize=(15.2, 4.8), sharey=True)
    fig.patch.set_facecolor("white")
    for ax, (title, models) in zip(axes, panels):
        base_axes(ax)
        ax.set_title(title, fontweight="bold", fontsize=12, pad=12)
        ax.set_xlim(-0.25, 4.25)
        ax.set_ylim(-0.25, 10.6)
        ax.set_xticks(range(5), ["None", "Low", "Med.", "High", "XH"])
        ax.set_yticks(range(0, 11, 2))
        for model in models:
            pp = sorted((p for p in points if p["model"] == model),
                        key=lambda p: EFFORT_ORDER[p["effort"]])
            if not pp:
                continue
            xx = [EFFORT_ORDER[p["effort"]] for p in pp]
            yy = [p["audited_solved"] for p in pp]
            name = NAMES[model].replace(title + " ", "") if len(models) > 1 else title
            ax.plot(xx, yy, color=COLORS[model], linewidth=2, marker="o",
                    markersize=6, markeredgecolor="white", label=name, zorder=3)
            for p, x, y in zip(pp, xx, yy):
                if p["cap_limited"]:
                    ax.scatter(x, y, s=75, facecolor="white",
                               edgecolor=COLORS[model], linewidth=2, zorder=4)
        if len(models) > 1:
            ax.legend(frameon=False, fontsize=8, loc="upper left")
    axes[0].set_ylabel("Audited valid answers / 10")
    fig.suptitle("GPT Family · Ultra-Hard Accuracy by Effort", fontsize=17,
                 fontweight="bold", x=0.06, ha="left", y=0.99)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.82, bottom=0.19, wspace=0.13)
    fig.text(0.06, 0.035, "Ten recorded responses per setting; open points had cap-limited answers counted incorrect. Missing points were not evaluated.",
             color="#57677c", fontsize=9)
    save(fig, "fig_ultra_gpt_family")


def build():
    points = collect()
    cohort_plot(points, LATEST, "fig_ultra_latest_models",
                "Current Models · Ultra-Hard Accuracy vs. Output Tokens",
                "Provider-specific effort; Gemini 4 cap: 32768.")
    cohort_plot(points, PREVIOUS, "fig_ultra_previous_generation",
                "Recent Predecessors · Ultra-Hard Accuracy vs. Output Tokens",
                "Only complete 10-response configurations are shown.")
    latest_effort_plot(points)
    gpt_family_plot(points)
    print(f"Saved four ultra-hard plots from {len(points)} complete configurations")


if __name__ == "__main__":
    build()
