"""Build a small set of readable MazeBench comparisons from the path audit.

All scores come from the path viewer's independent grid replay. A configuration
enters a core-set plot only when all 100 mazes have successful saved responses.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "paper"

COLORS = {
    "gpt-6-astra": "#696b68",
    "gpt-6-sol": "#3978bd",
    "gpt-6-luna": "#159e85",
    "claude-opus-5-5": "#ec6937",
    "gemini-3.1-pro-preview": "#e5a11a",
    "gemini-4-argon": "#9b4dcc",
    "qwen3.5-plus": "#238356",
    "qwen3.5-flash": "#8eaa52",
    "gpt-5.6-sol": "#2b65c5",
    "gpt-5.6-terra": "#b54b87",
    "gpt-5.6-luna": "#0c91ad",
    "gpt-5.5": "#7263c6",
    "claude-opus-4-7": "#c55356",
    "claude-opus-4-8": "#ba5460",
    "claude-opus-5": "#9e4265",
    "gemini-3-flash-preview": "#d88626",
    "gpt-5.4": "#65758d",
    "gpt-5.4-mini": "#a17a56",
}

NAMES = {
    "gpt-6-astra": "GPT-6 Astra",
    "gpt-6-sol": "GPT-6 Sol",
    "gpt-6-luna": "GPT-6 Luna",
    "claude-opus-5-5": "Claude Opus 5.5",
    "claude-haiku-5-5": "Claude Haiku 5.5",
    "claude-sonnet-5-5": "Claude Sonnet 5.5",
    "gemini-3.1-pro-preview": "Gemini 3.1 Pro",
    "gemini-4-argon": "Gemini 4 Argon",
    "qwen3.5-plus": "Qwen 3.5 Plus",
    "qwen3.5-flash": "Qwen 3.5 Flash",
    "gpt-5.6-sol": "GPT-5.6 Sol",
    "gpt-5.6-terra": "GPT-5.6 Terra",
    "gpt-5.6-luna": "GPT-5.6 Luna",
    "gpt-5.5": "GPT-5.5",
    "claude-opus-4-7": "Claude Opus 4.7",
    "claude-opus-4-8": "Claude Opus 4.8",
    "claude-opus-5": "Claude Opus 5",
    "gemini-3-flash-preview": "Gemini 3 Flash",
    "gpt-5.4": "GPT-5.4",
    "gpt-5.4-mini": "GPT-5.4 mini",
}

LATEST = (
    "gpt-6-astra", "gpt-6-sol", "gpt-6-luna", "claude-opus-5-5",
    "gemini-4-argon",
)
PREVIOUS = (
    "gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna", "gpt-5.5",
    "claude-opus-4-7", "gemini-3-flash-preview",
)
EFFORT_ORDER = {"none": 0, "low": 1, "medium": 2, "high": 3, "xhigh": 4, "default": 5, "budget 2048": 6}
EFFORT_MARKERS = {"none": "o", "low": "s", "medium": "D", "high": "^", "xhigh": "v", "default": "P", "budget 2048": "X"}
EFFORT_TAGS = {"none": "N", "low": "L", "medium": "M", "high": "H", "xhigh": "XH", "default": "D", "budget 2048": "2k"}


def effort_name(raw: str) -> str:
    if raw == "provider default":
        return "default"
    if raw == "thinking budget 2048":
        return "budget 2048"
    if raw == "budget 1024":
        return "low"
    return raw


def prefer_matched_opus_cap(points: list[dict], excluded: list[dict]) -> list[dict]:
    """Select the full 32K Opus sweep once all three efforts exist; never by score."""
    matched = [p for p in points if p['model'] == 'claude-opus-5-5' and p['cap'] == 32768]
    if {p['effort'] for p in matched} == {'low', 'medium', 'high'}:
        superseded = [p for p in points if p['model'] == 'claude-opus-5-5' and p['cap'] != 32768]
        excluded.extend({**p, 'reason': 'Historical cap; complete matched 32K Opus sweep selected'} for p in superseded)
        return [p for p in points if p not in superseded]
    return [p for p in points if p['model'] != 'claude-opus-5-5' or p['cap'] != 32768]


def collect() -> list[dict]:
    page = (ROOT / "path-viewer/index.html").read_text()
    viewer = json.loads(page.split('<script id="maze-data" type="application/json">')[1].split('</script>')[0])
    summaries: dict[str, dict] = {}
    points, excluded = [], []
    for config in viewer["models"]:
        if config["protocol"] != "Image benchmark":
            continue
        records = {name: attempts[0] for name, attempts in config["results"].items()
                   if int(name.rsplit("_", 1)[1]) <= 100}
        successful = sum(r["transport_ok"] for r in records.values())
        capped = sum(not r["transport_ok"] and r.get("output_tokens") == 8192
                     for r in records.values())
        if len(records) != 100 or successful + capped != 100:
            excluded.append({"model": config["name"], "effort": config["effort"],
                             "saved_core": len(records), "successful_core": successful})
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
            if tokens is None:  # Gemini separates visible output and hidden thinking.
                tokens = usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0)
            output_tokens += tokens
        points.append({
            "model": config["name"], "name": NAMES.get(config["name"], config["name"]),
            "effort": effort_name(config["effort"]), "raw_effort": config["effort"],
            "audited_solved": sum(r["answer_valid"] for r in records.values()),
            "output_tokens": output_tokens, "core_responses": 100, "cap": config["cap"],
            "cap_limited": capped,
            "sources": sorted(sources),
        })
    points = prefer_matched_opus_cap(points, excluded)
    assert len(points) == len({(p["model"], p["effort"]) for p in points})
    assert {(p["effort"], p["audited_solved"]) for p in points
            if p["model"] == "claude-opus-5-5" and p["cap"] == 16384} in (set(), {("low", 96), ("medium", 99), ("high", 100)})
    artifact = {
        "score": "Independent image-grid audit; 100 recorded core responses required. Cap-limited unfinished responses count incorrect and use open plot markers; other request errors exclude a configuration",
        "tokens": "Provider output including reasoning; Gemini candidate plus thought tokens",
        "effort_note": "Provider effort settings differ; Qwen used a 2048-token thinking budget",
        "points": points, "excluded": excluded,
        "cohorts": {"latest": list(LATEST), "previous": list(PREVIOUS)},
    }
    (OUT / "fig_efficiency_scatter_data.json").write_text(json.dumps(artifact, indent=2) + "\n")
    return points


def base_axes(ax):
    ax.set_facecolor("white")
    ax.grid(axis="y", color="#d7d6ce", linewidth=0.9)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for edge in ("left", "bottom"):
        ax.spines[edge].set_color("#262724")
        ax.spines[edge].set_linewidth(1.1)
    ax.tick_params(colors="#585b58", labelsize=10, length=0, pad=7)


def save(fig, stem: str):
    fig.savefig(OUT / f"{stem}.png", dpi=240, facecolor="white", bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.svg", facecolor="white", bbox_inches="tight")
    plt.close(fig)


def cohort_plot(points: list[dict], models: tuple[str, ...], stem: str, title: str, note: str, heading: str | None = None):
    selected = [p for p in points if p["model"] in models]
    assert {p["model"] for p in selected} == set(models), (stem, {p["model"] for p in selected})
    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    fig.patch.set_facecolor("white")
    base_axes(ax)
    ax.set_xscale("log")
    ax.set_xlim(8, 900)
    ax.set_ylim(-2, 108)
    ax.set_xticks([10, 25, 50, 100, 250, 500, 800])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{int(x)}K"))
    ax.set_yticks(range(0, 101, 20))
    ax.set_xlabel("Output tokens across 100 mazes (thousands, log scale)", labelpad=16, fontsize=12)
    ax.set_ylabel("Valid answers (%)", labelpad=16, fontsize=12)
    heading = heading or ("100-Maze Core · " + ("Current Models" if models == LATEST else "Recent Predecessors"))
    fig.text(0.07, 0.945, heading, fontsize=19, fontweight="bold", color="#242523")
    fig.text(0.93, 0.945, "Accuracy vs Output Tokens", ha="right", fontsize=13, color="#626561")
    legend = []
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
            tag = {"medium": "med", "default": "default", "budget 2048": "2k"}.get(p["effort"], p["effort"])
            dx, dy = {
                ("claude-opus-5-5", "low"): (-5, -19),
                ("claude-opus-5-5", "medium"): (-3, -19),
                ("claude-opus-5-5", "high"): (11, 10),
                ("gpt-6-astra", "low"): (-5, -19),
                ("gpt-6-sol", "medium"): (8, -17),
                ("gemini-4-argon", "medium"): (0, 16),
                ("gemini-4-argon", "high"): (8, -19),
                ("qwen3.5-plus", "budget 2048"): (10, -17),
                ("qwen3.5-flash", "budget 2048"): (10, 9),
            }.get((model, p["effort"]), (7, 9))
            ax.annotate(tag, (x, y), xytext=(dx, dy), textcoords="offset points",
                        color="#292b29", fontsize=9, zorder=5,
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.25})
        legend.append(Line2D([], [], color=color, marker="o", markersize=6,
                             linewidth=0, label=NAMES[model]))
    fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, 0.89),
               ncol=4, frameon=False, fontsize=10.5, columnspacing=1.6,
               handletextpad=0.35)
    fig.subplots_adjust(left=0.09, right=0.95, top=0.74, bottom=0.18)
    fig.text(0.09, 0.045,
             "Independent path audit · 100 recorded mazes · open points include cap-limited responses · output includes reasoning. " + note,
             color="#626561", fontsize=9)
    save(fig, stem)


def latest_effort_plot(points: list[dict]):
    models = ("gpt-6-astra", "gpt-6-sol", "gpt-6-luna", "claude-opus-5-5", "gemini-4-argon")
    selected = [p for p in points if p["model"] in models and p["effort"] in EFFORT_ORDER]
    fig, ax = plt.subplots(figsize=(10.7, 5.5))
    fig.patch.set_facecolor("white")
    base_axes(ax)
    ax.set_xlim(-0.35, 4.38)
    ax.set_ylim(0, 108)
    ax.set_xticks(range(5), ["None", "Low", "Medium", "High", "Xhigh"])
    ax.set_yticks(range(0, 101, 20))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{int(y)}%"))
    ax.set_ylabel("Audited valid answers / 100")
    ax.set_title("Latest Models · Accuracy by Reasoning Effort", loc="left",
                 fontsize=17, fontweight="bold", pad=24)
    ax.text(0, 1.015, "Missing points were unsupported or not evaluated", transform=ax.transAxes,
            fontsize=10, color="#52627b")
    offsets = {"gpt-6-astra": -0.14, "gpt-6-sol": -0.07,
               "gpt-6-luna": 0, "claude-opus-5-5": 0.07, "gemini-4-argon": 0.14}
    handles = []
    for model in models:
        pp = sorted((p for p in selected if p["model"] == model),
                    key=lambda p: EFFORT_ORDER[p["effort"]])
        xx = [EFFORT_ORDER[p["effort"]] + offsets[model] for p in pp]
        yy = [p["audited_solved"] for p in pp]
        color = COLORS[model]
        ax.plot(xx, yy, color=color, linewidth=2.3, marker="o", markersize=7,
                markeredgecolor="white", markeredgewidth=1, zorder=3)
        for p, x, y in zip(pp, xx, yy):
            if p["cap_limited"]:
                ax.scatter(x, y, s=82, facecolor="white", edgecolor=color,
                           linewidth=2, zorder=4)
            dx, dy = {
                ("gpt-6-astra", "low"): (-22, 9),
                ("gpt-6-sol", "low"): (11, -17),
                ("claude-opus-5-5", "low"): (10, -17),
                ("gpt-6-sol", "medium"): (-12, -17),
                ("claude-opus-5-5", "medium"): (10, -17),
                ("gemini-4-argon", "medium"): (12, 10),
                ("gemini-4-argon", "high"): (12, 10),
            }.get((model, p["effort"]), (0, -16 if y >= 94 else 9))
            ax.annotate(str(y), (x, y), xytext=(dx, dy),
                        textcoords="offset points", ha="center", color=color,
                        fontsize=8.5, fontweight="bold")
        handles.append(Line2D([], [], color=color, linewidth=2.3, marker="o",
                              markersize=6, label=NAMES[model]))
    ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=9)
    fig.subplots_adjust(left=0.10, right=0.95, top=0.84, bottom=0.18)
    fig.text(0.10, 0.035, "Open points count capped answers incorrect. Provider-specific effort; caps: GPT 8192, Opus 32768, Gemini 4 32768.",
             color="#57677c", fontsize=9)
    save(fig, "fig_latest_effort")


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
        ax.set_ylim(0, 108)
        ax.set_xticks(range(5), ["None", "Low", "Med.", "High", "XH"])
        ax.set_yticks(range(0, 101, 20))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{int(y)}%"))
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
            ax.legend(frameon=False, fontsize=8, loc="lower right")
    axes[0].set_ylabel("Audited valid answers / 100")
    fig.suptitle("GPT Family · Accuracy by Reasoning Effort", fontsize=17,
                 fontweight="bold", x=0.08, ha="left", y=0.99)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.82, bottom=0.19, wspace=0.13)
    fig.text(0.06, 0.035, "Each panel contains 100 recorded responses per configuration; open points had cap-limited answers. "
             "GPT-6 Astra was evaluated at low effort only.", color="#57677c", fontsize=9)
    save(fig, "fig_gpt_family")


def build():
    points = collect()
    cohort_plot(points, LATEST, "fig_latest_models",
                "Current Model Cohort · Accuracy vs. Output Tokens",
                "Provider-specific effort; Gemini 4 cap: 32768.")
    shutil.copyfile(OUT / "fig_latest_models.png", OUT / "fig_efficiency_scatter.png")
    cohort_plot(points, PREVIOUS, "fig_previous_generation",
                "Recent Predecessors · Accuracy vs. Output Tokens",
                "Opus 4.8 is omitted: only 58/100 successful core responses are saved.")
    latest_effort_plot(points)
    gpt_family_plot(points)
    print(f"Saved four grouped plots and the main figure from {len(points)} audited configurations")
    try:
        from .generate_ultra_grouped_plots import build as build_ultra
    except ImportError:
        from generate_ultra_grouped_plots import build as build_ultra
    build_ultra()
    try:
        from .generate_readme_plots import build as build_readme
    except ImportError:
        from generate_readme_plots import build as build_readme
    build_readme()


if __name__ == "__main__":
    build()
