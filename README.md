# MazeBench: Visual Maze Reasoning for Multimodal LLMs

<p align="center">
  <img src="paper/fig_hero.png" alt="MazeBench: maze examples at increasing difficulty (top) and audited exact solve rate against output tokens for frontier models (bottom)" width="100%">
</p>

<p align="center">
  <b>Top:</b> MazeBench mazes at increasing difficulty, 5×5 to 20×20. <b>Bottom:</b> exact solve rate on the 100 core mazes against output tokens (thinking included) for GPT-6 Astra, Sol and Luna, Claude Opus 5.5 and Gemini 4 Argon at every completed thinking level.
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2603.26839"><img src="https://img.shields.io/badge/arXiv-2603.26839-b31b1b.svg" alt="arXiv"></a>
  <a href="https://huggingface.co/datasets/albertoRodriguez97/MazeBench"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-MazeBench-yellow" alt="HuggingFace"></a>
  <a href="https://albertoagentic.com/maze-benchmark.html"><img src="https://img.shields.io/badge/Blog-Post-blue" alt="Blog"></a>
</p>

Each model gets one maze image and one fixed prompt, with no tools. It must say whether the explorer can reach the treasure and, if so, return a shortest route as a list of moves. An answer counts only if the reachability call is right and the route is a legal shortest path with the right length.

## Results

Updated **2026-12-03** with every complete run on the 110 mazes (100 core mazes from 5×5 to 13×13, plus 10 ultra-hard 20×20 mazes).

- **GPT-6 Astra (low) and Claude Opus 5.5 (high) solve all 110 mazes.** Astra uses about 335 output tokens per maze, Opus about 870.
- **Most current models solve every maze up to 13×13.** The 20×20 mazes separate them: Sonnet 5.5 and GPT-6 Sol get 9/10, Haiku 5.5 and Gemini 4 Argon 5/10.
- **Claude improved sharply.** Opus 4.7 solved 34 of the 100 core mazes; Opus 5.5 solves all 100 at medium and high thinking.

<p align="center">
  <img src="paper/fig_2d_by_size.png" alt="Grid of mazes solved by maze size for the current models: GPT-6 Astra and Claude Opus 5.5 solve every size, most models drop only on 20×20" width="88%">
</p>

| Model | Thinking | Core (100) | Core, first reply only | Ultra-hard (10) | All 110 | Output tokens per maze | Output limit |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GPT-6 Astra | low | **100** | 100 | **10** | **110** | 335 | 8,192 |
| Claude Opus 5.5 | high | **100** | 100 | **10** | **110** | 873 | 32,768 |
| Claude Sonnet 5.5 | high | **100** | 99 | 9 | 109 | 1,025 | 32,768 |
| GPT-6 Sol | medium | 97 | 97 | 9 | 106 | 983 | 8,192 |
| Claude Haiku 5.5 | high | **100** | 100 | 5 | 105 | 2,714 | 32,768 |
| Gemini 4 Argon | medium | **100** | 100 | 5 | 105 | 956 | 32,768 |
| GPT-5.5 | medium | 98 | – | 6 | 104 | 2,500 | 8,192 |
| GPT-5.6 Sol | medium | 95 | 95 | 7 | 102 | 1,103 | 8,192 |
| GPT-6 Luna | xhigh | 85 | 74 | 4 | 89 | 3,828 | 8,192 |
| Gemini 3.1 Pro | default | 80 | – | 0 | 80 | 6,644 | 8,192 |
| Claude Opus 4.7 | low | 34 | 34 | 3 | 37 | 2,034 | 16,384 |
| Qwen 3.5 Flash | 2,048-token budget | 15 | 15 | 0 | 15 | 2,159 | 4,096 |

Each row is the model's best complete setting. [`results/mazebench_2d_results.csv`](results/mazebench_2d_results.csv) has all 54 complete runs, every thinking level, the per-size counts, capped answers, first-reply scores and token totals. The by-size figure is rebuilt from that file with `python3 paper/generate_2d_by_size.py`. To see every model's route on every maze, download [`path-viewer/index.html`](path-viewer/index.html) and open it in a browser; it works offline.

**How to read these numbers**

- Scores come from an independent audit ([`tools/maze_path_viewer`](tools/maze_path_viewer/README.md)) that replays every returned route on the maze grid. It accepts any valid shortest route, including ones missing from the original capped list of accepted paths.
- When a reply was cut off by the output limit or wasn't readable JSON, the harness asked again, up to three tries, and scored the last reply. The "first reply only" column shows the score without retries where earlier replies were saved (– means they weren't). This mostly matters for GPT-6 Luna at high and xhigh thinking.
- Output tokens include hidden thinking and count only the scored reply. Input tokens are excluded.
- Output limits and thinking levels differ by provider, so this is not an equal-budget comparison. A reply still cut off after the retries counts as wrong.
- Only complete runs appear. Incomplete ones are left out, not filled in: Claude Opus 4.8, Opus 5 and Fable 5 have only partial saved core runs, and Kimi K3.1 Pro has 47 of the 100 core mazes.

## Token efficiency

### Frontier models: 100 core mazes

![Frontier model reasoning-token efficiency on the 100 core mazes](paper/fig_2d_frontier_core.png)

[SVG](paper/fig_2d_frontier_core.svg) · [PDF](paper/fig_2d_frontier_core.pdf)

### Frontier models: ten ultra-hard mazes

![Frontier model reasoning-token efficiency on the ten ultra-hard 20×20 mazes](paper/fig_2d_frontier_ultra.png)

[SVG](paper/fig_2d_frontier_ultra.svg) · [PDF](paper/fig_2d_frontier_ultra.pdf)

### Progress within each model family

| Family | 100 core mazes | Ten ultra-hard mazes |
| --- | --- | --- |
| GPT: 5.4, 5.5, 5.6 and 6 | [PNG](paper/fig_2d_gpt_core.png) · [SVG](paper/fig_2d_gpt_core.svg) · [PDF](paper/fig_2d_gpt_core.pdf) | [PNG](paper/fig_2d_gpt_ultra.png) · [SVG](paper/fig_2d_gpt_ultra.svg) · [PDF](paper/fig_2d_gpt_ultra.pdf) |
| Claude: Haiku, Sonnet and Opus generations | [PNG](paper/fig_2d_claude_core.png) · [SVG](paper/fig_2d_claude_core.svg) · [PDF](paper/fig_2d_claude_core.pdf) | [PNG](paper/fig_2d_claude_ultra.png) · [SVG](paper/fig_2d_claude_ultra.svg) · [PDF](paper/fig_2d_claude_ultra.pdf) |

Colors follow the provider in the frontier plots and the generation in the Claude plots. Bubble size marks a rough model tier, not a parameter count. Faint lines join the thinking levels of one model. Open bubbles mark settings where some answers were still cut off by the output limit. The exact scores, limits, exclusions and source runs behind every point are in [`paper/fig_2d_readme_data.json`](paper/fig_2d_readme_data.json).

> **About the earlier Claude scores.** The paper's text-grid ablation found that reading the grid from the image limited Claude 4.x. Claude Opus, Sonnet and Haiku 5.5 no longer show that gap on this benchmark.

## Latest news

- `2026-12-03`: README refreshed with the audited results of all complete runs, a by-size results figure and a results CSV.
- `2026-10-18`: Claude Opus 5.5 rerun at low/medium/high with a 32,768-token limit, the same as Sonnet and Haiku 5.5: **95**, **100** and **100** of the 100 core mazes, **8**, **9** and **10** of the 10 ultra-hard ones.
- `2026-10-17`: Claude Sonnet 5.5 (core **95/95/100**, ultra-hard **3/7/9**) and Claude Haiku 5.5 (core **97/98/100**, ultra-hard **1/5/5**) at low/medium/high, 32,768-token limit.
- `2026-10-16`: Gemini 4 Argon at low/medium/high: core **69/100/100**, ultra-hard **1/5/5**, 32,768-token limit.
- `2026-09-24`: GPT-6 Sol and Luna at high and xhigh. Sol scores **99** and **98** core and **7/10** ultra-hard at both. Luna scores **82** and **85** core and **3** and **4** ultra-hard.
- `2026-09-23`: GPT-6 Sol and Luna at none, low and medium; GPT-6 Astra at low solves all 110.
- `2026-06-01` (corrected): Claude Opus 4.8 was reported at 44/100 on the core set. Its saved run has only 58 of the 100 core answers scored, so it is now left out of the audited results until the run is complete.
- `2026-04-25`: GPT-5.5 added. Audited core scores are **15**, **93** and **98** at none, low and medium.
- `2026-04-24`: Claude Opus 4.7 added: **34** and **30** core at low and medium. In the paper's text-grid ablation Opus 4.7 reaches 90/100.

This repository contains MazeBench, a benchmark and dataset for visually grounded maze reasoning with multimodal models. Each model receives only a maze image and a fixed prompt, then must decide whether the treasure is reachable and, if so, return one valid shortest path in JSON.

**Paper:** [From Pixels to BFS: High Maze Accuracy Does Not Imply Visual Planning](https://arxiv.org/abs/2603.26839)

**Blog post:** [maze_benchmark_blog.html](https://albertoagentic.com/maze-benchmark.html) (the original 10-maze experiment)

**Dataset:** [Hugging Face Hub](https://huggingface.co/datasets/albertoRodriguez97/MazeBench)

## What Is Included

- `benchmark/` — benchmark runner, prompt, provider adapters, parser, validation, and scoring
- `scripts/maze_generator/` — procedural maze generator with sprite rendering and annotation
- `paper/` — LaTeX source and figures for the arXiv paper
- `mazes_imgs/` — the 10 hand-curated maze images from the blog post
- `results/` — audited results of every complete run on the 110 mazes
- `tools/maze_path_viewer/` — the independent audit that replays every returned route on the maze grid
- `acl-style-files/` — ACL LaTeX formatting templates

## Benchmark Design

The benchmark keeps the setup intentionally simple:

- load maze images directly from a folder
- send the same fixed prompt to every model
- disable tool use in the API call
- avoid API-enforced structured outputs
- parse and validate JSON locally
- score predictions against manually transcribed shortest-path annotations

The main metric is `solved`: the model must identify reachability correctly and, on reachable mazes, return an accepted shortest path with the correct length.

## Project Layout

```text
benchmark/
  main.py
  prompts.py
  ground_truth/
    maze_annotations.json
  models/
    base.py
    openai_adapter.py
    anthropic_adapter.py
    dashscope_adapter.py
    gemini_adapter.py
    moonshot_adapter.py
    mock_adapter.py
  utils/
    evaluation.py
    image_loader.py
    json_parser.py
    results_writer.py
    validators.py
  tests/
  outputs/
scripts/
  maze_generator/        # procedural maze generation
paper/
  maze_benchmark.tex     # LaTeX source
  maze_benchmark.pdf     # compiled paper
  references.bib
  fig_2d_*.png/svg/pdf   # README result figures
  generate_*.py          # figure scripts
results/
  mazebench_2d_results.csv
tools/
  maze_path_viewer/      # independent route audit
acl-style-files/         # ACL formatting templates
mazes_imgs/
  maze_1.jpg ... maze_10.png
```

## Requirements

- Python 3.10+
- Standard library only for the benchmark runner; the audit and figures also need Pillow, NumPy and Matplotlib
- API keys via environment variables when running live models:
  - `OPENAI_API_KEY`
  - `ANTHROPIC_API_KEY`
  - `GEMINI_API_KEY`
  - `DASHSCOPE_API_KEY`
  - `MOONSHOT_API_KEY`

You can copy `.env.example` and export only the keys you need.

## Quick Start

Smoke test the full pipeline without external APIs:

```bash
python3 -m benchmark.main --model mock:baseline
```

Run the default OpenAI benchmark:

```bash
python3 -m benchmark.main
```

That default run uses:

- `openai:gpt-5.4`
- `openai:gpt-5.1`
- `--openai-reasoning-effort medium`
- `--max-output-tokens 8192`

## Example Commands

OpenAI:

```bash
python3 -m benchmark.main \
  --model openai:gpt-6-astra \
  --model openai:gpt-6-sol \
  --openai-reasoning-effort low \
  --max-output-tokens 8192
```

Anthropic:

```bash
python3 -m benchmark.main \
  --model anthropic:claude-opus-5-5 \
  --model anthropic:claude-sonnet-5-5 \
  --anthropic-effort high \
  --max-output-tokens 32768
```

```bash
python3 -m benchmark.main \
  --model anthropic:claude-haiku-4-5-20251001 \
  --anthropic-thinking-budget 4096 \
  --max-output-tokens 16384
```

Google:

```bash
python3 -m benchmark.main \
  --model gemini:gemini-3-pro-preview \
  --model gemini:gemini-3-flash-preview \
  --max-output-tokens 16384
```

DashScope / Qwen:

```bash
python3 -m benchmark.main \
  --model dashscope:qwen3.5-plus \
  --model dashscope:qwen3.5-flash \
  --max-output-tokens 4096
```

Run a subset of mazes:

```bash
python3 -m benchmark.main \
  --model openai:gpt-5.4 \
  --maze-name maze_1 \
  --maze-name maze_2
```

## Dataset

The 110-maze evaluation set from the paper is hosted on [Hugging Face](https://huggingface.co/datasets/albertoRodriguez97/MazeBench). It spans 8 structural families and grid sizes from 5x5 to 20x20, with ground-truth shortest-path annotations.

### Download

```bash
pip install huggingface_hub
huggingface-cli download albertoRodriguez97/MazeBench --repo-type dataset --local-dir generated_mazes/
```

Contents: 110 maze PNGs (`gen_maze_001.png` ... `gen_maze_110.png`) and `maze_annotations.json` with reachability, shortest path length, and accepted paths.

## Maze Generation

### Single mazes

Generate example mazes with sprite rendering:

```bash
python3 -m scripts.maze_generator
```

Outputs maze PNGs and a `maze_annotations.json` to `generated_mazes/`.

## Outputs

Every benchmark run writes a timestamped directory under `benchmark/outputs/` with:

- `raw_text/`: raw model text per maze
- `raw_payload/`: request and response snapshots with image payloads redacted
- `parsed/`: parsed JSON when recovery succeeds
- `summary.csv`: one row per model x maze
- `summary.jsonl`: JSONL version of the same rows
- `report.md`: short run summary

Generated outputs are intentionally gitignored.

## Prompt And Scoring

- Fixed prompt: `benchmark/prompts.py`
- Ground truth annotations: `benchmark/ground_truth/maze_annotations.json`
- Scoring logic: `benchmark/utils/evaluation.py`

The scorer treats a maze as solved only when:

- reachability is correct
- shortest-path length is correct
- the returned path is a legal shortest path: it matches an accepted path annotation or, when the annotation includes the maze grid, it replays from start to treasure without touching a wall or trap

The accepted-path list is capped, so newly generated annotations also store the grid. The published results use the independent audit in [`tools/maze_path_viewer`](tools/maze_path_viewer/README.md), which rebuilds each grid from the maze image and replays every saved answer:

```bash
python3 tools/maze_path_viewer/build.py
python3 -m unittest discover -s tools/maze_path_viewer -p 'test_*.py'
python3 -m unittest benchmark.tests.test_evaluation
```

Model runs are saved under `benchmark/outputs/`, which is gitignored, so the plot scripts in `paper/` need your own runs. The figure data and the results CSV are committed.

## Citation

```bibtex
@article{rodriguezsalgado2026mazebench,
  title   = {From Pixels to BFS: High Maze Accuracy Does Not Imply Visual Planning},
  author  = {Rodriguez Salgado, Alberto},
  journal = {arXiv preprint arXiv:2603.26839},
  year    = {2026},
}
```

## Notes

- This repository is designed to be easy to extend with additional providers or evaluation rules.
- The benchmark does not attempt to verify internal reasoning traces.
- Weak performance on this task should be interpreted narrowly: it is evidence about this visual maze task, not a general ranking of model quality.
