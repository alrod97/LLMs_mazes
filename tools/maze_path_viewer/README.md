# MazeBench path viewer

Open `path-viewer/index.html` in a browser. It is a self-contained offline HTML file: all maze images and audited result data are embedded. No API keys or network calls are needed.

- Select one or several model/effort configurations.
- Start with the 10 ultra-hard mazes, or switch to the 100 core mazes.
- Each configuration retains one color. Solid routes with circular endpoints indicate correct shortest-path answers. Dashed routes use crosses; the larger cross marks the first illegal move.
- Inspect a maze to zoom, choose a different saved run, read failure reasons, or download a standalone SVG plot.
- Missing results, failed requests, unparseable output, incorrect no-path answers, and correctly unreachable answers remain distinct.
- The default record is the newest non-error request by saved summary modification time, otherwise the newest failed request. Selection never depends on accuracy. All saved alternatives are accessible from response details.
- Historical scores are preserved alongside independently audited validity. Effort/cap/protocol/temperature differences form separate configurations; text-grid ablation settings without request snapshots are labeled as run-name inferences.

## Rebuild

From the repository root, using Python 3.10+ with Pillow installed:

```sh
python3 tools/maze_path_viewer/build.py
python3 -m unittest discover -s tools/maze_path_viewer -p 'test_*.py' -v
```

The builder scans `benchmark/outputs/*/summary.jsonl`, reads saved model responses, and exports only the required fields. It compares all 110 original maze images to regenerated topology, reproduces their capped annotation sets, computes shortest distances independently, and replays every saved answer. It never runs a model or modifies benchmark scores.

The original 10-image blog experiment uses a different dataset and is intentionally excluded from this research-set viewer. Incomplete configurations remain visible with explicit coverage counts. `path-viewer/inventory.json` records included configurations and skipped records.

To serve locally, if preferred:

```sh
python3 -m http.server 8766 --bind 127.0.0.1 --directory path-viewer
```
