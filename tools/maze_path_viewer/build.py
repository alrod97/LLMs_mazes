"""Build a portable, offline path viewer from saved runs; never calls model APIs.

Run from the repository root with Python >=3.10 and Pillow installed.
"""
from __future__ import annotations

import base64
import hashlib
import json
import re
import sys
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from benchmark.utils.json_parser import parse_json_response
from benchmark.utils.validators import validate_response_schema


def shortest(grid, start, goal):
    distances = {tuple(start): 0}
    counts = {tuple(start): 1}
    queue = deque([tuple(start)])
    while queue:
        r, c = queue.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            q = (r + dr, c + dc)
            if not (0 <= q[0] < len(grid) and 0 <= q[1] < len(grid[0])):
                continue
            if grid[q[0]][q[1]] not in (0, 3, 4):
                continue
            distance = distances[(r, c)] + 1
            if q not in distances:
                distances[q] = distance
                counts[q] = counts[(r, c)]
                queue.append(q)
            elif distances[q] == distance:
                counts[q] += counts[(r, c)]
    return distances.get(tuple(goal)), counts.get(tuple(goal), 0)


def audit(pred, maze, error=False):
    """Separate geometry from complete-answer validity; preserve illegal moves."""
    out = dict(status='no_output', label='No usable JSON', answer_valid=False,
               path_valid=False, points=[], first_bad=None, reasons=[], moves=0)
    if error:
        out.update(status='error', label='Request failed', reasons=['Saved request did not complete successfully.'])
        return out
    if not isinstance(pred, dict):
        out['reasons'] = ['The saved response contains no recoverable JSON object.']
        return out
    # Do not feed unhashable model values into the legacy validator.
    try:
        validation = validate_response_schema(pred)
        schema = validation.valid
        schema_errors = validation.errors
    except (TypeError, ValueError):
        schema, schema_errors = False, ['Response contains incorrectly typed fields.']
    path = pred.get('path')
    if not isinstance(path, list):
        out.update(status='invalid', label='Malformed path', reasons=['Path is not a list.'])
        return out
    out['moves'] = len(path)
    out['reported_length'] = pred.get('shortest_path_length')
    if pred.get('reachable') is False and not path:
        ok = maze['distance'] is None and schema
        out.update(status='unreachable' if ok else 'invalid',
                   label='Correct: unreachable' if ok else 'Incorrect no-path answer',
                   answer_valid=ok,
                   reasons=[] if ok else (['A route exists in this maze.'] if maze['distance'] is not None else schema_errors))
        return out
    pos = list(maze['start'])
    out['points'] = [pos[:]]
    directions = {'U': (-1, 0), 'D': (1, 0), 'L': (0, -1), 'R': (0, 1)}
    for index, move in enumerate(path, 1):
        if not isinstance(move, str) or move not in directions:
            out['first_bad'] = out['first_bad'] or dict(step=index, position=pos[:], reason='Unknown direction')
            out['reasons'].append(f'Unknown direction at move {index}.')
            break
        dr, dc = directions[move]
        pos = [pos[0] + dr, pos[1] + dc]
        out['points'].append(pos[:])
        inside = 0 <= pos[0] < maze['rows'] and 0 <= pos[1] < maze['cols']
        blocked = not inside or maze['grid'][pos[0]][pos[1]] not in (0, 3, 4)
        if blocked and out['first_bad'] is None:
            why = 'Leaves grid' if not inside else ('Enters trap' if maze['grid'][pos[0]][pos[1]] == 2 else 'Enters wall')
            out['first_bad'] = dict(step=index, position=pos[:], reason=why)
            out['reasons'].append(f'{why} at move {index}, row {pos[0]+1}, column {pos[1]+1}.')
    reaches = pos == maze['goal']
    legal = out['first_bad'] is None and len(out['points']) == len(path) + 1
    optimal = legal and reaches and maze['distance'] is not None and len(path) == maze['distance']
    out['path_valid'] = optimal
    if not reaches:
        out['reasons'].append('Does not finish at the treasure.')
    elif legal and not optimal:
        out['reasons'].append(f'Route is not shortest: {len(path)} moves vs {maze["distance"]}.')
    if not schema:
        out['reasons'].extend(schema_errors)
    ok = optimal and schema and pred.get('reachable') is True and pred.get('shortest_path_length') == maze['distance']
    out['answer_valid'] = ok
    out['status'] = 'valid' if ok else 'invalid'
    out['label'] = 'Valid shortest path' if ok else ('Valid route; invalid answer' if optimal else 'Invalid path')
    if not ok and not out['reasons']:
        out['reasons'].append('Reported reachability or length is inconsistent with the route.')
    return out


def load_mazes():
    from PIL import Image, ImageChops, ImageStat
    from scripts.maze_generator.__main__ import _SPECS
    from scripts.maze_generator.maze_model import MazeConfig
    from scripts.maze_generator.generator import generate_maze
    from scripts.maze_generator.solver import bfs_solve
    from scripts.maze_generator.sprites import generate_sprite_sheet
    annotations = json.loads((ROOT/'generated_mazes/maze_annotations.json').read_text())
    mazes = {}
    sprites_cache = {}
    for spec in _SPECS:
        maze = generate_maze(MazeConfig(**{k: getattr(spec, k) for k in MazeConfig.__dataclass_fields__}))
        image_path = ROOT/'generated_mazes'/f'{spec.name}.png'
        image = Image.open(image_path).convert('RGB')
        tile = int(image.width * .88) // max(spec.rows, spec.cols)
        ox, oy = (image.width - tile * spec.cols)//2, (image.height - tile * spec.rows)//2
        key = (tile, spec.palette)
        if key not in sprites_cache:
            sprites_cache[key] = generate_sprite_sheet(tile, spec.palette, seed=42)
        # Identify each original image tile independently, then compare topology.
        grid = []
        for r in range(spec.rows):
            row = []
            for c in range(spec.cols):
                crop = image.crop((ox+c*tile, oy+r*tile, ox+(c+1)*tile, oy+(r+1)*tile))
                costs = [(sum(ImageStat.Stat(ImageChops.difference(crop, sprite)).mean), int(kind))
                         for kind, sprite in sprites_cache[key].items()]
                row.append(min(costs)[1])
            grid.append(row)
        assert grid == [[int(v) for v in row] for row in maze.grid], f'Image topology mismatch: {spec.name}'
        reachable, paths = bfs_solve(maze)
        assert set(paths) == set(annotations[spec.name]['accepted_shortest_paths']), spec.name
        assert reachable == annotations[spec.name]['reachable'], spec.name
        start, goal = list(maze.start), list(maze.goal)
        distance, count = shortest(grid, start, goal)
        mazes[spec.name] = dict(id=spec.name, number=int(spec.name.rsplit('_', 1)[1]),
            rows=spec.rows, cols=spec.cols, grid=grid, start=start, goal=goal,
            distance=distance, route_count=count, accepted_count=len(paths), tile=tile,
            ox=ox, oy=oy, width=image.width, height=image.height,
            sha256=hashlib.sha256(image_path.read_bytes()).hexdigest(),
            image='data:image/png;base64,'+base64.b64encode(image_path.read_bytes()).decode())
    return mazes


def infer_settings(request, run, text_grid=False):
    if text_grid:
        return dict(effort='low (run name)', cap=None, protocol='Text-grid ablation', temperature=None)
    effort = ((request.get('reasoning') or {}).get('effort') or request.get('reasoning_effort')
              or (request.get('output_config') or {}).get('effort')
              or ((request.get('generationConfig') or {}).get('thinkingConfig') or {}).get('thinkingLevel'))
    thinking = request.get('thinking') or {}
    if not effort:
        if thinking.get('budget_tokens') is not None:
            effort = f'budget {thinking["budget_tokens"]}'
        elif request.get('enable_thinking'):
            effort = f'thinking budget {request.get("thinking_budget", "default")}'
        elif 'generationConfig' in request:
            effort = 'provider default'
        elif thinking.get('type') == 'disabled' or 'nothinking' in run:
            effort = 'none'
        else:
            match = re.search(r'_(none|low|medium|high)(?:_|$)', run)
            effort = (match.group(1) + ' (run name)') if match else 'unspecified'
    # Some older visual-ablation rows have an incorrect prompt_name.
    protocol = 'Visual-only ablation' if 'visual_prompt' in run else 'Image benchmark'
    service_tier = request.get('service_tier')
    if protocol == 'Image benchmark' and service_tier not in (None, 'auto', 'default'):
        protocol = f'Image benchmark ({service_tier} service tier)'
    generation = request.get('generationConfig') or {}
    return dict(effort=effort, cap=request.get('max_output_tokens', request.get('max_tokens', generation.get('maxOutputTokens'))),
                protocol=protocol, temperature=request.get('temperature', generation.get('temperature')))


def output_token_count(usage):
    if 'output_tokens' in usage:
        return usage['output_tokens']
    if 'completion_tokens' in usage:
        return usage['completion_tokens']
    if 'candidatesTokenCount' in usage or 'thoughtsTokenCount' in usage:
        return usage.get('candidatesTokenCount', 0) + usage.get('thoughtsTokenCount', 0)
    return None


def collect(mazes):
    configs = {}
    skipped = []
    annotations = json.loads((ROOT/'generated_mazes/maze_annotations.json').read_text())
    for summary in sorted((ROOT/'benchmark/outputs').glob('*/summary.jsonl')):
        run = summary.parent
        rows = []
        for n, line in enumerate(summary.read_text().splitlines()):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                skipped.append(f'{run.name}: malformed summary line {n+1}')
                continue
            for field in ('solved', 'schema_valid', 'json_parse_success'):
                if isinstance(row.get(field), str):
                    row[field] = {'true': True, 'false': False}.get(row[field].lower())
            if isinstance(row.get('status_code'), str):
                row['status_code'] = int(row['status_code']) if row['status_code'].isdigit() else None
            if row.get('maze_name') in mazes:
                rows.append(row)
        samples = {}
        for row in rows:
            name = row['maze_name']
            model = row.get('model_id')
            text_grid = not model and 'textgrid' in run.name
            if text_grid:
                model = 'anthropic:claude-opus-4-7' if run.name.startswith('opus47') else 'anthropic:claude-sonnet-4-6'
            if not model or model.startswith('mock:'):
                skipped.append(f'{run.name}/{name}: unknown model or mock')
                continue
            slug = re.sub(r'[^a-z0-9._-]+', '_', model.lower()).strip('_')
            if model not in samples:
                files = sorted((run/'raw_payload'/slug).glob('*.json'))
                request = json.loads(files[0].read_text()).get('request', {}) if files else {}
                samples[model] = infer_settings(request, run.name, text_grid)
            settings = samples[model]
            identity = json.dumps([model, settings], sort_keys=True)
            key = hashlib.sha256(identity.encode()).hexdigest()[:12]
            if key not in configs:
                configs[key] = dict(id=key, model=model, name=model.split(':', 1)[1], **settings, results={})
            parsed_file = run/'parsed'/slug/f'{name}.json'
            raw_file = run/'raw_text'/slug/f'{name}.txt' if not text_grid else run/'raw_text'/f'{name}.txt'
            pred = None
            if raw_file.exists():
                pred = parse_json_response(raw_file.read_text()).parsed
            elif parsed_file.exists():
                pred = json.loads(parsed_file.read_text())
            error = bool(row.get('error_message') or row.get('error')) or (row.get('status_code') is not None and row['status_code'] >= 400)
            checked = audit(pred, mazes[name], error)
            checked.update(run=run.name, source=str(summary.relative_to(ROOT)),
                           response_source=str(raw_file.relative_to(ROOT)) if raw_file.exists() else str(parsed_file.relative_to(ROOT)),
                           legacy=row.get('solved'), latency=row.get('latency_seconds'),
                           modified=summary.stat().st_mtime, transport_ok=not error,
                           cap_false_negative=(checked['answer_valid'] and row.get('solved') is False
                               and checked['path_valid'] and mazes[name]['accepted_count'] == 50
                               and ''.join(pred['path']) not in annotations[name]['accepted_shortest_paths']))
            if isinstance(pred, dict):
                checked['path'] = pred.get('path') if isinstance(pred.get('path'), list) else []
            usage = row.get('usage')
            if isinstance(usage, str):
                try:
                    usage = json.loads(usage)
                except json.JSONDecodeError:
                    usage = {}
            if isinstance(usage, dict):
                checked['output_tokens'] = output_token_count(usage)
            configs[key]['results'].setdefault(name, []).append(checked)
    for config in configs.values():
        for records in config['results'].values():
            # Never select by score/validity. Keep every rerun accessible.
            records.sort(key=lambda r: (r['transport_ok'], r['modified'], r['run']), reverse=True)
    models = sorted(configs.values(), key=lambda c: (c['name'] != 'gpt-6-astra', c['model'], c['effort'], str(c['cap']), c['protocol']))
    return models, skipped


def main():
    output = ROOT/'path-viewer'
    output.mkdir(exist_ok=True)
    mazes = load_mazes()
    print(f'Checked original image topology and annotations for {len(mazes)} mazes.', flush=True)
    configs, skipped = collect(mazes)
    data = dict(created=datetime.now(timezone.utc).isoformat(), mazes=list(mazes.values()), models=configs,
                policy='Latest saved non-error request per configuration and maze; otherwise latest failed request. All saved reruns remain selectable. Selection never depends on score.',
                skipped=skipped)
    serialized = json.dumps(data, separators=(',', ':'), ensure_ascii=True).replace('</', '<\\/')
    html = (Path(__file__).parent/'viewer.html').read_text().replace('__MAZE_DATA__', serialized)
    (output/'index.html').write_text(html)
    inventory = [{k:v for k,v in c.items() if k != 'results'} | dict(mazes=len(c['results']),
                  ultra=sum(int(n.rsplit('_',1)[1])>100 for n in c['results']),
                  saved_records=sum(map(len,c['results'].values()))) for c in configs]
    (output/'inventory.json').write_text(json.dumps(dict(models=inventory, skipped=skipped), indent=2)+'\n')
    print(json.dumps(inventory, indent=2))
    print(f'Built {output / "index.html"} ({len(html):,} characters)')


if __name__ == '__main__':
    main()
