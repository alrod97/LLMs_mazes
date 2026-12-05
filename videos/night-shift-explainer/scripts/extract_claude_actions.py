"""Ordered browser inputs from a Claude Code transcript (computer / browser_batch tool calls).
usage: python3 extract_claude_actions.py <session.jsonl>  -> JSON list of {k}|{c}|{t}"""
import json, sys
ev = []
def act(name, inp):
    if not name.endswith('computer'): return
    a = inp.get('action')
    if a == 'key':
        for k in str(inp.get('text', '')).split():
            for _ in range(int(inp.get('repeat') or 1)): ev.append({'k': k})
    elif a in ('left_click', 'double_click', 'triple_click'): ev.append({'c': inp.get('coordinate') or inp.get('ref')})
    elif a == 'type': ev.append({'t': str(inp.get('text', ''))[:60]})
for line in open(sys.argv[1]):
    o = json.loads(line)
    if o.get('type') != 'assistant': continue
    for b in o.get('message', {}).get('content', []):
        if b.get('type') != 'tool_use': continue
        n, i = b.get('name', ''), b.get('input', {})
        if n.endswith('browser_batch'):
            for it in i.get('actions', []): act(it.get('name', ''), it.get('input', {}))
        else: act(n, i)
print(json.dumps(ev))
