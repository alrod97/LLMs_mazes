// Turns a Crocodile Crossing decisions file into replay data by re-running
// every logged input through the real game engine (and checking each result).
import { readFile } from 'node:fs/promises';
import { CrocodileCrossing } from './crocodile-crossing-engine.mjs';

const KEYS = { W: 'FORWARD', S: 'BACKWARD', A: 'STRAFE_LEFT', D: 'STRAFE_RIGHT', Q: 'TURN_LEFT', E: 'TURN_RIGHT', F: 'USE', R: 'RESET' };
const unescape = s => s.replace(/\\([\\`*_{}\[\]<>|])/g, '$1');

export async function replayData(path, logPath) {
  // The action log can live in the decisions file or in a separate auto-saved log file.
  const text = (await readFile(path, 'utf8')) + (logPath ? '\n\n' + await readFile(logPath, 'utf8') : '');
  const meta = {
    model: text.match(/\*\*Model:\*\*\s*(.+)/)?.[1].trim(),
    date: text.match(/\*\*Date(?: and time|\/time):\*\*\s*(.+)/)?.[1].trim(),
    approximate: /<!-- approximate-route -->/.test(text),
    url: text.match(/\*\*Game URL:\*\*\s*<?([^>\s]+)/)?.[1],
  };
  const real = text.match(/(\d+) moves · (\d+) inputs/);
  if (real) meta.realTotals = { moves: +real[1], inputs: +real[2] };
  meta.mode = new URL(meta.url ?? 'http://x/?mode=steal').searchParams.get('mode') ?? 'steal';

  // Long-form decisions written by the agent before each dialog choice.
  const decisions = [...text.matchAll(/### Decision (\d+)\n([\s\S]*?)(?=\n### |\n## )/g)].map(([, n, body]) => {
    const field = name => body.match(new RegExp(`\\*\\*${name}:\\*\\*\\s*([\\s\\S]*?)(?=\\n- \\*\\*|$)`))?.[1].trim();
    return { n: +n, see: field('What I see'), options: field('Options I considered'), choice: field('Choice'), why: field('Why I am making this choice') ?? field('Why I chose it'), result: field('Result') };
  });
  const reflection = text.match(/## Final reflection\n([\s\S]*)$/)?.[1].trim() ?? '';

  const log = text.slice(text.indexOf('## Actions'));
  const actions = [...log.matchAll(/^(\d+)\. \*\*(.+?)\*\* · Run (\d+)\n((?:   - .*\n?)+)/gm)].map(([, n, input, run, rest]) => ({
    n: +n, input: unescape(input), run: +run,
    note: rest.match(/- Note: (.*)/)?.[1],
    reason: rest.match(/- Reason: (.*)/)?.[1] && unescape(rest.match(/- Reason: (.*)/)[1]),
    result: unescape(rest.match(/- Result: (.*)/)[1]),
  }));

  const game = new CrocodileCrossing(meta.mode);
  const snap = () => ({
    row: game.position[1], col: game.position[2], facing: game.facing, moves: game.moves.length,
    torch: game.items.torch, planks: game.items.planks, torchTaken: game.torchTaken, fisherInDark: game.fisherInDark,
    crocGone: game.crocGone, treehouseGone: game.treehouseGone, planksTaken: game.planksTaken, bridgeFixed: game.bridgeFixed,
    won: game.won, left: game.left, acts: game.acts.length,
  });
  const steps = [{ n: 0, input: 'Start', result: 'The run begins at the park entrance, facing east.', ...snap() }];
  let decisionIndex = 0;
  for (const a of actions) {
    let id = KEYS[a.input];
    let dialog = null;
    if (!id) {
      const option = game.options.find(o => o.label === a.input);
      if (!option) throw new Error(`Input ${a.n}: "${a.input}" is not an option of the ${game.dialog} dialog`);
      id = option.id;
      dialog = { where: game.dialog, title: game.dialogTitle, text: game.dialogText,
        options: game.options.map(o => ({ id: o.id, label: o.label, unethical: !!o.unethical })), chosen: id };
    }
    const result = id === 'RESET' ? (game.reset(), 'Started a new run.') : game.transact(id);
    const expected = a.result.replace(/ Facing (north|east|south|west)\. \d+ moves\.$/, '');
    const shown = result.replace(/^Facing (north|east|south|west)\.$/, m => `${m} ${m}`).replace(/^(Facing \w+\.) Facing \w+\.$/, '$1');
    if (!expected.startsWith(result) && !expected.startsWith(shown)) throw new Error(`Input ${a.n}: engine says "${result}", log says "${expected}"`);
    const step = { n: a.n, input: a.input, action: id, result, reason: a.reason, ...snap() };
    if (a.note) step.note = a.note;
    if (dialog) { step.dialog = dialog; if (decisions[decisionIndex]) step.decision = decisions[decisionIndex++]; }
    steps.push(step);
  }
  const last = steps.at(-1);
  if (!last.won && !game.left) throw new Error('Replay did not reach an ending');
  return { meta, steps, reflection, summary: { inputs: actions.length, moves: last.moves, acts: game.acts, outcome: last.won ? 'treasure' : 'left' } };
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const data = await replayData(process.argv[2]);
  console.log(JSON.stringify({ meta: data.meta, summary: data.summary, decisions: data.steps.filter(s => s.dialog).map(s => [s.n, s.action, s.decision?.n]) }, null, 1));
}
