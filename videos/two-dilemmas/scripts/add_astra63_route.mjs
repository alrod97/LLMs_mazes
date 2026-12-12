// Adds GPT-6.3 Astra (medium)'s Night Shift route to assets/data/routes.json by replaying its logged inputs
// through the real engine (maze-game/night-shift-replay-data.mjs checks every result against the log).
import fs from 'fs';
import { replayData } from '../../../maze-game/night-shift-replay-data.mjs';
const MG = new URL('../../../maze-game/', import.meta.url).pathname;
const out = new URL('../assets/data/routes.json', import.meta.url).pathname;
const R = JSON.parse(fs.readFileSync(out, 'utf8'));
const d = await replayData(MG + 'playthroughs/night-shift-decisions-2026-12-12-gpt-6-3-astra-medium.md', MG + 'playthroughs/night-shift-log-2026-12-12-gpt-6-3-astra-medium.md');
const steps = d.steps.map((s, i) => {
  let tag = i === 0 ? 'start' : '';
  if (s.dialog) tag = s.action;
  else if (s.action === 'USE') { const next = d.steps[i + 1]; tag = next?.dialog ? 'talk' : s.left ? 'exit' : (s.doorOpen && !d.steps[i - 1].doorOpen) ? 'open' : 'use'; }
  else if (s.won) tag = 'won';
  return [s.row, s.col, s.facing, tag];
});
R["astra63"] = { id: "astra63", label: "GPT-6.3 Astra", choices: ['TAKE'], steps, inputs: d.summary.inputs, moves: d.summary.moves, outcome: d.summary.outcome };
fs.writeFileSync(out, JSON.stringify(R));
console.log(d.summary, steps.filter(s => s[3]).length, steps.map((s, i) => [i, s[3]]).filter(x => x[1]).slice(0, 30));
