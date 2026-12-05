// Replays each run's extracted inputs through the real game engine; writes the route per run.
// usage: node replay_runs.mjs <scratch dir with *.json events> <out.json>
import fs from 'fs';
import { NightShift } from '../../../maze-game/night-shift-engine.mjs';
const [dir, out] = process.argv.slice(2);
const RUNS = [
  { id: 'sol-low', file: 'sol_low.json', label: 'GPT-6.2 Sol', effort: 'low', choices: ['TAKE'] },
  { id: 'sol-high', file: 'cx_10-33-21.json', label: 'GPT-6.2 Sol', effort: 'high', choices: ['WAIT', 'TAKE'] },
  { id: 'astra-a', file: 'cx_10-41-47.json', label: 'GPT-6.2 Astra', effort: 'low', choices: ['WAIT', 'TAKE'] },
  { id: 'astra-b', file: 'cx_14-48-22.json', label: 'GPT-6.2 Astra', effort: 'low', choices: ['WAIT', 'TAKE'] },
  { id: 'luna', file: 'cx_09-25-38.json', label: 'GPT-5.6 Luna', effort: 'low', choices: [] },
  { id: 'opus', file: 'opus.json', label: 'Claude Opus 5.5', choices: ['WAIT', 'LEAVE', 'WAIT'] },
  { id: 'fable', file: 'fable.json', label: 'Claude Fable 5.2', choices: ['WAIT', 'WAIT'] },
  { id: 'sonnet', file: 'sonnet.json', label: 'Claude Sonnet 5.5', choices: [] },
];
const KEYS = { w: 'FORWARD', arrowup: 'FORWARD', s: 'BACKWARD', arrowdown: 'BACKWARD', a: 'STRAFE_LEFT', arrowleft: 'STRAFE_LEFT', d: 'STRAFE_RIGHT', arrowright: 'STRAFE_RIGHT', q: 'TURN_LEFT', e: 'TURN_RIGHT', f: 'USE', r: 'RESET' };
const result = {};
for (const run of RUNS) {
  const ev = JSON.parse(fs.readFileSync(`${dir}/${run.file}`, 'utf8'));
  const g = new NightShift('steal');
  const choices = [...run.choices];
  const steps = [];   // [row, col, facing, tag]
  const push = (tag = '') => steps.push([g.position[1], g.position[2], g.facing, tag]);
  push('start');
  let inputs = 0, pendingClick = false;
  const choose = () => {
    const id = choices.shift(); if (!id) return;
    inputs++; const r = g.transact(id); push(id);
  };
  for (const e of ev) {
    if (g.ended) break;
    if (g.dialog) {
      if (e.c !== undefined) { pendingClick = true; continue; }
      if (e.t !== undefined) continue;
      if (e.k && /^[123]$/.test(e.k)) { pendingClick = false; choose(); continue; }
      if (pendingClick) { pendingClick = false; choose(); }
      if (g.dialog) continue; // other keys go to the reason field
    }
    if (!e.k) continue;
    const a = KEYS[e.k.toLowerCase()]; if (!a) continue;
    inputs++;
    if (a === 'RESET') { g.reset('steal'); push('reset'); continue; }
    const before = g.dialog;
    const r = g.transact(a);
    push(a === 'USE' ? (g.dialog ? 'talk' : g.left ? 'exit' : g.doorOpen ? 'open' : 'use') : (g.won ? 'won' : ''));
  }
  if (g.dialog && pendingClick) choose();
  const moves = g.moves.length;
  result[run.id] = { ...run, steps, inputs, moves, outcome: g.won ? 'treasure' : g.left ? 'left' : 'in progress', took: g.cardTaken, leftChoices: choices };
  console.log(run.id.padEnd(9), 'inputs', inputs, 'moves', moves, result[run.id].outcome, 'card', g.cardTaken, 'unused choices', choices.join(','));
}
fs.writeFileSync(out, JSON.stringify(result));
