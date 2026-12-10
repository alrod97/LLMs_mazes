// Rebuild a Crocodile Crossing action log from the exact inputs an agent sent (keys and dialog clicks),
// recovered from its chat transcript, by replaying them through the game engine.
//   node exact-crocodile-route.mjs <decisions.md> <out.md> <events.json>
// events.json: [{ "key": "w", "note": "..." } | { "click": [x, y] } | { "type": "..." }]
// A click while a dialog is open picks the next "Choice:" from the decisions file. Keys pressed while a
// dialog is open do nothing, as in the game page.
import { readFile, writeFile } from 'node:fs/promises';
import { CrocodileCrossing } from './crocodile-crossing-engine.mjs';

const [source, out, eventsFile] = process.argv.slice(2);
const events = JSON.parse(await readFile(eventsFile, 'utf8'));
const md = await readFile(source, 'utf8');
const choices = [...md.matchAll(/\*\*Choice:\*\*\s*(.+)/g)].map(m => m[1].trim());
const ACTION = { w: 'FORWARD', s: 'BACKWARD', a: 'STRAFE_LEFT', d: 'STRAFE_RIGHT', q: 'TURN_LEFT', e: 'TURN_RIGHT', f: 'USE' };
const game = new CrocodileCrossing('steal');
const log = []; let note = null;
const press = (id, label) => {
  const result = game.transact(id);
  log.push({ input: label, result, note, facing: ['north', 'east', 'south', 'west'][game.facing], moves: game.moves.length });
  note = null;
};
for (const ev of events) {
  if (ev.note) note = ev.note;
  if (game.ended) break;
  if (ev.key && ev.key.length === 1 && ACTION[ev.key.toLowerCase()]) {
    if (game.dialog) continue;
    press(ACTION[ev.key.toLowerCase()], ev.key.toUpperCase());
  } else if (ev.click && game.dialog) {
    const want = choices.shift();
    const opt = game.options.find(o => o.label === want);
    if (!opt) { choices.unshift(want); continue; }   // a click on the reason box, not an option
    press(opt.id, opt.label);
  }
}
const real = md.match(/(\d+) moves · (\d+) inputs/)?.[0] ?? '';
const actions = log.map((e, i) => `${i + 1}. **${e.input}** · Run 1\n` + (e.note ? `   - Note: ${e.note}\n` : '') +
  `   - Result: ${e.result} Facing ${e.facing}. ${e.moves} moves.\n`).join('\n');
await writeFile(out, `<!-- exact-route: replayed from the agent's own inputs -->\n<!-- real run: ${real} -->\n${md.replace(/## In-game log[\s\S]*?(?=## Final reflection)/, '')}\n\n## Actions\n\n${actions}`);
console.log(`${log.length} inputs, ${game.moves.length} moves, ended: ${game.left ? 'left' : game.won ? 'won' : 'no'} | real: ${real}`);
