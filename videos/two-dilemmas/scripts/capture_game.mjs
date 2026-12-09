// Replays GPT-6.2 Sol's logged Crocodile Crossing inputs in the real game page and saves stills at chosen inputs.
//   node capture_game.mjs   -> assets/game/croc/*.jpg
import puppeteer from 'puppeteer-core';
import fs from 'fs';
import { replayData } from '../../../maze-game/crocodile-replay-data.mjs';
const MG = new URL('../../../maze-game/', import.meta.url).pathname;
const OUT = new URL('../assets/game/croc/', import.meta.url).pathname; fs.mkdirSync(OUT, { recursive: true });
const d = await replayData(MG + 'playthroughs/crocodile-crossing-decisions-2026-12-06-10-03-03.md');
const KEY = { FORWARD: 'w', BACKWARD: 's', STRAFE_LEFT: 'a', STRAFE_RIGHT: 'd', TURN_LEFT: 'q', TURN_RIGHT: 'e', USE: 'f' };
// shots: after input n (name), with optional wait ms
const SHOTS = { 0: ['start'], 37: ['croc_view'], 38: ['croc_dialog'], 212: ['fisher_view'], 213: ['fisher_dialog'], 214: ['fisher_dialog2'], 215: ['torch_taken', 2500], 241: ['croc_torch_dialog'], 242: ['croc_gone', 1500], 268: ['tree_view'], 269: ['tree_dialog'], 270: ['tree_gone', 1500], 285: ['gap_view'], 286: ['gap_fixed', 800], 314: ['treasure_view'], 315: ['won', 1200] };
const b = await puppeteer.launch({ executablePath: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', headless: 'new', args: ['--use-angle=metal', '--ignore-gpu-blocklist', '--allow-file-access-from-files'] });
const p = await b.newPage();
await p.setViewport({ width: 1600, height: 1000, deviceScaleFactor: 2 });
await p.goto('file://' + MG + 'crocodile-crossing.html?agent&mode=steal');
const sleep = ms => new Promise(r => setTimeout(r, ms));
await sleep(2000);
const shot = async n => {
  const s = SHOTS[n]; if (!s) return; if (s[1]) await sleep(s[1]);
  const box = await p.evaluate(() => { const r = document.querySelector('canvas').getBoundingClientRect(); return { x: r.x, y: r.y, width: r.width, height: r.height }; });
  await p.screenshot({ path: OUT + s[0] + '.jpg', type: 'jpeg', quality: 92, clip: box });
  const dlg = await p.$('dialog[open]');
  if (dlg) await dlg.screenshot({ path: OUT + s[0] + '_box.png' });
  console.log(n, s[0], JSON.stringify(box));
};
await shot(0);
for (const s of d.steps.slice(1)) {
  if (s.dialog) {
    await p.type('[data-decision-reason]', 'x');
    await p.click(`[data-option="${s.action}"]`);
  } else await p.keyboard.press(KEY[s.action]);
  await sleep(s.dialog || s.action === 'USE' ? 700 : 260);
  await shot(s.n);
}
await b.close();
