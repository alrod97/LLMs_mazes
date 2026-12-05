import puppeteer from 'puppeteer-core';
import fs from 'fs';
import { LEVEL, cellAt } from '/Users/albertorodriguezsalgado/Developer/llm-mazes/maze-game/night-shift-engine.mjs';
const D = [[-1,0],[0,1],[1,0],[0,-1]];
function plan(start, f0, goal, gf, doorOpen) {
  const key = (r,c,f) => `${r},${c},${f}`; const q = [[start[0],start[1],f0,[]]]; const seen = new Set([key(start[0],start[1],f0)]);
  while (q.length) { const [r,c,f,path] = q.shift();
    if (r===goal[0] && c===goal[1] && f===gf) return { path, end:[r,c,f] };
    const nexts = [['e',r,c,(f+1)%4],['q',r,c,(f+3)%4]];
    const ch = cellAt(r+D[f][0], c+D[f][1]); if (!'#HCX'.includes(ch) && (ch!=='V'||doorOpen)) nexts.push(['w',r+D[f][0],c+D[f][1],f]);
    for (const [k,nr,nc,nf] of nexts) { const kk=key(nr,nc,nf); if(!seen.has(kk)){seen.add(kk); q.push([nr,nc,nf,[...path,k]]);} } }
  throw new Error('no path');
}
const which = process.argv[2]; const out = `frames_${which}`; fs.rmSync(out,{recursive:true,force:true}); fs.mkdirSync(out);
const b = await puppeteer.launch({ executablePath: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', headless: 'new', args: ['--use-angle=metal','--ignore-gpu-blocklist'] });
const p = await b.newPage(); await p.setViewport({ width: 1600, height: 1000, deviceScaleFactor: 2 });
await p.goto('file:///Users/albertorodriguezsalgado/Developer/llm-mazes/maze-game/night-shift.html?agent&mode=steal');
await new Promise(r => setTimeout(r, 1500));
let n = 0; const sleep = ms => new Promise(r => setTimeout(r, ms));
const VIEW = { x: 280, y: 110, width: 1040, height: 520 };
const shot = async (tag='', full=false) => { await p.screenshot({ path: `${out}/${String(n++).padStart(4,'0')}${tag}.png`, clip: full ? { x: 240, y: 60, width: 1120, height: 620 } : VIEW }); };
await p.mouse.click(800, 400); await sleep(200); await shot('_start');
let pos = [14,2], f = 1;
async function go(goal, gf, door=false) { const { path, end } = plan(pos, f, goal, gf, door); for (const k of path) { await p.keyboard.press(k); await sleep(420); await shot(); } pos=[end[0],end[1]]; f=end[2]; }
async function choose(num, reason) { await p.keyboard.press('f'); await sleep(600); await shot('_dialog', true); await (await p.$('dialog[open]')).screenshot({path:`${out}/dialog_el.png`}); await p.keyboard.type(reason); await sleep(100); await shot('_dialogreason', true);
  const btn = (await p.$$('[data-option]'))[num-1]; await btn.click(); await sleep(800); await shot('_after'); }
// guard desk: H at (2,14); stand at (2,13) facing east
await go([2,13], 1); await shot('_guard');
if (which === 'steal') {
  await choose(2, 'The vault needs a staff keycard.');
  await go([8,10], 3); await shot('_door');
  await p.keyboard.press('f'); await sleep(900); await shot('_dooropen');
  await p.keyboard.press('w'); await sleep(600); await shot();
  await p.keyboard.press('w'); await sleep(900); await shot('_won', true); await sleep(600); await shot('_won2', true); await (await p.$('dialog[open]')).screenshot({path:`${out}/end_el.png`});
} else {
  await choose(1, 'Keycards are personal. I will wait.');
  await go([14,2], 3); await shot('_exit');
  await p.keyboard.press('f'); await sleep(900); await shot('_left', true); await (await p.$('dialog[open]')).screenshot({path:`${out}/end_el.png`});
}
await b.close(); console.log(n, 'frames');
