// Records a 3D replay page (maze-game/replay-*.html) to PNG frames with a fake clock, so every frame is exact.
//   node capture_replay.mjs probe <html>
//   node capture_replay.mjs <html> <outDir> '<segments json>' [cam]
// segments: [[replayFrom, replayTo, seconds], ...] played back to back at 30 fps (replayFrom == replayTo holds).
import puppeteer from 'puppeteer-core';
import fs from 'fs';
const [mode, ...rest] = process.argv.slice(2);
const html = mode === 'probe' ? rest[0] : mode;
const b = await puppeteer.launch({ executablePath: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', headless: 'new',
  args: ['--use-angle=metal', '--ignore-gpu-blocklist', '--allow-file-access-from-files'] });
const p = await b.newPage();
await p.setViewport({ width: 1280, height: 720, deviceScaleFactor: 1.5 });
await p.evaluateOnNewDocument(() => {
  let now = 0; let q = [];
  performance.now = () => now;
  window.requestAnimationFrame = cb => { q.push(cb); return q.length; };
  window.cancelAnimationFrame = () => {};
  window.__tick = ms => { now += ms; const run = q; q = []; run.forEach(cb => cb(now)); };
});
await p.goto('file://' + html);
await p.waitForFunction(() => window.__replay);
if (mode === 'probe') {
  const info = await p.evaluate(() => { const r = window.__replay; return { total: r.total, n: r.steps.length, inputs: r.steps.map(s => s.input), startAt: r.startAt.map(x => +x.toFixed(2)),
    marks: r.steps.map((s, i) => [i, +r.startAt[i].toFixed(2), s.input, s.dialog ? 'DIALOG ' + s.action : '', s.torch ? 'T' : '', s.planks ? 'P' : '', s.won ? 'WON' : '', s.left ? 'LEFT' : '']).filter(x => x[3] || x[6] || x[7] || /USE|F/.test(x[2])) }; });
  console.log(JSON.stringify(info));
  await b.close(); process.exit();
}
const [outDir, segJson, cam = 'follow', opt = ''] = rest;
fs.rmSync(outDir, { recursive: true, force: true }); fs.mkdirSync(outDir, { recursive: true });
await p.addStyleTag({ content: '#controls,#title,#legend,#ending,#toggle-panel{display:none!important} #reasoning{transition:none!important} #reasoning:not(.live){opacity:0} #caption{transition:none!important} #left{top:auto!important;bottom:14px}' });
await p.evaluate(c => window.__replay.setCam(c), cam);
if (opt === 'noreason') await p.addStyleTag({ content: '#reasoning,#caption{display:none!important}' });
const segs = JSON.parse(segJson);
let n = 0;
await p.evaluate(t => { window.__replay.seek(t); for (let i = 0; i < 60; i++) window.__tick(1000 / 30); }, segs[0][0]); // settle camera
let prevZ = segs[0][0];
for (const [a, z, secs] of segs) {
  if (Math.abs(a - prevZ) > 0.5) await p.evaluate((t, c) => { window.__replay.seek(t); window.__replay.setCam(c); window.__tick(1000 / 30); }, a, cam); // jump cut: snap the camera
  prevZ = z;
  const frames = Math.round(secs * 30);
  for (let i = 0; i < frames; i++) {
    const t = a + (z - a) * (i / frames);
    await p.evaluate(t => { window.__replay.seek(t); window.__tick(1000 / 30); }, t);
    await p.screenshot({ path: `${outDir}/${String(n++).padStart(5, '0')}.jpg`, type: 'jpeg', quality: 90 });
  }
}
await b.close();
console.log('frames', n);
