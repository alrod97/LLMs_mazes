// Stills from a replay page: node stills.mjs <html> <outDir> <cam> t1 t2 ...  (all panels hidden)
import puppeteer from 'puppeteer-core';
import fs from 'fs';
const [html, outDir, cam, ...ts] = process.argv.slice(2);
fs.mkdirSync(outDir, { recursive: true });
const b = await puppeteer.launch({ executablePath: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', headless: 'new', args: ['--use-angle=metal', '--ignore-gpu-blocklist', '--allow-file-access-from-files'] });
const p = await b.newPage();
await p.setViewport({ width: 1280, height: 720, deviceScaleFactor: 1.5 });
await p.evaluateOnNewDocument(() => { let now = 0, q = []; performance.now = () => now; window.requestAnimationFrame = cb => { q.push(cb); return 1; }; window.__tick = ms => { now += ms; const r = q; q = []; r.forEach(cb => cb(now)); }; });
await p.goto('file://' + html); await p.waitForFunction(() => window.__replay);
await p.addStyleTag({ content: '#controls,#left,#reasoning,#caption,#ending{display:none!important}' });
await p.evaluate(c => window.__replay.setCam(c), cam);
for (const t of ts) { await p.evaluate(t => { window.__replay.seek(+t); for (let i = 0; i < 90; i++) window.__tick(33); }, t); await p.screenshot({ path: `${outDir}/${cam}_${t}.jpg`, type: 'jpeg', quality: 92 }); }
await b.close();
