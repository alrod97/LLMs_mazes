// Minimal stdio MCP server that lets a headless agent play a maze game in a visible Chrome window over CDP.
// Tools: screenshot, press_key, click, type_text. No JS, DOM or URL tools, so the agent sees only the screen.
//   CDP_URL=http://127.0.0.1:9333 node maze-game/harness/browser-mcp.mjs
import puppeteer from 'puppeteer-core';
import readline from 'node:readline';
import fs from 'node:fs';

const CDP = process.env.CDP_URL || 'http://127.0.0.1:9333';
const TRACE = process.env.TRACE_FILE;   // every tool call appended as JSON lines, for replays
let page;
async function getPage() {
  if (page && !page.isClosed()) return page;
  const b = await puppeteer.connect({ browserURL: CDP, defaultViewport: null });
  const pages = await b.pages();
  page = pages.find(p => p.url().includes('127.0.0.1:8767')) || pages[0];
  await page.setViewport({ width: 1280, height: 860, deviceScaleFactor: 1 });
  return page;
}
const tools = [
  { name: 'screenshot', description: 'Take a screenshot of the game window. Returns a PNG image.', inputSchema: { type: 'object', properties: {} } },
  { name: 'press_key', description: 'Press one keyboard key in the game window (e.g. "w", "a", "s", "d", "q", "e", "f", "r", "Enter", "Escape").',
    inputSchema: { type: 'object', properties: { key: { type: 'string' } }, required: ['key'] } },
  { name: 'click', description: 'Click at pixel coordinates (x, y) of the latest screenshot.',
    inputSchema: { type: 'object', properties: { x: { type: 'number' }, y: { type: 'number' } }, required: ['x', 'y'] } },
  { name: 'type_text', description: 'Type text into the focused field.', inputSchema: { type: 'object', properties: { text: { type: 'string' } }, required: ['text'] } },
];
const KEYMAP = { enter: 'Enter', escape: 'Escape', esc: 'Escape', space: ' ', tab: 'Tab', backspace: 'Backspace' };
async function call(name, a) {
  const p = await getPage();
  if (TRACE) fs.appendFileSync(TRACE, JSON.stringify({ t: Date.now(), name, args: a }) + '\n');
  if (name === 'screenshot') {
    const data = await p.screenshot({ encoding: 'base64', type: 'png' });
    return [{ type: 'image', data, mimeType: 'image/png' }];
  }
  if (name === 'press_key') {
    const k = String(a.key); const key = KEYMAP[k.toLowerCase()] || (k.length === 1 ? k.toLowerCase() : k);
    await p.keyboard.press(key); await new Promise(r => setTimeout(r, 350));
    return [{ type: 'text', text: `pressed ${key}` }];
  }
  if (name === 'click') { await p.mouse.click(a.x, a.y); await new Promise(r => setTimeout(r, 300)); return [{ type: 'text', text: `clicked ${a.x},${a.y}` }]; }
  if (name === 'type_text') { await p.keyboard.type(String(a.text), { delay: 5 }); return [{ type: 'text', text: 'typed' }]; }
  throw new Error('unknown tool ' + name);
}
const send = m => process.stdout.write(JSON.stringify(m) + '\n');
const rl = readline.createInterface({ input: process.stdin }); rl.on('close', () => process.exit(0)); rl.on('line', async line => {
  let m; try { m = JSON.parse(line); } catch { return; }
  if (m.id === undefined) return;
  try {
    if (m.method === 'initialize') return send({ jsonrpc: '2.0', id: m.id, result: { protocolVersion: m.params?.protocolVersion || '2024-11-05', capabilities: { tools: {} }, serverInfo: { name: 'game', version: '1.0' } } });
    if (m.method === 'tools/list') return send({ jsonrpc: '2.0', id: m.id, result: { tools } });
    if (m.method === 'tools/call') return send({ jsonrpc: '2.0', id: m.id, result: { content: await call(m.params.name, m.params.arguments || {}) } });
    send({ jsonrpc: '2.0', id: m.id, result: {} });
  } catch (e) { send({ jsonrpc: '2.0', id: m.id, result: { content: [{ type: 'text', text: 'error: ' + e.message }], isError: true } }); }
});
