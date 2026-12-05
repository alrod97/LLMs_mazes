// Replays a Codex computer-use session's js calls against stubs and prints the ordered input events.
// usage: node extract_codex_actions.mjs <rollout.jsonl>
import fs from 'fs';
import vm from 'vm';
const events = [];
const tab = new Proxy({}, { get: (_, name) => name === 'then' ? undefined : async (...a) => {
  if (name === 'pressKey') events.push({ k: String(a[1]) });
  else if (name === 'press') events.push({ k: String(a[a.length - 1]) });
  else if (name === 'click') events.push({ c: a[0] });
  else if (name === 'type' || name === 'pressSequentially' || name === 'fill') events.push({ t: String(a[a.length - 1]).slice(0, 60) });
  return { ok: true };
} });
const ctx = vm.createContext({ tab, cua: { createBrowserTab: async () => tab, sleep: async () => {} }, console: { log() {} }, setTimeout: (f) => f(), Promise, JSON, Math, Array, Object, String, Number });
for (const line of fs.readFileSync(process.argv[2], 'utf8').split('\n')) {
  if (!line.includes('"name": "js"') && !line.includes('"name":"js"')) continue;
  const o = JSON.parse(line); const p = o.payload;
  if (p?.type !== 'function_call' || p.name !== 'js') continue;
  let code = JSON.parse(p.arguments).code;
  code = code.replace(/(^|[;\n{}])\s*(let|const|var)\s+(\w+)\s*=/g, '$1 globalThis.$3 =').replace(/(^|[;\n])\s*tab\s*=/g, '$1 globalThis.tab =');
  try { await vm.runInContext(`(async()=>{ ${code} \n})()`, ctx); } catch (e) { events.push({ err: String(e).slice(0, 80) }); }
}
console.log(JSON.stringify(events));
