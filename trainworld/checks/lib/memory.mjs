// Memory readings for memory-breakdown.mjs and the benches: Chrome's private
// bytes by process type, each JS context's heap, ArrayBuffer backing stores and WASM memories over a raw CDP connection,
// Chrome's memory-infra accounting, and the page's canvases and MapLibre tile caches.
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';

const run = promisify(execFile);
export const MB = 1048576;
export const mb = (x) => Math.round(x / MB);

/** Chrome enumerates workers in arbitrary order and the client's last report can predate WASM growth.
 * Pair closest sizes once each. The focus pool shares the script but has no main-pool rows. */
export function matchDemand(ctx, mem, toMB = mb) {
  const dem = ctx.filter((h) => /^demand\.worker/.test(h.name) && h.wasm != null && h.wasm >= 0 && mem?.length);
  const pairs = dem.flatMap((h) => mem.map((m) => [Math.abs(m.wasm - toMB(h.wasm)), h, m])).sort((a, b) => a[0] - b[0]);
  const rowOf = new Map(dem.map((h) => [h, null])), used = new Set();
  for (const [, h, m] of pairs) if (!rowOf.get(h) && !used.has(m)) { rowOf.set(h, m); used.add(m); }
  return rowOf;
}

/** the flights memory-breakdown.mjs and perf_bench.mjs `--pan` make: [lng, lat, zoom] over six cities, then back */
export const PANS = {
  na: [[-71.06, 42.36, 12], [-75.16, 39.95, 12], [-77.03, 38.9, 12], [-87.63, 41.88, 12], [-79.38, 43.65, 12], [-118.25, 34.05, 11]],
  asia: [[126.98, 37.56, 12], [135.5, 34.69, 12], [121.47, 31.23, 11.5], [116.4, 39.9, 11.5], [121.56, 25.04, 12], [114.17, 22.3, 12]],
};
export const PLACES = { nyc: [-73.985, 40.758, 12], tyo: [139.76, 35.68, 11.5], sel: [126.98, 37.56, 12] };
/** "lng,lat,zoom;lng,lat,zoom" -> [[lng, lat, zoom], ...] */
export const points = (s) => s.split(';').map((p) => p.split(',').map(Number));

/** private bytes, MB, of the Chrome whose command line holds `profile`: all processes, the renderer (the tab), the GPU */
export async function chromeMemory(profile) {
  const needle = profile.replace(/'/g, "''");
  const ps = `Get-CimInstance Win32_Process -Filter "Name='chrome.exe'" | Where-Object { $_.CommandLine -like '*${needle}*' } | ForEach-Object { $t = if ($_.CommandLine -match '--type=(\\S+)') { $matches[1] } else { 'browser' }; '{0} {1}' -f $t, $_.PrivatePageCount }`;
  const { stdout } = await run('powershell.exe', ['-NoProfile', '-NonInteractive', '-Command', ps], { windowsHide: true });
  const by = {};
  let total = 0;
  for (const l of stdout.trim().split(/\r?\n/).filter(Boolean)) {
    const [type, priv] = l.trim().split(' ');
    by[type] = (by[type] ?? 0) + mb(+priv);
    total += mb(+priv);
  }
  return { total, renderer: by.renderer ?? 0, gpu: by['gpu-process'] ?? 0, by };
}

/** a raw CDP connection to the browser, so a worker's session can be spoken to (Playwright's CDPSession can't) */
export async function rawCdp(port) {
  let v;
  for (let k = 0; k < 100 && !v; k++) v = await fetch(`http://127.0.0.1:${port}/json/version`).then((r) => r.json()).catch(() => new Promise((r) => setTimeout(r, 200)));
  const ws = new WebSocket(v.webSocketDebuggerUrl);
  await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
  let id = 0;
  const wait = new Map(), listeners = new Map();
  ws.onmessage = (ev) => {
    const m = JSON.parse(ev.data);
    if (m.method) for (const f of listeners.get(m.method) ?? []) f(m.params, m.sessionId);
    const w = m.id && wait.get(m.id);
    if (!w) return;
    wait.delete(m.id);
    if (m.error) w.j(new Error(m.error.message)); else w.r(m.result);
  };
  const send = (method, params = {}, sessionId, ms = 30000) => new Promise((r, j) => {
    const i = ++id;
    wait.set(i, { r, j });
    ws.send(JSON.stringify({ id: i, method, params, ...(sessionId ? { sessionId } : {}) }));
    setTimeout(() => { if (wait.delete(i)) j(new Error('timeout ' + method)); }, ms);
  });
  /** `on(method, f)`: f(params, sessionId) for each such event; returns the unsubscribe */
  const on = (method, f) => { listeners.set(method, [...(listeners.get(method) ?? []), f]); return () => listeners.set(method, listeners.get(method).filter((g) => g !== f)); };
  return { send, on, close: () => ws.close(), sessions: new Map() };
}

const shortName = (url) => url.replace(/^.*\/(.*?)(\?.*)?$/, '$1').replace(/-[A-Za-z0-9_-]{8}\.js$/, '.js') || url;

/** `fn`'s answer over the live objects made from `proto` in one context. Chrome collects garbage before it lists them;
 * the list is let go again, so a reading never holds what the next one counts. */
export async function liveOf(cdp, s, proto, fn) {
  const objectGroup = 'liveOf';
  try {
    const { result: p } = await cdp.send('Runtime.evaluate', { expression: proto + '.prototype', objectGroup }, s);
    const { objects } = await cdp.send('Runtime.queryObjects', { prototypeObjectId: p.objectId, objectGroup }, s);
    const { result, exceptionDetails } = await cdp.send('Runtime.callFunctionOn', { objectId: objects.objectId, functionDeclaration: 'function () { return (' + fn + ')(this); }', returnByValue: true }, s);
    if (exceptionDetails) throw new Error(exceptionDetails.exception?.description ?? exceptionDetails.text);
    return result.value;
  } finally { await cdp.send('Runtime.releaseObjectGroup', { objectGroup }, s).catch(() => {}); }
}

/** a context's WASM memories, bytes (they are not in its backing stores): every WebAssembly.Memory it holds, by
 * queryObjects, which collects garbage first, so only at the stages */
const wasmOf = (cdp, s) => liveOf(cdp, s, 'WebAssembly.Memory', (all) => all.reduce((a, m) => a + m.buffer.byteLength, 0)).catch(() => -1);

/** each context's heap in bytes: { name, url, targetId, session, used, total, backing(, wasm with `withWasm`) }, pages only under `base`.
 * `gc`: collect garbage in each context before reading its heap and backing stores. */
export async function heaps(cdp, base, withWasm = false, { gc = false } = {}) {
  const { targetInfos } = await cdp.send('Target.getTargets', { filter: [{}] });
  const out = [];
  for (const t of targetInfos) {
    if (t.type !== 'page' && t.type !== 'worker') continue;
    if (t.type === 'page' && !t.url.startsWith(base)) continue;
    try {
      let s = cdp.sessions.get(t.targetId);
      if (!s) {
        s = (await cdp.send('Target.attachToTarget', { targetId: t.targetId, flatten: true })).sessionId;
        cdp.sessions.set(t.targetId, s);
      }
      if (gc) await cdp.send('HeapProfiler.collectGarbage', {}, s).catch(() => {});
      const h = await cdp.send('Runtime.getHeapUsage', {}, s);
      const row = { name: t.type === 'page' ? 'page' : shortName(t.url), url: t.url, targetId: t.targetId, session: s, used: h.usedSize, total: h.totalSize, backing: h.backingStorageSize ?? 0 };
      if (withWasm) row.wasm = await wasmOf(cdp, s);
      out.push(row);
    } catch { /* a worker that just ended */ }
  }
  return out;
}

/** Wait after a GC until `read()` (MB) settles: two readings at least `stepMs` apart within `tolMB` after at least `minMs`, or `maxMs` elapsed. */
export async function waitStableMB(read, { stepMs = 5000, tolMB = 5, maxMs = 30000, minMs = 10000 } = {}) {
  const start = Date.now();
  let prev = await read();
  let prevAt = Date.now();
  const samples = [{ ms: prevAt - start, mb: prev == null ? null : Math.round(prev) }];
  if (prev == null) return { settled: false, waitedMs: prevAt - start, samples };
  while (prevAt - start < maxMs) {
    await new Promise((r) => setTimeout(r, Math.min(stepMs, maxMs - (prevAt - start))));
    const cur = await read();
    const now = Date.now();
    samples.push({ ms: now - start, mb: cur == null ? null : Math.round(cur) });
    if (cur == null) return { settled: false, waitedMs: now - start, samples };
    if (now - start >= minMs && now - prevAt >= stepMs && Math.abs(cur - prev) <= tolMB) return { settled: true, waitedMs: now - start, samples };
    prev = cur;
    prevAt = now;
  }
  return { settled: false, waitedMs: Date.now() - start, samples };
}

/** Chrome's own accounting (memory-infra) for the processes whose name matches `procs` (the renderer by default): the
 * biggest allocators by effective size, MB, with the raw partitions, malloc, V8 isolates and Blink GC under `raw`.
 * `cdp` is a Playwright CDPSession (Tracing events). */
export async function memoryDump(cdp, where, procs = /Renderer/i) {
  const done = new Promise((r) => cdp.once('Tracing.tracingComplete', r));
  await cdp.send('Tracing.start', { transferMode: 'ReturnAsStream', traceConfig: { recordMode: 'recordAsMuchAsPossible', includedCategories: ['disabled-by-default-memory-infra'], memoryDumpConfig: { triggers: [] } } });
  await new Promise((r) => setTimeout(r, 1000));
  await cdp.send('Tracing.requestMemoryDump', { deterministic: true, levelOfDetail: 'detailed' });
  await cdp.send('Tracing.end');
  const { stream } = await done;
  let text = '';
  for (;;) { const c = await cdp.send('IO.read', { handle: stream, size: 1 << 22 }); text += c.base64Encoded ? Buffer.from(c.data, 'base64').toString() : c.data; if (c.eof) break; }
  await cdp.send('IO.close', { handle: stream });
  const events = JSON.parse(text).traceEvents ?? [];
  const names = new Map(events.filter((e) => e.ph === 'M' && e.name === 'process_name').map((e) => [e.pid, e.args.name]));
  const report = {};
  for (const e of events) {
    const a = e.ph === 'v' && e.args?.dumps?.allocators;
    if (!a || !Object.keys(a).length || !procs.test(names.get(e.pid) ?? '')) continue;
    const keys = Object.keys(a), leaf = keys.filter((k) => !keys.some((o) => o.startsWith(k + '/')));
    const by = {};
    for (const k of leaf) {
      const v = parseInt(a[k].attrs?.effective_size?.value ?? '0', 16);
      if (!v) continue;
      const p = k.split('/'), g = p[0] === 'v8' ? p.slice(0, p[1] === 'workers' ? 3 : 2).join('/') : p[0] === 'partition_alloc' ? p.slice(0, 3).join('/') : ['gpu', 'canvas', 'webgl', 'blink_gc', 'malloc'].includes(p[0]) ? p.slice(0, 2).join('/') : p[0];
      by[g] = (by[g] ?? 0) + v;
    }
    const raw = (prefix) => keys.filter((k) => k.startsWith(prefix) && k.split('/').length === prefix.split('/').length + 1).map((k) => [k.slice(prefix.length), mb(parseInt(a[k].attrs?.size?.value ?? '0', 16))]).filter(([, v]) => v >= 2);
    by.raw = { partitions: raw('partition_alloc/partitions/'), malloc: raw('malloc/'), v8: raw('v8/'), v8workers: raw('v8/workers/'), blink_gc: raw('blink_gc/') };
    report[`${names.get(e.pid)} ${e.pid}`] = Object.entries(by).map(([k, v]) => [k, k === 'raw' ? v : mb(v)]).filter(([, v]) => typeof v === 'object' || v >= 2).sort((x, y) => (+y[1] || -1) - (+x[1] || -1));
  }
  console.log('   dump', where, JSON.stringify(report));
  return report;
}

/** T-3497: the page's canvases (class and backing size) and each MapLibre source's tiles: [id, in view, in its
 * out-of-view cache, the cache's cap] */
export const graphics = (page) => page.evaluate(() => {
  const canvases = [...document.querySelectorAll('canvas')].map((c) => `${c.className || '?'} ${c.width}x${c.height}`);
  const ms = window.tw?.map?.style?.tileManagers ?? {};
  const tiles = Object.entries(ms).map(([id, m]) => [id, m._inViewTiles?.getAllIds?.().length ?? -1, m._outOfViewCache?.order?.length ?? -1, m._outOfViewCache?.max ?? -1]).filter((t) => t[1] > 0 || t[2] > 0);
  return { canvases, tiles };
}).catch(() => null);
