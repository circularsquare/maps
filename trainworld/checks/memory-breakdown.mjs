// T-5382 stage 0: where a game's memory lives (docs/memory-breakdown.md), by Chrome process, JS context and worker role,
// at a save's load peak, 30 s after its final, and after flying across several cities; a focus city alone against the
// same city inside a big save is the T-5382 scorecard (`compare`). Measure only: it changes no game code.
//   node trainworld/checks/memory-breakdown.mjs <save file | nyc | tyo | na | asia | new> [--focus nyc|tyo|sel|<lng,lat,zoom>]
//        [--pan na|asia|<lng,lat,zoom;...>] [--label name] [--qs "demandWorkers=2&..."] [--edit] [--snap] [--no-dump] [--port n]
//   node trainworld/checks/memory-breakdown.mjs compare <alone label> <big label>
// Its own Vite (dev server: about 30 MB a context above production, T-2485) and a headless Chrome with a throwaway
// profile, 1400 x 900, pinned to TW_CORES_WANT cores (default 4) claimed by launchChrome; `?demandWorkers=auto`, so the
// page's own pool rule runs (`--qs` overrides). --snap adds a heap snapshot summary of the page and the clock worker
// (lib/heapsnap.mjs); --edit adds a train count edit to see whether the figures on screen (`ShownStore`) fill.
// Writes artifacts/trainworld/t5382/<label>.json.
import { readFile, writeFile, mkdir } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { ARTIFACTS, GL, MAPS, REAL_SAVE, collectErrors, demandFinal, importSave, launchChrome, startVite } from './lib.mjs';
import { chromeMemory, graphics, heaps, mb, memoryDump, rawCdp } from './lib/memory.mjs';
import { summarise, takeSnapshot } from './lib/heapsnap.mjs';

const OUT = join(ARTIFACTS, 't5382');
const SAVES = { nyc: REAL_SAVE, tyo: join(MAPS, 'trainworld/data/packs/real/tyo.save'), na: join(MAPS, 'artifacts/trainworld/saves/na-day-491.save'), asia: join(MAPS, 'artifacts/trainworld/t3600-asianita-1852.save') };
const PLACES = { nyc: [-73.985, 40.758, 12], tyo: [139.76, 35.68, 11.5], sel: [126.98, 37.56, 12] };
const PANS = {
  na: [[-71.06, 42.36, 12], [-75.16, 39.95, 12], [-77.03, 38.9, 12], [-87.63, 41.88, 12], [-79.38, 43.65, 12], [-118.25, 34.05, 11]],
  asia: [[126.98, 37.56, 12], [135.5, 34.69, 12], [121.47, 31.23, 11.5], [116.4, 39.9, 11.5], [121.56, 25.04, 12], [114.17, 22.3, 12]],
};
const points = (s) => s.split(';').map((p) => p.split(',').map(Number));

// ---- the buckets every stage is read into, MB
const sum = (xs, f) => xs.reduce((a, x) => a + Math.max(0, f(x) ?? 0), 0);
/** sets each context's `role`: the page, the clock worker, a demand worker by its row in the client's `memory()`,
 * MapLibre's workers, or another worker by its file. A demand worker's WASM grows between `heaps()` and `memory()`, so
 * contexts and rows are paired greedily by the closest WASM MB, each row once; a context left without a row is the
 * focus pool's (a pool of its own runs beside the rows only while it has work) */
export function assignRoles(ctx, mem) {
  const dem = ctx.filter((h) => /^demand\.worker/.test(h.name) && h.wasm >= 0 && mem?.length);
  const pairs = dem.flatMap((h) => mem.map((m) => [Math.abs(m.wasm - mb(h.wasm)), h, m])).sort((a, b) => a[0] - b[0]);
  const rowOf = new Map(), used = new Set();
  for (const [, h, m] of pairs) if (!rowOf.has(h) && !used.has(m)) { rowOf.set(h, m); used.add(m); }
  for (const h of ctx) {
    if (h.name === 'page') h.role = 'page';
    else if (/^clock\.worker/.test(h.name)) h.role = 'clock';
    else if (/maplibre/i.test(h.name)) h.role = 'maplibre';
    else if (/^demand\.worker/.test(h.name)) h.role = !dem.includes(h) ? 'demand' : !rowOf.has(h) ? 'demand focus pool' : rowOf.get(h).aux ? 'demand aux' : 'demand solving';
    else h.role = 'other';
  }
  return ctx;
}
export function buckets(s) {
  const by = (r) => s.ctx.filter((c) => c.role === r);
  const js = (r) => mb(sum(by(r), (c) => c.used)), buf = (r) => mb(sum(by(r), (c) => c.backing)), wasm = (r) => mb(sum(by(r), (c) => c.wasm));
  const inHeaps = sum(s.ctx, (c) => c.used + c.backing + Math.max(0, c.wasm ?? 0));
  const committed = sum(s.ctx, (c) => c.total + c.backing + Math.max(0, c.wasm ?? 0));
  // (the load's samples read no WASM, which collects garbage: there the demand workers' come from the client's own report)
  const read = s.ctx.some((c) => c.wasm !== undefined), mem = s.demand?.mem ?? [];
  const solving = mem.filter((m) => !m.aux), aux = mem.filter((m) => m.aux);
  const demandJs = mb(sum(s.ctx.filter((c) => c.role.startsWith('demand')), (c) => c.used + c.backing));
  return [
    ['all processes', s.total], ['renderer (the tab)', s.renderer], ['GPU process', s.gpu], ['browser + utility', s.total - s.renderer - s.gpu],
    ['page JS', js('page')], ['page ArrayBuffers', buf('page')],
    ['clock JS', js('clock')], ['clock ArrayBuffers', buf('clock')], ['clock WASM', read ? wasm('clock') : -1],
    ['solving WASM', read ? wasm('demand solving') : sum(solving, (m) => m.wasm)], ['solving live (allocator)', sum(solving, (m) => m.heap)],
    ['aux WASM', read ? wasm('demand aux') : sum(aux, (m) => m.wasm)], ['aux live (allocator)', sum(aux, (m) => m.heap)],
    ['focus pool WASM', wasm('demand focus pool')], ['demand workers JS + buffers', demandJs],
    ['MapLibre workers JS + buffers', js('maplibre') + buf('maplibre')], ['other workers JS + buffers + WASM', js('other') + buf('other') + wasm('other')],
    ['renderer outside heaps (V8 used)', s.renderer - mb(inHeaps)], ['renderer outside heaps (V8 committed)', s.renderer - mb(committed)],
  ];
}

async function compare(a, b) {
  const [A, B] = await Promise.all([a, b].map((l) => readFile(join(OUT, `${l}.json`), 'utf8').then(JSON.parse)));
  for (const st of ['load peak', 'settled', 'after pan']) {
    const x = A.stages.find((s) => s.where === st), y = B.stages.find((s) => s.where === st);
    if (!x || !y) continue;
    // (roles re-derived from the saved contexts, so a file measured with an older matching rule compares the same)
    for (const s of [x, y]) assignRoles(s.ctx, s.demand?.mem);
    console.log(`\n${st}: ${a} -> ${b}, MB (delta = above the city alone)`);
    const bx = new Map(buckets(x)), rows = buckets(y);
    for (const [k, v] of rows) console.log(`  ${k.padEnd(38)} ${String(bx.get(k)).padStart(6)} ${String(v).padStart(6)} ${(v - bx.get(k) >= 0 ? '+' : '') + (v - bx.get(k))}`);
  }
}

// ---- one run
async function run(args) {
  const opt = { focus: null, pan: null, label: null, qs: '', edit: false, snap: false, dump: true, port: 6300 + Math.floor(Math.random() * 90) };
  const what = args[0];
  for (let i = 1; i < args.length; i++) {
    const a = args[i];
    if (a === '--edit') opt.edit = true; else if (a === '--snap') opt.snap = true; else if (a === '--no-dump') opt.dump = false;
    else if (['--focus', '--pan', '--label', '--qs', '--port'].includes(a)) opt[a.slice(2)] = args[++i];
    else throw new Error('unknown argument ' + a);
  }
  const file = what === 'new' ? null : SAVES[what] ?? resolve(what);
  if (file && !existsSync(file)) throw new Error('no save at ' + file);
  const focus = opt.focus ? PLACES[opt.focus] ?? points(opt.focus)[0] : null;
  const pans = opt.pan ? PANS[opt.pan] ?? points(opt.pan) : null;
  const label = opt.label ?? `${what.replace(/^.*[\\/]|\.save$/g, '')}${opt.focus ? '-' + opt.focus : ''}`;
  if (+opt.port === 8800) throw new Error('8800 is the shared game server');
  process.env.TW_CORES_WANT ??= '4';
  await mkdir(OUT, { recursive: true });

  const vite = await startVite(opt.port);
  const cdpPort = 9300 + Math.floor(Math.random() * 500);
  const chrome = await launchChrome({ prefix: 'tw-t5382-', args: [...GL, `--remote-debugging-port=${cdpPort}`] });
  const raw = await rawCdp(cdpPort);
  const errors = [], stages = [], timeline = [], times = {};
  let stage = 'boot', sampling = true, page = null;
  const t0 = Date.now(), at = () => Math.round((Date.now() - t0) / 1000);
  const demandState = () => page.evaluate(() => {
    const c = window.twDemand?.client;
    if (!c) return null;
    // (`computeN`, `holding`, `cur` are the client's private fields, read for measuring only)
    return { computeN: c.computeN, mem: c.memory?.() ?? [], holding: !!c.holding, curSnap: !!c.cur?.snap, shownBytes: c.shownSnap?.bytes?.() ?? null };
  }).catch(() => null);
  const sampler = (async () => {
    while (sampling) {
      try {
        const [proc, ctx, demand] = await Promise.all([chromeMemory(chrome.profile), heaps(raw, vite.url), page ? demandState() : null]);
        timeline.push({ s: at(), stage, ...proc, demand, ctx: assignRoles(ctx, null).map(({ session, targetId, url, ...c }) => c) });
      } catch { /* the browser is closing */ }
      await new Promise((r) => setTimeout(r, 2000));
    }
  })();

  const measure = async (where, full = true) => {
    const natural = await heaps(raw, vite.url);
    if (full) await raw.send('HeapProfiler.collectGarbage', {}, natural.find((h) => h.name === 'page')?.session).catch(() => {});
    const ctx = full ? await heaps(raw, vite.url, true) : natural;
    const demand = await demandState();
    assignRoles(ctx, demand?.mem);
    const extra = await page.evaluate(() => {
      const w = window.tw?.world?.value, log = window.twDemand?.log ?? [];
      return { lines: w?.save?.lines?.length ?? 0, stations: w?.save?.stations?.length ?? 0, zonesOpen: window.twDemand?.client?.opened?.size ?? null, lastSolve: log.length ? { version: log.at(-1).version, snap: !!log.at(-1).snap, cities: log.at(-1).cities?.length } : null };
    }).catch(() => null);
    const s = { where, s: at(), ...(await chromeMemory(chrome.profile)), demand, ...extra, gfx: await graphics(page), naturalPage: natural.filter((h) => h.name === 'page').map((h) => [mb(h.used), mb(h.backing)])[0] };
    s.ctx = ctx.map(({ session, targetId, url, ...c }) => c);
    if (full && opt.dump) s.dump = await memoryDump(await chrome.ctx.newCDPSession(page), where, /Renderer|GPU/i).catch((e) => String(e));
    if (full && opt.snap) {
      s.snap = {};
      for (const c of ctx.filter((c) => c.role === 'page' || c.role === 'clock')) s.snap[c.role] = summarise(await takeSnapshot(raw, c.session));
    }
    stages.push(s);
    console.log(`${where} at ${s.s} s:`, buckets(s).map(([k, v]) => `${k} ${v}`).join(', '));
    return s;
  };

  try {
    page = await chrome.ctx.newPage();
    collectErrors(page, errors, /favicon|openfreemap|AJAXError/, /maplibre-gl/);
    const q = new URLSearchParams('debug=1&new=1&paused=0&demandWorkers=auto');
    for (const [k, v] of new URLSearchParams(opt.qs)) q.set(k, v);
    await page.goto(`${vite.url}?${q}`);
    await page.waitForFunction(() => window.tw?.world?.value && window.twDemand?.client, undefined, { timeout: 240000 });
    await demandFinal(page, { timeout: 300000, strict: false });
    await measure('new game', !file);
    if (file) {
      stage = 'load';
      const tLoad = Date.now();
      await importSave(page, await readFile(file));
      await page.waitForFunction(() => (window.tw.world.value?.save?.lines?.length ?? 0) > 0, undefined, { timeout: 600000, polling: 500 });
      times.network = (Date.now() - tLoad) / 1000;
      if (focus) await page.evaluate(([c, z]) => { window.tw.map.jumpTo({ center: c, zoom: z }); }, [focus.slice(0, 2), focus[2]]);
      await demandFinal(page, { timeout: 1800000, lines: 0, held: true, polling: 1000 });
      times.final = (Date.now() - tLoad) / 1000;
      const peak = timeline.filter((t) => t.stage === 'load').reduce((a, t) => (!a || t.total > a.total ? t : a), null);
      if (peak) stages.push({ ...peak, where: 'load peak' });
      stage = 'settle';
      await page.waitForTimeout(30000);
      await measure('settled');
    }
    if (pans) {
      stage = 'pan';
      for (const p of [...pans, ...(focus ? [focus] : [])]) {
        await page.evaluate(([c, z]) => { window.tw.map.jumpTo({ center: c, zoom: z }); }, [p.slice(0, 2), p[2]]);
        await page.waitForTimeout(6000);
        for (const d of [[400, 0], [0, 300], [-400, 0]]) { await page.evaluate((d) => { window.tw.map.panBy(d, { duration: 800 }); }, d); await page.waitForTimeout(2500); }
      }
      await page.waitForTimeout(30000);
      await measure('after pan');
    }
    if (opt.edit) {
      stage = 'edit';
      const e = await page.evaluate(async () => {
        const ls = window.tw.world.value.save.lines, l = ls.reduce((a, b) => ((b.stops?.length ?? 0) > (a?.stops?.length ?? 0) ? b : a), null);
        const r = await window.tw.client.edit({ op: 'setTrainCount', line: l.num, trains: [6, 4, 3] });
        return { line: l.num, ok: r?.ok ?? null };
      });
      await page.waitForTimeout(20000);
      const s = await measure('20 s into an edit', false);
      console.log(`edit on line ${e.line} (ok ${e.ok}): split pool ${s.demand?.holding}, last solve v${s.lastSolve?.version} snap ${s.lastSolve?.snap}, ShownStore ${s.demand?.shownBytes} bytes`);
    }
    console.log('times (s from the import)', JSON.stringify(times), '| errors', errors.length, errors.slice(0, 3).join(' | '));
  } catch (e) {
    console.log('FAILED', String(e).slice(0, 400));
    process.exitCode = 1;
  } finally {
    sampling = false;
    await sampler;
    await writeFile(join(OUT, `${label}.json`), JSON.stringify({ label, save: file, focus, pans, qs: opt.qs, times, stages, timeline, errors }, null, 1));
    console.log('wrote', join(OUT, `${label}.json`));
    raw.close();
    await chrome.close();
    vite.child.kill();
  }
}

const args = process.argv.slice(2);
if (!args.length) console.log('usage: see the header of trainworld/checks/memory-breakdown.mjs');
else if (args[0] === 'compare') await compare(args[1], args[2]);
else {
  await run(args);
  // Vite's npm/cmd child keeps handles open on Windows after kill(), so the process is ended here, not left to drain
  process.exit(process.exitCode ?? 0);
}
