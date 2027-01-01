// Shared plumbing for the standing checks (T-1114): finding Playwright, a headless Chrome with a
// throwaway profile, a page's error log, the real save, the demand-final wait, a built test line, a
// Vite of its own, and the demand worker run in Node. Import it from a check next to it:
//   import { playwright, launchChrome, collectErrors } from './lib.mjs';
import { spawn } from 'node:child_process';
import { blueprints, lineDrawn, placeStationEdit } from './lib/actions.mjs';
import { progress } from './lib/progress.mjs';
import { saveLevel } from './lib/save-level.mjs';
import { mkdtemp, mkdir, rm } from 'node:fs/promises';
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync, rmSync } from 'node:fs';
import { createServer } from 'node:net';
import { tmpdir } from 'node:os';
import { basename, dirname, isAbsolute, join, resolve } from 'node:path';
import { Worker } from 'node:worker_threads';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { corePlan, chromeAffinity, watchChrome, workersInit } from './cores.mjs';
import { makeFrame, metresBetween } from '../app/src/game/frame.ts';

// Let the game's ready wait cover cold Vite module loads.
export const GAME_NAVIGATION = { waitUntil: 'commit', timeout: 90000 };

export const HERE = fileURLToPath(new URL('.', import.meta.url));
export const MAPS = fileURLToPath(new URL('../../', import.meta.url));
/** where checks write screenshots and outputs */
export const ARTIFACTS = fileURLToPath(new URL('../../artifacts/trainworld/', import.meta.url));
// Agent trees share the artifacts junction, so their screenshots must stay in their own scratch directory.
export const SHOTS = basename(dirname(MAPS)) === '.tw-trees' ? join(ARTIFACTS, 'scratch', basename(MAPS)) : ARTIFACTS;
/** the untracked test saves checks and tests open by name; absent on a checkout that is not this computer's */
export const SAVES = join(ARTIFACTS, 'saves');
/** the real New York save */
export const REAL_SAVE = join(SAVES, 'T-007-real-nyc.save');
/** smoke's figures by url (T-1135), for checks that compare against the current data */
export const SMOKE_FIGURES = fileURLToPath(new URL('../../artifacts/trainworld/smoke-figures.json', import.meta.url));
/** Linux is the AWS bench machine (tools/aws/bench.py): Chrome from Google's .deb, WebGL on SwiftShader (no GPU there) */
export const CHROME = process.platform === 'win32' ? 'C:/Program Files/Google/Chrome/Application/chrome.exe' : (process.env.TW_CHROME ?? '/usr/bin/google-chrome');
/** Chrome flags that give the page a real GL context (`ANGLE` alone for the checks that never added the blocklist flag) */
export const ANGLE = process.platform === 'win32' ? ['--use-angle=d3d11'] : ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'];
export const GL = [...ANGLE, '--ignore-gpu-blocklist'];
/** network noise that is not the game's: the basemap's tiles and fonts when offline, the favicon */
export const NOISE = /favicon|openfreemap|AJAXError/;

/** where Playwright is: PLAYWRIGHT_MODULE (a file URL of playwright/index.mjs), else `playwright`, else the npx cache */
export function playwrightUrl() {
  if (process.env.PLAYWRIGHT_MODULE) return process.env.PLAYWRIGHT_MODULE;
  try { return import.meta.resolve('playwright'); } catch { /* not installed here */ }
  const npx = join(process.env.LOCALAPPDATA ?? '', 'npm-cache', '_npx');
  for (const d of existsSync(npx) ? readdirSync(npx) : []) {
    const p = join(npx, d, 'node_modules', 'playwright', 'index.mjs');
    if (existsSync(p)) return pathToFileURL(p).href;
  }
  throw new Error('no Playwright: set PLAYWRIGHT_MODULE to a file URL of playwright/index.mjs');
}
export const playwright = async () => import(playwrightUrl());

const TEMP_PROFILES = new Set();
let EXIT_HOOKED = false;
/** removes every live temp profile, synchronously (a profile Chrome still holds is retried; T-1213) */
function removeTempProfiles() {
  for (const dir of TEMP_PROFILES) {
    try { rmSync(dir, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 }); TEMP_PROFILES.delete(dir); } catch { /* left for the next run's smoke warning */ }
  }
}

/**
 * A new throwaway --user-data-dir for headless Chrome (T-1213): a folder named `prefix` plus random
 * characters in the temp folder (a full path prefix goes where it says), removed by `remove()` and
 * otherwise when the process exits: normally, on an uncaught error, process.exit() or Ctrl-C.
 * @returns {Promise<{ dir: string, remove: () => Promise<void> }>}
 */
export async function tempProfile(prefix = 'tw-check-') {
  const dir = await mkdtemp(isAbsolute(prefix) ? prefix : join(tmpdir(), prefix));
  TEMP_PROFILES.add(dir);
  if (!EXIT_HOOKED) {
    EXIT_HOOKED = true;
    process.on('exit', removeTempProfiles);
    for (const [sig, code] of [['SIGINT', 130], ['SIGTERM', 143], ['SIGHUP', 129], ['SIGBREAK', 149]]) process.on(sig, () => process.exit(code));
  }
  return { dir, remove: async () => { await rm(dir, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 }); TEMP_PROFILES.delete(dir); } };
}

/**
 * Headless Chrome with a persistent context. `prefix` names a throwaway profile (see `tempProfile`),
 * deleted by `close()` or at exit. `profile` names a folder to use instead: kept afterwards, and
 * emptied first unless `fresh` is false (a profile that holds the last run's save). `size` is
 * [width, height]; `args` default to GL; any other option goes to Playwright.
 * @returns {Promise<{ ctx: import('playwright').BrowserContext, close: () => Promise<void>, profile: string }>}
 */
export async function launchChrome({ prefix = 'tw-check-', profile, fresh = true, size = [1400, 900], args = GL, ...options } = {}) {
  // the claim and this process's pin come first: Chrome inherits the pin, and a claim can wait for room for minutes
  const plan = corePlan();
  const { chromium } = await playwright();
  const temp = profile ? null : await tempProfile(prefix);
  if (temp) profile = temp.dir;
  else if (fresh) await rm(profile, { recursive: true, force: true });
  try {
    const ctx = await chromium.launchPersistentContext(profile, { executablePath: CHROME, headless: true, viewport: { width: size[0], height: size[1] }, args, ...options });
    let unwatch = () => {};
    if (plan) {
      await ctx.addInitScript(workersInit(plan.workers));
      // (a timing run on Anita's laptop names its cores but leaves this process unpinned, so there is nothing to inherit)
      if (process.env.TW_CORE_MASK) chromeAffinity({ profile, mask: plan.mask });
      unwatch = watchChrome({ profile });
    }
    return { ctx, profile, close: async () => {
      try {
        if (plan) { const a = chromeAffinity({ profile }); console.log(`      chrome at close: ${a.count} processes, affinity ${a.masks.join(' ')}`); }
        await ctx.close();
      } finally { unwatch(); await temp?.remove().catch(() => {}); }
    } };
  } catch (e) {
    await temp?.remove().catch(() => {});
    throw e;
  }
}

/** push a page's page errors and console errors onto `errors`, except console errors whose text matches `ignore` (null: none) or whose source url matches `ignoreUrl` */
export function collectErrors(page, errors, ignore = NOISE, ignoreUrl = null) {
  // the stack's first app frames, so a rare error can be placed (T-1544)
  page.on('pageerror', (e) => errors.push('pageerror: ' + e.message + (e.stack ? ' @ ' + e.stack.split('\n').slice(1, 4).map((l) => l.trim().replace(/^at /, '').replace(/https?:\/\/[^/]+\//, '')).join(' < ') : '')));
  page.on('console', (m) => {
    const text = m.text(), url = m.location()?.url ?? '';
    if (m.type() === 'error' && !ignore?.test(text) && !ignoreUrl?.test(url)) errors.push(/^Failed to load resource/.test(text) && url ? `${text} (${url})` : text);
  });
}

/** post the bytes of a save to the page as an import; the page's performance.now() as it posts */
export const importSave = (page, bytes) => page.evaluate((data) => { const b = Uint8Array.from(data).buffer; const t = performance.now(); window.tw.client.post({ kind: 'import', bytes: b }, [b]); return t; }, Array.from(bytes));

export const keepLegacyButton = (page) => page.locator('dialog.confirmation[open] button', { hasText: 'Keep as is' });

/**
 * Wait for load-time confirmation modals (such as the legacy stations question on a loaded save) to
 * settle and answer them with "Keep as is" when offered (otherwise the dialog's cancel/close
 * button), so checks that drive the map with real mouse events start with no modal open.
 */
export async function dismissLoadDialogs(page, { timeout = 30000 } = {}) {
  const deadline = Date.now() + timeout;
  while (Date.now() < deadline) {
    const state = await page.evaluate(() => {
      const { startup, legacyPromptPending, typesPromptPending, loadChanges } = window.tw;
      if (startup.value === 'failed') throw new Error('startup failed while waiting for load dialogs');
      if (document.querySelector('dialog.confirmation[open]')) return 'open';
      if (startup.value !== 'ready' || legacyPromptPending.value || typesPromptPending?.value || loadChanges.value.length > 0) return 'pending';
      return 'clear';
    });
    if (state === 'clear') return;
    if (state === 'open') {
      const keep = keepLegacyButton(page);
      const btn = (await keep.count()) > 0 ? keep.first() : page.locator('dialog.confirmation[open] .confirmation-actions button').first();
      await btn.click();
      try {
        await page.waitForFunction(() => window.tw.startup.value === 'failed' || !document.querySelector('dialog.confirmation[open]'),
          undefined, { timeout: Math.max(1000, deadline - Date.now()) });
      } catch (error) {
        if (error.name !== 'TimeoutError') throw error;
        break;
      }
    } else {
      await page.waitForTimeout(100);
    }
  }
  const startup = await page.evaluate(() => window.tw.startup.value);
  throw new Error(`load dialogs did not clear before timeout (startup=${startup})`);
}

/**
 * Wait for a demand final. Strict: the newest solve's final, none waiting, never a cached result's
 * (version 0: shown before the network arrives, it can be the only entry, T-1539). `strict: false` takes the
 * view as it is; `after` wants a version above it; `held` also waits for the clock to start;
 * `lines` wants more lines than that. "The newest solve" leaves out the focus pool's solves (T-2105, T-2045):
 * during a game load each is logged with `rough` set and a version above the whole solve's when it is
 * sent after it, and the view never takes its version, so the log's last entry stays one the view never reaches.
 * A check that reads the log the same way takes `d.log.findLast((x) => !d.client.fversions?.has(x.version))`.
 */
export const demandFinal = async (page, { timeout = 300000, polling = 500, strict = true, after = null, held = false, lines = null } = {}) => {
  const status = progress('waiting for trips', { sample: () => page.evaluate(finalInPage, { describe: true }) });
  try { return await page.waitForFunction(finalInPage, { strict, after, held, lines }, { timeout, polling }); }
  finally { status.done(); }
};
/** `demandFinal`'s test, run in the page: it can use nothing from this file */
export function finalInPage({ strict = true, after = null, held = false, lines = null, describe = false } = {}) {
  const d = window.twDemand, s = d?.log?.findLast((x) => !d.client.fversions?.has(x.version)), v = d?.view?.();
  if (describe) return `round ${v?.round ?? '?'}, view v${v?.version ?? '?'}, newest solve v${s?.version ?? '?'}`;
  return !!v && (!strict || (s && v.version === s.version && v.version !== 0)) && v.final && !d.client.waiting
    && (after === null || v.version > after) && (!held || !window.tw.clock.held.peek()) && (lines === null || v.lines.size > lines);
}

/**
 * A line of stations through `pts` ([lng, lat] each), built with the edit API: track between them,
 * a station at each, the line added, then one Construct of it all. `wait` overrides the pauses in ms
 * (`route`, `station`, `settle`); `trains` sets the line's trains an hour by level when given.
 * Answers `.line` its number, `.ok` whether it runs with its trains taken, and `.issues` why not
 * (a new game's cash covers about 60 km; `construct: Money:<cost>:<cash>` when it falls short).
 */
export const buildLine = async (page, pts, { name = 'Check', colour = '#0a7d3b', trains = null, wait = {}, editNote = false } = {}) => {
  const before = await blueprints(page);
  const nodes = await page.evaluate(async ([PTS, wait]) => {
    const tw = window.tw, c = tw.client;
    const xy = PTS.map(([lng, lat]) => { const p = tw.lngLatToPack(lng, lat); return [p.x, p.y]; });
    const near = (p) => { let best = null, bd = 1e12; for (const n of tw.world.value.nodes.values()) { const d = Math.hypot(n.x - p[0], n.y - p[1]); if (d < bd) { bd = d; best = n.id; } } return best; };
    const pause = (ms) => new Promise((d) => setTimeout(d, ms));
    await c.edit({ op: 'route', from: { kind: 'free', x: xy[0][0], y: xy[0][1], level: -1 }, to: { kind: 'free', x: xy[1][0], y: xy[1][1], level: -1 }, pis: [], tracks: 2 });
    for (let k = 2; k < xy.length; k++) {
      await pause(wait.route ?? 300);
      await c.edit({ op: 'route', from: { kind: 'node', node: near(xy[k - 1]) }, to: { kind: 'free', x: xy[k][0], y: xy[k][1], level: -1 }, pis: [], tracks: 2 });
    }
    await pause(wait.settle ?? 500);
    return xy.map(near);
  }, [pts, wait]);
  const stops = [];
  for (const node of nodes) {
    const st = await placeStationEdit(page, { at: { kind: 'node', node }, platform: 200, name: '' });
    if (!st.ok) return { ok: false, issues: st.issues };
    stops.push(st.station);
    if (wait.station ?? 200) await page.waitForTimeout(wait.station ?? 200);
  }
  // T-1561: a line past the cash stays planned, so nothing is built and demand has nothing to solve
  const { line, refused } = await lineDrawn(page, before, { stops, name, colour, trains, editNote });
  return { ok: !refused.length, line: line ?? undefined, issues: refused };
};

/** a built line of three stations `km` apart, east to west across [lng, lat], three trains set; its number or null */
export const acrossLine = async (page, [lng, lat], km = 2) => {
  const dLng = km / (111.32 * Math.cos((lat * Math.PI) / 180));
  const r = await buildLine(page, [-1, 0, 1].map((k) => [lng + k * dLng, lat]), { trains: [6, 4, 3], wait: { route: 300, station: 150, settle: 300 } });
  return r?.ok ? r.line : null;
};

function portFree(port) {
  return new Promise((resolve) => {
    const s = createServer();
    s.once('error', () => resolve(false));
    s.once('listening', () => s.close(() => resolve(true)));
    // Match Vite's bind address even when localhost resolves to IPv6 first.
    s.listen(port, 'localhost');
  });
}

/** a port nobody is listening on, from the agents' 6100-6199 */
export async function pickFreePort(allowed = () => true) {
  const start = Math.floor(Math.random() * 100);
  for (let i = 0; i < 100; i++) {
    const p = 6100 + ((start + i) % 100);
    if (allowed(p) && await portFree(p)) return p;
  }
  throw new Error('no free port in 6100-6199');
}

/** this check's own Vite (dev-nowatch.mjs) on `port`; `child.kill()` stops it */
export async function startVite(port) {
  const child = spawn(process.execPath, [join(HERE, 'dev-nowatch.mjs'), String(port)], { stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true });
  let out = '';
  child.stdout.on('data', (d) => { out += d; });
  child.stderr.on('data', (d) => { out += d; });
  const deadline = Date.now() + 60000;
  while (!/localhost:/.test(out)) {
    if (child.exitCode !== null || Date.now() > deadline) {
      child.kill();   // a hung server's pipes would keep the caller alive
      throw new Error('Vite did not start: ' + out.trim());
    }
    await new Promise((r) => setTimeout(r, 200));
  }
  return { child, url: `http://localhost:${port}/` };
}

// ---- app code and the demand worker in Node

/**
 * App code bundled by Vite and imported, for the Node checks. `spec` is a path under app/
 * ('src/map/network.ts'), or the source of a virtual entry whose `@app` stands for app's folder:
 * "export { a } from '@app/src/x.ts';".
 */
const loadAppDirs = [];
export async function loadApp(spec) {
  const { build } = await import(pathToFileURL(join(HERE, '../app/node_modules/vite/dist/node/index.js')).href);
  const app = fileURLToPath(new URL('../app', import.meta.url)).replace(/\\/g, '/');
  const virtual = /\bexport\b/.test(spec);
  const bundle = await build({
    configFile: false, logLevel: 'silent',
    define: { __TW_SAVE_LEVEL__: JSON.stringify(saveLevel(MAPS)) },
    plugins: virtual ? [{ name: 'app-entry', resolveId(id) { if (id.endsWith('app-entry')) return '\0app-entry'; }, load(id) { if (id === '\0app-entry') return spec.replaceAll('@app', app); } }] : [],
    worker: { format: 'es' }, // the app's own setting: its workers import modules with top-level await (i18n)
    build: { write: false, minify: false, lib: { entry: virtual ? 'app-entry' : `${app}/${spec}`, formats: ['es'] } },
  });
  // written out, since the entry imports its own chunks (a dynamic import, the workers' files) by relative path
  const out = (Array.isArray(bundle) ? bundle[0] : bundle).output;
  const dir = await mkdtemp(join(tmpdir(), 'tw-loadapp-'));
  loadAppDirs.push(dir);
  if (loadAppDirs.length === 1) process.on('exit', () => { for (const d of loadAppDirs) try { rmSync(d, { recursive: true, force: true }); } catch {} });
  writeFileSync(join(dir, 'package.json'), '{"type":"module"}'); // the chunks are ES modules whatever their extension
  for (const o of out) {
    mkdirSync(dirname(join(dir, o.fileName)), { recursive: true });
    writeFileSync(join(dir, o.fileName), o.type === 'chunk' ? o.code : o.source);
  }
  return import(pathToFileURL(join(dir, out.find((o) => o.type === 'chunk' && o.isEntry).fileName)).href);
}

/**
 * Bundle the demand worker into artifacts/trainworld/<name>/ with a Node adapter (worker messages,
 * a fetch that serves the WASM file); the adapter's path, for `new Worker`.
 */
export async function bundleDemandWorker(name) {
  const dir = join(ARTIFACTS, name);
  await mkdir(dir, { recursive: true });
  const compiled = join(dir, 'demand-worker.mjs'), wrapper = join(dir, 'worker-adapter.mjs');
  const wasm = fileURLToPath(new URL('../app/src/wasm/demand/sim_bg.wasm', import.meta.url));
  const { rolldown } = await import(pathToFileURL(join(HERE, '../app/node_modules/rolldown/dist/index.mjs')).href);
  // Rolldown has no Vite `?url` loader; demand.worker.ts imports sim_bg.wasm?url for initWasmWithMax.
  const urlPlugin = {
    name: 'vite-url',
    resolveId(id, importer) {
      if (!id.endsWith('?url')) return null;
      return '\0url:' + resolve(importer ? dirname(importer) : HERE, id.slice(0, -4));
    },
    load(id) {
      if (!id.startsWith('\0url:')) return null;
      return `export default ${JSON.stringify(pathToFileURL(id.slice(5)).href)};`;
    },
  };
  const bundle = await rolldown({ input: fileURLToPath(new URL('../app/src/workers/demand.worker.ts', import.meta.url)), platform: 'browser', plugins: [urlPlugin], transform: { define: { 'import.meta.env.DEV': 'false', 'import.meta.glob': '(() => ({}))' } } });
  await bundle.write({ file: compiled, format: 'esm', codeSplitting: false });
  await bundle.close();
  writeFileSync(wrapper, `import {parentPort} from 'node:worker_threads';
import {readFileSync} from 'node:fs';
globalThis.onmessage=null;
globalThis.location={search:'',hash:'',href:'http://localhost/'};
globalThis.postMessage=(data,options={})=>parentPort.postMessage(data,options.transfer??[]);
globalThis.fetch=async url=>String(url).endsWith('/attractions.json')
  ? new Response(readFileSync(${JSON.stringify(join(HERE, '../app/src/game/attractions.json'))}))
  : new Response(readFileSync(${JSON.stringify(wasm)}),{headers:{'Content-Type':'application/wasm'}});
await import(${JSON.stringify(pathToFileURL(compiled).href)});
parentPort.on('message',data=>globalThis.onmessage({data}));
parentPort.postMessage({kind:'boot'});
`);
  return wrapper;
}

/**
 * A demand worker: `messages` it has sent, `next(predicate, from)` the first message to match (from
 * index `from`), `ask(query)` a request with a fresh id and its answer. An error in the worker ends
 * the check.
 */
export function startWorker(wrapper, { timeout = 300000 } = {}) {
  const w = new Worker(wrapper), messages = [], waiters = [];
  w.on('message', (msg) => { messages.push(msg); for (const f of [...waiters]) f(msg); });
  w.on('error', (e) => { console.error(e); process.exit(1); });
  const next = (predicate, from = 0) => new Promise((resolve, reject) => {
    const existing = messages.slice(from).find(predicate); if (existing) return resolve(existing);
    const timer = setTimeout(() => reject(new Error('worker timed out; had ' + messages.map((m) => m.kind + (m.error ? ':' + m.error : '')).join(','))), timeout);
    const f = (m) => { if (predicate(m)) { clearTimeout(timer); waiters.splice(waiters.indexOf(f), 1); resolve(m); } }; waiters.push(f);
  });
  let nextId = 1;
  const ask = (q) => { const id = nextId++; w.postMessage({ ...q, id }); return next((m) => m.kind === q.kind && m.id === id); };
  return { w, messages, next, ask };
}

export function demandLine(lngLat) {
  const world = makeFrame(registry().frame);
  const pts = lngLat.map(([lon, lat]) => world.fromLonLat(lon, lat));
  const km = lngLat.slice(1).map((p, k) => metresBetween(...lngLat[k], ...p) / 1000);
  return { pts, km };
}

export function midtownNetwork() {
  const origin = makeFrame({ kind: 'equirect', lon: -73.985, lat: 40.758 });
  const { pts } = demandLine([0, 4000, 8000].map((x) => origin.toLonLat(x, 0)));
  const { times, tph } = lineService([60, 60], [12, 12, 12]);
  return {
    stXY: new Float32Array(pts.flat()), complex: new Uint32Array([0, 1, 2]),
    lineN: new Uint32Array([3]), stops: new Uint32Array([0, 1, 2]), times: new Float32Array(times),
    tph: new Float32Array(tph), cars: new Float32Array([4]), fare: { base: 1, perKm: .1 }, hopKm: new Float32Array([4, 4, 0, 0, 4, 4]),
  };
}
export const LINES = {
  bos: [[-71.0552, 42.3523], [-71.0752, 42.3474], [-71.1001, 42.3480], [-71.1210, 42.3510]],
  phl: [[-75.1817, 39.9557], [-75.1636, 39.9526], [-75.1530, 39.9510], [-75.1340, 39.9690]],
};
// a period's row of a line's three (high, medium, low): sim shared/mod.rs PERIOD_ROW, game/periods.ts ROWS_OF[3]
const PERIOD_ROW = [0, 0, 0, 1, 2], NP = PERIOD_ROW.length;
/** a line's run times (`hops`, seconds, one per hop) and trains an hour (`rows`: high, medium, low) as the demand
 * worker takes them, per period (game/periods.ts TIMES_PER_STOP a stop, a value a period) */
export function lineService(hops, rows) {
  const m = hops.length + 1, times = new Array(2 * NP * m).fill(0);
  for (let q = 0; q < NP; q++) for (let k = 0; k < m - 1; k++) { times[q * m + k] = hops[k]; times[(NP + q) * m + k + 1] = hops[m - 2 - k]; }
  return { times, tph: PERIOD_ROW.map((r) => rows[r]) };
}
/** a network of Boston's and Philadelphia's test lines (`ids`, of `lines`), each 4 stations, 3 minutes a hop (a line in `kmh`: its hops at
 * that speed), `tph` trains an hour (high, medium, low) */
export function network(ids, tph = { bos: [12, 10, 6], phl: [12, 10, 6] }, lines = LINES, kmh = {}) {
  const stXY = [], lineN = [], stops = [], times = [], tphs = [], cars = [], hopKm = [];
  for (const id of ids) {
    const s0 = stXY.length / 2, { pts, km } = demandLine(lines[id]), m = pts.length;
    for (const p of pts) stXY.push(...p);
    lineN.push(m);
    for (let k = 0; k < m; k++) stops.push(s0 + k);
    const s = lineService(km.map((k) => (kmh[id] ? 3600 * k / kmh[id] : 180)), tph[id]);
    times.push(...s.times);
    tphs.push(...s.tph);
    cars.push(6);
    hopKm.push(...km, 0, ...km.slice().reverse(), 0);
  }
  return { stXY: new Float32Array(stXY), complex: new Uint32Array(stXY.length / 2).map((_, i) => i), lineN: new Uint32Array(lineN), stops: new Uint32Array(stops), times: new Float32Array(times), tph: new Float32Array(tphs), cars: new Float32Array(cars), fare: { base: 2.9, perKm: 0.1 }, hopKm: new Float32Array(hopKm) };
}

let REGISTRY = null;
/** app/src/game/registry.json */
export const registry = () => REGISTRY ??= JSON.parse(readFileSync(new URL('../app/src/game/registry.json', import.meta.url)));
/** null for a zone id of the registry, else why not and the closest ids: the app quietly opens its home city for one it lacks */
export function unknownCity(id) {
  const zones = registry().cities;
  if (zones.some((z) => z.id === id)) return null;
  const fold = (s) => s.normalize('NFKD').toLowerCase().replace(/[^\p{L}\p{N}]/gu, '');
  const q = fold(id), far = Math.max(1, Math.floor(q.length / 3));
  // names too: ids are short codes (New Delhi is `ned`)
  const near = zones.map((z) => {
    const name = fold(z.name);
    return { z, d: Math.min(editDistance(q, z.id), editDistance(q, name), q.length > 2 && name.includes(q) ? 1 : Infinity) };
  }).filter((x) => x.d <= far).sort((a, b) => a.d - b.d || (b.z.localTrips ?? 0) - (a.z.localTrips ?? 0)).slice(0, 3);
  return `unknown city id "${id}"${near.length ? `; close: ${near.map(({ z }) => `${z.id} (${z.name})`).join(', ')}` : ''}`;
}
function editDistance(a, b) {
  let row = Array.from({ length: b.length + 1 }, (_, j) => j);
  for (let i = 1; i <= a.length; i++) {
    const next = [i];
    for (let j = 1; j <= b.length; j++) next[j] = Math.min(row[j] + 1, next[j - 1] + 1, row[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
    row = next;
  }
  return row[b.length];
}
/** `id => ` the zone's city pack as the page sends it to the worker, for the zones `ids`. Its attractions are picked by
 * the page's own `zoneAttractions`. */
export async function workerPacks(ids) {
  // the app's zone registry reads the page's address as it loads
  globalThis.location ??= new URL('http://localhost/');
  const app = await loadApp(`
    export { zoneAttractions } from '@app/src/workers/demandAttractions.ts';
    export { loadAttractions } from '@app/src/game/attractions.ts';`);
  // a list that fails to load comes back empty, which would solve with no attractions and pass
  if (!(await app.loadAttractions()).n) throw new Error('the attractions did not load');
  const attractions = new Map(await Promise.all(ids.map(async (id) => [id, await app.zoneAttractions(id)])));
  const file = (id, ext) => readFileSync(new URL(`../data/packs/${id}.${ext}`, import.meta.url));
  return (id) => ({ id, header: file(id, 'json').toString('utf8'), bin: Uint8Array.from(file(id, 'bin')).buffer, attractions: attractions.get(id) });
}
/** the zones' market packs, as the page sends them */
export const marketPacks = (ids) => ids.map((id) => ({ id, pack: readFileSync(new URL(`../data/packs/${id}.market.json`, import.meta.url), 'utf8') }));
/** the world market's rows, which the page sends with the first market pack (T-776) */
export const marketRows = () => readFileSync(new URL('../app/src/game/market-rows.json', import.meta.url), 'utf8');
/** T-279: the market's routed drives (data/packs/market-drives.bin, or TW_MARKET_DRIVES as the dev
 * server takes it), null where there are none */
export const marketDrives = () => {
  const f = process.env.TW_MARKET_DRIVES || fileURLToPath(new URL('../data/packs/market-drives.bin', import.meta.url));
  return existsSync(f) ? new Uint8Array(readFileSync(f)) : null;
};
