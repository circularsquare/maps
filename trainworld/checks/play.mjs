// T-3666: a game kept open for probes. `start` opens it once in a headless Chrome of its own (a background
// process, one per Vite port, with one claim in the cores ledger while awake); each later command runs in that open game and
// answers with one line of JSON in a few seconds, waiting on conditions, never fixed times.
//
//   node trainworld/checks/play.mjs start <city|file.save> --port 6195 [--cores 3] [--mode sandbox] [--run] [--ready <seconds>]
//        [--banner-task T-####] [--query 'opened=all&x=1'] [--size 1400x900] [--touch] [--phone] [--via panel] [--idle 30] [--timeout 100] [--base trainworld] (default on :8800, the production build)
//   node trainworld/checks/play.mjs do '<calls>' [--timeout 60] [--full]      or  do --file probe.js
//   node trainworld/checks/play.mjs sim <read> ['<json arg>']                  or  sim '<page expression>'
//   node trainworld/checks/play.mjs edits <file.json>
//   node trainworld/checks/play.mjs reload [<city|file.save>] [--cores 1|2|3] [--banner-task T-####] [--fresh] (restart hosted Vite)
// Hosted UI games start at 1 core, others at 3. Reload keeps the count unless changed. Changing it while queued rejoins at the back.
//   node trainworld/checks/play.mjs status | sleep | stop
//
// `--port` is your Vite's; leave it out when this tree has one game open. Quoting: from Git Bash the calls in
// single quotes, JS strings inside in double ones; from PowerShell the other way round (it drops inner double
// quotes); anything long in a file (`do --file`). `start` returns once the game has loaded (a new game ~11 s, the
// real save ~30 s); its trips are calculated after that (`do 'wait.final()'`, ~2 minutes for the real save on 3
// cores). Past `--timeout` it says still loading, and the next command waits for the load. `--timeout` is at most
// 170 s (a tool call is moved to the background at 180 s): a wait that times out is simply asked again. The game
// releases Chrome and its cores after 4 unused minutes if others wait. Reopen with `reload`.
// Use `sleep` to give cores back until reload (unsaved edits are lost). `stop` ends the process.
// After `--idle` minutes (30), hosted games sleep and standalone games exit.
// `--ready` sets the game's open wait independently of `--timeout`.
// At start and reload, a "since opening" banner requires --banner-task naming an open P1-P3 task.
// One first seen on do, sim or edits without a task appears in saveFaults once and again at stop.
// "Found later" fails every call until reload. To check whether the save already had that fault,
// reopen it and look before making any edit, even one the game refuses.
//
// `do` runs JS in the open game; a lone expression is its answer, else end with `return`. In scope:
//   act, see, state      the harness (lib/play.mjs, lib/actions.mjs): act.camera(lngLat, zoom), act.click(name),
//                        act.press(p), act.hover(p), act.drag(a, b), act.key(k), act.tool(...) (1-16 tracks,
//                        spacing, station kind/template/tracks, select/delete modes), drawTrack, drawCrossover,
//                        a point p is [lng, lat] or { edge, slot?, frac?, exact? } on drawn track. An exact press
//                        fails if still covered after a pan. Supplying frac makes placeStation and addWaypoint
//                        exact unless exact: false. Nearby substitutions print the cover and distance to stderr.
//                        placeStation, construct, newLine, pickTrack, pickSlot, addTrack, setDirection,
//                        splitTrack, moveNode, editStops, setExactStops, addWaypoint, removeWaypoint,
//                        addExactStop, platformEdge, stationUpgrade; see.panel(), see.blueprintBar(),
//                        see.platformPicture(), see.upgrades(), see.exactStops(), see.tags(), see.feedback(),
//                        see.notes(), state.counts(), state.edgesFrom(), state.snapTargets(),
//                        state.trackPoint(), state.snapAt(), state.dragHandles(), state.bonks(), state.movePlan(),
//                        state.picked(), state.trips(), state.bubbles({ kind }), ... (state.lines() is for all lines)
//   state.line(which)    one line by number (digits mean the number), exact name, or selected/only one; adds kind, cars, issue, km. e.g. state.line('Red')
//   state.station(which) one station the same way, plus at: [lng, lat]. e.g. state.station(12)
//   state(name, arg), see(name, arg) take the raw read argument, e.g. state("edgesFrom", { from: 5 })
//   edit(item)           one item as in `edits` below, e.g. await edit({ across: [-73.93, 40.66] })
//   wait.settled()       edits shown, camera still, map and panels drawn. Returns { ms }. Trips and line lanes may follow.
//   wait.final()         the demand final, then state.trips(); after edit or edits it waits for a newer solve
//   wait.panel(text)     a panel shown (holding `text`);  wait.selection(kind)  a selection (of that kind)
//   wait.blueprintBar()  the selection bar (.blueprint-bar) shown
//   wait.bubbles({ kind, n })  demand bubbles drawn (each with its lngLat to press)
//   wait.lines(n)        n lines or more;  wait.days(n)  the clock n game days on (it must run; ~90 s a day at speed 2)
//   wait.until(get, ok)  any condition (`get` async, `ok` on its value)
//   shot(name, opts)     waits for settled first; { now: true } skips settling; { at: [lng, lat], zoom? } moves the camera first (stays there; zoom needs at). e.g. shot('a', { at: s.at, zoom: 15 })
//   clock({ run, speed }) start/stop the clock, speed step 0-2;  sim(read, arg) as the sim command
//   g, page              the game object and the Playwright page, for anything else
// A wait gives up after 20 s ({ timeout: ms } for longer), the final and days at the call's --timeout (60 s). The answer:
// {"ok":true,"ms":..,"result":..}, cut to 3000 characters unless --full; a failure exits 1 with the error, the
// tool notes and the status tag; page errors since the last call come as "pageErrors".
//
// `sim` reads the simulation: a named read from lib/reads.mjs STATE (counts, trips, lines, stations, clock, demand,
// money, selection, view, bubbles, ...) with an optional JSON argument, or any page expression (await allowed; Maps
// come back as objects, long arrays cut).
//
// `edits <file>`: a JSON list run in order, each waiting for the world to change: a raw edit op (as tw.client.edit
// takes; `{"$node": [lng, lat]}` becomes the nearest node's id, `{"$free": [lng, lat], "level": -1}` a free
// point), `{"line": [[lng, lat], ...], "name", "trains": [h, m, l]}` (track, a station at each point, built, a line),
// or `{"across": [lng, lat], "km": 2}` (a three-station line east to west, 6/4/3 trains). It answers `after`, the
// demand version before the edits, for `do 'wait.final({ after: N })'`.
// Snapshot and restore were tried and not kept (trainworld/notes/T-3666.md).
import { spawn, spawnSync } from 'node:child_process';
import { createServer } from 'node:http';
import { existsSync, mkdirSync, openSync, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs';
import { PLAY_DIR, alive, gameProcess, playStates } from './lib/play-state.mjs';
import { randomBytes } from 'node:crypto';
import { isAbsolute, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { othersWaiting, pinSelf, queuePlaces } from './cores.mjs';
import { blueprints, lineDrawn, placeStationEdit } from './lib/actions.mjs';
import { SEE, STATE, newBanners, uncoveredBanners } from './lib/reads.mjs';
import { setReadyWait } from './lib/ready.mjs';
import { openTask } from './twpaths.mjs';
import { unknownCity } from './lib.mjs';

const ME = fileURLToPath(import.meta.url);
const TREE = fileURLToPath(new URL('../../', import.meta.url)).replace(/[\\/]$/, '');
const DIR = PLAY_DIR;
const { statePath, readState, removeState, game, games } = playStates(DIR);
const logPath = (port) => join(DIR, `${port}.log`);
const OUT_CAP = 3000;
/** T-4375: `--phone`, an Android phone as the game sees one: its user agent (so `mobileDevice()` and the phone defaults
 * apply), a pixel ratio of 3 and touch; the GPU stays this machine's */
const PHONE = { deviceScaleFactor: 3, isMobile: true, userAgent: 'Mozilla/5.0 (Linux; Android 10; K) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/145.0.0.0 Mobile Safari/537.36' };
const MAX_S = 170; // a tool call still running at 180 s is moved to the background

// (Windows refuses the rename while `start` has the file open to read it: try again a moment later)
const writeState = (s) => {
  mkdirSync(DIR, { recursive: true });
  const tmp = statePath(s.port) + '.tmp';
  writeFileSync(tmp, JSON.stringify(s));
  for (let i = 0; ; i++) {
    try { return renameSync(tmp, statePath(s.port)); } catch (e) { if (i >= 40 || e.code !== 'EPERM' && e.code !== 'EBUSY' && e.code !== 'EACCES') throw e; }
    Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 25);
  }
};

function parseArgs(argv) {
  const pos = [], opt = {};
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a.startsWith('--')) {
      const k = a.slice(2), next = argv[i + 1];
      if (['run', 'touch', 'phone', 'full', 'all', 'fresh'].includes(k)) opt[k] = true;
      else { opt[k] = next; i++; }
    } else pos.push(a);
  }
  return { pos, opt };
}

function fail(msg, code = 1) { console.log(JSON.stringify({ ok: false, error: msg })); process.exit(code); }

/** this tree's one open game, or the one on --port */
function pick(opt) {
  if (opt.port) {
    const s = game(opt.port);
    if (!s) fail(`no game open on :${opt.port}; node trainworld/checks/play.mjs start <city|save> --port ${opt.port}`);
    return s;
  }
  const mine = games().filter((s) => s.tree === TREE);
  if (mine.length === 1) return mine[0];
  if (!mine.length) fail('no game open from this tree; node trainworld/checks/play.mjs start <city|save> --port <your Vite>');
  fail(`${mine.length} games open from this tree (ports ${mine.map((s) => s.port).join(', ')}); pass --port`);
}

/** a JSON line, cut to the cap unless `full` */
function emit(obj, full) {
  let s = JSON.stringify(obj, jsonable);
  if (!full && s.length > OUT_CAP) s = s.slice(0, OUT_CAP) + ` ...(${s.length} characters; --full for all)`;
  console.log(s);
}
function jsonable(_k, v) {
  if (v instanceof Map) return Object.fromEntries(v);
  if (v instanceof Set) return [...v];
  return v;
}

async function call(s, path, body, timeoutS) {
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), (timeoutS + 15) * 1000);
  try {
    const r = await fetch(`http://127.0.0.1:${s.ctl}/${path}`, { method: 'POST', headers: { 'x-token': s.token }, body: JSON.stringify(body ?? {}), signal: ctl.signal });
    return await r.json();
  } catch (e) {
    return { ok: false, error: `the game on :${s.port} did not answer (${e.name === 'AbortError' ? 'timed out' : e.message}); see ${s.log}` };
  } finally { clearTimeout(timer); }
}

const secs = (opt, dflt) => { const t = Number(opt.timeout ?? dflt); if (!(t > 0)) fail('--timeout wants seconds'); if (t > MAX_S) fail(`--timeout ${t} is over ${MAX_S} s (a tool call is moved to the background at 180 s): wait again in a second call`); return t; };

function checkBannerTask(opt) {
  if (!('banner-task' in opt)) return null;
  const id = opt['banner-task'];
  if (!id || !openTask(id)) fail(`${id ?? '(missing)'} is not an open task in TASKS.md`);
  return id;
}

// ---- the commands

/** what `start` and `reload` open: a save's path, or null for a city id; anything else ends the command before anything is started */
function savePathOf(what) {
  const save = /\.save$/i.test(what) || existsSync(what) ? resolve(what) : null;
  if (save && !existsSync(save)) fail(`no such save: ${save}`);
  const unknown = !save && unknownCity(what);
  if (unknown) fail(unknown);
  return save;
}

export async function refreshDevServer(port, { token = null, restart = null, fetchFn = fetch } = {}) {
  if (port === 8800) return { ok: true, skipped: true };
  let r;
  try {
    const headers = { accept: 'application/json' };
    if (token) headers['x-play-token'] = token;
    r = await fetchFn(restart ? `http://127.0.0.1:${restart}/` : `http://localhost:${port}/__fresh`, {
      method: 'POST',
      headers,
      signal: AbortSignal.timeout(restart ? 60000 : 5000),
      redirect: 'error',
    });
  } catch (e) {
    return { ok: false, error: `dev server refresh on :${port} failed: ${e.message}` };
  }
  if (!restart && r.status === 404) return { ok: true, skipped: true };
  const body = await r.json().catch(() => null);
  if (r.ok && (!restart || body?.ok)) return body?.host ? { ok: true, host: body.host } : { ok: true };
  return { ok: false, error: body?.error ?? `dev server refresh on :${port} failed: HTTP ${r.status}` };
}

async function start({ pos, opt }) {
  const env = { ...process.env };
  if ('ready' in opt) {
    try { setReadyWait(env, opt.ready); } catch (e) { fail(e.message); }
  }
  const port = Number(opt.port);
  if (!port) fail('start wants --port <your Vite port>');
  const what = pos[0];
  if (!what) fail('start wants a city id (nyc) or a .save file');
  const save = savePathOf(what);
  const bannerTask = checkBannerTask(opt);
  const old = game(port);
  if (old) {
    if (old.tree !== TREE) fail(`:${port} has a game from another tree (${old.tree}); pick your own Vite port`);
    fail(`a game is already open on :${port} (${old.what}); play.mjs stop, or play.mjs reload <city|save>`);
  }
  // 8800 (serve.py) serves the game under /trainworld/; Git Bash rewrites a leading-slash argument into a Windows path, so --base is given as `trainworld`
  const base = String(opt.base ?? (port === 8800 ? 'trainworld' : '')).replace(/^\/+|\/+$/g, '');
  const url = `http://localhost:${port}/${base && base + '/'}`;
  // T-4210: a dev Vite serves the packs at /packs only: under a base every pack, water mask and boundary comes back as
  // the page ("New York could not load", each ghost waiting on a mask that never comes)
  if (base && port !== 8800) fail(`--base is for 8800's build; a Vite on :${port} serves the game at its root`);
  try { await fetch(url, { signal: AbortSignal.timeout(5000) }); } catch { fail(`no Vite on :${port}: node trainworld/checks/dev-nowatch.mjs ${port}`); }
  const fresh = await refreshDevServer(port);
  if (!fresh.ok) fail(fresh.error);
  if (opt['vite-pid'] && fresh.host?.pid !== Number(opt['vite-pid'])) fail('Vite does not belong to this runner');
  mkdirSync(DIR, { recursive: true });
  const fd = openSync(logPath(port), 'w');
  const conf = { port, url, what, save, mode: opt.mode ?? null, run: !!opt.run, query: opt.query ?? '', size: opt.size ?? (opt.phone ? '412x915' : null), touch: !!opt.touch || !!opt.phone, phone: !!opt.phone, via: opt.via ?? 'post', idle: Number(opt.idle ?? 30), bannerTask };
  if (opt.cores) env.TW_CORES_WANT = String(opt.cores);
  if (opt['vite-pid']) conf.host = fresh.host;
  // cwd outside the tree, so the open game never holds a tree a landing wants to remove
  const child = spawn(process.execPath, [ME, 'serve', JSON.stringify(conf)], { cwd: DIR, detached: true, stdio: ['ignore', fd, fd], windowsHide: true, env });
  child.unref();
  const t0 = Date.now(), limit = secs(opt, 100) * 1000;
  for (;;) {
    const s = readState(port);
    if (s && s.pid === child.pid && (s.phase === 'ready' || s.phase === 'failed')) {
      if (s.phase === 'failed') {
        console.log(`failed: ${s.error}\n${tail(logPath(port))}`);
        await call(s, 'stop', {}, 20);
        process.exit(1);
      }
      const opening = s.openingBanners ?? [];
      const uncovered = uncoveredBanners(opening, s.bannerTask);
      if (uncovered.length) {
        for (const text of uncovered) console.log(`red banner on opening that no open task names: ${text}. File a task for it (or name the open one) and start again with --banner-task T-####`);
        await call(s, 'stop', {}, 20);
        process.exit(1);
      }
      console.log(`ready: ${s.what} on :${port} in ${s.loadS} s; ${s.cores} cores, pid ${s.pid}, log ${s.log}`);
      for (const text of opening) console.log(`banner covered by ${s.bannerTask}: ${text}`);
      return;
    }
    if (!alive(child.pid)) { console.log(`failed: the game process ended\n${tail(logPath(port))}`); process.exit(1); }
    if (Date.now() - t0 > limit) {
      const last = tail(logPath(port), 3).replace(/\s+/g, ' ').trim();
      const count = s?.cores ? `, ${s.cores} cores` : '';
      console.log(`still loading after ${Math.round((Date.now() - t0) / 1000)} s (pid ${child.pid}, phase ${s?.phase ?? 'starting'}${count}${last ? `; log: ${last.slice(-180)}` : ''}); the next play command waits for it`);
      return;
    }
    await new Promise((r) => setTimeout(r, 250));
  }
}

function tail(file, n = 12) { try { return readFileSync(file, 'utf8').trimEnd().split('\n').slice(-n).join('\n'); } catch { return ''; } }

function canStop(s, owner) {
  if (owner === 'unknown') fail(`cannot verify game process ${s.pid} on :${s.port}`);
  return owner === 'game';
}

async function client(cmd, { pos, opt }) {
  if (cmd === 'status') {
    const all = games();
    let places;
    for (const g of all) {
      let phase = g.owner === 'unknown' ? 'unknown' : g.phase;
      if (phase === 'sleeping') phase += ` (${g.error})`;
      if (phase === 'waiting-core') {
        const place = (places ??= queuePlaces()).get(g.claim);
        phase = place ? `waiting for cores, place ${place}` : 'waiting for cores';
      }
      console.log(`:${g.port} ${g.what} ${phase}, pid ${g.pid}, ${g.phase === 'sleeping' ? 0 : g.cores} cores, since ${new Date(g.startedAt).toLocaleTimeString()}, tree ${g.tree}`);
    }
    if (!all.length) console.log('no games open');
    return;
  }
  const s = pick(opt);
  const full = !!opt.full;
  if (cmd === 'stop') {
    canStop(s, s.owner);
    const r = await call(s, 'stop', {}, 20);
    for (let i = 0; i < 80 && alive(s.pid); i++) await new Promise((res) => setTimeout(res, 250));
    if (canStop(s, gameProcess(s.pid))) {
      // the game process did not end: stop it (only that pid) and its Chrome by profile path
      try { process.kill(s.pid); } catch (e) { if (e.code !== 'ESRCH') fail(e.message); }
      killChrome(s.profile);
      if (!alive(s.pid)) removeState(s);
      console.log(JSON.stringify({ ok: true, forced: true, note: r.error ?? null, saveFaults: r.saveFaults }));
    } else console.log(JSON.stringify({ ok: true, stopped: `:${s.port} ${s.what}`, saveFaults: r.saveFaults }));
    return;
  }
  const timeout = secs(opt, 60);
  let body;
  if (cmd === 'sleep') body = {};
  else if (cmd === 'do') {
    const code = opt.file ? readFileSync(opt.file, 'utf8') : pos[0];
    if (!code) fail("do wants the calls: do 'see.panel()'");
    body = { code };
  } else if (cmd === 'sim') {
    if (!pos[0]) fail("sim wants a read (counts, trips, lines, clock, ...) or a page expression");
    body = { read: pos[0], arg: pos[1] ? JSON.parse(pos[1]) : undefined };
  } else if (cmd === 'edits') {
    if (!pos[0]) fail('edits wants a JSON file');
    body = { items: JSON.parse(readFileSync(pos[0], 'utf8')) };
  } else if (cmd === 'reload') {
    const what = pos[0];
    const bannerTask = checkBannerTask(opt);
    body = what ? { what, save: savePathOf(what), bannerTask }
      : ('banner-task' in opt ? { bannerTask } : {});
    if ('cores' in opt) {
      if (!/^[123]$/.test(opt.cores)) fail('reload wants --cores 1, 2 or 3');
      body.cores = Number(opt.cores);
    }
    if (opt.fresh) {
      if (s.tree !== TREE || s.port === 8800) fail('--fresh requires this tree’s hosted game');
      body.fresh = true;
    }
  } else fail(`unknown command ${cmd}`);
  const r = await call(s, cmd, { ...body, timeout }, timeout);
  for (const line of r.aimMoves ?? []) console.error(line);
  delete r.aimMoves;
  emit(r, full);
  if (!r.ok) process.exit(1);
}

function killChrome(profile) {
  if (!profile || process.platform !== 'win32') return;
  const ps = `Get-CimInstance Win32_Process -Filter "Name='chrome.exe'" | Where-Object { $_.CommandLine -and $_.CommandLine.Contains($env:TW_PROFILE) } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }`;
  spawnSync('powershell', ['-NoProfile', '-NonInteractive', '-Command', ps], { env: { ...process.env, TW_PROFILE: profile.replace(/\//g, '\\') }, stdio: 'ignore', windowsHide: true });
  try { rmSync(profile, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 }); } catch { /* daily disk cleanup retries */ }
}

// ---- the game process

export function stopReason(conf, phase, lastUsed, { isAlive = alive, waiting, busy, held } = {}) {
  if (conf.host) {
    if (!isAlive(conf.host.pid)) return { exit: 'hosted Vite exited' };
    if (phase !== 'ready') return null;
  }
  if (busy) return null;
  const unused = Date.now() - lastUsed;
  if (unused >= conf.idle * 60000) {
    return conf.host ? { sleep: `closed after ${conf.idle} unused minutes` } : { exit: `unused for ${conf.idle} min` };
  }
  const limit = 4;
  if (held && phase === 'ready' && unused >= limit * 60000 && waiting()) {
    return { sleep: `closed after ${limit} unused minutes while others waited` };
  }
  return null;
}

export async function releaseGame({ save, closeBrowser, lease }, { sleep, failed }) {
  await closeBrowser();
  lease?.drop();
  const phase = sleep ? 'sleeping' : 'failed';
  const error = sleep ? `${sleep}; play.mjs reload opens it again` : failed;
  save({ phase, error, profile: null });
}

export async function loadPage(page, reload) {
  const { lease, save, close, open, conf, state, fetchFn } = page;
  if (reload?.fresh && (!conf.host || conf.port === 8800)) throw new Error('--fresh requires a hosted game');
  try {
    if (lease && !lease.held) {
      save({ phase: 'waiting-core' });
      await lease.take();
    }
    if (reload) {
      await close();
      save({ phase: 'loading' });
      const fresh = await refreshDevServer(conf.port, { token: state.token, restart: reload.fresh && conf.host.port, fetchFn });
      if (!fresh.ok) throw new Error(fresh.error);
    }
    return await open();
  } catch (e) {
    await page.onFailure?.();
    await releaseGame(page, { failed: e.message.split('\n')[0] });
    throw e;
  }
}

export function playControl({ state, coreWait, execute, sleep, shutdown, saveFaults, isBusy, resize }) {
  let pending;
  async function command(what, body) {
    if (what === 'stop') {
      setTimeout(() => shutdown(0), 50);
      return { ok: true, saveFaults: [...saveFaults] };
    }
    if (what === 'sleep') {
      if (pending || isBusy()) return { ok: false, error: 'game busy; try sleep again' };
      if (state.phase !== 'sleeping') await sleep('closed on request');
      return { ok: true, sleeping: state.error, saveFaults: [...saveFaults] };
    }
    if (what !== 'reload') return execute(what, body);

    // The deadline belongs to this caller. Keep the queue position and the full reply for retries.
    const { timeout = 60, cores, ...options } = body;
    const key = JSON.stringify(options);
    const queued = state.phase === 'waiting-core';
    const changing = cores !== undefined && cores !== state.cores;
    if (changing && !resize) return { ok: false, error: 'this game has no core claim to resize' };
    if (pending) {
      const coresOnly = cores !== undefined && !Object.keys(options).length;
      const sameLoad = pending.key === key || coresOnly;
      const sameCount = cores === undefined || cores === (pending.body.cores ?? state.cores);
      if (!sameLoad || (!queued && !sameCount)) {
        return { ok: false, error: 'a different reload is still running; check play.mjs status' };
      }
    }
    // The initial load can be waiting ahead of execute(), or the reload itself can be waiting.
    if (queued && changing) {
      resize(cores);
      if (pending) pending.body.cores = cores;
    }
    pending ??= { key, body, result: execute(what, body).finally(() => { pending = null; }) };
    let timer;
    const wait = new Promise(resolve => {
      timer = setTimeout(() => resolve({ ok: true, waiting: state.phase === 'waiting-core' ? coreWait() : 'the game to load' }), timeout * 1000);
    });
    try {
      const reply = await Promise.race([pending.result, wait]);
      return queued && changing ? { note: 'Changed core count. Rejoined the back of the queue.', ...reply } : reply;
    }
    finally { clearTimeout(timer); }
  }
  command.reloading = () => !!pending;
  return command;
}

async function serve(conf) {
  const { launchGames } = await import('./lib/play.mjs');
  const { corePlan } = await import('./cores.mjs');
  // lazy: a blocking claim would leave the control port dead while it waits for room
  const plan = corePlan({ lazy: true, hosted: !!conf.host }), lease = plan?.lease ?? null;
  const state = { port: conf.port, pid: process.pid, tree: TREE, what: conf.what, bannerTask: conf.bannerTask ?? null, openingBanners: [], phase: 'starting', startedAt: Date.now(), log: logPath(conf.port), token: randomBytes(12).toString('hex'), ctl: null, cores: plan?.n ?? null, profile: null };
  const save = (patch) => { Object.assign(state, patch); writeState(state); };
  const log = (...a) => console.log(new Date().toISOString().slice(11, 19), ...a);
  save({ claim: lease?.name });

  const coreWait = () => `${state.cores} free cores from the ledger (cores.py list shows the queue)`;
  function resize(cores) {
    lease.resize(cores);
    save({ cores: plan.n });
  }
  let gamesOf = null, g = null, lastErr = 0, lastUsed = Date.now(), busy = null, loaded;
  const calls = { sim, editedAfter: null };
  const saveFaults = new Set();
  let ready = new Promise((r) => { loaded = r; });
  const [w, h] = (conf.size ?? '1400x900').split('x').map(Number);

  async function open(what, savePath, bannerTask = state.bannerTask) {
    const t0 = Date.now();
    const city = savePath ? null : what;
    g = await gamesOf.open({ url: conf.url, city, save: savePath, saveVia: conf.via, mode: conf.mode, paused: !conf.run, query: conf.query, failOnInvariant: false });
    g.driver.onAimMove = (line) => busy?.aimMoves.push(line);
    lastErr = 0;
    g.page.on('crash', () => { log('page crashed'); shutdown(1); });
    save({ what, bannerTask, openingBanners: await g.checkInvariants() });
    conf.save = savePath;
    const loadS = Math.round((Date.now() - t0) / 100) / 10;
    log(`opened ${what} in ${loadS} s`);
    return loadS;
  }

  let stopping = false, closing;
  async function closeBrowser() {
    closing ??= gamesOf?.close().catch((e) => log('close:', e.message));
    await closing;
    gamesOf = g = closing = null;
    calls.editedAfter = null;
  }
  function sleep(reason) {
    ready = releaseGame({ save, closeBrowser, lease }, { sleep: reason });
    return ready;
  }
  async function shutdown(code = 0) {
    if (stopping) return;
    stopping = true;
    log('stopping');
    await closeBrowser();
    removeState(state);
    process.exit(code);
  }

  const command = playControl({
    state, coreWait, resize: lease && resize, execute, sleep, shutdown, saveFaults,
    isBusy: () => busy || closing || !['ready', 'failed', 'sleeping'].includes(state.phase),
  });
  // the control port opens at once, so a command sent while loading waits for the load
  const server = createServer((req, res) => {
    let raw = '';
    req.on('data', (d) => { raw += d; });
    req.on('end', async () => {
      const reply = (o) => { res.writeHead(200, { 'content-type': 'application/json' }); res.end(JSON.stringify(o, jsonable)); };
      if (req.headers['x-token'] !== state.token) { res.writeHead(403); res.end(); return; }
      lastUsed = Date.now();
      res.once('finish', () => { lastUsed = Date.now(); });
      const what = req.url.slice(1);
      let body;
      try { body = JSON.parse(raw || '{}'); } catch { return reply({ ok: false, error: 'bad request' }); }
      reply(await command(what, body));
    });
  });

  async function execute(what, body) {
    const t0 = Date.now(), deadline = t0 + (body.timeout ?? 60) * 1000;
    try {
      // A call ahead of us can start a new load while we wait for the old page.
      for (;;) {
        const before = ready;
        const wait = busy?.p ?? before;
        if (what === 'reload') await wait;
        else await Promise.race([wait, timeoutAt(deadline, () => state.phase === 'waiting-core' ? coreWait() : busy ? `the ${busy.what} call` : 'the game to load')]);
        if (!busy && before === ready) break;
      }
    } catch (e) {
      return { ok: false, ms: Date.now() - t0, error: e.message };
    }
    if (state.phase !== 'ready' && what !== 'reload') return { ok: false, ms: Date.now() - t0, error: state.error };
    const mine = { what, aimMoves: [] };
    let out;
    try {
      if (what === 'reload') {
        const run = handle(what, body, deadline);
        ready = run.catch(() => {});
        out = { ok: true, result: await run };
      } else {
        let done;
        mine.p = new Promise(r => { done = r; });
        busy = mine;
        const run = handle(what, body, deadline);
        const finish = () => {
          if (busy !== mine) return;
          lastUsed = Date.now();
          busy = null;
          done();
        };
        run.finally(finish).catch(() => {});
        setTimeout(() => {
          if (busy === mine) log(`${what}: still running 10 s past its timeout; the next call goes ahead`);
          finish();
        }, deadline - Date.now() + 10000);
        out = { ok: true, result: await Promise.race([run, timeoutAt(deadline, () => `the ${what} call (its --timeout)`)]) };
      }
    } catch (e) {
      out = { ok: false, ms: 0, error: String(e?.message ?? e).split('\n').slice(0, 3).join(' ') };
      try {
        out.status = await g.see.status().catch(() => undefined);
        out.notes = (await g.see.notes()).map((n) => n.text);
        const tags = await g.see.tags();
        if (tags.length) out.tags = tags.map((t) => (t.bad ? '[bad] ' : '') + t.text);
        const lastSound = (await g.state.bonks()).last;
        if (lastSound) out.lastSound = lastSound;
      } catch {}
    }
    out.ms = Date.now() - t0;
    const errs = g?.pageErrors() ?? [];
    if (errs.length > lastErr) { out.pageErrors = errs.slice(lastErr).map((s) => s.slice(0, 300)); lastErr = errs.length; }
    const banners = g ? await g.checkInvariants() : [];
    const fresh = [];
    const inv = what === 'reload' ? uncoveredBanners(banners, state.bannerTask) : newBanners(banners, (text) => {
      if (state.bannerTask) return;
      const fault = `${state.what}: ${text}. No open task named for this fault. Include it in the report.`;
      if (saveFaults.has(fault)) return;
      saveFaults.add(fault);
      fresh.push(fault);
    });
    // Keep warnings ahead of a long result that emit may truncate.
    if (fresh.length) out = { saveFaults: fresh, ...out };
    if (inv.length) {
      const msg = `red invariant banner (${inv.length}): ${inv.join(' | ')}`;
      const { ok: _ok, error: prevErr, ...rest } = out;
      out = { ok: false, error: prevErr ? `${prevErr}; ${msg}` : msg, invariants: inv, ...rest };
    }
    if (mine.aimMoves.length) out.aimMoves = mine.aimMoves;
    return out;
  }

  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  save({ ctl: server.address().port });

  const timeoutAt = (deadline, what) => new Promise((_, rej) => setTimeout(() => rej(new Error(`timed out waiting for ${what()}`)), Math.max(0, deadline - Date.now())));

  async function handle(what, body, deadline) {
    if (what === 'do') return runDo(g, body.code, deadline, calls);
    if (what === 'sim') return sim(body.read, body.arg);
    if (what === 'edits') return runEdits(g, body.items, deadline, calls);
    if (what === 'reload') {
      if (body.cores && body.cores !== state.cores) {
        // Chrome installs the worker count on its context at launch.
        await closeBrowser();
        resize(body.cores);
      }
      const target = body.what ?? state.what, savePath = body.what ? body.save : conf.save;
      const nextTask = 'bannerTask' in body ? body.bannerTask : state.bannerTask;
      const loadS = await load(target, savePath, nextTask, body);
      return { reopened: target, loadS };
    }
    throw new Error(`unknown call ${what}`);
  }

  async function sim(read, arg) {
    if (STATE[read]) return g.page.evaluate(STATE[read], arg ?? {});
    return g.page.evaluate(PAGE_EXPR, read);
  }

  setInterval(() => {
    const reason = stopReason(conf, state.phase, lastUsed, {
      busy: busy || closing || command.reloading(), held: lease?.held, waiting: () => othersWaiting(lease.name),
    });
    if (reason?.exit) { log(reason.exit); shutdown(0); }
    if (reason?.sleep) { log(reason.sleep); sleep(reason.sleep); }
  }, 30000).unref();
  for (const sig of ['SIGINT', 'SIGTERM', 'SIGBREAK']) process.on(sig, () => shutdown(0));

  async function load(target, savePath, bannerTask, reload) {
    const t0 = Date.now();
    const loadS = await loadPage({
      lease, save, conf, state, closeBrowser, onFailure,
      async close() {
        await g?.close().catch(() => {});
        g = null;
      },
      async open() {
        lastUsed = Date.now();
        if (!gamesOf) {
          save({ phase: 'launching' });
          gamesOf = await launchGames({ prefix: `tw-play-${conf.port}-`, size: [w || 1400, h || 900], touch: conf.touch, ...(conf.phone ? PHONE : {}) });
        }
        save({ profile: gamesOf.chrome.profile, phase: 'loading' });
        return open(target, savePath, bannerTask);
      },
    }, reload);
    save({ phase: 'ready', error: null, loadS: Math.round((Date.now() - t0) / 100) / 10 });
    lastUsed = Date.now();
    return loadS;
  }

  async function onFailure() {
    for (const p of gamesOf?.chrome?.ctx?.pages?.() ?? []) log('page', p.url(), JSON.stringify(await p.evaluate(() => ({ tw: !!window.tw, world: !!window.tw?.world?.value, tools: !!window.tw?.tools, demand: !!window.twDemand?.client, lastLoad: window.tw?.client?.lastLoad ?? null, lines: window.tw?.world?.value?.save?.lines?.length })).catch((x) => x.message)));
  }

  try {
    await load(conf.what, conf.save);
  } catch (e) {
    log('failed:', e.message);
  } finally {
    loaded();
  }
}

/** a page expression's value as JSON text: Maps as objects, Sets and typed arrays as arrays, long lists cut */
const PAGE_EXPR = async (src) => {
  const v = await new Function(`return (async () => (${src}\n))();`)();
  const seen = new WeakSet();
  const cut = (x, depth) => {
    if (x === null || typeof x !== 'object') return typeof x === 'function' ? '[function]' : typeof x === 'bigint' ? Number(x) : x;
    if (seen.has(x)) return '[seen]';
    seen.add(x);
    if (depth > 6) return '[deeper]';
    if (ArrayBuffer.isView(x)) x = Array.from(x.slice(0, 50));
    if (x instanceof Map) x = Object.fromEntries([...x.entries()].slice(0, 200));
    else if (x instanceof Set) x = [...x];
    if (Array.isArray(x)) { const a = x.slice(0, 200).map((y) => cut(y, depth + 1)); if (x.length > 200) a.push(`...${x.length} in all`); return a; }
    const o = {};
    for (const [k, y] of Object.entries(x)) o[k] = cut(y, depth + 1);
    return o;
  };
  return cut(v, 0);
};

/** one raw op item of an edits file, run in the page; waits for the world to change after the edit */
const EDIT_OP = async (item) => {
  const tw = window.tw, c = tw.client;
  const nearNode = ([lng, lat]) => { const p = tw.lngLatToPack(lng, lat); let best = null, bd = Infinity; for (const n of tw.world.value.nodes.values()) { const d = Math.hypot(n.x - p.x, n.y - p.y); if (d < bd) { bd = d; best = n.id; } } return best; };
  const free = ([lng, lat], level = -1) => { const p = tw.lngLatToPack(lng, lat); return { kind: 'free', x: p.x, y: p.y, level }; };
  const res = (v) => Array.isArray(v) ? v.map(res) : v && typeof v === 'object' ? ('$node' in v ? nearNode(v.$node) : '$free' in v ? free(v.$free, v.level ?? -1) : Object.fromEntries(Object.entries(v).map(([k, x]) => [k, res(x)]))) : v;
  const w0 = tw.world.value, t = performance.now();
  const a = await c.edit(res(item));
  while (tw.world.value === w0 && performance.now() - t < 3000) await new Promise((r) => setTimeout(r, 30));
  const s = JSON.stringify(a ?? null);
  return s.length < 400 ? a : { ok: a?.ok, issues: a?.issues?.slice?.(0, 5), line: a?.line, keys: Object.keys(a) };
};

async function runEdits(g, items, deadline, calls) {
  const after = (await g.state.trips())?.version ?? 0;
  const edits = [];
  for (const item of items) {
    if (Date.now() > deadline) throw new Error(`timed out after ${edits.length} of ${items.length} edits`);
    const result = await runEdit(g.page, item);
    // No newer solve is owed for a refused edit.
    if (result?.ok !== false) calls.editedAfter = after;
    edits.push(result);
  }
  return { after, edits };
}

/** one item of an edits file (`op`, `line`, or `across`) */
async function runEdit(page, item) {
  if (item.op) return page.evaluate(EDIT_OP, item);
  const pts = item.line ?? (item.across ? (() => {
    const [lng, lat] = item.across, km = item.km ?? 2, d = km / (111.32 * Math.cos((lat * Math.PI) / 180));
    return [-1, 0, 1].map((k) => [lng + k * d, lat]);
  })() : null);
  if (!pts) throw new Error(`an edit wants "op", "line" or "across": ${JSON.stringify(item).slice(0, 100)}`);
  const name = item.name, trains = item.line ? item.trains : item.trains ?? [6, 4, 3];
  const before = await blueprints(page);
  const { nodes, issues } = await page.evaluate(async (pts) => {
    const tw = window.tw, c = tw.client;
    // `skip`: node ids left out (a line's own track is found among the nodes its routes added, not the network's)
    const nearNode = ([lng, lat], skip) => { const p = tw.lngLatToPack(lng, lat); let best = null, bd = Infinity; for (const n of tw.world.value.nodes.values()) { if (skip.has(n.id)) continue; const d = Math.hypot(n.x - p.x, n.y - p.y); if (d < bd) { bd = d; best = n.id; } } return best; };
    const free = ([lng, lat], level = -1) => { const p = tw.lngLatToPack(lng, lat); return { kind: 'free', x: p.x, y: p.y, level }; };
    const send = async (op) => {
      const w0 = tw.world.value, t = performance.now();
      const a = await c.edit(op);
      while (tw.world.value === w0 && performance.now() - t < 3000) await new Promise((r) => setTimeout(r, 30));
      return a;
    };
    const old = new Set([...tw.world.value.nodes.values()].map((n) => n.id)), mine = (p) => nearNode(p, old);
    // every step's refusal, named, so the first cause shows (a station on a crossing, then the line's path)
    const issues = [];
    const step = async (what, op) => { const a = await send(op); if (a?.ok === false) issues.push(`${what}: ${(a.issues ?? []).join(', ')}`); return a; };
    await step('track 1', { op: 'route', from: free(pts[0]), to: free(pts[1]), pis: [], tracks: 2 });
    for (let k = 2; k < pts.length; k++) await step(`track ${k}`, { op: 'route', from: { kind: 'node', node: mine(pts[k - 1]) }, to: free(pts[k]), pis: [], tracks: 2 });
    return { nodes: pts.map(mine), issues };
  }, pts);
  const stops = [];
  for (const [k, node] of nodes.entries()) {
    const st = await placeStationEdit(page, { at: { kind: 'node', node }, platform: 200, name: '' });
    if (st.ok) stops.push(st.station);
    else issues.push(`station ${k + 1}: ${(st.issues ?? []).join(', ')}`);
  }
  const made = await lineDrawn(page, before, { stops, name: name ?? 'Check', trains });
  issues.push(...made.refused);
  return { ok: !issues.length, line: made.line, issues };
}

function callTable(group, methods, reads = {}, driver) {
  function unknown(name) {
    const names = [...new Set([...Object.keys(methods), ...Object.keys(reads)])];
    throw new Error(`no ${driver ? 'read' : 'call'} ${group}.${name}; ${group} has: ${names.join(', ')}`);
  }
  const read = (name, arg = {}) => {
    if (!Object.hasOwn(reads, name)) unknown(name);
    return driver[group](name, arg);
  };
  return new Proxy(driver ? Object.assign(read, methods) : methods, {
    get(_, name) {
      if (name === 'then' || name === 'toJSON' || typeof name === 'symbol') return undefined;
      if (Object.hasOwn(methods, name)) return methods[name];
      if (Object.hasOwn(reads, name)) return (arg) => read(name, arg);
      unknown(name);
    },
  });
}

export async function runDo(g, code, deadline, calls) {
  // a wait ends before the call does, so its own message (what it waited for, the last value) is the answer;
  // all but the final give up after 20 s unless given { timeout } in ms
  const left = (cap = Infinity) => Math.max(500, Math.min(cap, deadline - Date.now() - 2000));
  const waitTimeout = (o) => left(o.timeout ?? 20000);
  const until = (get, ok, o = {}) => g.until(get, ok, { ...o, timeout: waitTimeout(o) });
  const wait = {
    settled: (o = {}) => g.driver.state('settle', { timeout: waitTimeout(o) }),
    async final(o = {}) {
      const opts = { polling: 250, after: calls.editedAfter, ...o, timeout: left(o.timeout) };
      try {
        await g.waitDemand(opts);
      } catch (err) {
        if (err.name !== 'TimeoutError') throw err;
        const [d, t] = await Promise.all([g.state.demand(), g.state.trips()]).catch(() => [null, null]);
        if (!d) throw err;
        const hint = opts.after != null && (d.newest == null || d.newest <= opts.after)
          ? `. No solve newer than v${opts.after} has arrived. Use wait.final({ after: null }) for the last solve.` : '';
        throw new Error(`wait.final timed out (view v${d.version ?? '?'}, round ${t?.round ?? '?'}, newest solve v${d.newest ?? '?'})${hint}`, { cause: err });
      }
      const t = await g.state.trips();
      if (calls.editedAfter !== null && t.version > calls.editedAfter) calls.editedAfter = null;
      return t;
    },
    panel: (text = null) => until(() => g.see.panel(), (p) => !!p?.text && (!text || p.text.includes(text)), { what: `a panel${text ? ` with "${text}"` : ''}` }),
    blueprintBar: () => until(() => g.see.blueprintBar(), Boolean, { what: 'the selection bar' }),
    selection: (kind = null) => until(() => g.state.selection(), (s) => !!s && (!kind || s.kind === kind), { what: `a selection${kind ? ` of kind ${kind}` : ''}` }),
    lines: (n) => until(() => g.state.counts(), (c) => c.lines >= n, { what: `${n} lines` }),
    bubbles: (o = {}) => until(() => g.state.bubbles(o), (b) => b.length >= (o.n ?? 1), { what: 'demand bubbles drawn', every: 300 }),
    async days(n, o = {}) {
      // a clock just started can be held a moment
      const c0 = await until(() => g.state.clock(), (c) => c.running && !c.held, { timeout: 5000, what: 'the clock to run (clock({ run: true }) first)' });
      return until(() => g.state.clock(), (c) => c.now >= c0.now + n * 86400, { what: `${n} game days`, every: 500, timeout: Infinity, ...o });
    },
    until,
  };
  const clock = ({ run, speed } = {}) => g.page.evaluate(({ run, speed }) => {
    const c = window.tw.clock;
    if (run !== undefined) c.setRunning(!!run);
    if (speed !== undefined) c.setSpeed(speed);
    return { running: c.running.peek(), speed: c.speed.peek() };
  }, { run, speed });
  const scope = {
    g, page: g.page, act: callTable('act', g.act), wait: callTable('wait', wait),
    see: callTable('see', g.see, SEE, g.driver), state: callTable('state', g.state, STATE, g.driver),
    clock, sim: calls.sim,
    edit: async (item) => (await runEdits(g, [item], deadline, calls)).edits[0],
    async shot(name, { now = false, at, zoom, ...opts } = {}) {
      if (zoom != null && at == null) throw new Error('zoom needs at');
      if (at != null) await g.act.camera(at, zoom);
      if (!now) await wait.settled(opts);
      return g.shot(name, opts);
    },
  };
  const AsyncFunction = (async () => {}).constructor;
  const names = Object.keys(scope);
  let fn;
  try { fn = new AsyncFunction(...names, `return (${code}\n);`); }
  catch { fn = new AsyncFunction(...names, `{\n${code}\n}`); }
  return fn(...Object.values(scope));
}

if (process.argv[1] && resolve(process.argv[1]).toLowerCase() === ME.toLowerCase()) {
  const [cmd, ...rest] = process.argv.slice(2);
  if (cmd) pinSelf();
  if (cmd === 'serve') await serve(JSON.parse(rest[0]));
  else if (cmd === 'start') await start(parseArgs(rest));
  else if (['do', 'sim', 'edits', 'reload', 'status', 'sleep', 'stop'].includes(cmd)) await client(cmd, parseArgs(rest));
  else {
    console.log(readFileSync(ME, 'utf8').split('\n').filter((l) => l.startsWith('//')).slice(0, 14).map((l) => l.slice(3)).join('\n'));
    process.exit(cmd ? 1 : 0);
  }
}
