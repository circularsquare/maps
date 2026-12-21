// T-5436: the load invariants, on the converted NYC and Tokyo saves opened the player's way (Saved games, Open a file)
// from 8800's last build: the load makes one whole solve, none of its solves is thrown away before its final, and no
// pack is downloaded twice or missing. Catches an extra load solve (T-5433) or a pack re-fetch after the load (T-5434)
// without a perf_bench run. Counts only, no timings, so it runs on any cores.
//
//   node trainworld/checks/load-invariants.mjs due <commit>      after an 8800 build (snap8800.py calls it): starts a
//        hidden run when workers, loading or demand changed since the last run's commit and that run began 4 h ago or more
//   node trainworld/checks/load-invariants.mjs run [--dist <dir> | --url <base>] [--saves nyc,tokyo] [--record]
//        one run now, on a hard-linked copy of the dist (default 8800's), so a rebuild swapping it mid-run changes nothing;
//        --url: an agent's own Vite instead (http://localhost:6153/), through a proxy that counts its requests;
//        --record (the hidden run) writes the state, appends runs.jsonl and messages the orchestrator (inbox.py) on a failure;
//        a run that could not tell (Chrome, a timeout, a crash) is told too, checks nothing and is retried
//   node trainworld/checks/load-invariants.mjs splits                (T-5451) local-splits.json covers every city with localTrips
//   node trainworld/checks/load-invariants.mjs status               the last run and what changed since
//
// State, runs.jsonl and the hidden run's log: artifacts/trainworld/load-invariants/ of the main tree.
import { spawnSync } from 'node:child_process';
import { startHidden } from './lib/hidden.mjs';
import { createServer, request as httpRequest } from 'node:http';
import { appendFileSync, copyFileSync, existsSync, linkSync, mkdirSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { serveStatic } from './static-serve.mjs';

const TREE = resolve(fileURLToPath(new URL('../..', import.meta.url)));
const MAPS = TREE.replace(/[\\/]\.tw-trees[\\/][^\\/]+$/, '');
const HOME = join(MAPS, 'artifacts', 'trainworld', 'load-invariants');
const STATE = join(HOME, 'state.json');
const SNAP = join(MAPS, '.tw-snap');
const SAVES = { nyc: 'T-007-real-nyc-converted.save', tokyo: 't3939-standin-13zones-converted.save' };
/** what a load's solves and downloads come from: a change here can move the invariants */
const WATCH = ['trainworld/app/src/workers', 'trainworld/app/src/game/loading.ts',
  'trainworld/app/src/game/registry.json', 'trainworld/app/src/game/market-rows.json', 'trainworld/sim/src/demand', 'trainworld/sim/src/shared'];
const EVERY_MS = 4 * 3600e3;
/** as perf_bench: a fixed worker count, so the plan (and its re-deal) is the same whatever the cores */
const WORKERS = 3;
/** after the final: how long without a pack request before the downloads count as done (a re-deal follows the final) */
const QUIET_MS = 5000;
/** T-5493: small <id>.json pack headers may be read up to 3 times under no-store: initial downloadPack, deliberate
 * T-484 post-.bin safety re-read, and clockGround worker packHeader. Every other pack fetch (.bin, .market.json,
 * .places.json, ranged reads, outlines/regions) allows at most 1. */
const PACK_HEADER_RE = /^\/packs\/(?!outlines\.json$|regions\.json$)[^/.]+\.json$/;
const MAX_HEADER_FETCHES = 3;

const args = process.argv.slice(2);
const opt = (k, d) => { const i = args.indexOf('--' + k); return i < 0 ? d : (args[i + 1] === undefined || args[i + 1].startsWith('--') ? true : args[i + 1]); };
const git = (dir, ...a) => spawnSync('git', ['-C', dir, ...a], { encoding: 'utf8', windowsHide: true });
const readState = () => { try { return JSON.parse(readFileSync(STATE, 'utf8')); } catch { return {}; } };
const writeState = (s) => { mkdirSync(HOME, { recursive: true }); writeFileSync(STATE, JSON.stringify(s, null, 1) + '\n'); };
const short = (c) => (c ? c.slice(0, 9) : 'none');
const outcome = (r) => (r.ok ? 'ok' : r.code === 2 ? 'COULD NOT RUN' : 'FAILED') + ' (' + short(r.commit) + ')' + (r.ok ? '' : ': ' + r.failures.join('; '));
const alive = (pid) => { try { process.kill(pid, 0); return true; } catch { return false; } };

/** the WATCH files changed from `base` to `head`; every one when there is no base or git can't tell */
function changedSince(base, head) {
  if (!base) return ['(no run yet)'];
  const r = git(MAPS, 'diff', '--name-only', base + '..' + head, '--', ...WATCH);
  return r.status === 0 ? r.stdout.split('\n').filter(Boolean) : ['(git diff ' + base.slice(0, 9) + '..' + head.slice(0, 9) + ' failed)'];
}

function due(commit) {
  if (!commit) throw new Error('due <commit>');
  const st = readState();
  const changed = changedSince(st.checked, commit);
  const say = (s) => console.log('load invariants: ' + s);
  if (st.result && !st.result.ok) say('LAST RUN ' + outcome(st.result));
  if (!changed.length) return say('nothing in workers, loading or demand changed since ' + short(st.checked));
  const wait = st.at ? Date.parse(st.at) + EVERY_MS - Date.now() : 0;
  if (wait > 0) return say(changed.length + ' files changed since ' + short(st.checked) + '; next run due after ' + new Date(Date.now() + wait).toISOString().slice(0, 16) + 'Z');
  writeState({ ...st, at: new Date().toISOString(), started: commit });
  const cmd = join(HOME, 'run.cmd');
  writeFileSync(cmd, `@echo off\r\ncd /d "${MAPS}"\r\n"${process.execPath}" "${join(MAPS, 'trainworld', 'checks', 'load-invariants.mjs')}" run --record > "${join(HOME, 'last.log')}" 2>&1\r\n`);
  say('started (' + changed.length + ' files changed): ' + startHidden(cmd) + ', log ' + join(HOME, 'last.log'));
}

/** `src` as hard links under `dst` (a copy where a link can't be made) */
function linkTree(src, dst) {
  mkdirSync(dst, { recursive: true });
  for (const name of readdirSync(src)) {
    const a = join(src, name), b = join(dst, name);
    if (statSync(a).isDirectory()) linkTree(a, b);  // statSync follows a junction or symlink, which a dirent does not
    else try { linkSync(a, b); } catch { copyFileSync(a, b); }
  }
}

/** one save loaded: its whole solves, those whose final was never shown, and the packs asked twice or missing */
async function loadOne(games, url, tally, name) {
  const t = Date.now();
  const g = await games.open({ url, save: join(MAPS, 'artifacts', 'trainworld', 'perfbench', 'saves', SAVES[name]), paused: false, query: { demandWorkers: WORKERS } });
  try {
    await g.waitDemand({ timeout: 1800e3 });
    for (let k = 0; k < 120 && Date.now() - tally.lastPack < QUIET_MS; k++) await g.page.waitForTimeout(500);
    const solves = await g.page.evaluate(() => {
      const d = window.twDemand, seen = window.__twFinals ?? {};
      return d.log.filter((s) => !s.rough && !d.client.fversions?.has(s.version)).map((s) => ({ v: s.version, final: !!seen[s.version] }));
    });
    const asked = new Map();
    for (const k of tally.packs) asked.set(k, (asked.get(k) ?? 0) + 1);
    const rawErrors = g.pageErrors();
    return {
      solves: solves.length, aborted: solves.filter((s) => !s.final).map((s) => s.v),
      twice: [...asked].filter(([k, n]) => n > (PACK_HEADER_RE.test(k) ? MAX_HEADER_FETCHES : 1)).map(([k, n]) => k + ' x' + n),
      missing: [...tally.missing],
      packs: tally.packs.length, errors: rawErrors.length, errorTexts: tallyErrors(rawErrors), s: Math.round((Date.now() - t) / 1000),
    };
  } catch (e) {
    throw Object.assign(e, { errorTexts: tallyErrors(g.pageErrors()) });
  } finally { await g.close(); }
}

const firstLine = (e) => String(e?.message ?? e).split('\n')[0].slice(0, 300);
const MAX_ERROR_TEXTS = 10;

function tallyErrors(raw) {
  const counts = new Map();
  for (const e of raw) {
    const text = String(e).replace(/\s+/g, ' ').trim().slice(0, 300);
    counts.set(text, (counts.get(text) ?? 0) + 1);
  }
  const all = [...counts].map(([text, count]) => ({ text, count }));
  if (all.length <= MAX_ERROR_TEXTS) return all;
  const rest = all.slice(MAX_ERROR_TEXTS);
  return [...all.slice(0, MAX_ERROR_TEXTS), { text: `and ${rest.length} more`, count: rest.reduce((s, e) => s + e.count, 0), more: true }];
}

/** A proxy on 127.0.0.1 in front of the server at `base` (a dev server), calling `onRequest({ path, range, status })` as
 * each answer comes, paths as `serveStatic` gives them; the packs are sent no-store, as the site sends them. */
function serveProxy(base, { onRequest }) {
  const to = new URL(base);
  const server = createServer((req, res) => {
    let p = decodeURIComponent((req.url ?? '/').split('?')[0]);
    if (p.endsWith('/')) p += 'index.html';
    const up = httpRequest({ host: to.hostname, port: to.port, method: req.method, path: req.url, headers: { ...req.headers, host: to.host } }, (r) => {
      onRequest({ path: p, range: req.headers.range ?? null, status: r.statusCode });
      const headers = { ...r.headers };
      if (p.startsWith('/packs/')) headers['cache-control'] = 'no-store';
      res.writeHead(r.statusCode ?? 502, headers);
      r.pipe(res);
    });
    up.on('error', () => { res.statusCode = 502; res.end(); });
    req.pipe(up);
  });
  return new Promise((r) => server.listen(0, '127.0.0.1', () => r({ url: 'http://127.0.0.1:' + server.address().port + '/', close: () => server.close() })));
}

/** loads each of `ran.names` into `ran.saves`; a save that could not load (Chrome, a timeout, a crash) gets `failed` */
async function check(ran) {
  const url = opt('url', null);
  const src = resolve(opt('dist', join(SNAP, 'trainworld', 'app', 'dist')));
  if (!url && !existsSync(join(src, 'index.html'))) throw new Error('no build at ' + src);
  ran.commit = opt('dist', null) || url ? null : git(SNAP, 'rev-parse', 'HEAD').stdout.trim() || null;
  mkdirSync(HOME, { recursive: true });
  for (const d of readdirSync(HOME)) { const pid = Number(/^dist-(\d+)$/.exec(d)?.[1]); if (pid && !alive(pid)) rmSync(join(HOME, d), { recursive: true, force: true }); }
  const dist = join(HOME, 'dist-' + process.pid);
  const t = Date.now();
  try {
    if (!url) {
      linkTree(src, dist);
      console.log('linked ' + src + (ran.commit ? ' (' + ran.commit.slice(0, 9) + ')' : '') + ' in ' + Math.round((Date.now() - t) / 1000) + ' s');
    }
    // a page's downloads count from its document's request: the save opens by reloading the page
    const tally = { packs: [], missing: new Set(), lastPack: 0 };
    const onRequest = ({ path, range, status }) => {
      if (path === '/index.html') { tally.packs = []; tally.missing = new Set(); return; }
      if (!path.startsWith('/packs/')) return;
      tally.lastPack = Date.now();
      if (status === 404) tally.missing.add(path); else tally.packs.push(path + (range ? ' ' + range : ''));
    };
    const srv = url ? await serveProxy(url, { onRequest }) : await serveStatic(dist, { onRequest });
    try {
      const { launchGames } = await import('./lib/play.mjs');
      for (const n of ran.names) {
        let games = null;
        try {
          games = await launchGames({ prefix: 'tw-loadinv-' });
          // every version whose final the page showed: a solve with none was thrown away (or never ended)
          await games.chrome.ctx.addInitScript(() => { const seen = (window.__twFinals = {}); setInterval(() => { const v = window.twDemand?.view?.(); if (v?.final) seen[v.version] = true; }, 50); });
          ran.saves[n] = await loadOne(games, srv.url, tally, n);
        } catch (e) { ran.saves[n] = { failed: firstLine(e), ...(e?.errorTexts ? { errorTexts: e.errorTexts } : {}) }; } finally { await games?.close().catch(() => {}); }
      }
    } finally { srv.close(); }
  } finally { rmSync(dist, { recursive: true, force: true }); }
}

async function run() {
  const record = !!opt('record', false);
  const names = String(opt('saves', 'nyc,tokyo')).split(',');
  for (const n of names) if (!SAVES[n]) throw new Error('no save ' + n + ' (' + Object.keys(SAVES).join(', ') + ')');
  const ran = { names, commit: null, saves: {} };
  let crash = null;
  try { await check(ran); } catch (e) { if (!record) throw e; console.error(e); crash = firstLine(e); }
  // failures break an invariant; `unsure` is what kept the run from telling, so such a run checks nothing
  const failures = [], unsure = crash ? ['run: ' + crash] : [];
  for (const [n, r] of Object.entries(ran.saves)) {
    if (r.failed) { unsure.push(n + ': ' + r.failed); continue; }
    if (r.solves !== 1) failures.push(n + ': ' + r.solves + ' load solves');
    if (r.aborted.length) failures.push(n + ': ' + r.aborted.length + ' solves never final (v' + r.aborted.join(', v') + ')');
    if (r.twice.length) failures.push(n + ': ' + r.twice.length + ' packs downloaded twice (' + r.twice.slice(0, 4).join(', ') + ')');
    if (r.missing.length) failures.push(n + ': ' + r.missing.length + ' packs missing (' + r.missing.slice(0, 4).join(', ') + ')');
  }
  const problems = [...failures, ...unsure];
  const code = failures.length ? 1 : unsure.length ? 2 : 0;
  const result = { commit: ran.commit, at: new Date().toISOString(), ok: !code, code, inconclusive: !!unsure.length, failures: problems, saves: ran.saves };
  for (const [n, r] of Object.entries(ran.saves)) {
    console.log(n.padEnd(6) + (r.failed ? ' COULD NOT LOAD ' + r.failed : ' ' + r.solves + ' solves, ' + r.aborted.length + ' never final, ' + r.packs + ' pack requests, ' + r.twice.length + ' twice, ' + r.missing.length + ' missing, ' + r.errors + ' page errors, ' + r.s + ' s'));
    for (const { text, count, more } of r.errorTexts ?? []) console.log(more ? '  ' + text : '  page error x' + count + ': ' + text);
  }
  console.log(['ok', 'FAILED: ', 'INCONCLUSIVE: '][code] + problems.join('; '));
  if (!record) return code;
  const st = readState();
  // a run that could not tell leaves the commit unchecked and the next build retries; after two in a row the 4 h wait
  // stands, so a broken Chrome does not run (and message) on every build
  writeState(result.inconclusive ? { ...st, at: st.result?.inconclusive ? st.at : undefined, result } : { ...st, checked: ran.commit, result });
  appendFileSync(join(HOME, 'runs.jsonl'), JSON.stringify(result) + '\n');
  if (code) {
    const title = failures.length ? 'Load invariants failed' : 'Load invariants could not run';
    const py = existsSync(join(MAPS, 'venv', 'Scripts', 'python.exe')) ? join(MAPS, 'venv', 'Scripts', 'python.exe') : 'python';
    const detail = problems.join('; ').slice(0, 300);
    const msg = `[load-invariants, automatic] ${title} on 8800 build ${short(ran.commit)}: ${detail} | log ${join(HOME, 'last.log')}`;
    spawnSync(py, [join(MAPS, 'trainworld', 'tools', 'inbox.py'), 'send', '--role', 'main', msg], { cwd: MAPS, windowsHide: true, stdio: 'inherit' });
  }
  return code;
}

function status() {
  const st = readState();
  if (!st.started) return console.log('no run yet');
  console.log('last started on ' + short(st.started) + (st.at ? ' at ' + st.at : ' (a retry is due)') + '; last result ' + (st.result ? outcome(st.result) + ' at ' + st.result.at : 'none yet') + '; last checked ' + short(st.checked));
  const head = git(MAPS, 'rev-parse', 'master').stdout.trim();
  console.log(changedSince(st.checked, head).length + ' watched files changed since, up to master ' + head.slice(0, 9));
}

/** T-5451: local-splits.json covers every city with localTrips, each [walk, none] permille with walk + none <= 1000; returns the problems */
function splitsProblems(game = join(TREE, 'trainworld', 'app', 'src', 'game')) {
  let splits;
  try { splits = JSON.parse(readFileSync(join(game, 'local-splits.json'), 'utf8')); } catch (e) { return ['local-splits.json: ' + firstLine(e)]; }
  const bad = [], missing = [];
  for (const c of JSON.parse(readFileSync(join(game, 'registry.json'), 'utf8')).cities) {
    if (!(c.localTrips > 0)) continue;
    const s = splits[c.id];
    if (!s) missing.push(c.id);
    else if (!(Array.isArray(s) && s.length === 2 && s.every((v) => Number.isInteger(v) && v >= 0 && v <= 1000) && s[0] + s[1] <= 1000)) bad.push(c.id);
  }
  return [...(missing.length ? [missing.length + ' cities without a split (' + missing.slice(0, 4).join(', ') + ')'] : []),
    ...(bad.length ? [bad.length + ' invalid splits (' + bad.slice(0, 4).join(', ') + ')'] : [])];
}

const cmd = args[0];
if (cmd === 'splits') { const p = splitsProblems(); console.log(p.length ? 'local splits FAILED: ' + p.join('; ') : 'local splits ok'); process.exit(p.length ? 1 : 0); }
else if (cmd === 'due') due(args[1]);
else if (cmd === 'status') status();
else if (cmd === 'run') run().then((c) => process.exit(c), (e) => { console.error(e); process.exit(2); });
else console.log(readFileSync(fileURLToPath(import.meta.url), 'utf8').split('\n').filter((l) => l.startsWith('//')).join('\n'));
