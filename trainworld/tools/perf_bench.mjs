// T-4025: the performance bench. A fixed set of saves measured the same way on any build: load, trips calculated,
// one fixed edit, memory, bytes downloaded, and counts of the work done that do not depend on how busy the machine
// is. `run` appends one line per save to notes/perf-ledger.jsonl and flags anything over 10% worse than the last
// publish. How to read it and when to run which saves: notes/T-4025.md.
//
//   node trainworld/tools/perf_bench.mjs build <commit | tree folder> [--label L]   a production build, printed path
//   node trainworld/tools/perf_bench.mjs run <dist> --label L [--saves typical,big] [--runs 1]
//        [--published vX.Y.Z] [--no-ledger] [--edit-trips] [--min-cores 3]       measure, append to the ledger
//        [--baseline] [--cores 4] [--workers 3|auto] [--query key=value]
//   --workers auto, --query and --no-core-ledger imply --no-ledger and rule out --baseline and --published.
//   --no-core-ledger: a computer without cores.py (ops/laptop_bench.mjs)
//        [--focus nyc|tyo|sel|<lng,lat,zoom>] [--pan na|asia|<lng,lat,zoom;...>]   T-5452: --pan adds the memory after a flight
//   node trainworld/tools/perf_bench.mjs run <dist> --leaks                         before a publish, about 65 s: exits 1 if edits leave old networks or edge maps behind (`leakRounds` says what it can't see)
//
// The saves are players' (checks/player-saves.json). Inside .tw-trees/<name>/ the default is typical and a run is diffed against master's stored numbers
// (perfbench/baseline.json) by itself; only the main tree writes the baseline, with `run <dist> --label L --baseline`
// (both saves, replaces those saves' lines). Times count only under a core hold (ops/bench_hold.ps1 -Run "node ... run ..."):
// a bare run gives bytes and memory, and writes no ledger line and no baseline.
//   node trainworld/tools/perf_bench.mjs compare <old> <new> [--saves typical] [--pairs 3] [--on laptop] [--first-open] [--setup]
//                                                     two builds in turns: the only fair wall-clock. Each side a release (v0.5.0.6), a build's
//                                                     folder, or the live game (https://anita.garden/trainsworld/). It makes the saves, checks that both sides are alike, times them
//                                                     and prints the verdict (perf_compare.mjs; docs/orchestrator/publish.md "The full speed test")
//        It takes 2 cores to see what loads and holds 4 (ops/bench_hold.ps1) only during each timed opening: start it without a hold
//        --workers n: Cores set to n in both builds, when Auto gives them different numbers
//        --first-open: opening the save as it is for the first time, converting included. --setup: makes the saves, compares
//        what each build loaded and stops. --on laptop: the timing runs on Anita's laptop (ops/laptop_bench.mjs; --anyway: when it isn't fit)
//   For run and compare, --saves also takes names in perfbench/saves/<name>.save or key=path items
//   (unique keys of lowercase letters, digits and hyphens, excluding bench names). Full run records include riders
//   by line id before the fixed edit. The ledger keeps only the summary.
//   node trainworld/tools/perf_bench.mjs check-keys <key> ...                      validate custom save keys before building
//   node trainworld/tools/perf_bench.mjs check [--label L]                          flags of the ledger's lines for L (default the last)
//   node trainworld/tools/perf_bench.mjs published <label> <vX.Y.Z>                 after a publish: its lines become the reference
//   node trainworld/tools/perf_bench.mjs trend [--save typical] [--last 12]              T-5452: the ledger as a table by release: load, edit,
//        downloads, settled total / GPU / arrays / browser MB, growth after a pan, and each big save against its city alone (`-` where a
//        line predates a field). Reads the ledger only. Pairs: run the saves na-nyc / nyc-alone, asia-tyo / tyo-alone (a
//        saves/<name>.save each) with --focus and --pan, e.g. `run <dist> --label L --saves na-nyc,nyc-alone --focus nyc --pan na`
//
// From the maps root or a tree; the ledger is always the main tree's. Builds go through checks/agent-tree.mjs; dists,
// Cargo target dirs, saves and each run's full record live in the main tree's artifacts/trainworld/perfbench/. Each run
// is a fresh headless Chrome with its own profile and by default 3 demand workers whatever the cores (compare: Auto, as Anita plays), so the work counts compare
// however busy the machine is.
import { spawn, spawnSync } from 'node:child_process';
import { ownerAlive } from '../checks/cores.mjs';
import { packsForTree } from '../checks/lib/packs-for-tree.mjs';
import { progress } from '../checks/lib/progress.mjs';
import { gunzipSync } from 'node:zlib';
import { existsSync, statSync, readFileSync, readdirSync, writeFileSync, appendFileSync, mkdirSync, rmSync, utimesSync, linkSync, copyFileSync, renameSync, mkdirSync as mkdirLock, rmdirSync, readdirSync as ls } from 'node:fs';
import { cpus } from 'node:os';
import { createHash } from 'node:crypto';
import { join, resolve, basename, delimiter } from 'node:path';
import { HERE, TREE, MAPS, TREE_NAME, FILE_HOSTS, onlyHosts, readOnly, readDrawn, verifyBenchPage, refuseReferenceInTree, CORE_LEDGER, held, claim, release, median, r1, sleep, readDistIdentity, serveBenchDist } from './bench_gate.mjs';
import { MB, PANS, PLACES, heaps, liveOf, matchDemand, points, rawCdp, waitStableMB } from '../checks/lib/memory.mjs';
import { keptSave, PLAYER_SAVES } from '../checks/lib/player-saves.mjs';
import { STATE } from '../checks/lib/reads.mjs';
import { badOptions, dataOf, drift, faults, findBuild, liveGame, refusal, report, unlike, workDone } from './perf_compare.mjs';

const HOME = join(MAPS, 'artifacts', 'trainworld', 'perfbench');
const LEDGER = join(MAPS, 'trainworld', 'notes', 'perf-ledger.jsonl');
const BASELINE = join(HOME, 'baseline.json');                            // master's numbers: { save: ledger line }
const readBaseline = () => { try { return JSON.parse(readFileSync(BASELINE, 'utf8')); } catch { return {}; } };   // the main tree's, from any tree
const WORSE = 0.10;

const args = process.argv.slice(2);
const cmd = args[0];
const pos = args.filter((a, i) => i > 0 && !a.startsWith('--') && !args[i - 1].startsWith('--'));
const opt = (k, d) => { const i = args.indexOf('--' + k); return i < 0 ? d : (args[i + 1] === undefined || args[i + 1].startsWith('--') ? true : args[i + 1]); };
// Anita 2026-12-04: load time is measured with 3 demand workers on 4 cores; --workers and --cores override for a one-off
const workers = opt('workers', 3);
const WORKERS = workers === 'auto' ? workers : Number(workers);
const WANT_CORES = Number(opt('cores', 4));
const QUERY = opt('query', '');
if (QUERY === true) throw new Error('--query needs page flags');
/** --leaks: after the usual figures, the same few edits again and again, counting what they leave behind */
const LEAKS = !!opt('leaks', false);
const ONE_OFF = !!QUERY || WORKERS === 'auto' || LEAKS || !CORE_LEDGER;
if (ONE_OFF && (opt('baseline', false) || opt('published', false))) throw new Error('--query, --workers auto, --leaks and --no-core-ledger runs cannot set reference numbers');
const NO_LEDGER = ONE_OFF || opt('no-ledger', false);
/** how a run's page is opened; `editTrips`: also wait for the trips after the edit */
const PAGE = { workers: WORKERS, query: QUERY, editTrips: !!opt('edit-trips', false) };
/** compare's, for both sides: Cores on Auto as Anita plays (or --workers n for both), the drawing players get, and their map from the internet */
const AS_PLAYERS = { workers: String(opt('workers', 'auto')), query: 'published=1', editTrips: true, internet: true };
/** --pan na|asia|"lng,lat,zoom;...": after the edit, fly across those places and back, then read memory again (T-5452) */
const PAN = typeof opt('pan', null) === 'string' ? (PANS[opt('pan')] ?? points(opt('pan'))) : null;
/** --focus nyc|tyo|sel|"lng,lat,zoom": jump the map there once the lines are drawn, so a big save is read at one city */
const FOCUS = typeof opt('focus', null) === 'string' ? (PLACES[opt('focus')] ?? points(opt('focus'))[0]) : null;

/** The bench. \`touches\`: what a change to it would show, for picking one save for a small change. */
const SAVES = {
  ...PLAYER_SAVES,
  tokyo: { file: join(HOME, 'saves', 't3939-standin-13zones.save'), from: join(MAPS, 'artifacts', 'trainworld', 't3939-standin-13zones.save'),
    what: "Tokyo's real network with 13 zones open (T-3939's stand-in for the iPhone crash saves): many zones, the big solve" },
  belgrade: { file: join(HOME, 'saves', 'belgrade-df9whrkk-r1.save'), url: 'https://market.anita.garden/trainworld/community/df9whrkk/1/save',
    what: 'Belgrade (real world, traced, detailed), a Community save: 256 lines, mostly buses, 9 zones', timeoutS: 4800 },
};

const git = (dir, ...a) => spawnSync('git', ['-C', dir, ...a], { encoding: 'utf8', windowsHide: true }).stdout?.trim() ?? '';

// ---------------------------------------------------------------------------------------------- cores

const cpuSnap = () => cpus().map((c) => c.times);
function busyPct(a, b) {
  let busy = 0, all = 0;
  for (let i = 0; i < a.length; i++) {
    const d = Object.fromEntries(Object.keys(a[i]).map((k) => [k, b[i][k] - a[i][k]]));
    const t = d.user + d.nice + d.sys + d.irq + d.idle;
    busy += t - d.idle; all += t;
  }
  return all ? Math.round((100 * busy) / all) : null;
}

// ---------------------------------------------------------------------------------------------- build

/** agent-tree.mjs, which makes and removes trees with the shared junctions safely (it unlinks them first) */
const agentTree = (...a) => { const r = spawnSync('node', [join(MAPS, 'trainworld', 'checks', 'agent-tree.mjs'), ...a], { stdio: 'inherit', windowsHide: true, cwd: MAPS }); if (r.status !== 0) throw new Error('agent-tree.mjs ' + a.join(' ') + ' failed (' + r.status + ')'); };

const sha = (buf) => createHash('sha256').update(buf).digest('hex').slice(0, 16);

/** Every file of the sim crate that cargo watches, with its path */
function simFiles(tree) {
  const root = join(tree, 'trainworld', 'sim'), out = [];
  const walk = (d) => { for (const e of ls(d, { withFileTypes: true })) {
    if (e.name === 'target' || e.name === 'pkg') continue;
    const p = join(d, e.name);
    if (e.isDirectory()) walk(p); else if (/\.(rs|toml|lock)$/.test(e.name)) out.push(p);
  } };
  walk(root);
  return out.sort();
}

/** T-4189: the track and demand target dirs are shared by every build, and cargo takes a unit as fresh when its sources
 * are older than the last build in the dir. A base tree's files (checked out before another build finished) were taken
 * as built by that other build: the head's WASM came out of a base build. So one build at a time in the shared dirs, and
 * every sim source touched inside the lock, so it is newer than whatever the last build left. */
function withWasmLock(label, fn) {
  const lock = join(HOME, 'wasm.lock');
  const started = Date.now();
  for (;;) {
    try { mkdirLock(lock); writeFileSync(join(lock, 'owner'), process.pid + ' ' + label); break; } catch (e) {
      if (e.code !== 'EEXIST') throw e;
      const file = join(lock, 'owner');
      let owner = '', written;
      try { owner = readFileSync(file, 'utf8'); written = statSync(file).mtimeMs / 1000; } catch { owner = ''; /* being made or removed */ }
      const pid = Number(owner.split(' ')[0]);
      if (pid && ownerAlive(pid, written) === false) { rmSync(lock, { recursive: true, force: true }); continue; }
      if (Date.now() - started > 90 * 60000) throw new Error('waited 90 minutes for the WASM build lock held by ' + owner);
      console.log('waiting for the WASM build lock held by ' + (owner || '?'));
      Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 20000);
    }
  }
  try { return fn(); } finally { rmSync(lock, { recursive: true, force: true }); }
}

/** T-4425: a dist is its packs (hard links to data/, free) plus about 60 MB of built files. A new dist shares each file
 * it has in common with another dist (same path, same bytes: hashed asset names, fonts, flags, the sim WASM when the sim
 * did not change) as one hard link. A run or compare touches its dist, so the daily cleanup (ops/disk.py) sees it in use. */
const DISTS = join(HOME, 'dist');
const sameFile = (a, b) => { const x = statSync(a), y = statSync(b); return x.ino === y.ino && x.dev === y.dev; };
function distFiles(root, rel = '') {
  const out = [];
  for (const e of ls(join(root, rel), { withFileTypes: true })) {
    const r = rel ? rel + '/' + e.name : e.name;
    if (e.isDirectory()) { if (r !== 'packs') out.push(...distFiles(root, r)); } else out.push(r);
  }
  return out;
}
function shareFiles(out) {
  const others = existsSync(DISTS) ? ls(DISTS).filter((d) => join(DISTS, d) !== out && existsSync(join(DISTS, d, 'index.html'))).map((d) => join(DISTS, d)) : [];
  let n = 0, bytes = 0;
  for (const rel of distFiles(out)) {
    const mine = join(out, rel), size = statSync(mine).size;
    if (rel === 'perf-build.json' || size < 4096) continue;
    for (const o of others) {
      const theirs = join(o, rel);
      if (!existsSync(theirs) || statSync(theirs).size !== size || sameFile(mine, theirs)) continue;
      if (!readFileSync(mine).equals(readFileSync(theirs))) continue;
      rmSync(mine);
      try { linkSync(theirs, mine); n++; bytes += size; } catch { copyFileSync(theirs, mine); }
      break;
    }
  }
  console.log('shared ' + n + ' files (' + Math.round(bytes / MB) + ' MB) with the other dists');
}
function touchDist(dist) {
  const d = resolve(dist);
  if (resolve(d, '..') !== resolve(DISTS)) return;
  const now = new Date();
  try { utimesSync(d, now, now); } catch { /* best effort */ }
}

/** A production build (shipped WASM profile, Vite) of a commit or of a tree's working copy, into HOME/dist/<label>. */
function build(src, label) {
  const out = join(HOME, 'dist', label);
  const sh = (c, a, o = {}) => { const r = spawnSync(c, a, { stdio: 'inherit', windowsHide: true, shell: process.platform === 'win32', ...o }); if (r.status !== 0) throw new Error(c + ' ' + a.join(' ') + ' failed (' + r.status + ')'); };
  let tree, temp = null, commit, wasm;
  if (existsSync(src) && statSync(src).isDirectory()) {
    tree = resolve(src);
    commit = git(tree, 'rev-parse', 'HEAD') + (git(tree, 'status', '--porcelain', '--', 'trainworld/app', 'trainworld/sim') ? '+changes' : '');
  } else {
    temp = 'bench-' + label.replace(/[^\w-]/g, '-');
    tree = join(MAPS, '.tw-trees', temp);
    if (existsSync(tree)) agentTree('remove', temp, '--force');
    agentTree('new', temp, src);
    commit = git(tree, 'rev-parse', 'HEAD');
    // agent-tree.mjs can carry local changes outside the freeze's game files.
    const copied = git(tree, 'status', '--porcelain', '--', 'trainworld').split('\n').filter(Boolean).map((l) => l.slice(3));
    if (copied.length) { commit += '+main-json'; console.log('with the main tree\'s uncommitted ' + copied.join(', ')); }
  }
  const tt = join(HOME, 'target-track'), td = join(HOME, 'target-demand');
  const name = 'perfbench-build-' + label;
  if (!claim(4, name, 'perf_bench build ' + label)) throw new Error('no 4 free cores within 30 minutes: not built');
  const env = { ...process.env, TW_CORES: '4', CARGO_BUILD_JOBS: '2', BINARYEN_CORES: '2', RAYON_NUM_THREADS: '4', TW_LINK_PACKS: '1', PATH: join(process.env.USERPROFILE ?? process.env.HOME ?? '', '.cargo', 'bin') + delimiter + process.env.PATH };
  const t = Date.now();
  try {
    const app = join(tree, 'trainworld', 'app');
    env.TW_PACKS = packsForTree(app, env);
    if (existsSync(out)) rmSync(out, { recursive: true, force: true });
    wasm = withWasmLock(label, () => {
      const now = new Date(), files = simFiles(tree);
      for (const f of files) utimesSync(f, now, now);
      sh('python', [join(tree, 'trainworld', 'tools', 'snap_wasm.py'), tt, td],
        { cwd: app, env: { ...env, TW_WASM_SEED: join(MAPS, '.tw-snap-target') } });
      const h = createHash('sha256');
      for (const f of files) h.update(f.slice(tree.length)).update(readFileSync(f));
      const w = (m) => sha(readFileSync(join(app, 'src', 'wasm', m, 'sim_bg.wasm')));
      return { simSrc: h.digest('hex').slice(0, 16), track: w('track'), demand: w('demand') };
    });
    sh('npx', ['vite', 'build', '--outDir', out, '--emptyOutDir', '--sourcemap', 'hidden'], { cwd: app, env });
  } finally {
    release(name);
    if (temp) agentTree('remove', temp, '--force');
  }
  writeFileSync(join(out, 'perf-build.json'), JSON.stringify({ label, commit, src, wasm, builtAt: new Date().toISOString(), buildS: Math.round((Date.now() - t) / 1000) }) + '\n');
  shareFiles(out);
  console.log('built ' + commit.slice(0, 8) + ' into ' + out + ' in ' + Math.round((Date.now() - t) / 1000) + ' s');
  return out;
}

// ---------------------------------------------------------------------------------------------- server

/** checks/static-serve.mjs with the bytes it sent counted, packs apart.
 * PERF_REQLOG=<file>: each request's status and path appended to it (tools/aws/bench.py lists the missing packs of a machine's partial data). */
async function serve(dist) {
  const st = { bytes: 0, packs: 0, requests: 0, asked: new Set(), missing: new Set() };
  const onRequest = ({ path, status, bytes }, res) => {
    // (404s elsewhere are files of other maps, which no build holds)
    if (/^\/(packs|assets)\//.test(path)) (status === 404 ? st.missing : st.asked).add(path.slice(1));
    if (status === 404) return;
    st.requests++;
    res.on('finish', () => { st.bytes += bytes; if (path.startsWith('/packs/')) st.packs += bytes; });
  };
  return { st, ...await serveBenchDist(dist, { onRequest, reqlog: process.env.PERF_REQLOG }) };
}

// ---------------------------------------------------------------------------------------------- measuring

/** Every second, the private bytes and CPU seconds of each process of the Chrome whose command line holds `profile`, by
 * process type: one PowerShell for the whole run on Windows, /proc on Linux (the AWS bench machine, tools/aws/bench.py).
 * Peaks kept; `cpu()` reads the latest CPU seconds by type. */
function procWatch(profile) {
  const w = { peak: { renderer: 0, total: 0, gpu: 0 }, last: null, samples: 0 };
  /** one sample: [type, private bytes, CPU seconds, pid] a process */
  const take = (procs) => {
    const by = {}, cpu = {};
    let total = 0, big = 0, pid = null;
    for (const [t, priv, c, id] of procs) {
      by[t] = (by[t] ?? 0) + priv / MB; cpu[t] = (cpu[t] ?? 0) + c; total += priv / MB;
      if (t === 'renderer' && priv > big) { big = priv; pid = id; }
    }
    w.last = { by, cpu, total, pid, at: Date.now() };
    w.samples++;
    w.peak.renderer = Math.max(w.peak.renderer, by.renderer ?? 0);
    w.peak.gpu = Math.max(w.peak.gpu, by['gpu-process'] ?? 0);
    w.peak.total = Math.max(w.peak.total, total);
  };
  let stop;
  if (process.platform === 'win32') {
    const needle = profile.replace(/\//g, '\\').replace(/'/g, "''");
    const ps = "while (Get-Process -Id " + process.pid + " -ErrorAction SilentlyContinue) { $o = @(); Get-CimInstance Win32_Process -Filter \"Name='chrome.exe'\" | Where-Object { $_.CommandLine -and $_.CommandLine.Contains('" + needle + "') } | ForEach-Object { $t = if ($_.CommandLine -match '--type=(\\S+)') { $matches[1] } else { 'browser' }; if ($t -eq 'renderer' -and $_.CommandLine -match '--extension-process') { $t = 'ext' }; $o += ('{0}:{1}:{2}:{3}' -f $t, $_.PrivatePageCount, ($_.KernelModeTime + $_.UserModeTime), $_.ProcessId) }; [Console]::Out.WriteLine('S ' + ($o -join ' ')); [Console]::Out.Flush(); Start-Sleep -Milliseconds 1000 }";
    const p = spawn('powershell.exe', ['-NoProfile', '-NonInteractive', '-Command', ps], { windowsHide: true });
    let buf = '';
    p.stdout.on('data', (d) => {
      buf += d;
      let i;
      while ((i = buf.indexOf('\n')) >= 0) {
        const line = buf.slice(0, i).trim(); buf = buf.slice(i + 1);
        if (!line.startsWith('S')) continue;
        take(line.slice(1).trim().split(' ').filter(Boolean).map((part) => { const [t, priv, c, id] = part.split(':'); return [t, Number(priv), Number(c) / 1e7, Number(id)]; }));
      }
    });
    stop = () => { try { p.kill(); } catch { /* gone */ } };
  } else {
    const id = setInterval(() => take(linuxChrome(profile)), 1000);
    stop = () => clearInterval(id);
  }
  return {
    w,
    /** the next sample's CPU seconds by type (waits for one taken after now) */
    async cpu() { const t = Date.now(); for (let k = 0; k < 100 && !(w.last && w.last.at > t); k++) await sleep(100); return w.last?.cpu ?? {}; },
    stop,
  };
}

/** Linux: [type, private bytes, CPU seconds, pid] of each process whose command line holds `profile` (Chrome's types as
 * on Windows; private bytes are smaps_rollup's private pages, near Windows' private bytes). Clock ticks are 100 a second. */
function linuxChrome(profile) {
  const out = [];
  for (const d of readdirSync('/proc')) {
    if (!/^\d+$/.test(d)) continue;
    try {
      const cmd = readFileSync('/proc/' + d + '/cmdline', 'utf8').replace(/\0/g, ' ');
      if (!cmd.includes(profile)) continue;
      let t = /--type=(\S+)/.exec(cmd)?.[1] ?? 'browser';
      if (t === 'renderer' && cmd.includes('--extension-process')) t = 'ext';
      const roll = readFileSync('/proc/' + d + '/smaps_rollup', 'utf8');
      const kb = (k) => Number(new RegExp('^' + k + ':\\s+(\\d+)', 'm').exec(roll)?.[1] ?? 0);
      out.push([t, (kb('Private_Clean') + kb('Private_Dirty')) * 1024, statCpu('/proc/' + d + '/stat'), Number(d)]);
    } catch { /* a process that just ended */ }
  }
  return out;
}
/** utime + stime of a /proc stat file, in seconds (the fields after the command name, which may hold spaces) */
const statCpu = (f) => { const s = readFileSync(f, 'utf8'); const a = s.slice(s.lastIndexOf(')') + 2).split(' '); return (Number(a[11]) + Number(a[12])) / 100; };

/** CPU seconds of each thread of the tab's process (tools/perf_threads.ps1 on Windows, /proc on Linux), by thread id.
 * Chrome's workers are threads of the renderer, and CDP gives a worker no CPU time, so a worker's CPU is its thread's. */
function threadCpu(pid) {
  if (!pid) return {};
  const out = {};
  if (process.platform !== 'win32') {
    try { for (const t of readdirSync('/proc/' + pid + '/task')) { try { out[t] = statCpu('/proc/' + pid + '/task/' + t + '/stat'); } catch { /* ended */ } } } catch { /* gone */ }
    return out;
  }
  const r = spawnSync('powershell.exe', ['-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass', '-File', join(HERE, 'perf_threads.ps1'), String(pid)], { encoding: 'utf8', windowsHide: true });
  for (const l of (r.stdout ?? '').split(/\r?\n/)) { const m = /^([\d.,]+) (\d+)/.exec(l.trim()); if (m) out[m[2]] = Number(m[1].replace(/,/g, '')); }
  return out;
}
/** the threads' CPU between two readings, the busiest first: the top ones of a load are the demand workers */
const threadDelta = (a, b) => Object.entries(b).map(([id, s]) => s - (a[id] ?? 0)).filter((x) => x >= 0.05).sort((x, y) => y - x);

/** The page and each of its workers (via checks/lib/memory.mjs `heaps`): JS heap used, ArrayBuffer backing stores and CPU
 * seconds (CDP ThreadTime); `deep` collects garbage first and adds WASM memory. Workers of one script are numbered in the
 * order they were met. */
function contexts(raw, base) {
  const known = new Map();
  async function probe(deep = false) {
    const out = {};
    for (const r of await heaps(raw, base, deep, { gc: deep })) {
      let k = known.get(r.targetId);
      if (!k) {
        await raw.send('Performance.enable', { timeDomain: 'threadTicks' }, r.session).catch(() => raw.send('Performance.enable', {}, r.session).catch(() => {}));
        const n = r.name.replace(/\.js$/, '') || 'worker';
        const same = [...known.values()].filter((x) => x.base === n).length;
        k = { s: r.session, base: n, name: same ? n + '#' + (same + 1) : n };
        known.set(r.targetId, k);
      }
      const m = await raw.send('Performance.getMetrics', {}, k.s).catch(() => null);
      const row = { heap: r.used / MB, spare: Math.max(0, (r.total - r.used) / MB), backing: r.backing / MB, cpu: m?.metrics?.find((x) => x.name === 'ThreadTime')?.value ?? null };
      if (deep) row.wasm = r.wasm >= 0 ? r.wasm / MB : null;
      out[k.name] = row;
    }
    return out;
  }
  /** `fn` of the session of each context still there, by name */
  probe.each = async (fn) => {
    const live = await probe(), out = {};
    for (const k of known.values()) if (k.name in live) out[k.name] = await fn(k.s);
    return out;
  };
  return probe;
}

/** The client knows roles and allocator stats but can still report pack-open sizes after solving.
 * Use Chrome's deep reading for WASM and ArrayBuffer backing stores, using client rows only to label each matched
 * context as `solving` or `aux` (keeping `unmatchedRows` only if a demand context's WASM couldn't be read). */
async function demandMemory(page, ctx) {
  const rows = await page.evaluate(() => window.twDemand.client.memory()).catch(() => []);
  const workers = Object.entries(ctx).map(([name, v]) => ({ name, wasm: v.wasm, backing: v.backing }));
  const matched = new Set(), roles = new Map();
  for (const [h, row] of matchDemand(workers, rows, Math.round)) if (row) {
    row.wasm = Math.round(h.wasm);
    row.backing = Math.round(h.backing);
    matched.add(row);
    roles.set(h.name, row.aux ? 'aux' : 'solving');
  }
  return { rows, roles, unmatchedRows: rows.filter((m) => !matched.has(m)) };
}

/** T-5452 / T-7794: the tab's memory by bucket, MB, from the newest process sample and a deep `probe` (`ctx`): GPU process,
 * page JS, clock (JS + WASM), solving, aux and unlabelled (`otherWasm`) WASM from Chrome's deep reading (with client rows
 * used only to label solving/aux, or fill in a demand context whose WASM couldn't be read), the other workers' JS,
 * ArrayBuffer backing stores (`buffers`, split into `pageBuffers`, `clockBuffers`, `demandBuffers`, `otherBuffers`),
 * V8's committed-but-unused heap (`spare`, total minus used across all contexts), and `browser`, what is left of the tab
 * (Blink partitions, malloc, compiled code, WebGL client side: memory-breakdown.mjs names them). `total` is every process of the run's Chrome. */
async function memSnap(procs, ctx, { roles, unmatchedRows }) {
  await procs.cpu();
  const l = procs.w.last;
  if (!l) return null;
  const sum = (a) => a.reduce((x, y) => x + y, 0);
  const entries = Object.entries(ctx);
  const isClock = (k) => /clock/i.test(k);
  const isDemand = (k) => /^demand\.worker/.test(k);
  const readableWasm = (v) => v.wasm != null && v.wasm >= 0;
  const wasmSum = (pred) => sum(entries.filter(([k, v]) => pred(k) && readableWasm(v)).map(([, v]) => v.wasm));
  const back = (pred) => sum(entries.filter(([k]) => pred(k)).map(([, v]) => v.backing ?? 0));
  const page_ = ctx.page?.heap ?? 0;
  const clock = sum(entries.filter(([k]) => isClock(k)).map(([, v]) => v.heap + Math.max(0, v.wasm ?? 0)));
  const other = sum(entries.filter(([k]) => k !== 'page' && !isClock(k)).map(([, v]) => v.heap));
  const unreadDemand = entries.some(([k, v]) => isDemand(k) && !readableWasm(v));
  const fallback = unreadDemand ? unmatchedRows : [];
  const solving = wasmSum((k) => !isClock(k) && roles.get(k) === 'solving') + sum(fallback.filter((m) => !m.aux).map((m) => m.wasm));
  const aux = wasmSum((k) => !isClock(k) && roles.get(k) === 'aux') + sum(fallback.filter((m) => m.aux).map((m) => m.wasm));
  const otherWasm = wasmSum((k) => !isClock(k) && !roles.has(k));
  const pageBuffers = ctx.page?.backing ?? 0;
  const clockBuffers = back(isClock);
  const demandBuffers = back(isDemand);
  const otherBuffers = back((k) => k !== 'page' && !isClock(k) && !isDemand(k));
  const buffers = pageBuffers + clockBuffers + demandBuffers + otherBuffers;
  const spare = sum(entries.map(([, v]) => v.spare ?? 0));
  const tab = l.by.renderer ?? 0;
  const browser = tab - page_ - clock - solving - aux - other - otherWasm - buffers - spare;
  return Object.fromEntries(Object.entries({
    total: l.total, tab, gpu: l.by['gpu-process'] ?? 0,
    page: page_, clock, solving, aux, otherWasm, other,
    pageBuffers, clockBuffers, demandBuffers, otherBuffers, buffers, spare, browser,
  }).map(([k, v]) => [k, Math.round(v)]));
}

/** A near-empty solve can still be final when the imported lines appear. The clock stays held until
 * the save is playable. An edit can finish calculating trips while the clock is held. */
const PROBE = ({ t0, edit }) => {
  const initialNet = window.tw?.renderer?.net;
  const b = (window.__b = { t0, marks: {}, wasm: window.__b?.wasm ?? [] });
  const mark = (k) => { if (!(k in b.marks)) b.marks[k] = Math.round(performance.now() - t0); };
  const id = setInterval(() => {
    const w = window.tw?.world?.value, d = window.twDemand, v = d?.view?.();
    try { for (const m of d.client.memory?.() ?? []) b.wasm[m.worker] = Math.max(b.wasm[m.worker] ?? 0, m.wasm); } catch { /* older build */ }
    if (edit != null) { if (w?.save?.stations && !w.save.stations.some((s) => s.id === edit)) mark('shown'); }
    else {
      const net = window.tw?.renderer?.net;
      if ((w?.save?.lines?.length ?? 0) > 0) mark('drawn');
      if ((net && net !== initialNet) || 'drawn' in b.marks) mark('track');
    }
    const s = d?.log?.findLast?.((x) => !d.client.fversions?.has(x.version));
    const final = (edit != null ? 'shown' : 'drawn') in b.marks && s && s.arrivedAt >= t0 && v?.version === s.version && v.final && !d.client.waiting;
    if (!final) return;
    if (edit != null) mark('final');
    if (window.tw?.clock?.held?.peek() === false && !window.tw.clock.capped?.peek()) {
      mark('playable');
      b.marks.final ??= b.marks.playable;
      clearInterval(id);
    }
  }, 20);
};

/** Counts of the work the load's solve did, read from twDemand's log; none depends on how busy the machine is.
 * T-5453: `solves` counts the focus pool's too (`focusSolves` of them); `periodsSolved` sums every solving worker's
 * (under the split each solves every period of what it holds, so up to 5 per worker), `periodsBusiest` the most one
 * worker solved. Older ledger lines have neither new field. */
const COUNTS = (t0) => {
  const d = window.twDemand, v = d.view(), w = window.tw.world.value;
  const mine = d.log.filter((x) => x.arrivedAt >= t0);
  const s = mine.findLast((x) => !d.client.fversions?.has(x.version)) ?? mine.at(-1);
  const sum = (a) => (a ?? []).reduce((x, y) => x + (y ?? 0), 0);
  const solved = s?.periods ? s.periods.filter(Boolean).map((p) => p[1]) : null;
  return {
    lines: w.save.lines.length, stations: w.save.stations.length,
    zones: s?.cities?.length ?? null, markets: s?.markets?.length ?? null, rounds: (s?.got ?? s)?.byRound?.length ?? v.round ?? null, // (builds before T-7397 keep it on the solve)
    solves: mine.length, focusSolves: mine.filter((x) => d.client.fversions?.has(x.version)).length,
    periodsSolved: solved ? sum(solved) : null, periodsBusiest: solved?.length ? Math.max(...solved) : null, clustersSolved: s?.clusters?.[1] ?? null,
    periodMs: s?.periodMs ? Math.round(sum(s.periodMs.flat())) : null, setupMs: s?.setupMs ? Math.round(sum(s.setupMs)) : null,
    rows: v.lines?.size ?? null,
  };
};

/** What the page really loaded and how it runs it, for a compare's checks. `shared`: the most workers that calculate one city
 * together; `trains`: at each line's busiest level. */
const FACTS = (t0) => {
  const d = window.twDemand, w = window.tw.world.value, s = d.log.findLast((x) => x.arrivedAt >= t0 && !d.client.fversions?.has(x.version));
  const solvers = Object.fromEntries((s?.plan?.cities ?? []).map((c) => [c.id, [...new Set(c.solver?.length ? c.solver : [c.by])]]));
  const fleets = w.save.lines.map((l) => Math.max(0, ...(w.lineStats[l.id]?.trainsNeeded ?? [])));
  const gl = document.createElement('canvas').getContext('webgl2');
  const graphics = gl ? String(gl.getParameter(gl.getExtension('WEBGL_debug_renderer_info')?.UNMASKED_RENDERER_WEBGL ?? gl.RENDERER)) : 'none';
  gl?.getExtension('WEBGL_lose_context')?.loseContext();
  return { converted: !!window.tw.client.lastLoad?.converted, lines: w.save.lines.length, running: fleets.filter((n) => n > 0).length, trains: fleets.reduce((a, n) => a + n, 0),
    zones: s ? [...(s.sent?.cities ?? s.cities)].sort() : null, markets: s ? [...(s.sent?.markets ?? s.markets)].sort() : null,
    workers: d.client.memory().filter((m) => !m.aux).length, solvers, shared: Math.max(0, ...Object.values(solvers).map((x) => x.length)) || null, measured: !!s?.plan?.cities.some((c) => c.solver), graphics };
};

/** the station removed by the fixed edit: the middle stop of the line with the most stops (ties: the lowest id) */
const PICK = () => {
  const w = window.tw.world.value.save;
  const ids = new Map(w.stations.map((s) => [s.id, s]));
  const mid = (l) => l.stops[l.stops.length >> 1];
  const line = w.lines.filter((l) => l.stops.length >= 3 && ids.has(mid(l))).sort((a, b) => b.stops.length - a.stops.length || a.id - b.id)[0];
  return line ? { node: mid(line), line: line.id, stops: line.stops.length, name: ids.get(mid(line)).name } : null;
};

/** What an edit replaces: `is` tells one, by the property names a released build keeps (its class names are shortened; run in
 * the page), and `at` is where one must always be found, or a renamed property would hide every leak of it. Counted
 * everywhere. A new row counts as proven once a build with its leak fails on it. */
const KEPT = {
  networks: { at: 'page', is: (o) => Object.hasOwn(o, 'edgePts') && Object.hasOwn(o, 'lineTable') },
  'edge maps': { at: 'clock.worker', is: (o) => o instanceof Map && o.values().next().value instanceof Float64Array },
};
/** how many of each kind a context has alive (a class's own prototype can throw when asked) */
const COUNT_KEPT = '(all) => { const n = {}; for (const [kind, is] of Object.entries({' + Object.entries(KEPT).map(([k, { is }]) => JSON.stringify(k) + ': ' + is).join(', ')
  + '})) n[kind] = all.filter((o) => { try { return is(o); } catch { return false; } }).length; return n; }';

/** T-7415: a warm-up round and five measured ones, each a piece of track laid and undone. Throws if a kind of KEPT rises in
 * every measured round in the page or a worker: what fills once stops rising. Throws too when a round can't be compared: an
 * edit that never showed, a worker gone or new, a kind not found where it must be.
 * It sees the two leaks of 0.5.0.5 it was proven on (T-7397): old networks held by the click grids, and old edge maps
 * chained in the clock worker. Not seen: old trip results held by the attraction and airport marks (their number moves by
 * a few on its own), what the workers sent for a solve cut short, growth without edits, graphics memory. */
async function leakRounds(page, raw, probe) {
  const pick = await page.evaluate(PICK);
  if (!pick) throw new Error('leaks: no line with 3 stops to edit near');
  // about 600 m of tunnel near the station
  const [from, to] = await page.evaluate((id) => {
    const s = window.tw.world.value.save.stations.find((x) => x.id === id);
    return [[0.003, 0.002], [0.011, 0.005]].map(([x, y]) => { const p = window.tw.lngLatToPack(s.lng + x, s.lat + y); return { kind: 'free', x: p.x, y: p.y, level: -1 }; });
  }, pick.node);
  // the page's network is the one the clock worker built and posted, so an edit seen in it has reached both
  await page.evaluate(() => { window.__edges = new Set(window.tw.renderer.net.edgePts.keys()); });
  const counts = [];
  for (let round = 0; round <= 5; round++) {
    const start = Date.now(), name = round ? 'round ' + round : 'warm-up';
    for (const op of [{ op: 'route', from, to, pis: [], tracks: 2 }, { op: 'undo' }]) {
      const { ok, issues } = await page.evaluate((op) => window.tw.client.edit(op).then(({ ok, issues }) => ({ ok, issues })), op);
      if (!ok) throw new Error('leaks: ' + op.op + ' was refused: ' + issues);
      await page.waitForFunction((laid) => {
        const ids = window.tw.renderer.net.edgePts, was = window.__edges;
        return laid ? [...ids.keys()].some((id) => !was.has(id)) : ids.size === was.size && [...was].every((id) => ids.has(id));
      }, op.op === 'route', { timeout: 30000, polling: 50 }).catch((e) => { throw new Error('leaks: the ' + op.op + ' of ' + name + " never reached the page's network: " + e.message); });
    }
    const n = await probe.each((s) => liveOf(raw, s, 'Object', COUNT_KEPT));
    counts.push(n);
    console.log('  leaks ' + name + ' (' + r1((Date.now() - start) / 1000) + ' s): '
      + Object.entries(n).map(([ctx, c]) => ctx + ' ' + (Object.entries(c).filter(([, x]) => x).map(([k, x]) => x + ' ' + k).join(', ') || 'none')).join('; '));
    const moved = [...new Set([...Object.keys(counts[0]), ...Object.keys(n)])].filter((ctx) => !(ctx in counts[0] && ctx in n));
    if (moved.length) throw new Error('leaks: ' + moved.join(', ') + ' gone or new in ' + name + ': its rounds can\'t be compared');
    for (const [kind, { at }] of Object.entries(KEPT)) if (!n[at]?.[kind]) throw new Error('leaks: found no ' + kind + ' in ' + at + ' in ' + name + ": the check can't see them any more");
  }
  const faults = [];
  for (const ctx of Object.keys(counts[0])) for (const kind of Object.keys(KEPT)) {
    const n = counts.map((c) => c[ctx][kind]);
    if (n.slice(1).every((x, i) => x > n[i])) faults.push(ctx + ' ' + kind + ' ' + n.join(' -> '));
  }
  if (faults.length) throw new Error('LEAK: ' + faults.join('; '));
}

/** `saveTo`: also writes the game to that file once its trips are calculated, as this build saves it */
async function runOnce(save, base, srv, label, { workers, query, editTrips, internet = false } = PAGE, saveTo = null) {
  const { GAME_NAVIGATION, launchChrome, collectErrors, GL } = await import('../checks/lib.mjs');
  const port = 9300 + Math.floor(Math.random() * 600);
  const chrome = await launchChrome({ prefix: 'tw-perf-', size: [1400, 900], args: [...GL, '--remote-debugging-port=' + port, onlyHosts(internet ? FILE_HOSTS : [])], acceptDownloads: true, serviceWorkers: internet ? 'block' : 'allow' });
  const procs = procWatch(chrome.profile);
  const errors = [], unopened = new Set();
  let outside = { blocked: new Set(), missing: new Set() };
  const raw = await rawCdp(port);
  const probe = contexts(raw, base);
  const ctxPeak = {};
  let sampling = true;
  const sampler = (async () => { while (sampling) { try { for (const [k, v] of Object.entries(await probe(false))) ctxPeak[k] = Math.max(ctxPeak[k] ?? 0, v.heap); } catch { /* closing */ } await sleep(2000); } })();
  const rec = { errors, last: null };
  const status = progress(label, { sample: () => {
    const { round, final, loads } = rec.last ?? {};
    return `round ${round ?? '?'}, final ${final ?? '?'}, loads ${loads?.got ?? '?'}/${loads?.n ?? '?'}`;
  } });
  try {
    const page = await chrome.ctx.newPage();
    if (internet) outside = await readOnly(page);
    // a build that can't read a data file carries on without it and only warns
    page.on('console', (m) => { if (/would not open|market drives:/.test(m.text())) unopened.add(m.text().slice(0, 300)); });
    collectErrors(page, errors, /favicon|openfreemap|AJAXError|ERR_NAME_NOT_RESOLVED|Failed to load resource/);
    srv.st.bytes = 0; srv.st.packs = 0; srv.st.requests = 0;
    srv.st.asked.clear(); srv.st.missing.clear();
    const flags = '?debug=1&new=1&demandWorkers=' + workers + (query ? '&' + new URLSearchParams(query) : '');
    await page.goto(base + flags + '&v=' + Date.now(), GAME_NAVIGATION);
    await page.waitForFunction(() => { const d = window.twDemand, v = d?.view?.(); return window.tw?.world?.value && v?.final && !d.client.waiting && window.tw.clock?.held?.peek() === false; }, undefined, { timeout: 240000, polling: 100 });
    rec.boot = await page.evaluate(() => Math.round(performance.now()));
    rec.verifiedBuild = await srv.verifyPage(page);
    rec.bootBytes = srv.st.bytes;
    await page.waitForTimeout(1500);
    const bytes = readFileSync(save.file);
    const cpu0 = await procs.cpu(), ctx0 = await probe(false);
    const tabPid = procs.w.last?.pid, th0 = threadCpu(tabPid);
    srv.st.bytes = 0; srv.st.packs = 0; srv.st.requests = 0;
    const machine0 = cpuSnap();
    const t0 = await page.evaluate(({ data, PROBE }) => {
      const b = Uint8Array.from(data).buffer;
      // A direct import skips the player's open action, leaving demand focused on the boot view.
      window.tw.client.fitNextGame();
      const t = performance.now();
      (0, eval)('(' + PROBE + ')')({ t0: t, edit: null });
      window.tw.client.post({ kind: 'import', bytes: b }, [b]);
      return t;
    }, { data: Array.from(bytes), PROBE: PROBE.toString() });
    if (FOCUS) {
      await page.waitForFunction(() => (window.tw.world.value?.save?.lines?.length ?? 0) > 0, undefined, { timeout: 600000, polling: 200 });
      await page.evaluate(([c, z]) => { window.tw.map.jumpTo({ center: c, zoom: z }); }, [FOCUS.slice(0, 2), FOCUS[2]]);
    }
    const state = () => page.evaluate(() => { const d = window.twDemand, v = d?.view?.(), s = d?.log?.at(-1); return { marks: window.__b?.marks, round: v?.round, final: v?.final, version: v?.version, logV: s?.version, waiting: !!d?.client?.waiting, held: window.tw?.clock?.held?.peek(), capped: window.tw?.clock?.capped?.peek?.() ?? null, lines: window.tw?.world?.value?.save?.lines?.length, solves: d?.log?.length,
      log: (d?.log ?? []).map((x) => ({ v: x.version, rough: !!x.rough, f: d.client.fversions?.has(x.version) ?? null, pub: x.published, rounds: (x.got ?? x).byRound?.length, first: x.firstAt ? Math.round(x.firstAt) : null, refined: x.refinedAt ? Math.round(x.refinedAt) : null, arrived: Math.round(x.arrivedAt), zones: x.cities?.length, newZones: !!x.newZones })),
      tag: document.querySelector('.status-tag, .statusTag, [class*=status]')?.textContent?.slice(0, 120) ?? null, now: Math.round(performance.now()),
      loads: (() => { const l = d?.start?.loads ?? []; return { n: l.length, open: l.filter((x) => x.openedAt).length, got: l.filter((x) => x.downloadedAt).length, waiting: l.filter((x) => !x.openedAt).map((x) => x.item).slice(0, 12) }; })(),
      mem: (() => { try { return d.client.memory().map((m) => [m.wasm, m.heap, m.aux ? 'aux' : '']); } catch { return null; } })(),
      work: (() => { const s = d?.log?.at(-1); return s?.workLog ? s.workLog.slice(-4).map((w) => [w.i, w.stage, w.done, w.of]) : s?.work ?? null; })() }; }).catch((e) => ({ error: String(e).slice(0, 100) }));
    const ticker = setInterval(async () => { rec.last = await state(); if (process.env.PERF_VERBOSE) { console.log('    ' + JSON.stringify(rec.last)); await page.screenshot({ path: join(HOME, 'last.png') }).catch(() => {}); } }, 30000);
    try { await page.waitForFunction(() => window.__b?.marks?.playable !== undefined, undefined, { timeout: Number(process.env.PERF_TIMEOUT_S ?? save.timeoutS ?? 1200) * 1000, polling: 500 }); }
    finally { clearInterval(ticker); }
    await page.waitForTimeout(2000);
    const cpu1 = await procs.cpu(), th1 = threadCpu(tabPid), ctx1 = await probe(true);
    const demand = await demandMemory(page, ctx1);
    rec.threadsLoad = threadDelta(th0, th1);
    rec.busy = busyPct(machine0, cpuSnap());
    rec.marks = await page.evaluate(() => window.__b.marks);
    rec.bytes = { all: srv.st.bytes, packs: srv.st.packs, requests: srv.st.requests };
    rec.counts = await page.evaluate(COUNTS, t0);
    const { tripsPerDay, railTripsPerDay, byId } = await page.evaluate(STATE.trips, { byId: true });
    rec.counts.railTripsPerDay = railTripsPerDay ?? 0;
    rec.riders = { tripsPerDay, railTripsPerDay, byId };
    rec.facts = { flags, ...await page.evaluate(FACTS, t0) };
    // T-4182: where the load went, ms from the import: each pack's request, download and open, and each solve's sending
    rec.timeline = await page.evaluate((t0) => { const d = window.twDemand, r = (x) => (x == null ? null : Math.round(x - t0));
      return { loads: (d.start?.loads ?? []).map((l) => ({ item: l.item, bare: !!l.bare, asked: r(l.requestedAt), got: r(l.downloadedAt), open: r(l.openedAt) })),
        solves: (d.log ?? []).map((s) => ({ v: s.version, zones: s.cities?.length, markets: s.markets?.length, arrived: r(s.arrivedAt), sent: r(s.sentAt), setupMs: Math.round(Math.max(0, ...(s.setupMs ?? []).map((x) => x ?? 0))), periodMs: Math.round((s.periodMs ?? []).flat().reduce((a, b) => a + (b ?? 0), 0)) })) }; }, t0).catch(() => null);
    // A worker can grow after the final or restart smaller before the deep snapshot.
    rec.demandWasm = await page.evaluate(() => window.__b.wasm);
    rec.demandBacking = [];
    for (const m of demand.rows) {
      rec.demandWasm[m.worker] = Math.max(rec.demandWasm[m.worker] ?? 0, m.wasm);
      rec.demandBacking[m.worker] = m.backing ?? null;
    }
    // T-4179: each worker's heap and its peaks too: the WASM figure moves in 32 MB steps
    rec.demandHeap = demand.rows.map(({ wasm, heap, backing, peakNow, solvePeak }) => ({ wasm, heap, backing: backing ?? null, peakNow, solvePeak }));
    rec.cpuLoad = { renderer: (cpu1.renderer ?? 0) - (cpu0.renderer ?? 0), gpu: (cpu1['gpu-process'] ?? 0) - (cpu0['gpu-process'] ?? 0),
      byContext: Object.fromEntries(Object.entries(ctx1).map(([k, v]) => [k, v.cpu !== null && ctx0[k]?.cpu != null ? v.cpu - ctx0[k].cpu : v.cpu])) };
    rec.ctxEnd = ctx1;
    // Wait after GC for PartitionAlloc / V8 to release freed pages (no forciblyPurge: players' tabs don't get one).
    // Shared by memSettled and memPan so panGrowthMB compares like with like; reuse pre-wait WASM only when settled.
    const settledSnap = async (pre) => {
      const before = pre ?? await probe(true);
      const settle = await waitStableMB(async () => { await procs.cpu(); return procs.w.last?.by.renderer ?? null; });
      const ctx = await probe(!settle.settled);
      if (settle.settled) for (const [k, v] of Object.entries(ctx)) if (k in before) v.wasm = before[k].wasm;
      return { snap: await memSnap(procs, ctx, await demandMemory(page, ctx)), settle };
    };
    const { snap: memSettled, settle } = await settledSnap(ctx1);
    rec.memSettle = settle;
    rec.memSettled = memSettled;
    if (saveTo) {
      const download = page.waitForEvent('download', { timeout: 60000 });
      await page.evaluate(() => window.tw.client.post({ kind: 'export' }));
      await (await download).saveAs(saveTo);
    }
    // the fixed edit
    const pick = await page.evaluate(PICK);
    rec.edit = pick;
    if (pick) {
      const e0 = await procs.cpu(), te0 = threadCpu(tabPid);
      await page.evaluate(({ PROBE, node }) => { const t = performance.now(); (0, eval)('(' + PROBE + ')')({ t0: t, edit: node }); window.__e0 = t; window.tw.client.edit({ op: 'removeStation', node }); }, { PROBE: PROBE.toString(), node: pick.node });
      if (editTrips) await page.waitForFunction(() => window.__b?.marks?.final !== undefined, undefined, { timeout: Math.max(600, save.timeoutS ?? 0) * 1000, polling: 250 }).catch(() => {});
      else await page.waitForFunction(() => window.__b?.marks?.shown !== undefined, undefined, { timeout: 120000, polling: 50 }).catch(() => {});
      await page.waitForTimeout(editTrips ? 1000 : 3000);
      const e1 = await procs.cpu(), te1 = threadCpu(tabPid);
      rec.threadsEdit = threadDelta(te0, te1);
      rec.editMarks = await page.evaluate(() => window.__b.marks);
      rec.editCounts = await page.evaluate(() => { const d = window.twDemand, s = d.log.filter((x) => x.arrivedAt >= window.__e0); const sum = (a) => (a ?? []).reduce((x, y) => x + (y ?? 0), 0); const last = s.findLast((x) => !d.client.fversions?.has(x.version));
        // the busiest worker's share of the costliest city's period times, by where each period sits after the edit
        const busiest = () => { const h = d.client.holding, top = Object.entries(h?.savedCosts() ?? {}).filter(([id]) => id !== 'market' && h.solver(id)).map(([id, r]) => [id, r.slice(0, 5)]).sort((a, b) => sum(b[1]) - sum(a[1]))[0]; if (!top) return null;
          const at = h.now?.(top[0]) ?? h.solver(top[0]), load = []; top[1].forEach((ms, q) => { load[at[q]] = (load[at[q]] ?? 0) + ms; }); return Math.round(100 * Math.max(...load.filter(Boolean)) / sum(top[1])) / 100; };
        return { solves: s.length, periodsSolved: last?.periods ? sum(last.periods.map((p) => p[1])) : null, units: last?.work ? sum(last.work.map((w) => w ? w.done[0] + w.done[1] : 0)) : null, busiestShare: busiest() }; });
      rec.cpuEdit = (e1.renderer ?? 0) - (e0.renderer ?? 0);
    }
    if (PAN) {
      // the flight of memory-breakdown.mjs: each place, then three pans, settle 30 s, a forced collection, read
      for (const p of [...PAN, ...(FOCUS ? [FOCUS] : [])]) {
        await page.evaluate(([c, z]) => { window.tw.map.jumpTo({ center: c, zoom: z }); }, [p.slice(0, 2), p[2]]);
        await page.waitForTimeout(6000);
        for (const d of [[400, 0], [0, 300], [-400, 0]]) { await page.evaluate((d) => { window.tw.map.panBy(d, { duration: 800 }); }, d); await page.waitForTimeout(2500); }
      }
      await page.waitForTimeout(30000);
      const { snap, settle: panSettle } = await settledSnap();
      rec.memPanSettle = panSettle;
      rec.memPan = snap;
    }
    rec.ctxPeak = { ...ctxPeak };
    rec.procPeak = { ...procs.w.peak };
    // after the last reading, so looking costs none of them anything
    if (internet) {
      rec.picture = join(HOME, 'pictures', label.replace(/[^\w.]+/g, '-') + '.png');
      rec.facts.drawn = await readDrawn(page, rec.picture);
    }
    if (LEAKS) await leakRounds(page, raw, probe);
  } catch (e) {
    rec.failed = String(e.message ?? e).slice(0, 300) + (rec.last ? ' | last ' + JSON.stringify(rec.last) : '');
  } finally {
    if (rec.facts) Object.assign(rec.facts, { missing: [...srv.st.missing, ...outside.missing].sort(), blocked: [...outside.blocked].sort(), errors: [...errors], unopened: [...unopened].sort() });
    status.done();
    sampling = false; await sampler; procs.stop(); raw.close(); await chrome.close().catch(() => {});
  }
  return rec;
}

/** a run's record as the ledger keeps it: seconds, MB, the work counts */
function summarise(rec) {
  if (rec.failed) return { failed: rec.failed, errors: rec.errors.length };
  const s = (ms) => (ms == null ? null : r1(ms / 1000));
  const ctx = rec.ctxEnd ?? {};
  const named = (re) => Object.entries(ctx).filter(([k]) => re.test(k));
  const clock = named(/clock/i)[0]?.[1];
  const clockBacking = named(/clock/i).reduce((a, [, v]) => a + (v.backing ?? 0), 0);
  const dw = (rec.demandWasm ?? []).filter((x) => x != null);
  const db = (rec.demandBacking ?? []).filter((x) => x !== undefined);
  return {
    wall: { boot: s(rec.boot), trackShown: s(rec.marks?.track), firstMap: s(rec.marks?.drawn), trips: s(rec.marks?.final), playable: s(rec.marks?.playable), editShows: s(rec.editMarks?.shown), editTrips: s(rec.editMarks?.final) },
    cpu: { load: r1(rec.cpuLoad?.renderer), edit: r1(rec.cpuEdit), page: r1(rec.cpuLoad?.byContext?.page), threads: (rec.threadsLoad ?? []).slice(0, 6).map((x) => r1(x)), editThreads: (rec.threadsEdit ?? []).slice(0, 4).map((x) => r1(x)) },
    mem: { tabPeak: Math.round(rec.procPeak?.renderer ?? 0), chromePeak: Math.round(rec.procPeak?.total ?? 0), pageHeap: Math.round(ctx.page?.heap ?? 0), pageHeapPeak: Math.round(rec.ctxPeak?.page ?? 0),
      pageBuffers: Math.round(ctx.page?.backing ?? 0), clockHeap: Math.round(clock?.heap ?? 0), clockWasm: Math.round(clock?.wasm ?? 0), clockBuffers: Math.round(clockBacking),
      demandWasm: dw.map((x) => Math.round(x)), demandWasmSum: Math.round(dw.reduce((a, b) => a + b, 0)),
      demandBuffers: db.map((x) => (x == null ? null : Math.round(x))), demandBuffersSum: Math.round(db.reduce((a, b) => a + (b ?? 0), 0)),
      ...(rec.memSettled ? { settled: rec.memSettled } : {}),
      ...(rec.memSettle?.settled === false ? { unsettled: true } : {}),
      ...(rec.memPan ? { pan: rec.memPan, panGrowthMB: rec.memPan.total - (rec.memSettled?.total ?? 0), ...(rec.memPanSettle?.settled === false ? { panUnsettled: true } : {}) } : {}) },
    bytes: { bootMB: r1(rec.bootBytes / MB), allMB: r1(rec.bytes?.all / MB), packsMB: r1(rec.bytes?.packs / MB), requests: rec.bytes?.requests },
    work: { ...rec.counts, edit: rec.editCounts ?? null },
    edit: rec.edit, busy: rec.busy, errors: rec.errors.length,
  };
}

/** the median of several runs' summaries, number by number */
function combine(sums) {
  const ok = sums.filter((x) => !x.failed);
  if (!ok.length) return sums[0];
  const walk = (vals) => {
    const v0 = vals[0];
    if (Array.isArray(v0)) return v0.map((_, i) => walk(vals.map((v) => v?.[i])));
    if (v0 && typeof v0 === 'object') return Object.fromEntries(Object.keys(v0).map((k) => [k, walk(vals.map((v) => v?.[k]))]));
    return typeof v0 === 'number' ? r1(median(vals)) : v0;
  };
  const out = walk(ok);
  out.runs = ok.length;
  if (ok.length > 1) out.spread = { trips: r1(Math.max(...ok.map((x) => x.wall.trips)) / Math.min(...ok.map((x) => x.wall.trips)), 2), cpuLoad: r1(Math.max(...ok.map((x) => x.cpu.load)) / Math.min(...ok.map((x) => x.cpu.load)), 2), tabPeak: r1(Math.max(...ok.map((x) => x.mem.tabPeak)) / Math.min(...ok.map((x) => x.mem.tabPeak)), 2) };
  if (ok.some((x) => x.mem?.unsettled)) out.mem.unsettled = true;
  if (ok.some((x) => x.mem?.panUnsettled)) out.mem.panUnsettled = true;
  if (ok.length < sums.length) out.failedRuns = sums.length - ok.length;
  return out;
}

// ---------------------------------------------------------------------------------------------- the ledger and its flags

/** What is judged (higher is worse) and the least change that counts. Wall-clock is never judged from the ledger. */
const JUDGED = [
  ['cpu.load', 1], ['cpu.edit', 5], ['mem.tabPeak', 30], ['mem.chromePeak', 50], ['mem.pageHeap', 10], ['mem.clockWasm', 10], ['mem.demandWasmSum', 20],
  ['mem.settled.total', 100], ['mem.settled.gpu', 40], ['mem.settled.buffers', 60], ['mem.settled.browser', 60], ['mem.panGrowthMB', 100],
  ['bytes.bootMB', 0.5], ['bytes.allMB', 1], ['work.periodMs', 1000], ['work.setupMs', 500],
];
const CHANGED = ['work.solves', 'work.zones', 'work.markets', 'work.rounds', 'work.rows', 'work.railTripsPerDay', 'work.lines', 'work.stations'];
const get = (o, p) => p.split('.').reduce((a, k) => a?.[k], o);

function flags(row, ref) {
  const out = [];
  if (!ref) return out;
  for (const [p, floor] of JUDGED) {
    const a = get(ref, p), b = get(row, p);
    if (typeof a !== 'number' || typeof b !== 'number') continue;
    if (b > a * (1 + WORSE) && b - a > floor) out.push(p + ' ' + a + ' -> ' + b + ' (+' + Math.round((100 * (b - a)) / Math.max(a, 1e-9)) + '%)');
  }
  for (const p of CHANGED) {
    const a = get(ref, p), b = get(row, p);
    if (a != null && b != null && a !== b) out.push('changed ' + p + ' ' + a + ' -> ' + b +
      (p === 'work.markets' ? ' WARNING: different market counts mean different workloads. Do not compare speed.' : ''));
  }
  return out;
}
const readLedger = () => existsSync(LEDGER) ? readFileSync(LEDGER, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l)) : [];
const lastPublished = (rows, save, before) => rows.filter((r) => r.save === save && r.published && r !== before).at(-1) ?? null;

function line(r) {
  if (r.failed) return r.save.padEnd(9) + ' FAILED ' + r.failed;
  const w = r.wall, c = r.cpu, m = r.mem, k = r.work;
  return [r.save.padEnd(9), 'track ' + w.trackShown + 's', 'map ' + w.firstMap + 's', 'trips ' + w.trips + 's', 'edit ' + w.editShows + '/' + w.editTrips + 's', 'cpu ' + c.load + '+' + c.edit + 's',
    'tab ' + m.tabPeak + 'MB', 'page ' + m.pageHeap, 'clock ' + m.clockWasm, 'demand ' + m.demandWasmSum, r.bytes.allMB + 'MB down',
    ...(m.settled ? ['settled ' + m.settled.total + 'MB' + (m.unsettled ? ' (unsettled)' : '') + ' (gpu ' + m.settled.gpu + (m.settled.browser != null ? ', arrays ' + m.settled.buffers + ' [p' + m.settled.pageBuffers + '/c' + m.settled.clockBuffers + '/d' + m.settled.demandBuffers + '/o' + m.settled.otherBuffers + ']' + (m.settled.otherWasm != null ? ', otherWasm ' + m.settled.otherWasm : '') + (m.settled.spare != null ? ', spare ' + m.settled.spare : '') + ', browser ' + m.settled.browser : ', native ' + m.settled.native) + ')'] : []), ...(m.panGrowthMB != null ? ['pan +' + m.panGrowthMB + 'MB' + (m.panUnsettled ? ' (unsettled)' : '')] : []),
    k.zones + ' zones', (k.markets ?? '?') + ' markets', 'solver ' + r1((k.periodMs ?? 0) / 1000) + 's', k.solves + ' solves', k.railTripsPerDay + ' rail/day'].join('  ');
}

// ---------------------------------------------------------------------------------------------- trend

/** big save, the city alone it is judged against (the T-5382 scorecard's pairs) */
const PAIRS = [['na-nyc', 'nyc-alone'], ['asia-tyo', 'tyo-alone']];
const BUCKETS = ['total', 'gpu', 'tab', 'page', 'pageBuffers', 'clock', 'clockBuffers', 'solving', 'aux', 'otherWasm', 'demandBuffers', 'other', 'otherBuffers', 'buffers', 'spare', 'browser', 'native'];
const num = (x, d = 0) => (typeof x === 'number' && !Number.isNaN(x) ? String(r1(x, d)) : '-');
const table = (head, rows) => [head, head.map(() => '---'), ...rows].map((r) => '| ' + r.join(' | ') + ' |').join('\n');

/** The ledger as markdown, per save, oldest first: a line that predates a field shows `-` for it. Never writes. */
function trend() {
  const all = readLedger().filter((r) => !r.failed);
  const only = opt('save', null), last = Number(opt('last', 12));
  for (const save of [...new Set(all.map((r) => r.save))].filter((s) => !only || s === only)) {
    const rows = all.filter((r) => r.save === save).slice(-last);
    const hasOld = rows.some((r) => r.mem?.settled?.native != null);
    console.log('\n### ' + save + ' (last ' + rows.length + ' lines; MB, s)\n');
    console.log(table(['date', 'label', 'release', 'load s', 'edit s', 'down MB', 'settled', 'GPU', 'otherWasm', 'arrays', 'spare', 'browser', ...(hasOld ? ['old native'] : []), 'pan +MB', 'note'],
      rows.map((r) => [r.date.slice(0, 10), r.label, r.published ?? '-', num(r.wall?.trips), num(r.wall?.editShows, 1), num(r.bytes?.allMB), num(r.mem?.settled?.total), num(r.mem?.settled?.gpu), num(r.mem?.settled?.otherWasm), num(r.mem?.settled?.buffers), num(r.mem?.settled?.spare), num(r.mem?.settled?.browser), ...(hasOld ? [num(r.mem?.settled?.native)] : []), num(r.mem?.panGrowthMB), [r.noisy ? 'noisy' : '', r.mem?.unsettled ? 'unsettled' : '', r.mem?.panUnsettled ? 'pan unsettled' : ''].filter(Boolean).join(', ')])));
  }
  for (const [big, alone] of PAIRS) {
    const b = all.filter((r) => r.save === big && r.mem?.settled).at(-1);
    if (!b || (only && only !== big && only !== alone)) continue;
    const a = all.find((r) => r.save === alone && r.label === b.label && r.mem?.settled) ?? all.filter((r) => r.save === alone && r.mem?.settled).at(-1);
    if (!a) { console.log('\n' + big + ' (' + b.label + '): no ' + alone + ' line to pair with'); continue; }
    console.log('\n### ' + big + ' (' + b.label + ') above ' + alone + ' (' + a.label + '), MB\n');
    const d = (x, y) => (typeof x === 'number' && typeof y === 'number' ? (y - x >= 0 ? '+' : '') + (y - x) : '-');
    const buckets = BUCKETS.filter((k) => k !== 'native' || a.mem.settled.native != null || b.mem.settled.native != null || a.mem.pan?.native != null || b.mem.pan?.native != null);
    console.log(table(['bucket', 'alone settled', 'big settled', 'delta', 'alone pan', 'big pan', 'delta'],
      buckets.map((k) => [k, num(a.mem.settled[k]), num(b.mem.settled[k]), d(a.mem.settled[k], b.mem.settled[k]), num(a.mem.pan?.[k]), num(b.mem.pan?.[k]), d(a.mem.pan?.[k], b.mem.pan?.[k])])));
  }
  if (!all.length) console.log('no ledger lines in ' + LEDGER);
}

// ---------------------------------------------------------------------------------------------- commands

function checkSaveKey(n) {
  if (!/^[a-z0-9-]+$/.test(n) || n in SAVES) throw new Error('invalid or reserved save key: ' + n);
}

function fetchSaves(items) {
  mkdirSync(join(HOME, 'saves'), { recursive: true });
  const names = new Set();
  for (const item of items) {
    const eq = item.indexOf('=');
    const n = eq < 0 ? item : item.slice(0, eq);
    if (names.has(n)) throw new Error('duplicate save key: ' + n);
    names.add(n);
    if (eq >= 0) {
      checkSaveKey(n);
      SAVES[n] = { file: item.slice(eq + 1) };
    }
    // any other save kept in HOME/saves by its name (a task's own, not in the ledger's bench)
    const own = join(HOME, 'saves', n + '.save');
    if (!SAVES[n] && existsSync(own)) SAVES[n] = { file: own, what: 'saves/' + n + '.save' };
    const s = SAVES[n];
    if (!s) throw new Error('no save ' + n + ' (' + Object.keys(SAVES).join(', ') + ', or a name in ' + join(HOME, 'saves') + ')');
    keptSave(n, s);
  }
  return [...names];
}

async function measure(dist, names, runs, name) {
  const cores = claim(WANT_CORES, name, 'perf_bench ' + names.join(','), Number(opt('min-cores', 3)));
  if (!cores) throw new Error('no ' + opt('min-cores', 3) + ' free cores within 30 minutes: not measured');
  process.env.TW_CORES = String(cores);  // lib.mjs claims no more
  const srv = await serve(resolve(dist));
  const out = {};
  try {
    for (let i = 0; i < runs; i++) for (const n of names) {
      const t = Date.now();
      const rec = await runOnce(SAVES[n], srv.url, srv, `${n} run ${i + 1} of ${runs}`);
      mkdirSync(join(HOME, 'runs'), { recursive: true });
      writeFileSync(join(HOME, 'runs', name.replace(/^perfbench-/, '') + '-' + n + '-' + (i + 1) + '.json'), JSON.stringify(rec));
      (out[n] ??= []).push(summarise(rec));
      console.log('  ' + n + ' run ' + (i + 1) + ': ' + Math.round((Date.now() - t) / 1000) + ' s' + (rec.failed ? ' FAILED ' + rec.failed : ''));
    }
  } finally { srv.close(); release(name); }
  return { cores, out };
}

// ---------------------------------------------------------------------------------------------- compare

/** the live game in the place of `serve`'s server: its files come from the website, so nothing is counted. An update of the site between
 * two openings, of the game or only its data, fails the opening. */
const liveServer = (live) => ({ url: live.url, st: { bytes: 0, packs: 0, requests: 0, asked: new Set(), missing: new Set() }, close() {}, async verifyPage(page) {
  const build = await verifyBenchPage(page, live), data = await page.evaluate(() => document.querySelector('meta[name="tw-data"]')?.content);
  if (!data?.endsWith('/' + live.data + '/')) throw new Error('the live game now reads ' + data + ', not data ' + live.data + ': it was updated');
  return build;
} });
/** One opening of a build with a save, on its own server or as the live game: all a compare or the laptop runs. Everything it depends on is in `spec`. */
async function opening({ dist, live, save, label, workers, saveTo = null }) {
  const srv = live ? liveServer(live) : await serve(dist);
  try {
    const rec = await runOnce(save, srv.url, srv, label, { ...AS_PLAYERS, workers }, saveTo);
    const loads = (rec.timeline?.loads ?? []).map((l) => l.got).filter((ms) => ms != null);
    return { at: new Date().toISOString(), ...summarise(rec), ...(live ? { bytes: null } : {}), filesIn: loads.length ? r1(Math.max(...loads) / 1000) : null, facts: rec.facts ?? null, asked: [...srv.st.asked].filter((f) => f.startsWith('packs/')), riders: rec.riders, picture: rec.picture };
  } finally { srv.close(); }
}
/** `opening` on cores claimed for just as long: 2 are enough to see what loads, and only a timed one takes a bench's share */
async function claimedOpening(spec, want = 2) {
  const name = 'perfbench-compare-' + process.pid, cores = claim(want, name, spec.label, Math.min(want, Number(opt('min-cores', 3))));
  if (!cores) throw new Error('no free cores within 30 minutes: not compared');
  process.env.TW_CORES = String(cores);
  try { return await opening(spec); } finally { release(name); }
}
/** the laptop's end of `opening`: the spec in base64, so no shell on the way has anything to quote */
async function openFor(spec, out) {
  writeFileSync(out, JSON.stringify(await claimedOpening(JSON.parse(Buffer.from(spec, 'base64url')), WANT_CORES)));
}

/** a save's header (level, the calculation times a build keeps in it) */
function saveHeader(file) {
  const raw = gunzipSync(readFileSync(file));
  return JSON.parse(raw.subarray(8, 8 + raw.readUInt32LE(4)).toString('utf8'));
}

/** `side`'s own save of a network, made once and kept: opened in that build, trips calculated, saved by it. So no timed opening
 * converts, and Auto deals the cities by times the build itself measured, as in a game somebody plays. */
async function ownSave(side, name) {
  const from = SAVES[name], dir = join(HOME, 'saves', 'resaved');
  const { workers } = AS_PLAYERS;
  const file = join(dir, name + '-' + side.key + '-' + sha(readFileSync(from.file)) + (workers === 'auto' ? '' : '-w' + workers) + '.save'), about = file + '.json';
  const had = existsSync(file) && existsSync(about) ? JSON.parse(readFileSync(about, 'utf8')) : null;
  if (had?.facts.drawn) return { file, ...had };   // (one kept from before the map was looked at is made again)
  mkdirSync(dir, { recursive: true });
  const part = file + '.part';
  const made = await claimedOpening({ dist: side.dist, live: side.live, workers, save: { ...from }, label: name + ', ' + side.name + ' makes its own save', saveTo: part });
  if (made.failed) throw new Error(side.name + ' could not open and save ' + name + ': ' + made.failed);
  const { level, release, demandCosts } = saveHeader(part);
  if (made.facts.measured && !demandCosts) throw new Error(side.name + ' saved ' + name + ' without the calculation times Auto deals its cities by');
  const kept = { side: side.name, level, release: release ?? null, facts: made.facts, asked: made.asked };
  if (!faults(made.facts, { converts: true }).length) { renameSync(part, file); writeFileSync(about, JSON.stringify(kept)); }
  return { file: existsSync(file) ? file : part, ...kept };
}

const LAPTOP = join(HERE, 'ops', 'laptop_bench.mjs');
/** the same opening by another process: on the laptop over a connection of its own, or here on processors held for just this long */
function openingElsewhere(spec, laptop) {
  const out = join(HOME, 'opening-' + process.pid + '.json').replaceAll('\\', '/'), b64 = Buffer.from(JSON.stringify(spec)).toString('base64url');
  rmSync(out, { force: true });
  const r = laptop ? spawnSync(process.execPath, [LAPTOP, 'open', b64, out], { stdio: 'inherit', windowsHide: true })
    : spawnSync('powershell', ['-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', join(HERE, 'ops', 'bench_hold.ps1'), '-Cores', String(WANT_CORES),
      '-Run', 'node trainworld/tools/perf_bench.mjs open ' + b64 + ' ' + out], { cwd: TREE, stdio: 'inherit', windowsHide: true });
  try { return r.status === 0 ? JSON.parse(readFileSync(out, 'utf8')) : { failed: 'the opening ended with ' + r.status, facts: null }; }
  finally { rmSync(out, { force: true }); }
}
// (the hold is Windows' own; a machine of tools/aws/ runs nothing else)
const HOLDS = process.platform === 'win32' && !process.env.TW_CORE_HOLD;
function toLaptop(command, ...a) {
  if (spawnSync(process.execPath, [LAPTOP, command, ...a], { stdio: 'inherit', windowsHide: true }).status !== 0) throw new Error('laptop_bench.mjs ' + command + ' failed: nothing timed');
}

/** Times one save in both builds. Returns true when the pair was fair and every pair ran. */
async function compareSave(name, sides, { pairs, laptop, firstOpen, setupOnly, write, record }) {
  const [a, b] = sides, from = SAVES[name];
  const title = `${name}: ${b.name} (new) against ${a.name} (old), ` + (firstOpen ? 'the first opening of this save, converting included' : 'each opening its own save of the same network');
  const refuse = (why) => { const text = refusal(title, why); console.log('\n' + text); record[name] = { ...record[name], refused: why }; write(); return false; };

  const since = Date.now(), minutes = () => Math.round((Date.now() - since) / 60000);
  const openings = new Set(sides.map((s) => s.key)).size * (setupOnly ? 1 : 2) + (setupOnly ? 0 : 2 * pairs);
  console.log(`up to ${openings} openings`);
  const own = {};
  for (const s of sides) own[s.key] ??= firstOpen && !laptop ? { file: from.file } : await ownSave(s, name);
  record[name] = { own: Object.fromEntries(Object.entries(own).map(([k, { asked, ...o }]) => [k, o])), untimed: {}, order: [], dropped: [] };
  write();
  /** what is unfair between the two readings `of(side)`, each side's own faults first */
  const unfair = (of, converts) => [...new Set(sides.flatMap((s) => faults(of(s), { converts }).map((w) => s.name + ': ' + w))), ...unlike(a.name, of(a), b.name, of(b))];
  if (own[a.key].facts && own[b.key].facts) {
    const why = unfair((s) => own[s.key].facts, true);
    // read again next time: the fix may be new data in the same folder
    if (why.length) { for (const o of Object.values(own)) rmSync(o.file + '.json', { force: true }); return refuse(why); }
  }
  if (setupOnly) { console.log('\n' + title + '\nBoth loaded the same: ' + JSON.stringify(own[a.key].facts)); return true; }

  const file = (s) => (firstOpen ? from.file : own[s.key].file);
  const send = () => { const list = join(HOME, 'laptop', 'send.json'); mkdirSync(join(HOME, 'laptop'), { recursive: true });
    writeFileSync(list, JSON.stringify({ saves: sides.map(file), dists: sides.filter((s) => s.dist).map((s) => ({ key: s.key, dist: s.dist, packs: own[s.key].asked })) })); toLaptop('setup', list); };
  if (laptop) send();
  const open = (s, label, timed) => {
    const spec = { key: s.key, dist: s.dist, live: s.live, workers: AS_PLAYERS.workers, save: { file: file(s), timeoutS: from.timeoutS }, label: `${name}, ${s.name}, ${label}` };
    return laptop || (timed && HOLDS) ? openingElsewhere(spec, laptop) : claimedOpening(spec, timed ? WANT_CORES : 2);
  };
  const untimed = record[name].untimed;
  for (const s of sides) {
    if (untimed[s.key]) continue;   // a build against itself
    for (let tries = 0; ; tries++) {
      const o = await open(s, 'not timed');
      if (o.failed) return refuse([s.name + ' did not open the save: ' + o.failed]);
      const unsent = laptop && s.dist ? o.facts.missing.filter((f) => existsSync(join(s.dist, f))) : [];
      untimed[s.key] = o;
      if (!unsent.length || tries === 2) break;
      own[s.key].asked = [...new Set([...own[s.key].asked, ...unsent])];
      send();
    }
    write();
  }
  const why = unfair((s) => untimed[s.key].facts, firstOpen);
  if (why.length) return refuse(why);

  /** an opening that did the same work as its side's untimed one; one that didn't is recorded, and run again */
  const good = async (s, side, i) => {
    for (;;) {
      const o = await open(s, `pair ${i + 1} of ${pairs}`, true);
      const bad = o.failed ? [o.failed] : [...faults(o.facts, { converts: firstOpen }), ...drift(untimed[s.key].facts, o.facts), ...(o.wall.editTrips ? [] : ['its trips after the edit never finished'])];
      record[name].order.push({ side, pair: i + 1, at: o.at, dropped: bad.length ? bad : undefined });
      if (!bad.length) return o;
      record[name].dropped.push({ side, pair: i + 1, why: bad, run: o });
      write();
      console.log('DROPPED, and run again: ' + s.name + ', pair ' + (i + 1) + ': ' + bad.join('; '));
      if (record[name].dropped.length > pairs) return null;
    }
  };
  const base = (record.res.base[name] = []), head = (record.res.head[name] = []);
  for (let i = 0; i < pairs; i++) {
    const got = {};
    for (const side of i % 2 ? ['head', 'base'] : ['base', 'head']) if (!(got[side] = await good(side === 'base' ? a : b, side, i))) break;
    if (!got.base || !got.head) break;
    base.push(got.base); head.push(got.head);
    write();
  }
  if (!base.length) return refuse(['no pair finished: ' + record[name].dropped.map((d) => d.why[0]).join('; ')]);
  const dropped = record[name].dropped;
  console.log('\n' + report({ title: title + ', ' + base.length + (base.length === 1 ? ' pair' : ' pairs') + ' in turns on ' + (laptop ? 'the laptop' : 'this PC') + ', Cores on ' + (AS_PLAYERS.workers === 'auto' ? 'Auto' : AS_PLAYERS.workers), oldName: a.name, newName: b.name, base, head, live:sides.filter((s) => s.live).map((s) => s.name), notes: [
    workDone(a.name, base), workDone(b.name, head), ...sides.map((s) => s.name + ': kept out, so a test never counts as a player: ' + (untimed[s.key].facts.blocked.join(', ') || 'nothing asked for') + '.'),
    ...(laptop ? [] : ['Pictures: ' + [...new Set(sides.map((s) => untimed[s.key].picture))].join(' and ') + '.']), 'Data: ' + a.name + ' on ' + dataOf(a) + '. ' + b.name + ' on ' + dataOf(b) + '.',
    ...(dropped.length ? ['Dropped and run again: ' + dropped.length + ' (' + [...new Set(dropped.map((d) => d.why[0]))].join('; ') + ').'] : []),
    ...(base.length < pairs ? ['STOPPED after ' + base.length + ' of ' + pairs + ' pairs: too many runs did other work than before timing.'] : []),
    `The comparison took ${minutes()} minutes, waiting for free cores included.`,
  ] }));
  return base.length === pairs;
}

async function compare() {
  const bad = badOptions(args);
  if (bad) throw new Error(bad);
  if (pos.length !== 2) throw new Error('compare <old> <new>: each a release (v0.5.0.6), a build\'s folder or https://anita.garden/trainsworld/, before any option');
  const on = opt('on', 'pc'), laptop = on === 'laptop', pairs = Number(opt('pairs', 3)), setupOnly = !!opt('setup', false);
  if (!['pc', 'laptop'].includes(on)) throw new Error('--on pc or laptop, not ' + on);
  if (!Number.isInteger(pairs) || pairs < 1) throw new Error('--pairs needs a whole number');
  const sides = [];
  for (const p of pos) {
    const s = /^https?:/.test(p) ? await liveGame(p) : findBuild(p);
    const which = s.live ? s.live.url + s.published : s.dist.toLowerCase() + statSync(join(s.dist, 'index.html')).mtimeMs;
    sides.push({ ...s, key: s.bundle.replace(/\.js$/, '') + '-' + sha(which).slice(0, 8) });
  }
  for (const [k, s] of [['old', sides[0]], ['new', sides[1]]]) { console.log(k + ': ' + s.name + ', build ' + s.build + (s.commit ? ', commit ' + s.commit.slice(0, 9) : '') + ', ' + (s.dist ?? s.live.url) + ', ' + dataOf(s)); if (s.dist) touchDist(s.dist); }
  const names = fetchSaves(String(opt('saves', 'typical')).split(','));
  if (laptop && !setupOnly && !opt('anyway', false)) toLaptop('check');
  const file = join(HOME, 'compare-' + new Date().toISOString().slice(0, 19).replace(/[:T]/g, '') + '.json');
  const record = { sides, machine: on, pairs, page: AS_PLAYERS, res: { base: {}, head: {} } };
  const write = () => writeFileSync(file, JSON.stringify(record, null, 1));
  let fine = true;
  try {
    for (const name of names) fine = await compareSave(name, sides, { pairs, laptop, firstOpen: !!opt('first-open', false), setupOnly, write, record }) && fine;
  } finally { write(); }
  console.log('every run: ' + file);
  return fine ? 0 : 1;
}

async function main() {
  if (cmd === 'check-keys') { args.slice(1).forEach(checkSaveKey); return; }
  refuseReferenceInTree((opt('baseline', false) && '--baseline') || ((cmd === 'published' || opt('published', false)) && 'published'));
  if (cmd === 'trend' || args.includes('--trend')) { trend(); return; }
  if (cmd === 'build') {
    if (!pos[0]) throw new Error('build <commit | tree folder> [--label L]');
    build(pos[0], opt('label', basename(resolve(pos[0])).replace(/[^\w.-]/g, '').slice(0, 20) || 'build'));
    return;
  }
  if (cmd === 'compare') return compare();
  if (cmd === 'open') { await openFor(pos[0], pos[1]); return; }
  const names = fetchSaves(String(opt('saves', LEAKS ? 'ref-amsterdam-converted' : TREE_NAME ? 'typical' : 'typical,big')).split(','));
  if (cmd === 'run') {
    const dist = pos[0];
    if (!dist || !existsSync(join(dist, 'index.html'))) throw new Error('run <dist folder with index.html> --label L');
    const label = opt('label', basename(resolve(dist)));
    const published = opt('published', null);
    const runs = Number(opt('runs', 1));
    const id = readDistIdentity(dist);
    // Keep only build/commit/wasm/bundle so perf-build.json's label never overwrites CLI --label in the ledger.
    const info = { build: id.build, commit: id.commit, wasm: id.wasm, bundle: id.bundle };
    touchDist(dist);
    const t = Date.now();
    const { cores, out } = await measure(dist, names, runs, 'perfbench-' + label);
    const fair = held();
    if (!fair) console.log('NO CORE HOLD: bytes and memory count, the times do not. Nothing written to the ledger (for times: tools/ops/bench_hold.ps1 -Run "...")');
    const ledger = readLedger();
    const rows = names.map((n) => ({ date: new Date().toISOString().slice(0, 16), label, ...info, published: published === true ? null : published, save: n, cores, workers: WORKERS, ...combine(out[n]), ...(TREE_NAME ? { tree: TREE_NAME } : {}) }));
    if (opt('baseline', false)) {
      const b = readBaseline();
      for (const r of rows) if (!r.failed) b[r.save] = r;
      if (fair) { writeFileSync(BASELINE, JSON.stringify(b, null, 1)); console.log('baseline written for ' + rows.map((r) => r.save).join(', ') + ': ' + BASELINE); }
      else console.log('BASELINE NOT WRITTEN: the run had no core hold');
    }
    const base = TREE_NAME ? readBaseline() : {};
    for (const r of rows) {
      const ref = base[r.save] ? { ...base[r.save], label: 'master baseline ' + base[r.save].label } : lastPublished(ledger, r.save, r);
      r.flags = flags(r, ref);
      r.vs = ref ? ref.label : null;
      console.log(line(r));
      if (TREE_NAME && !base[r.save]) console.log('    NO MASTER BASELINE FOR ' + r.save + ' (' + BASELINE + '): ' + (ref ? 'judged against the last published line' : 'nothing to judge against'));
      else if (!ref && !r.published) console.log('    NO PUBLISHED LINE FOR ' + r.save + ' IN ' + LEDGER + ': nothing to judge against');
      for (const f of r.flags) console.log('    ' + f + '  (vs ' + ref.label + ')');
      if (!NO_LEDGER && fair) appendFileSync(LEDGER, JSON.stringify(r) + '\n');
    }
    console.log('bench ' + Math.round((Date.now() - t) / 1000) + ' s on ' + cores + ' cores' + (NO_LEDGER || !fair ? '' : ', ' + rows.length + ' lines in notes/perf-ledger.jsonl'));
    return LEAKS && Object.values(out).flat().some((x) => x.failed) ? 1 : 0;
  }
  if (cmd === 'published') {
    const [label, version] = pos;
    if (!label || !version) throw new Error('published <label> <vX.Y.Z>');
    const rows = readLedger();
    let n = 0;
    for (const r of rows) if (r.label === label) { r.published = version; n++; }
    if (!n) throw new Error('no ledger lines labelled ' + label);
    writeFileSync(LEDGER, rows.map((r) => JSON.stringify(r)).join('\n') + '\n');
    console.log(n + ' lines of ' + label + ' marked published as ' + version);
    return;
  }
  if (cmd === 'check') {
    const rows = readLedger();
    const label = opt('label', rows.at(-1)?.label);
    for (const r of rows.filter((x) => x.label === label)) {
      const ref = lastPublished(rows, r.save, r);
      console.log(line(r));
      for (const f of flags(r, ref)) console.log('    ' + f + '  (vs ' + ref.label + ')');
    }
    return;
  }
  console.log(readFileSync(new URL(import.meta.url), 'utf8').split('\n').filter((l) => l.startsWith('//')).join('\n'));
}

main().then((code) => process.exit(code ?? 0), (e) => { console.error(e); process.exit(1); });
