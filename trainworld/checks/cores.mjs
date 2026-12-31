// A check waits here until the computer has room for it, then shares the job cores with every other job (cores.py at the
// maps root says which those are and what room is). lib.mjs's launchChrome uses this, so every browser check is covered.
//   TW_CORES=n          size the check for n cores, no ledger claim (the caller has one)
//   TW_CORE_MASK=0xC000 the cores to run on (hex or decimal mask), set by a timing run; default: every job core
//   TW_CORES_WANT=n     cores to ask the ledger for when TW_CORES is unset (default 3)
//   TW_CORES_MIN=n      take fewer than asked, down to n (default 2); the claim waits for room, up to
//                       TW_CORES_TIMEOUT seconds (default 1800), then the check stops
// A process that has its own claim and starts checks (perf_bench) sets TW_CORES for them, or they would wait for it.
//   corePlan({ lazy: true }): claims nothing yet; plan.lease takes the claim without blocking the process, and always
//                       for the full count, since the plan is made before the claim.
//   TW_NOPIN=1          no pinning, no claim and no ?demandWorkers (the page's natural worker pool; a timing run uses bench_hold.ps1)
// The pin is on this Node process and everything it starts inherits it, Chrome too. The page gets ?demandWorkers = n - 1
// (at least 1), added by an init script: n is the grant, never the number of cores in the mask.
import { spawn, spawnSync } from 'node:child_process';
import { existsSync, readFileSync } from 'node:fs';
import { constants as osConstants, cpus, getPriority, setPriority } from 'node:os';
import path, { basename } from 'node:path';
import { fileURLToPath } from 'node:url';
import { maps } from './twpaths.mjs';

const TREE = fileURLToPath(new URL('../../', import.meta.url));
const WIN_PIN = TREE + 'trainworld/tools/win_pin.py';

export const pythonExe = () => {
  if (process.env.TW_PYTHON) return process.env.TW_PYTHON;
  const venv = path.join(maps(), 'venv/Scripts/python.exe');
  return existsSync(venv) ? venv : 'python';
};
let PLAN = null;
/** a check's exit code when the machine, not the code under test, stopped it; a landing runs such a check once more */
export const MACHINE_EXIT = 2;

/**
 * T-5179: pin this Node process at startup off Anita's reserved bottom cores at BelowNormal/Idle CPU and VeryLow IO
 * priority (via tools/win_pin.py), so every child (git, tsc, vite, chrome, cargo) inherits the pin from ms 0.
 * Preserves an already narrower non-reserved affinity mask when `mask` is omitted; fails open on errors.
 */
export function pinSelf({ mask = null, priority = 'below_normal', ioPriority = 'very_low' } = {}) {
  if (process.platform !== 'win32') return { pinned: false, skipped: 'non-win32' };
  if (process.env.TW_NOPIN || process.env.TW_CORE_HOLD) return { pinned: false, skipped: 'env' };
  try {
    const want = priority === 'idle' ? osConstants.priority.PRIORITY_LOW : osConstants.priority.PRIORITY_BELOW_NORMAL;
    const cur = getPriority(0);
    // Higher niceness value = lower priority in libuv/Node; never raise Idle back up to BelowNormal.
    if (cur < want) setPriority(0, want);
  } catch { /* best effort */ }
  const args = [WIN_PIN, '--pid', String(process.pid), '--priority', priority, '--io-priority', ioPriority, '--json'];
  if (mask != null) args.push('--mask', String(mask));
  try {
    const r = spawnSync(pythonExe(), args, { encoding: 'utf8', windowsHide: true, timeout: 10000 });
    const out = (r.stdout ?? '').trim();
    if (out) return JSON.parse(out);
    return { pinned: false, error: (r.stderr ?? '').trim() || `exit ${r.status}` };
  } catch (e) {
    return { pinned: false, error: String(e?.message ?? e) };
  }
}

/** cores.py alive(): whether process `pid` runs and started by `since` (epoch seconds; a lock file's mtime) or exactly at `born`.
 * null when Python can't say. */
export function ownerAlive(pid, since, born) {
  const r = spawnSync(pythonExe(),
    ['-c', 'import sys; sys.path.insert(0, sys.argv[1]); import cores; print(int(cores.alive(sys.argv[2], born=sys.argv[3] or None, since=sys.argv[4] or None)))',
      TREE, String(pid), born || '', String(since ?? '')],
    { encoding: 'utf8', windowsHide: true, timeout: 5000, env: { ...process.env, PYTHONDONTWRITEBYTECODE: '1' } });
  const out = r.error || r.status !== 0 ? '' : r.stdout.trim();
  return out === '1' ? true : out === '0' ? false : null;
}

export function othersWaiting(ownName) {
  let rows;
  try { rows = JSON.parse(readFileSync(path.join(maps(), 'cores-waiting.json'), 'utf8')); }
  catch { return false; }
  return Array.isArray(rows) && rows.some(w => w?.pid && w.name !== ownName && ownerAlive(w.pid, w.t, w.born));
}

export function queuePlaces() {
  const r = spawnSync(pythonExe(), [TREE + 'cores.py', 'list'], { encoding: 'utf8', windowsHide: true, timeout: 10000 });
  const rows = (r.stdout ?? '').matchAll(/^waiting for \d+: (.+?) \(pid /gm);
  return new Map(Array.from(rows, (row, i) => [row[1], i + 1]));
}

/** A claim of `n` cores that is taken and given back without blocking the process. */
function lease(name, n, hosted) {
  let claimant;
  const ledger = (args) => new Promise((done) => {
    const p = spawn('python', [TREE + 'cores.py', ...args], { stdio: ['ignore', 'pipe', 'inherit'], windowsHide: true });
    if (args[0] === 'claim') claimant = p;
    let out = '';
    p.stdout.on('data', (d) => { out += d; });
    p.on('error', () => done({ code: -1, out }));
    p.on('close', (code) => done({ code, out }));
  });
  let held = false, pending = null, giving = Promise.resolve();
  return {
    name,
    get n() { return n; },
    resize(count) {
      if (count === n) return;
      this.drop();
      n = count;
      claimant?.kill();
    },
    get held() { return held; },
    /** resolves once the claim is held; rejects when the ledger gave none (timeout); a call while one is waiting joins it */
    take() {
      if (held) return Promise.resolve();
      pending ??= giving.then(async () => {
        for (;;) {
          const requested = n;
          const { code, out } = await ledger(['claim', String(requested), name, '--pid', String(process.pid), '--timeout', hosted ? 'owner' : String(process.env.TW_CORES_TIMEOUT ?? 1800), 'Playwright check']);
          const replaced = claimant.killed || requested !== n;
          claimant = null;
          if (replaced) {
            // A grant can race the kill. Clear it before rejoining under the same name.
            await ledger(['release', name]);
            continue;
          }
          if (code !== 0 || !(Number(out.trim().split('\n').at(-1)) >= 1)) throw new Error('no core from the ledger (see above)');
          held = true;
          return;
        }
      }).finally(() => { pending = null; });
      return pending;
    },
    /** gives the claim back; a later take() starts after this release ends */
    drop() {
      if (!held) return;
      held = false;
      giving = ledger(['release', name]);
      return giving;
    },
  };
}

/**
 * This process's core plan, made once: `{ n, mask, workers, lease }`, or null when TW_NOPIN is set. `mask`: the cores it
 * runs on, null when unknown (no pinning on this system). `lazy`: no claim now, but `lease` to take and drop it (null
 * when TW_CORES gives the process its cores). The first call decides.
 */
export function corePlan({ lazy = false, hosted = false } = {}) {
  if (PLAN !== null) return PLAN.off ? null : PLAN;
  if (process.env.TW_NOPIN) { PLAN = { off: true }; return null; }
  const total = cpus().length;
  const name = `check-${basename(process.argv[1] ?? 'node').replace(/\.mjs$/, '')}-${process.pid}`;
  const owned = process.env.TW_CORES;
  const want = Math.max(1, Math.min(total, Math.floor(Number(owned || (process.env.TW_CORES_WANT ?? 3)))));
  const lazyLease = lazy && !owned ? lease(name, want, hosted) : null;
  let n = want, claimed = null;
  if (!owned && !lazy) {
    const min = Math.min(want, Number(process.env.TW_CORES_MIN ?? 2));
    const r = spawnSync('python', [TREE + 'cores.py', 'claim', String(want), name, '--pid', String(process.pid), '--min', String(min), '--timeout', String(process.env.TW_CORES_TIMEOUT ?? 1800), 'Playwright check'], { encoding: 'utf8', windowsHide: true, stdio: ['ignore', 'pipe', 'inherit'] });
    n = Number(r.stdout?.trim().split('\n').at(-1));
    if (r.status !== 0 || !(n >= 1)) { console.error('no cores from the ledger (see above); not running'); process.exit(MACHINE_EXIT); }
    claimed = name;
  }
  const asked = Number(process.env.TW_CORE_MASK) || null;
  const mask = pinSelf({ mask: asked }).mask ?? asked;
  PLAN = {
    get n() { return lazyLease?.n ?? n; },
    get workers() { return Math.max(1, this.n - 1); },
    mask, lease: lazyLease,
  };
  process.on('exit', () => {
    const mine = claimed ?? (lazyLease?.held ? lazyLease.name : null);
    if (mine) spawnSync('python', [TREE + 'cores.py', 'release', mine], { stdio: 'ignore', windowsHide: true });
  });
  console.log(`      cores: ${n} (${mask ? `mask 0x${mask.toString(16).toUpperCase()}` : 'not pinned'})${claimed ? ', from the ledger' : ''}, demandWorkers ${PLAN.workers}`);
  return PLAN;
}

// The chrome.exe processes that are the root process, a descendant of it, or have `profile` in their command line.
const FIND = `
$all = @(Get-CimInstance Win32_Process -Filter "Name='chrome.exe'")
$ids = New-Object 'System.Collections.Generic.HashSet[int]'
if ($root) { [void]$ids.Add([int]$root) }
if ($prof) { foreach ($p in $all) { if ($p.CommandLine -and $p.CommandLine.Contains($prof)) { [void]$ids.Add([int]$p.ProcessId) } } }
do { $n = $ids.Count; foreach ($p in $all) { if ($ids.Contains([int]$p.ParentProcessId)) { [void]$ids.Add([int]$p.ProcessId) } } } while ($ids.Count -ne $n)`;

// Sets their affinity; with no MASK only reports. Prints "pid mask" per process.
const PS = `
$mask = $env:TW_PIN_MASK; $root = $env:TW_PIN_ROOT; $prof = $env:TW_PIN_PROFILE${FIND}
foreach ($id in $ids) {
  try { $pr = Get-Process -Id $id -ErrorAction Stop; if ($mask) { $pr.ProcessorAffinity = [IntPtr][int64]$mask }; "$id " + [int64]$pr.ProcessorAffinity } catch {}
}`;

/** pin (or, with mask null, read) the Chrome started with `profile` (or process `rootPid`); { count, masks } */
export function chromeAffinity({ profile = '', rootPid = '', mask = null } = {}) {
  if (process.platform !== 'win32') return { count: 0, masks: [] };
  const r = spawnSync('powershell', ['-NoProfile', '-NonInteractive', '-Command', PS], {
    encoding: 'utf8', windowsHide: true,
    env: { ...process.env, TW_PIN_MASK: mask ? String(mask) : '', TW_PIN_ROOT: String(rootPid || ''), TW_PIN_PROFILE: profile.replace(/\//g, '\\') },
  });
  const rows = (r.stdout ?? '').split('\n').map((l) => l.trim().split(' ')).filter((p) => p.length === 2);
  return { count: rows.length, masks: [...new Set(rows.map((p) => '0x' + Number(p[1]).toString(16).toUpperCase()))] };
}

/** the init script that adds ?demandWorkers=n to a page's address before the app reads it, where the check gave none */
export const workersInit = (n) => `(() => { try { if (location.protocol.startsWith('http') && !/[?&]demandWorkers=/.test(location.search)) { const u = new URL(location.href); u.searchParams.set('demandWorkers', ${n}); history.replaceState(history.state, '', u); } } catch {} })();`;

// A check killed hard leaves its Chrome running. This watcher sleeps until the owner (the checking node process) ends,
// then stops whatever Chrome of the profile is left.
const WATCH_PS = `
Wait-Process -Id ([int]$env:TW_PIN_OWNER) -ErrorAction SilentlyContinue
$prof = $env:TW_PIN_PROFILE; $root = ''${FIND}
foreach ($id in $ids) { Stop-Process -Id $id -Force -ErrorAction SilentlyContinue }`;

/** stops the Chrome started with `profile` once this process has ended; the returned function calls that off. */
export function watchChrome({ profile, ownerPid = process.pid }) {
  if (process.platform !== 'win32') return () => {};
  try {
    const child = spawn('powershell', ['-NoProfile', '-NonInteractive', '-Command', WATCH_PS], {
      windowsHide: true, stdio: 'ignore',
      env: { ...process.env, TW_PIN_PROFILE: profile.replace(/\//g, '\\'), TW_PIN_OWNER: String(ownerPid) },
    });
    child.on('error', () => {});
    child.unref();
    return () => { try { child.kill(); } catch { /* gone */ } };
  } catch { return () => {}; }
}
