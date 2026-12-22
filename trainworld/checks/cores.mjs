// T-2630: a check's Chrome keeps to its own CPU cores. An unpinned headless Chrome took ~15 of 16 cores
// (2026-11-06). lib.mjs's launchChrome uses this, so every browser check is covered; a check never calls it.
//   TW_CORES=n          use n cores, no ledger claim (the caller owns the budget)
//   TW_CORE_MASK=0xC000 which cores (hex mask); default: the top cores down, skipping those a live check holds
//   TW_CORES_WANT=n     cores to ask the ledger for when TW_CORES is unset (default 3)
//   TW_CORES_MIN=n      take fewer than asked, down to n (default 2); the claim waits until n are free, up to
//                       TW_CORES_TIMEOUT seconds (default 1800), then the check stops: it never runs over the cap
// A process that holds its own claim and starts checks (perf_bench) sets TW_CORES for them, or they would wait for it.
//   corePlan({ lazy: true }) (a long-lived process, play.mjs): pins at once but claims none; plan.lease takes the claim
//                       (async, waits at the cap) when the process starts working and gives it back when it is idle.
//                       It waits for the full count because it pins before claiming.
//   TW_NOPIN=1          no pinning, no claim and no ?demandWorkers (the page's natural worker pool; a timing run uses bench_hold.ps1)
// Life of a browser (T-4154): launchChrome claims first, pins right after the launch, and watchChrome re-pins every 2 s
// until the browser closes; if the checking process dies before that, the watcher stops the browser (its claim died too).
// With TW_CORES unset it claims from the ledger (`python cores.py claim`, at the maps root) and
// releases at exit. The page gets ?demandWorkers = cores - 1 (at least 1), added by an init script.
import { spawn, spawnSync } from 'node:child_process';
import { existsSync, readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { constants as osConstants, cpus, getPriority, setPriority } from 'node:os';
import path, { basename } from 'node:path';
import { fileURLToPath } from 'node:url';
import { maps } from './twpaths.mjs';

// cores.py finds the shared ledger itself from a worktree; the registry of which cores each check holds is the main tree's
const TREE = fileURLToPath(new URL('../../', import.meta.url));
const WIN_PIN = TREE + 'trainworld/tools/win_pin.py';

const registryPath = () => process.env.TW_CORE_REGISTRY || path.join(maps(), 'artifacts/trainworld/check-cores.json');
const ledgerPath = () => path.join(maps(), 'cores.json');
export const pythonExe = () => {
  if (process.env.TW_PYTHON) return process.env.TW_PYTHON;
  const venv = path.join(maps(), 'venv/Scripts/python.exe');
  return existsSync(venv) ? venv : 'python';
};
let PLAN = null;
/** a check's exit code when the machine, not the code under test, stopped it; a landing runs such a check once more */
export const MACHINE_EXIT = 2;

const alive = (pid) => { try { process.kill(pid, 0); return true; } catch (e) { return e.code === 'EPERM'; } };
const readRegistry = () => { try { return JSON.parse(readFileSync(registryPath(), 'utf8')); } catch { return {}; } };
const writeRegistry = (r) => {
  try {
    const p = registryPath();
    mkdirSync(p.replace(/[\\/][^\\/]+$/, ''), { recursive: true });
    writeFileSync(p, JSON.stringify(r));
  } catch { /* best effort */ }
};

// At least cores 0-1 stay Anita's; follows cores.json cap (matches tools/win_pin.py).
const MIN_RESERVED = 2;

export function readReserved(total = cpus().length) {
  if (total <= 1) return 0;
  if (total === 2) return 1;
  const floor = Math.min(MIN_RESERVED, total - 1);
  let cap = 0;
  try { cap = Number(JSON.parse(readFileSync(ledgerPath(), 'utf8')).cap) || 0; } catch {}
  if (!(cap > 0)) return floor;
  const ceiling = Math.max(floor, total - 2);
  return Math.max(floor, Math.min(ceiling, total - cap));
}

/** `n` core numbers from the top down, skipping those in `taken` (a bit mask) while enough remain */
export function pickCores(n, total, taken, reserved = readReserved(total)) {
  const free = [], used = [];
  for (let c = total - 1; c >= reserved; c--) (taken & (1 << c) ? used : free).push(c);
  return [...free, ...used].slice(0, Math.max(1, n)).sort((a, b) => a - b);
}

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

/** A claim of `n` cores that is taken and given back as the process starts and stops working (T-5048). */
function lease(name, n) {
  const ledger = (args) => new Promise((done) => {
    const p = spawn('python', [TREE + 'cores.py', ...args], { stdio: ['ignore', 'pipe', 'inherit'], windowsHide: true });
    let out = '';
    p.stdout.on('data', (d) => { out += d; });
    p.on('error', () => done({ code: -1, out }));
    p.on('close', (code) => done({ code, out }));
  });
  let held = false, pending = null, giving = Promise.resolve();
  return {
    name,
    get held() { return held; },
    /** resolves once the claim is held; rejects when the ledger gave none (timeout); a call while one is waiting joins it */
    take() {
      if (held) return Promise.resolve();
      pending ??= giving.then(() => ledger(['claim', String(n), name, '--pid', String(process.pid), '--timeout', String(process.env.TW_CORES_TIMEOUT ?? 1800), 'Playwright check']))
        .then(({ code, out }) => {
          if (code !== 0 || !(Number(out.trim().split('\n').at(-1)) >= 1)) throw new Error('no core from the ledger (see above)');
          held = true;
        }).finally(() => { pending = null; });
      return pending;
    },
    /** gives the claim back; a later take() starts after this release ends */
    drop() {
      if (!held) return;
      held = false;
      giving = ledger(['release', name]);
    },
  };
}

/**
 * This process's core plan, made once: `{ n, cores, mask, workers, claimed, lease }`, or null when TW_NOPIN is set
 * or this is not Windows (no pinning there; the page's worker count still follows the grant). `lazy`: no claim now, but
 * `lease` to take and drop it (null when TW_CORES gives the process its cores). The first call decides.
 */
export function corePlan({ lazy = false } = {}) {
  if (PLAN !== null) return PLAN.off ? null : PLAN;
  if (process.env.TW_NOPIN) { PLAN = { off: true }; return null; }
  const total = cpus().length;
  const name = `check-${basename(process.argv[1] ?? 'node').replace(/\.mjs$/, '')}-${process.pid}`;
  const owned = process.env.TW_CORES;
  const want = Math.max(1, Math.min(total, Math.floor(Number(owned || (process.env.TW_CORES_WANT ?? 3)))));
  const lazyLease = lazy && !owned ? lease(name, want) : null;
  let n = want, claimed = null;
  if (!owned && !lazy) {
    const min = Math.min(want, Number(process.env.TW_CORES_MIN ?? 2));
    const r = spawnSync('python', [TREE + 'cores.py', 'claim', String(want), name, '--pid', String(process.pid), '--min', String(min), '--timeout', String(process.env.TW_CORES_TIMEOUT ?? 1800), 'Playwright check'], { encoding: 'utf8', windowsHide: true, stdio: ['ignore', 'pipe', 'inherit'] });
    n = Number(r.stdout?.trim().split('\n').at(-1));
    if (r.status !== 0 || !(n >= 1)) { console.error('no cores from the ledger (see above); not running'); process.exit(MACHINE_EXIT); }
    claimed = name;
  }
  const reg = readRegistry();
  let taken = 0;
  for (const [pid, m] of Object.entries(reg)) {
    const p = Number(pid);
    if (p === process.pid) continue;
    if (alive(p)) taken |= m; else delete reg[pid];
  }
  const cores = process.env.TW_CORE_MASK
    ? [...Array(total).keys()].filter((c) => Number(process.env.TW_CORE_MASK) & (1 << c))
    : pickCores(n, total, taken);
  const mask = cores.reduce((m, c) => m | (1 << c), 0);
  reg[process.pid] = mask;
  writeRegistry(reg);
  pinSelf({ mask });
  PLAN = { n: cores.length, cores, mask, workers: Math.max(1, cores.length - 1), claimed, lease: lazyLease };
  process.on('exit', () => {
    const r = readRegistry(); delete r[process.pid]; writeRegistry(r);
    const mine = claimed ?? (lazyLease?.held ? lazyLease.name : null);
    if (mine) spawnSync('python', [TREE + 'cores.py', 'release', mine], { stdio: 'ignore', windowsHide: true });
  });
  console.log(`      cores: ${cores.length} (${cores.join(',')}, mask 0x${mask.toString(16).toUpperCase()})${claimed ? ', from the ledger' : lazyLease ? ', claimed while working' : ''}, demandWorkers ${PLAN.workers}`);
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

// T-4154: a pin made once leaves a gap (a child that started between the process list and the pin keeps every core), and a
// check killed hard leaves its Chrome running after the ledger dropped the claim. This watcher lives as long as the
// owner (the checking node process): every 2 s it pins every Chrome of the profile again, and when the owner is gone
// it stops them (the claim went with the owner) and ends. It ends on its own once the profile's Chrome has closed.
const WATCH_PS = `
$mask = [int64]$env:TW_PIN_MASK; $prof = $env:TW_PIN_PROFILE; $owner = [int]$env:TW_PIN_OWNER; $root = ''
$seen = $false; $empty = 0
while ($true) {
  $up = [bool](Get-Process -Id $owner -ErrorAction SilentlyContinue)${FIND}
  if (-not $up) { foreach ($id in $ids) { Stop-Process -Id $id -Force -ErrorAction SilentlyContinue }; break }
  if ($ids.Count) { $seen = $true; $empty = 0 } else { $empty++ }
  if ($empty -ge ($(if ($seen) { 2 } else { 60 }))) { break }
  foreach ($id in $ids) { try { $pr = Get-Process -Id $id -ErrorAction Stop; if ([int64]$pr.ProcessorAffinity -ne $mask) { $pr.ProcessorAffinity = [IntPtr]$mask } } catch {} }
  Start-Sleep -Seconds 2
}`;

/** keep the Chrome started with `profile` on `mask` until it closes; stops it if this process dies first. Returns a stop function. */
export function watchChrome({ profile, mask, ownerPid = process.pid }) {
  if (process.platform !== 'win32') return () => {};
  try {
    const child = spawn('powershell', ['-NoProfile', '-NonInteractive', '-Command', WATCH_PS], {
      windowsHide: true, stdio: 'ignore',
      env: { ...process.env, TW_PIN_MASK: String(mask), TW_PIN_PROFILE: profile.replace(/\//g, '\\'), TW_PIN_OWNER: String(ownerPid) },
    });
    child.on('error', () => {});
    child.unref();
    return () => { try { child.kill(); } catch { /* gone */ } };
  } catch { return () => {}; }
}
