// T-7507: openings on Anita's laptop, a quieter computer than this one, for `perf_bench.mjs compare <old> <new> --on laptop`, which
// calls check, setup and open itself. This file only sends files, starts perf_bench.mjs there and brings the result back; the
// measuring and the verdict are perf_bench's. Workers don't use ssh or scp: they stop at --dry-run, and the orchestrator runs
// the rest. Everything on the laptop stays inside ROOT; nothing is installed there, no setting is changed, and a run stops
// only what it started. If this side stops or the connection drops, all of the run there ends (own_job.mjs).
//
//   node trainworld/tools/ops/laptop_bench.mjs check                    is it fit to time now? exits 1 when not. Reads only (about 15 s)
//   node trainworld/tools/ops/laptop_bench.mjs setup <list.json>        sends Node, Playwright, the bench, and the list's saves, builds and
//                                     data files ({ saves, dists: [{ key, dist, packs }] }): what is missing or changed
//   node trainworld/tools/ops/laptop_bench.mjs open <spec> <out.json>   one opening there, over a connection of its own, on 4 fast processors of
//                                     different physical cores (the spec is perf_bench's `opening`, in base64)
//   node trainworld/tools/ops/laptop_bench.mjs gpu                      the graphics Chrome gets over ssh, and which processors are the fast ones
//   node trainworld/tools/ops/laptop_bench.mjs clean                    lists what is in ROOT there and deletes it all: the builds, their data and saves
// --dry-run with any of them prints its ssh and scp commands and runs none (setup's as if the laptop had nothing).
import { spawn, spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { copyFileSync, existsSync, linkSync, mkdirSync, readFileSync, readdirSync, rmSync, statSync } from 'node:fs';
import { basename, dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { MAPS, TREE, readDistIdentity } from '../bench_gate.mjs';
import { encoded, endTogether } from './own_job.mjs';

const HOST = 'anita@192.168.1.159';
const ROOT = 'C:/Users/anita/trainworld-timing';
const THERE = { node: ROOT + '/node.exe', maps: ROOT + '/maps', out: ROOT + '/out', tmp: ROOT + '/tmp', playwright: ROOT + '/playwright/node_modules' };
const SELF = 'trainworld/tools/ops/laptop_bench.mjs';
const DISTS = 'artifacts/trainworld/perfbench/dist';
const RESULTS = join(MAPS, 'artifacts', 'trainworld', 'perfbench', 'laptop');
const OPENSSH = 'C:/Windows/System32/OpenSSH/';
const SSH_OPTIONS = ['-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', '-o', 'ServerAliveInterval=30'];
const MIN_FREE_GB = 5, MAX_LOAD_PCT = 15, MAX_UPDATE_CPU_S = 0.5, MIN_DISK_GB = 5;
const MB = 1048576;

const words = process.argv.slice(2).filter((a) => a !== '--dry-run');
for (const w of words) if (w.startsWith('--')) throw new Error('unknown option: ' + w);
const DRY = process.argv.includes('--dry-run');

// ---------------------------------------------------------------------------------------------- ssh and scp

const shown = (cmd, a) => [cmd, ...a].map((x) => (/[\s"]/.test(x) ? JSON.stringify(x) : x)).join(' ');

/** Runs one ssh or scp command; its output. A dry run only prints it (null). `live`: a run there, its output shown as it comes and
 * its stdin held open until this process ends, which is how the run knows somebody still waits for it. */
function job(what, program, a, { live = false, cwd } = {}) {
  console.log((DRY ? 'would run: ' : '') + what);
  if (DRY) { console.log('  ' + (cwd ? '(in ' + cwd + ') ' : '') + shown(OPENSSH + program, a)); return null; }
  return new Promise((ok, fail) => {
    const p = spawn(OPENSSH + program, a, { cwd, windowsHide: true, stdio: [live ? 'pipe' : 'ignore', 'pipe', 'pipe'] });
    let out = '', err = '';
    p.stdout.setEncoding('utf8').on('data', (d) => { out += d; if (live) process.stdout.write(d); });
    p.stderr.setEncoding('utf8').on('data', (d) => { err += d; if (live) process.stderr.write(d); });
    p.on('error', fail);
    p.on('close', (code) => (code === 0 ? ok(out) : fail(new Error(what + ': ' + program + ' ended with ' + code + '\n' + (live ? '' : (err + out).trim().slice(-2000))))));
  });
}

/** a PowerShell script there; the laptop's ssh shell is cmd.exe */
function powershell(what, script, o) {
  const line = ['powershell.exe', ...encoded(script)].join(' ');
  if (line.length > 8000) throw new Error('the script of "' + what + '" is too long for a cmd.exe line: ' + line.length);
  const r = job(what, 'ssh.exe', [...SSH_OPTIONS, HOST, line], o);
  if (DRY) console.log('  which is this PowerShell:\n' + script.trim().split('\n').map((l) => '    ' + l).join('\n'));
  return r;
}
const nodeThere = (what, ...a) => job(what, 'ssh.exe', [...SSH_OPTIONS, HOST, [THERE.node, THERE.maps + '/' + SELF, ...a].join(' ').replaceAll('/', '\\')], { live: true });

const winRoot = ROOT.replaceAll('/', '\\');

// ---------------------------------------------------------------------------------------------- check

// Process CPU comes from the performance counters: Get-Process shows none for SYSTEM's processes, Windows Update's among them.
const CHECK_PS = `
$os = Get-CimInstance Win32_OperatingSystem
function Cpu { $m = @{}; Get-CimInstance Win32_PerfRawData_PerfProc_Process | Where-Object { $_.IDProcess -ne 0 } | ForEach-Object { $m[[string]$_.IDProcess] = @(($_.Name -replace '#.*$', ''), [double]$_.PercentProcessorTime) }; $m }
$a = Cpu; $load = @()
1..10 | ForEach-Object { Start-Sleep -Seconds 1; $load += (Get-CimInstance Win32_PerfFormattedData_PerfOS_Processor -Filter "Name='_Total'").PercentProcessorTime }
$b = Cpu
$used = foreach ($k in $b.Keys) { if ($a[$k]) { [pscustomobject]@{ name = $b[$k][0]; s = [math]::Round(($b[$k][1] - $a[$k][1]) / 1e7, 1) } } }
Add-Type -AssemblyName System.Windows.Forms
$sleep = [regex]::Matches((powercfg /q SCHEME_CURRENT SUB_SLEEP STANDBYIDLE | Out-String), '0x([0-9a-f]{8})')
$py = @(Get-Command python, py -ErrorAction SilentlyContinue | Where-Object { $_.Source -notlike '*WindowsApps*' })
[pscustomobject]@{
  cpu = (Get-CimInstance Win32_Processor | Select-Object -First 1).Name.Trim(); processors = [Environment]::ProcessorCount
  gpu = (@(Get-CimInstance Win32_VideoController).Name -join ', ')
  freeGB = $os.FreePhysicalMemory / 1MB; totalGB = $os.TotalVisibleMemorySize / 1MB
  load = ($load | Measure-Object -Average).Average; loadMax = ($load | Measure-Object -Maximum).Maximum
  mains = [string][System.Windows.Forms.SystemInformation]::PowerStatus.PowerLineStatus
  sleepS = $(if ($sleep.Count -ge 2) { [Convert]::ToInt64($sleep[$sleep.Count - 2].Groups[1].Value, 16) } else { -1 })
  updateS = [double](($used | Where-Object { $_.name -match '^(TiWorker|TrustedInstaller|MoUsoCoreWorker|UsoClient|wuauclt)$' } | Measure-Object s -Sum).Sum)
  top = @($used | Sort-Object s -Descending | Select-Object -First 5 | ForEach-Object { $_.name + ' ' + $_.s + ' s' }) -join ', '
  diskGB = (Get-CimInstance Win32_LogicalDisk -Filter "DeviceID='C:'").FreeSpace / 1GB
  python = $(if ($py.Count) { $py[0].Source } else { 'no' })
  chrome = Test-Path 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe'
} | ConvertTo-Json -Compress
`;

/** what the laptop is doing now, printed; true when it is fit to time */
async function check() {
  const out = await powershell('reads the laptop\'s free memory, load over 10 s, power, Windows Update, disk and Python (changes nothing)', CHECK_PS);
  if (DRY) return true;
  const c = JSON.parse(out.split(/\r?\n/).find((l) => l.startsWith('{')) ?? 'null');
  if (!c) throw new Error('no reading came back: ' + out.slice(0, 500));
  const gb = (x) => x.toFixed(1) + ' GB';
  const rows = [
    [c.freeGB >= MIN_FREE_GB, 'free memory', gb(c.freeGB) + ' of ' + gb(c.totalGB) + ' (needs ' + MIN_FREE_GB + ')'],
    [c.load <= MAX_LOAD_PCT, 'CPU load', Math.round(c.load) + '% on average over 10 s, highest ' + Math.round(c.loadMax) + '% (at most ' + MAX_LOAD_PCT + ' on average). Busiest: ' + c.top],
    [c.updateS <= MAX_UPDATE_CPU_S, 'Windows Update', c.updateS > MAX_UPDATE_CPU_S ? 'working: ' + c.updateS + ' CPU seconds in 10 s' : 'idle'],
    [c.mains === 'Online', 'mains power', c.mains === 'Online' ? 'yes' : c.mains === 'Offline' ? 'no, on battery' : 'unknown'],
    [c.diskGB >= MIN_DISK_GB, 'free disk', gb(c.diskGB) + ' (needs ' + MIN_DISK_GB + ')'],
    [c.chrome, 'Chrome', c.chrome ? 'yes' : 'not at the usual place'],
    [true, 'Python', c.python + ' (not needed)'],
    [true, 'sleep on mains', c.sleepS < 0 ? 'could not read' : c.sleepS === 0 ? 'never' : 'after ' + Math.round(c.sleepS / 60) + ' minutes unused: a longer run may be cut off'],
    [true, 'processor', c.cpu + ', ' + c.processors + ' logical; graphics ' + c.gpu],
  ];
  for (const [ok, name, what] of rows) console.log('  ' + (ok ? '   ' : 'NO ') + name.padEnd(16) + what);
  const bad = rows.filter(([ok]) => !ok).map(([, name]) => name);
  console.log(bad.length ? 'NOT FIT to time: ' + bad.join(', ') : 'FIT to time');
  return !bad.length;
}

// ---------------------------------------------------------------------------------------------- setup

/** `file` and every file it imports by a relative path, as paths from the maps root */
function imports(file, seen = new Set()) {
  const rel = file.slice(TREE.length + 1).replaceAll('\\', '/');
  if (seen.has(rel)) return seen;
  seen.add(rel);
  for (const [, to] of readFileSync(file, 'utf8').matchAll(/(?:^import\b[^'\n]*|\bimport\()'(\.[^']+)'/gm)) imports(resolve(dirname(file), to), seen);
  return seen;
}

const walk = (dir, skip = () => false, rel = '') => readdirSync(join(dir, rel), { withFileTypes: true }).flatMap((e) => {
  const r = rel + e.name;
  return skip(r) ? [] : e.isDirectory() ? walk(dir, skip, r + '/') : [r];
});

/** every file the laptop needs: path under ROOT -> the file here */
async function wanted({ saves, dists }) {
  const files = new Map([['node.exe', process.execPath]]);
  const tool = (f) => join(TREE, 'trainworld', 'tools', f);
  for (const f of [...imports(tool('perf_bench.mjs')), ...imports(tool('ops/laptop_bench.mjs')), 'trainworld/tools/perf_threads.ps1', 'trainworld/checks/player-saves.json']) files.set('maps/' + f, join(TREE, f));
  for (const f of saves) files.set('saves/' + basename(f), f);
  const { playwrightUrl } = await import('../../checks/lib.mjs');
  const modules = resolve(dirname(fileURLToPath(playwrightUrl())), '..');
  for (const m of ['playwright', 'playwright-core']) for (const f of walk(join(modules, m))) files.set('playwright/node_modules/' + m + '/' + f, join(modules, m, f));
  for (const { key, dist, packs } of dists) {
    readDistIdentity(dist);
    const at = 'maps/' + DISTS + '/' + key + '/';
    for (const f of [...walk(dist, (r) => r === 'packs' || r.endsWith('.map')), ...packs]) files.set(at + f, join(dist, f));
  }
  return files;
}

const LIST_PS = `
$r = '${winRoot}'
[Console]::OutputEncoding = New-Object Text.UTF8Encoding $false
foreach ($d in $r, "$r\\out", "$r\\tmp") { [void][IO.Directory]::CreateDirectory($d) }
$h = [Security.Cryptography.SHA256]::Create()
Get-ChildItem -LiteralPath $r -Recurse -File -Force | Where-Object { -not $_.FullName.StartsWith("$r\\tmp\\") } | ForEach-Object {
  $f = [IO.File]::OpenRead($_.FullName); try { $x = [BitConverter]::ToString($h.ComputeHash($f)).Replace('-', '').ToLower() } finally { $f.Close() }
  $x + ' ' + $_.FullName.Substring($r.Length + 1).Replace('\\', '/')
}
`;
const listThere = async (what) => new Map(((await powershell(what, LIST_PS)) ?? '').split(/\r?\n/).filter((l) => /^[0-9a-f]{64} /.test(l)).map((l) => [l.slice(65), l.slice(0, 64)]));

async function setup() {
  if (!words[1]) throw new Error('setup <list.json>');
  const files = await wanted(JSON.parse(readFileSync(words[1], 'utf8')));
  const hashes = new Map([...files].map(([to, from]) => [to, createHash('sha256').update(readFileSync(from)).digest('hex')]));
  const missing = (have) => [...files.keys()].filter((f) => have.get(f) !== hashes.get(f));
  const send = missing(await listThere('makes ' + ROOT + ' (with out and tmp) and reads which files it has'));
  const size = (list) => Math.round(list.reduce((n, f) => n + statSync(files.get(f)).size, 0) / MB) + ' MB';
  console.log(`the laptop needs ${files.size} files (${size([...files.keys()])}); ${send.length} to send (${size(send)})`);
  for (const [name, re] of [['Node', /^node\.exe$/], ['Playwright', /^playwright\//], ['bench', /^maps\/trainworld\//], ['saves', /^saves\//], ['builds', /\/dist\/[^/]+\/(?!packs\/)/], ['data', /\/dist\/[^/]+\/packs\//]]) {
    const some = send.filter((f) => re.test(f));
    console.log('  ' + name + ': ' + some.length + ' files, ' + size(some));
  }
  if (!send.length) return;
  // one scp of a folder laid out like ROOT; its local names are relative, since scp reads "C:" as a computer's name
  const stage = join(RESULTS, 'stage-' + process.pid);
  try {
    if (!DRY) for (const f of send) {
      mkdirSync(dirname(join(stage, f)), { recursive: true });
      try { linkSync(files.get(f), join(stage, f)); } catch { copyFileSync(files.get(f), join(stage, f)); }
    }
    await job('sends them', 'scp.exe', ['-r', '-q', ...SSH_OPTIONS, ...new Set(send.map((f) => f.split('/')[0])), HOST + ':' + ROOT + '/'], { cwd: stage });
  } finally { rmSync(stage, { recursive: true, force: true }); }
  const left = missing(await listThere('reads the files there again'));
  if (DRY) return;
  if (left.length) throw new Error(left.length + ' files did not arrive as they are here: ' + left.slice(0, 5).join(', '));
  console.log('all ' + files.size + ' files are there');
}

// ---------------------------------------------------------------------------------------------- one opening

async function open() {
  const [, spec, out] = words;
  if (!spec || !out) throw new Error('open <spec> <out.json>');
  const s = JSON.parse(Buffer.from(spec, 'base64url'));
  const there = { ...s, dist: s.dist && join(THERE.maps, DISTS, s.key), save: { ...s.save, file: ROOT + '/saves/' + basename(s.save.file) } };
  await nodeThere(s.label, 'open-here', Buffer.from(JSON.stringify(there)).toString('base64url'));
  const dir = join(RESULTS, 'back-' + process.pid);   // scp's local names are relative: it reads "C:" as a computer's name
  if (!DRY) mkdirSync(dir, { recursive: true });
  try {
    await job('brings the result back', 'scp.exe', ['-q', ...SSH_OPTIONS, HOST + ':' + THERE.out + '/opening.json', '.'], { cwd: dir });
    if (!DRY) copyFileSync(join(dir, 'opening.json'), out);
  } finally { rmSync(dir, { recursive: true, force: true }); }
}

// ---------------------------------------------------------------------------------------------- clean

async function clean() {
  // a link's target is outside the folder, and Remove-Item in Windows PowerShell can follow one
  const list = await powershell('lists what is in ' + ROOT, `
$r = '${winRoot}'
if (-not (Test-Path -LiteralPath $r)) { 'EMPTY'; exit }
$busy = @(Get-CimInstance Win32_Process | Where-Object { ($_.ExecutablePath -and $_.ExecutablePath.StartsWith("$r\\")) -or ($_.Name -eq 'chrome.exe' -and $_.CommandLine -and $_.CommandLine.Contains("$r\\")) })
if ($busy.Count) { 'BUSY ' + (($busy | ForEach-Object { $_.Name + ' ' + $_.ProcessId }) -join ', '); exit }
$all = @(Get-ChildItem -LiteralPath $r -Recurse -Force)
$links = @($all | Where-Object { $_.Attributes -band [IO.FileAttributes]::ReparsePoint })
if ($links.Count) { 'LINKS ' + ($links.FullName -join ', '); exit }
if (-not $all.Count) { 'EMPTY'; exit }
foreach ($e in Get-ChildItem -LiteralPath $r -Force) { $m = @(Get-ChildItem -LiteralPath $e.FullName -Recurse -File -Force | Measure-Object Length -Sum); '{0}: {1} files, {2:n0} MB' -f $e.FullName, $m[0].Count, ($m[0].Sum / 1MB) }
`);
  if (!DRY) {
    console.log(list.trim().split(/\r?\n/).map((l) => '  ' + l).join('\n'));
    if (/^(BUSY|LINKS) /m.test(list)) throw new Error('nothing removed: a run is still going there, or the folder holds a link');
    if (/^EMPTY/m.test(list)) return;
  }
  await powershell('removes them, keeping the folder', `Get-ChildItem -LiteralPath '${winRoot}' -Force | Remove-Item -Recurse -Force`);
  if (!DRY) console.log('removed');
}

// ---------------------------------------------------------------------------------------------- on the laptop

async function onLaptop() {
  if (resolve(TREE).toLowerCase() !== resolve(THERE.maps).toLowerCase()) throw new Error(words[0] + ' runs on the laptop, from ' + THERE.maps);
  Object.assign(process.env, { TEMP: resolve(THERE.tmp), TMP: resolve(THERE.tmp), PLAYWRIGHT_MODULE: 'file:///' + THERE.playwright + '/playwright/index.mjs' });
  await endTogether();
}

/** [{ speed, mask }] of each physical core; a higher speed is a faster kind of core (Windows' EfficiencyClass) */
function physicalCores() {
  const script = `
Add-Type -TypeDefinition @'
using System; using System.Runtime.InteropServices;
public static class Topology {
  [DllImport("kernel32.dll", SetLastError = true)] static extern bool GetLogicalProcessorInformationEx(int relation, IntPtr buffer, ref int length);
  public static string Read() {
    int n = 0; GetLogicalProcessorInformationEx(0, IntPtr.Zero, ref n);
    IntPtr p = Marshal.AllocHGlobal(n);
    if (!GetLogicalProcessorInformationEx(0, p, ref n)) throw new Exception("error " + Marshal.GetLastWin32Error());
    string s = "";
    for (int at = 0; at < n; at += Marshal.ReadInt32(p, at + 4)) s += Marshal.ReadByte(p, at + 9) + ":" + Marshal.ReadInt64(p, at + 32) + " ";
    return s;
  }
}
'@
[Topology]::Read()`;
  const r = spawnSync('powershell.exe', encoded(script), { encoding: 'utf8', windowsHide: true });
  const cores = [...(r.stdout ?? '').matchAll(/(\d+):(\d+)/g)].map((m) => ({ speed: Number(m[1]), mask: Number(m[2]) }));
  if (!cores.length) throw new Error('could not read which processors are fast, nothing timed: ' + (r.stderr ?? '').slice(0, 500));
  return cores;
}
const hex = (n) => '0x' + n.toString(16).toUpperCase();
/** One logical processor from each of `n` fast cores, leaving the first core alone, where Windows does most of its own work */
function fastMask(cores, n = 4) {
  const top = Math.max(...cores.map((c) => c.speed));
  const fast = cores.filter((c) => c.speed === top).sort((a, b) => a.mask - b.mask).slice(1, 1 + n);
  if (fast.length < n) throw new Error('fewer than ' + (n + 1) + ' fast cores: nothing timed');
  return fast.reduce((m, c) => m + (c.mask & -c.mask), 0);
}

async function gpuHere() {
  await onLaptop();
  process.env.TW_NOPIN = '1';
  const { launchChrome, GL } = await import('../../checks/lib.mjs');
  const chrome = await launchChrome({ prefix: 'tw-gpu-', args: GL });
  try {
    const page = await chrome.ctx.newPage();
    // over ssh Chrome's graphics process fails once at the start, and a page that asked for WebGL before it is back stays refused
    await page.waitForTimeout(3000);
    const { name, why } = await page.evaluate(() => {
      const canvas = document.createElement('canvas');
      let why = 'no reason given';
      canvas.addEventListener('webglcontextcreationerror', (e) => { why = e.statusMessage || why; });
      const gl = canvas.getContext('webgl2');
      return { why, name: gl ? gl.getParameter(gl.getExtension('WEBGL_debug_renderer_info')?.UNMASKED_RENDERER_WEBGL ?? gl.RENDERER) : null };
    });
    const software = /swiftshader|basic render|llvmpipe|warp/i.test(name ?? '');
    console.log('graphics: ' + (name ?? 'no WebGL: ' + why));
    console.log(!name ? 'NO ANSWER: this does not say what a timing run draws with'
      : (software ? 'SOFTWARE drawing of the map' : 'HARDWARE drawing of the map; the page is put together in software over ssh') + '. Compare two builds on the laptop, not its seconds with this PC\'s');
  } finally { await chrome.close(); }
  const cores = physicalCores();
  console.log('physical cores (speed class, processors): ' + cores.map((c) => c.speed + ' ' + hex(c.mask)).join(', '));
  console.log('an opening pins Chrome to ' + hex(fastMask(cores)));
}

async function openHere() {
  await onLaptop();
  const out = join(THERE.out, 'opening.json');
  rmSync(out, { force: true });
  // TW_CORE_HOLD as bench_hold.ps1 sets it: without it lib.mjs would run Chrome at below-normal priority
  const p = spawn(process.execPath, [join(TREE, 'trainworld', 'tools', 'perf_bench.mjs'), 'open', words[1], out, '--no-core-ledger'],
    { windowsHide: true, stdio: ['ignore', 'inherit', 'inherit'], env: { ...process.env, TW_CORE_MASK: hex(fastMask(physicalCores())), TW_CORE_HOLD: '4' } });
  const code = await new Promise((ok, fail) => { p.on('error', fail); p.on('close', ok); });
  if (code !== 0) throw new Error('perf_bench open ended with ' + code);
}

const COMMANDS = { check: async () => { if (!await check()) process.exitCode = 1; }, setup, gpu: () => nodeThere('starts Chrome there as the bench does and reads its graphics', 'gpu-here'), open, clean, 'gpu-here': gpuHere, 'open-here': openHere };
const command = COMMANDS[words[0]];
if (!command) {
  console.log(readFileSync(fileURLToPath(import.meta.url), 'utf8').split('\nimport ')[0]);
  process.exitCode = 1;
} else {
  try { await command(); } catch (e) { console.error(String(e.message ?? e)); process.exitCode = 1; }
}
