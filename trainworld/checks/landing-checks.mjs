// Landing checks and the corresponding worker commands for a tree.
// node trainworld/checks/landing-checks.mjs <tree dir> [--task T-1,T-2]
import { execFileSync, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { pythonExe } from './cores.mjs';
import { deletionSource, parseDeletes } from './deletes.mjs';
import { checksTrackRules, TRACK_RULES } from './track-rules.mjs';
import { saveLoadReason } from './held-saves.mjs';
import { git } from './lib/tree-files.mjs';
import { treeFiles } from './overlap.mjs';
import { maps } from './twpaths.mjs';

const simFile = f => f.startsWith('trainworld/sim/');
export const touchesSim = files => files.some(simFile);

export function gateDeletes(dir, tasks) {
  for (const task of tasks) {
    const rel = `trainworld/notes/${task}.md`;
    const notes = [dir, maps()].map(root => path.join(root, rel)).find(f => fs.existsSync(f));
    if (notes && parseDeletes(fs.readFileSync(notes, 'utf8'))) return fs.existsSync(dir) ? notes : rel;
  }
}

const py = 'venv/Scripts/python.exe';
const cargo = 'trainworld/tools/agent_cargo.py';
const wasm = `${py} ${cargo} wasm`;
const checkInputs = new Set([
  cargo, 'trainworld/tools/twpaths.py', 'trainworld/tools/progress.py', 'trainworld/tools/win_pin.py',
  'trainworld/pipeline/readsave.py', 'trainworld/docs/demand-rules.md',
]);
const appFile = f => f.startsWith('trainworld/app/');
const pipelineFile = f => f.startsWith('trainworld/pipeline/');
// Where a game is claimed for the account and uploaded: the page's start, the menu and the clock worker's side.
const accountFile = f =>
  /^trainworld\/app\/src\/(main\.ts|ui\/StartMenu\.tsx|game\/account[^/]*\.ts|workers\/(clockClient|slots|cloud[^/]*)\.ts)$/.test(f);

export function worldTables(dir) {
  const r = spawnSync(pythonExe(), ['trainworld/tools/rebuildq.py', 'tables'], {
    cwd: dir, encoding: 'utf8', windowsHide: true, timeout: 30e3,
  });
  return new Set(r.status === 0 ? r.stdout.split(/\r?\n/).filter(Boolean).map(p => 'trainworld/' + p) : []);
}

// Publication compares the whole sim tree. Rust's pass stamp covers that same tree,
// while typecheck and pipeline tests read world tables without a stamp.
export function restarts(paths, own, tables, deletes = false) {
  const app = own.some(appFile), pipeline = own.some(pipelineFile);
  const tooling = pipeline || own.some(f => /^trainworld\/(tools|board)\//.test(f));
  return paths.find(file => {
    if (own.includes(file) || (deletes && deletionSource(file))) return true;
    if (file === TRACK_RULES) return checksTrackRules(own);
    if (simFile(file) || checkInputs.has(file)) return true;
    if (file.endsWith('.md') || /^trainworld\/(notes|docs|wiki|changelog)\//.test(file)) return false;
    if (!file.startsWith('trainworld/')) return !file.includes('/');
    if (tables.has(file)) return pipeline || (app && appFile(file));
    if (/^trainworld\/(tools|board|research)\//.test(file) || (pipelineFile(file) && /\.(py|ps1)$/.test(file))) return tooling;
    return true;
  });
}

// Ruff judges only what the tree changed: the .py files it touched, and only the diagnostics those files did not already
// have at the merge base (so an old tree is not stopped by errors master fixed since).
export function ruffOwn(dir, tw, ruff, into) {
  const root = path.join(dir, 'trainworld');
  const base = git(dir, 'merge-base', 'HEAD', into);
  const rels = tw.map(f => f.slice('trainworld/'.length));
  if (!rels.length) return { ok: true, out: '' };
  const env = { ...process.env, PYTHONDONTWRITEBYTECODE: '1' };
  const json = (r) => { try { return JSON.parse(r.stdout || '[]'); } catch { return null; } };
  const r = spawnSync(ruff, ['check', '--output-format', 'json', '--no-cache', ...rels], { cwd: root, encoding: 'utf8', maxBuffer: 1 << 28, windowsHide: true, env });
  if (r.error) return { ok: false, out: String(r.error.message) };
  if (r.status === 0) return { ok: true, out: '' };
  const now = json(r);
  if (!now) return { ok: false, out: `${r.stdout ?? ''}${r.stderr ?? ''}`.trim().split('\n').slice(-40).join('\n') };
  const key = (d) => `${path.relative(root, d.filename).replace(/\\/g, '/')}|${d.code}`;
  const had = new Map();
  for (const rel of new Set(now.map((d) => key(d).split('|')[0]))) {
    let text = null;
    try { text = execFileSync('git', ['-C', dir, 'show', `${base}:trainworld/${rel}`], { encoding: 'utf8', windowsHide: true, maxBuffer: 1 << 28, stdio: ['ignore', 'pipe', 'ignore'] }); } catch { /* new file: nothing was there */ }
    if (text === null) continue;
    const b = spawnSync(ruff, ['check', '--output-format', 'json', '--no-cache', '--stdin-filename', rel, '-'], { cwd: root, input: text, encoding: 'utf8', maxBuffer: 1 << 28, windowsHide: true, env });
    for (const d of json(b) ?? []) { const k = `${rel}|${d.code}`; had.set(k, (had.get(k) ?? 0) + 1); }
  }
  // per file and rule, the first N diagnostics are the old ones; any beyond that the tree added
  const seen = new Map();
  const added = now.filter((d) => { const k = key(d); const n = (seen.get(k) ?? 0) + 1; seen.set(k, n); return n > (had.get(k) ?? 0); });
  if (!added.length) return { ok: true, out: '' };
  return { ok: false, out: added.slice(0, 40).map((d) => `${key(d).split('|')[0]}:${d.location?.row}:${d.location?.column}: ${d.code} ${d.message}`).join('\n') };
}
// compile: only the gates and the compile check. deferRust: every check, with the compile check in place of the Rust tests.
export function landingChecks({ dir, files, compile = false, deferRust = false, base = 'master', head, tasks = [], deletes = gateDeletes(dir, tasks) }) {
  const present = fs.existsSync(dir);
  files ??= present ? treeFiles(dir) : [];
  const sim = files.find(simFile);
  const app = files.find(appFile);
  const python = files.filter(f => /^trainworld\/(pipeline|tools)\/.*\.py$/.test(f));
  const lint = python.filter(f => fs.existsSync(path.join(dir, f)));
  const pipeline = python.find(pipelineFile);
  const held = !compile && sim && saveLoadReason(dir, head ? base : git(dir, 'merge-base', base, 'HEAD'), head);
  const gates = ['trainworld/checks/gates.mjs'];
  if (deletes) {
    const rel = path.relative(dir, path.resolve(dir, deletes)).replaceAll('\\', '/');
    gates.push('--deletes', rel.startsWith('../') ? deletes.replaceAll('\\', '/') : rel);
  }
  const rust = [cargo, 'test', '--full'];
  const tests = ['-m', 'unittest', 'discover', '-s', 'trainworld/pipeline', '-p', 'test_*.py'];
  const saves = ['trainworld/checks/held-saves.mjs', '--landing'];
  const account = ['trainworld/checks/t988-cloud.mjs', '--short'];
  const appDir = path.join(dir, 'trainworld/app');
  const vite = 'trainworld/checks/vite-config.mjs';
  const row = (label, when, why, worker, cmd, args, cwd = dir) =>
    ({ label, when, why: why || '', worker, cmd, args, cwd });
  const gate = row('gates', 'preparing to report', present && 'every landing',
    [`node ${gates.join(' ')}`], process.execPath, base === 'master' ? gates : [...gates, '--into', base]);
  const script = path.join(dir, cargo);
  const compiles = row('rust compile', '', sim, [], pythonExe(), [script, 'check']);
  if (compile) return [gate, compiles];
  return [
    gate,
    deferRust ? compiles
      : row('rust tests', 'sim/ changed', sim, [`${py} ${rust.join(' ')}`], pythonExe(), [script, ...rust.slice(1), '--force']),
    row('Vite config', 'app/ changed', app, [`node ${vite}`], process.execPath, [vite]),
    row('typecheck', 'app/ changed (build WASM first if sim/ also changed)', app,
      [...(sim ? [wasm] : []), 'npm run check --prefix trainworld/app'],
      process.execPath, [path.join(appDir, 'node_modules/typescript/bin/tsc'), '--noEmit'], appDir),
    row('ruff', 'Python files under pipeline/ or tools/ changed', lint[0],
      [`${py} -m ruff check ${lint.length ? lint.join(' ') : 'trainworld/pipeline trainworld/tools'}`],
      path.join(maps(), 'venv/Scripts/ruff.exe'), lint),
    row('pipeline tests', 'Python files under pipeline/ changed', pipeline, [`${py} ${tests.join(' ')}`], pythonExe(), tests),
    row('held saves', 'save loading changed', held, [wasm, `node ${saves.join(' ')}`], process.execPath, saves),
    row('account games', 'main.ts, StartMenu.tsx, game/account* or workers/clockClient, slots or cloud* changed (needs Go and shonei-server)',
      files.find(accountFile), [`node ${account.join(' ')}`], process.execPath, account),
  ];
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const [tree, flag, ids, ...rest] = process.argv.slice(2);
  if (!tree || (flag !== undefined && (flag !== '--task' || !ids)) || rest.length) {
    console.error('usage: landing-checks.mjs <tree dir> [--task T-1,T-2]');
    process.exit(2);
  }
  const dir = path.resolve(tree);
  const rows = landingChecks({ dir, tasks: ids?.split(',') });
  console.log(JSON.stringify(rows, ['label', 'when', 'why', 'worker']));
}
