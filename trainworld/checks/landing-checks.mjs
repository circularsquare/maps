// Landing checks and the corresponding worker commands for a tree.
// node trainworld/checks/landing-checks.mjs <tree dir> [--task T-1,T-2]
import { execFileSync, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { pythonExe } from './cores.mjs';
import { parseDeletes } from './deletes.mjs';
import { saveLoadReason } from './held-saves.mjs';
import { git } from './lib/tree-files.mjs';
import { treeFiles } from './overlap.mjs';
import { maps } from './twpaths.mjs';

const simFile = files => files.find(f => f.startsWith('trainworld/sim/'));
export const touchesSim = files => Boolean(simFile(files));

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
export function landingChecks({ dir, files, compile = false, base = 'master', head, tasks = [], deletes = gateDeletes(dir, tasks) }) {
  const present = fs.existsSync(dir);
  files ??= present ? treeFiles(dir) : [];
  const sim = simFile(files);
  const app = files.find(f => f.startsWith('trainworld/app/'));
  const python = files.filter(f => /^trainworld\/(pipeline|tools)\/.*\.py$/.test(f));
  const lint = python.filter(f => fs.existsSync(path.join(dir, f)));
  const pipeline = python.find(f => f.startsWith('trainworld/pipeline/'));
  const held = !compile && sim && saveLoadReason(dir, head ? base : git(dir, 'merge-base', base, 'HEAD'), head);
  const gates = ['trainworld/checks/gates.mjs'];
  if (deletes) {
    const rel = path.relative(dir, path.resolve(dir, deletes)).replaceAll('\\', '/');
    gates.push('--deletes', rel.startsWith('../') ? deletes.replaceAll('\\', '/') : rel);
  }
  const rust = [cargo, 'test', '--full'];
  const tests = ['-m', 'unittest', 'discover', '-s', 'trainworld/pipeline', '-p', 'test_*.py'];
  const saves = ['trainworld/checks/held-saves.mjs', '--landing'];
  const appDir = path.join(dir, 'trainworld/app');
  const row = (label, when, why, worker, cmd, args, cwd = dir) =>
    ({ label, when, why: why || '', worker, cmd, args, cwd });
  const gate = row('gates', 'preparing to report', present && 'every landing',
    [`node ${gates.join(' ')}`], process.execPath, base === 'master' ? gates : [...gates, '--into', base]);
  const script = path.join(dir, cargo);
  if (compile) return [gate, row('rust compile', '', sim, [], pythonExe(), [script, 'check'])];
  return [
    gate,
    row('rust tests', 'sim/ changed', sim, [`${py} ${rust.join(' ')}`], pythonExe(), [script, ...rust.slice(1), '--force']),
    row('typecheck', 'app/ changed (build WASM first if sim/ also changed)', app,
      [...(sim ? [wasm] : []), 'npm run check --prefix trainworld/app'],
      process.execPath, [path.join(appDir, 'node_modules/typescript/bin/tsc'), '--noEmit'], appDir),
    row('ruff', 'Python files under pipeline/ or tools/ changed', lint[0],
      [`${py} -m ruff check ${lint.length ? lint.join(' ') : 'trainworld/pipeline trainworld/tools'}`],
      path.join(maps(), 'venv/Scripts/ruff.exe'), lint),
    row('pipeline tests', 'Python files under pipeline/ changed', pipeline, [`${py} ${tests.join(' ')}`], pythonExe(), tests),
    row('held saves', 'save loading changed', held, [wasm, `node ${saves.join(' ')}`], process.execPath, saves),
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
