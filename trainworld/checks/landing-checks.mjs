// Landing checks and the corresponding worker commands for a tree.
// node trainworld/checks/landing-checks.mjs <tree dir> [--task T-1,T-2]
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

export function landingChecks({ dir, files, base = 'master', head, tasks = [], deletes = gateDeletes(dir, tasks) }) {
  const present = fs.existsSync(dir);
  files ??= present ? treeFiles(dir) : [];
  const sim = simFile(files);
  const app = files.find(f => f.startsWith('trainworld/app/'));
  const python = files.filter(f => /^trainworld\/(pipeline|tools)\/.*\.py$/.test(f));
  const lint = python.filter(f => fs.existsSync(path.join(dir, f)));
  const pipeline = python.find(f => f.startsWith('trainworld/pipeline/'));
  const held = sim && saveLoadReason(dir, head ? base : git(dir, 'merge-base', base, 'HEAD'), head);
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
  return [
    row('gates', 'preparing to report', present && 'every landing',
      [`node ${gates.join(' ')}`], process.execPath, base === 'master' ? gates : [...gates, '--into', base]),
    row('rust tests', 'sim/ changed', sim, [`${py} ${rust.join(' ')}`], pythonExe(), [...rust, '--force']),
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
