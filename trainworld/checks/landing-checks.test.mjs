// Worker and landing checks on changes to sim, save loading and Python tools.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { landingChecks } from './landing-checks.mjs';
import { git } from './lib/tree-files.mjs';

const dir = fileURLToPath(new URL('../..', import.meta.url));
test('only grouped preparation substitutes compile for the full suite', () => {
  const options = { dir, files: ['trainworld/sim/lib.rs', 'trainworld/app/main.ts'], base: 'HEAD', deletes: 'own.md' };
  const rows = landingChecks({ ...options, compile: true });
  assert.deepEqual(rows.map(r => r.label), ['gates', 'rust compile']);
  assert.deepEqual(rows[0].args.slice(1), ['--deletes', 'own.md', '--into', 'HEAD']);
  assert.deepEqual(rows[1].args, [path.join(dir, 'trainworld/tools/agent_cargo.py'), 'check']);
  assert.deepEqual(rows[1].worker, []);
  assert.equal(landingChecks(options).some(row => row.label === 'rust compile'), false);
});

test('a landing that tests afterwards swaps only the Rust tests for the compile check', () => {
  const options = { dir, files: ['trainworld/sim/lib.rs', 'trainworld/app/main.ts', 'trainworld/pipeline/freeze.py'], base: 'HEAD' };
  const labels = rows => rows.map(r => r.label + (r.why ? '' : ' (off)'));
  const before = labels(landingChecks(options));
  assert.equal(before[1], 'rust tests');
  assert.deepEqual(labels(landingChecks({ ...options, deferRust: true })), before.with(1, 'rust compile'));
});

function at(head) {
  const base = head + '^';
  const files = git(dir, 'diff', '--name-only', base, head).split('\n');
  const rows = landingChecks({ dir, base, head, files });
  const gates = rows[0];
  assert.equal(gates.label, 'gates');
  assert.ok(gates.why);
  assert.equal(gates.cwd, dir);
  assert.deepEqual(gates.args, ['trainworld/checks/gates.mjs', '--into', base]);
  return Object.fromEntries(rows.map(row => [row.label, row]));
}

test('save-level changes require the full suite and landing saves', () => {
  const rows = at('a4458a453');
  const rust = rows['rust tests'];
  assert.ok(rust.why);
  assert.match(rust.worker[0], /test --full$/);
  assert.deepEqual(rust.args.slice(-2), ['--full', '--force']);
  assert.match(rows['held saves'].why, /save-levels/);
  assert.match(rows['held saves'].worker[1], /held-saves.mjs --landing$/);
});

test('sim and app without a load change build WASM before typechecking', () => {
  const rows = at('575a7abd6');
  assert.ok(rows['rust tests'].why);
  assert.ok(rows.typecheck.why);
  assert.match(rows.typecheck.worker[0], /wasm$/);
  assert.equal(rows['held saves'].why, '');
});

test('a change to where account games are claimed and uploaded runs the short account check', () => {
  const why = file => landingChecks({ dir, files: ['trainworld/app/src/' + file], base: 'HEAD' })
    .find(row => row.label === 'account games').why;
  for (const file of ['main.ts', 'ui/StartMenu.tsx', 'game/accountGames.ts', 'workers/clockClient.ts', 'workers/slots.ts', 'workers/cloud.ts']) {
    assert.ok(why(file), file);
  }
  assert.equal(why('ui/SavesPanel.tsx'), '');
});

test('tools changes lint only the relevant paths', () => {
  const rows = at('cceb9cf54');
  assert.ok(rows.ruff.why);
  assert.match(rows.ruff.worker[0], /trainworld\/tools\/brief.py/);
  assert.doesNotMatch(rows.ruff.worker[0], /board/);
  assert.equal(rows['rust tests'].why, '');
  assert.equal(rows['pipeline tests'].why, '');
});

test('master uses the tree gates with the first applicable Deletes note', t => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'landing-'));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  const notes = path.join(dir, 'trainworld/notes');
  fs.mkdirSync(notes, { recursive: true });
  const gates = () => landingChecks({ dir, files: [], tasks: ['T-1', 'T-2'] })[0];
  fs.writeFileSync(path.join(notes, 'T-1.md'), '# Task');
  fs.writeFileSync(path.join(notes, 'T-2.md'), '# Task');
  assert.deepEqual(gates().args, ['trainworld/checks/gates.mjs']);
  fs.writeFileSync(path.join(notes, 'T-2.md'), '## Deletes\nsymbols: foo');
  assert.deepEqual(gates().args, ['trainworld/checks/gates.mjs', '--deletes', 'trainworld/notes/T-2.md']);
  assert.equal(gates().worker[0], 'node ' + gates().args.join(' '));
});
