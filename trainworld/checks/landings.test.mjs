// node --test trainworld/checks/landings.test.mjs
import assert from 'node:assert/strict';
import test from 'node:test';
import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { workerRefusal } from './agent-tree.mjs';
import { appendLedger, dayLine, readLedger } from './landings.mjs';

test('all trees prepare before the first lock, and a conflict stops the whole round', async (t) => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'landing-round-'));
  const previous = process.env.TW_TEST_ROOT;
  t.after(() => {
    if (previous === undefined) delete process.env.TW_TEST_ROOT;
    else process.env.TW_TEST_ROOT = previous;
    fs.rmSync(root, { recursive: true, force: true });
  });
  const init = spawnSync('git', ['init', '-q'], { cwd: root, windowsHide: true, encoding: 'utf8' });
  assert.equal(init.status, 0, init.stderr);
  process.env.TW_TEST_ROOT = root;
  const { runLandingRound } = await import('./agent-tree.mjs?landing-round');
  const lock = path.join(root, 'trainworld/data/work/landing.lock');
  const names = ['app', 'sim1', 'sim2'];
  const round = (dry, conflict) => {
    const events = [];
    runLandingRound(names, {
      names, dry,
      prepare(name) {
        assert.equal(fs.existsSync(lock), false);
        events.push('prepare ' + name);
        if (name === conflict) return { stop: true };
      },
      onTree(name, { acquireLanding }) {
        acquireLanding(false, name);
        assert.equal(JSON.parse(fs.readFileSync(lock, 'utf8')).pid, process.pid);
        events.push('land ' + name);
      },
    });
    assert.equal(fs.existsSync(lock), false);
    return events;
  };
  const prepared = names.map((n) => 'prepare ' + n);
  assert.deepEqual(round(false), [...prepared, ...names.map((n) => 'land ' + n)]);
  assert.deepEqual(round(false, 'sim1'), prepared.slice(0, 2));
  assert.deepEqual(round(true), prepared);
});

test('dayLine sums only the given day, by kind, gross and net', () => {
  const rows = [
    { t: '2026-12-05T09:00:00Z', change: 'fix', lines: { added: 40, removed: 10 } },
    { t: '2026-12-05T11:00:00Z', change: 'delete', lines: { added: 2, removed: 300 } },
    { t: '2026-12-05T12:00:00Z', change: 'fix', lines: { added: 5, removed: 0 } },
    { t: '2026-12-04T23:59:00Z', change: 'feature', lines: { added: 900, removed: 0 } },
  ];
  assert.equal(dayLine(rows, '2026-12-05'), 'landings 2026-12-05 UTC: 3 (2 fix, 1 delete); lines +47/-310 (net -263)');
  assert.equal(dayLine([], '2026-12-05'), 'landings 2026-12-05 UTC: 0 (none); lines +0/-0 (net 0)');
});

test('agent-tree.mjs finish refuses, before anything changes, an unknown --change', () => {
  const script = fileURLToPath(new URL('./agent-tree.mjs', import.meta.url));
  const r = spawnSync(process.execPath, [script, 'finish', 'no-such-tree-t5502', 'a sentence', '--no-task', '--change', 'move'],
    { encoding: 'utf8', windowsHide: true, env: { ...process.env, TW_WORKER_RUN: '' } });   // the orchestrator's run
  assert.equal(r.status, 2, r.stderr);
  assert.match(r.stderr, /--change takes fix\|feature\|delete\|refactor\|docs\|tooling/);
});

test('in a worker run agent-tree.mjs runs only rebase or continue on the own tree', () => {
  const env = { TW_WORKER_RUN: 'run-a', TW_WORKER_TREE: 'C:/m/.tw-trees/mine' };
  for (const sub of ['rebase', 'continue']) assert.equal(workerRefusal(env, sub, 'mine', []), null);
  for (const [cmd, name, rest] of [['finish', 'mine', []], ['remove', 'other', []], ['new', 'x', []], ['rebase', 'other', []],
    ['rebase', 'mine', ['--force']], ['park', undefined, []]]) assert.ok(workerRefusal(env, cmd, name, rest), cmd);
  assert.ok(workerRefusal({ TW_WORKER_RUN: 'run-a' }, 'rebase', '', []));
  assert.equal(workerRefusal({}, 'finish', 'mine', []), null);
  const script = fileURLToPath(new URL('./agent-tree.mjs', import.meta.url));
  const r = spawnSync(process.execPath, [script, 'remove', 'other'], { encoding: 'utf8', windowsHide: true, env: { ...process.env, ...env } });
  assert.equal(r.status, 2, r.stderr);
  assert.match(r.stderr, /a worker runs only rebase or continue/);
});

test('the ledger appends rows and skips a torn line', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'landings-'));
  const file = path.join(dir, 'landings.jsonl');
  try {
    assert.deepEqual(readLedger(file), []);
    appendLedger(file, { t: '2026-12-05T01:00:00Z', change: 'docs' });
    fs.appendFileSync(file, '{"t": "torn\n');
    appendLedger(file, { t: '2026-12-05T02:00:00Z', change: 'tooling' });
    assert.deepEqual(readLedger(file).map((r) => r.change), ['docs', 'tooling']);
  } finally { fs.rmSync(dir, { recursive: true, force: true }); }
});
