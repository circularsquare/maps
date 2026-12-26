// node --test trainworld/checks/park.test.mjs
import assert from 'node:assert/strict';
import test from 'node:test';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { parkVerdict, targetUse } from './agent-tree.mjs';
import { git } from './lib/tree-files.mjs';
import { closedTrees, markFinishing, parkTrees } from './park.mjs';

const H = 3600e3;
const now = Date.parse('2026-12-07T12:00:00Z');
const old = { bytes: 5e9, newest: now - 2 * H, recent: false };

test('parkVerdict parks only an old target with no live agent and no landing', () => {
  assert.equal(parkVerdict('a', old, new Set(), null, now), null);
  assert.equal(parkVerdict('a', old, new Set(['a']), null, now), 'a worker runs in it');
  assert.equal(parkVerdict('A', old, new Set(['a']), null, now), 'a worker runs in it');
  assert.match(parkVerdict('a', { ...old, newest: now - H / 2 }, new Set(), null, now), /written in the last 1 h/);
  assert.match(parkVerdict('a', { ...old, recent: true }, new Set(), null, now), /written/);
  assert.match(parkVerdict('a', old, new Set(), { pid: 1 }, now), /landing\.lock/);
  assert.equal(parkVerdict('_seed', old, new Set(), null, now), 'seed');
  assert.equal(parkVerdict('seed-copies', old, new Set(), null, now), 'seed');
});

test('only the last launch can close a tree, and only with archived tasks', (t) => {
  const trees = fs.mkdtempSync(path.join(os.tmpdir(), 'park-'));
  t.after(() => fs.rmSync(trees, { recursive: true, force: true }));
  const file = path.join(trees, 'launches.jsonl');
  const rows = [];
  for (const tree of ['_seed', 'seed-copies', 'busy', 'open', 'empty', 'closed', 'dirty', 'broken', 'unknown']) {
    fs.mkdirSync(path.join(trees, tree));
    fs.writeFileSync(path.join(trees, tree, '.git'), '');
    if (tree !== 'unknown') rows.push({ tree, tasks: ['T-1'] });
  }
  rows.push({ tree: 'open', tasks: ['T-1', 'T-2'] }, { tree: 'empty', tasks: [] });
  fs.writeFileSync(file, rows.map(row => JSON.stringify(row)).join('\n'));
  const closed = closedTrees(file, id => id === 'T-1');
  const lines = [], removed = [];
  t.mock.method(console, 'log', line => lines.push(line));
  const remove = (name, dry) => {
    if (name === 'broken') throw new Error('held');
    if (name === 'dirty') return '1 changed files not on master; land them';
    if (!dry) removed.push(name);
    return null;
  };
  const options = { trees, closed, remove, live: new Map([['busy', 'worker']]), fail: assert.fail, lock: () => null };
  parkTrees({ ...options, lock: () => ({ pid: 1 }) });
  parkTrees({ ...options, dry: true });
  assert.deepEqual(removed, []);
  assert.ok(lines.includes('would remove closed: task closed, nothing unlanded'));
  parkTrees(options);
  assert.deepEqual(removed, ['closed']);
  assert.ok(lines.includes('keep dirty: task closed but 1 changed files not on master'));
  assert.ok(lines.includes('could not remove broken: held'));
});

test('parking removes only the idle target and leaves both open trees', (t) => {
  const trees = fs.mkdtempSync(path.join(os.tmpdir(), 'park-'));
  t.after(() => fs.rmSync(trees, { recursive: true, force: true }));
  function target(name, age) {
    const dir = path.join(trees, name, 'trainworld/sim/target');
    fs.mkdirSync(dir, { recursive: true });
    fs.writeFileSync(path.join(trees, name, '.git'), '');
    const stamp = new Date(Date.now() - age);
    fs.utimesSync(dir, stamp, stamp);
    return dir;
  }
  const idle = target('idle', 2 * H), warm = target('warm', H / 2);
  parkTrees({ trees, closed: () => false, live: new Map(), lock: () => null, remove: assert.fail });
  assert.ok(!fs.existsSync(idle) && fs.existsSync(warm));
  assert.deepEqual(fs.readdirSync(trees).sort(), ['idle', 'warm']);
});

function landingTree(t) {
  const trees = fs.mkdtempSync(path.join(os.tmpdir(), 'park-'));
  t.after(() => fs.rmSync(trees, { recursive: true, force: true }));
  const main = path.join(trees, 'main'), dir = path.join(trees, 'closed');
  fs.mkdirSync(main);
  git(main, 'init', '-q');
  git(main, '-c', 'user.name=t', '-c', 'user.email=t@example.org', 'commit', '-q', '--allow-empty', '-m', 'one');
  git(main, 'worktree', 'add', '-q', '--detach', dir);
  return { trees, dir };
}

test('an old target stays when a landing comes to owe a full run during the parking pass', t => {
  const { trees, dir } = landingTree(t);
  const target = path.join(dir, 'trainworld/sim/target');
  fs.mkdirSync(target, { recursive: true });
  fs.utimesSync(target, 1e9, 1e9);
  parkTrees({ trees, live: new Map(), lock: () => null, remove: assert.fail,
    closed() { markFinishing(dir); return false; } });
  assert.ok(fs.existsSync(target));
});

test('a closed tree stays while its finish is alive, and goes once it has died', (t) => {
  const { trees, dir } = landingTree(t), removed = [];
  const park = () => parkTrees({ trees, closed: () => true, live: new Map(), lock: () => null, remove: name => { removed.push(name); return null; } });
  markFinishing(dir);
  park();
  assert.deepEqual(removed, []);
  const mark = path.join(git(dir, 'rev-parse', '--absolute-git-dir'), 'tw-finish');
  fs.utimesSync(mark, 1e9, 1e9);   // written long before this process started: another owner's
  park();
  assert.deepEqual(removed, ['closed']);
});

test('targetUse sees a new file deep in the folder, not only the folder itself', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'park-'));
  try {
    const deep = path.join(dir, 'agent', 'deps');
    fs.mkdirSync(deep, { recursive: true });
    const file = path.join(deep, 'x.rlib');
    fs.writeFileSync(file, 'x'.repeat(100));
    const long = new Date(Date.now() - 10 * H);
    fs.utimesSync(file, long, long);
    for (const d of [deep, path.join(dir, 'agent'), dir]) fs.utimesSync(d, long, long);
    const u = targetUse(dir, Date.now() - H);
    assert.equal(u.bytes, 100);
    assert.equal(u.recent, false);
    fs.utimesSync(file, new Date(), new Date());
    assert.equal(targetUse(dir, Date.now() - H).recent, true);
  } finally { fs.rmSync(dir, { recursive: true, force: true }); }
});
