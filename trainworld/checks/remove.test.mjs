// node --test trainworld/checks/remove.test.mjs
import assert from 'node:assert/strict';
import test from 'node:test';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { busyRefusal, copyGameJson, removeRefusal } from './agent-tree.mjs';
import { treeFiles } from './overlap.mjs';

const git = (cwd, ...a) => execFileSync('git', ['-C', cwd, '-c', 'user.name=t', '-c', 'user.email=t@t', ...a], { encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true });
// board/watch.py's question: which named trees hold work a landing would take
const work = (main, ...names) => JSON.parse(execFileSync('node', [path.join(import.meta.dirname, 'overlap.mjs'), 'work', ...names, '--maps', main], { encoding: 'utf8', windowsHide: true }));
const REG = 'trainworld/app/src/game/registry.json', ROWS = 'trainworld/app/src/game/market-rows.json', NOTE = 'trainworld/notes/T-1.md';

// A main tree with both game json files uncommitted, and a tree made from it by agent-tree.mjs new's own copy step.
function fake(t) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'remove-'));
  t.after(() => fs.rmSync(root, { recursive: true, force: true }));
  const main = path.join(root, 'maps'), tree = path.join(main, '.tw-trees', 'tree');
  const put = (dir, rel, text) => { fs.mkdirSync(path.dirname(path.join(dir, rel)), { recursive: true }); fs.writeFileSync(path.join(dir, rel), text); };
  fs.mkdirSync(main);
  git(main, 'init', '-q', '-b', 'master');
  put(main, REG, '{"a":1}\n');
  put(main, ROWS, '[]\n');
  put(main, NOTE, 'base\n');
  git(main, 'add', '.');
  git(main, 'commit', '-q', '-m', 'base');
  git(main, 'worktree', 'add', '-q', '-b', 'tw/tree', tree);
  put(main, REG, '{"a":2}\n');
  put(main, ROWS, '[1]\n');
  assert.deepEqual(copyGameJson(tree, main), [ROWS, REG]);
  const refusal = () => removeRefusal('tree', tree, main);
  return { main, tree, put, refusal };
}

test('a tree holding only copies identical to the main tree is removable and has nothing to land', (t) => {
  const { main, tree, refusal } = fake(t);
  assert.equal(refusal(), null);
  assert.deepEqual(treeFiles(tree), []);
  assert.deepEqual(work(main, 'tree', 'gone'), []);
});

test('busyRefusal refuses when a worker runs in the tree or the run folders cannot be read', () => {
  assert.equal(busyRefusal('tree', new Map()), null);
  assert.match(busyRefusal('Tree', new Map([['tree', 't1-20261211-100000 (gemini, pid 42)']])), /a worker runs in it \(t1-20261211-100000/);
  assert.match(busyRefusal('tree', null), /run folders could not be read/);
});

test('a copy edited in the tree, or one the main tree changed since, is refused', (t) => {
  const { main, tree, put, refusal } = fake(t);
  put(tree, REG, '{"a":3}\n');
  assert.match(refusal(), new RegExp(`1 changed files[^]*${REG}`));
  put(tree, REG, '{"a":2}\n');
  put(main, ROWS, '[2]\n');
  assert.match(refusal(), new RegExp(`1 changed files[^]*${ROWS}`));
});

test('an untracked file, a tracked edit, a staged file and a branch commit are each refused', (t) => {
  const { main, tree, put, refusal } = fake(t);
  put(tree, 'trainworld/notes/T-2.md', 'work\n');
  assert.match(refusal(), /T-2\.md/);
  assert.deepEqual(work(main, 'tree'), ['tree']);
  fs.rmSync(path.join(tree, 'trainworld/notes/T-2.md'));
  assert.equal(refusal(), null);
  put(tree, NOTE, 'edited\n');
  assert.match(refusal(), /T-1\.md/);
  git(tree, 'add', NOTE);
  assert.match(refusal(), /T-1\.md/);
  git(tree, 'commit', '-q', '-m', 'work', '--', NOTE);
  assert.deepEqual(git(tree, 'status', '--porcelain', '--', NOTE), '');
  assert.match(refusal(), /T-1\.md/);
});
