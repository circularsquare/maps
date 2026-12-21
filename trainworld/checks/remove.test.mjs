// node --test trainworld/checks/remove.test.mjs
import assert from 'node:assert/strict';
import test from 'node:test';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { busyRefusal, copyGameJson, removeRefusal, restoreFiles } from './agent-tree.mjs';
import { copiedFile, treeFiles } from './overlap.mjs';
import { deleteAdded } from './lib/tree-files.mjs';

const git = (cwd, ...a) => execFileSync('git', ['-C', cwd, '-c', 'user.name=t', '-c', 'user.email=t@t', ...a], { encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true });
// board/watch.py's question: which named trees hold work a landing would take
const work = (main, ...names) => JSON.parse(execFileSync('node', [path.join(import.meta.dirname, 'overlap.mjs'), 'work', ...names, '--maps', main], { encoding: 'utf8', windowsHide: true }));
const FLAGS = 'trainworld/app/src/game/flags.json', FARES = 'trainworld/app/src/game/fareBits.json', NOTE = 'trainworld/notes/T-1.md';

const REG = 'trainworld/app/src/game/registry.json';
function fake(t) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'remove-'));
  t.after(() => fs.rmSync(root, { recursive: true, force: true }));
  const main = path.join(root, 'maps'), tree = path.join(main, '.tw-trees', 'tree');
  const put = (dir, rel, text) => { fs.mkdirSync(path.dirname(path.join(dir, rel)), { recursive: true }); fs.writeFileSync(path.join(dir, rel), text); };
  fs.mkdirSync(main);
  git(main, 'init', '-q', '-b', 'master');
  put(main, FLAGS, '{"a":1}\n');
  put(main, FARES, '[]\n');
  put(main, REG, 'committed');
  put(main, NOTE, 'base\n');
  git(main, 'add', '.');
  git(main, 'commit', '-q', '-m', 'base');
  git(main, 'worktree', 'add', '-q', '-b', 'tw/tree', tree);
  put(main, FLAGS, '{"a":2}\n');
  put(main, FARES, '[1]\n');
  put(main, REG, 'world run');
  assert.deepEqual(copyGameJson(tree, main), [FARES, FLAGS]);
  assert.equal(fs.readFileSync(path.join(tree, REG), 'utf8'), 'committed');
  const refusal = () => removeRefusal('tree', tree, main);
  return { main, tree, put, refusal };
}

test('restore checks the entire batch before checkout and forgets only restored copies', (t) => {
  const { main, tree, put } = fake(t);
  put(tree, NOTE, 'edited');
  fs.symlinkSync(main, path.join(tree, 'trainworld/link'), 'junction');
  for (const bad of ['../x', 'trainworld/../x', path.join(tree, NOTE), 'trainworld/link', 'trainworld/link/' + FLAGS,
    'trainworld/notes', 'trainworld/notes/*.md']) {
    assert.throws(() => restoreFiles(tree, [NOTE, bad]), /relative file|through a link|not a tracked file/);
    assert.equal(fs.readFileSync(path.join(tree, NOTE), 'utf8'), 'edited');
  }
  restoreFiles(tree, [NOTE, FLAGS.replaceAll('/', '\\')]);
  assert.equal(fs.readFileSync(path.join(tree, NOTE), 'utf8').trim(), 'base');
  assert.equal(fs.readFileSync(path.join(tree, FLAGS), 'utf8').trim(), '{"a":1}');
  assert.deepEqual(Object.keys(JSON.parse(fs.readFileSync(copiedFile(tree), 'utf8'))), [FARES]);
});

test('delete checks every name before removing only untracked additions', t => {
  const { main, tree, put } = fake(t);
  const copy = 'trainworld/app/src/game/new.json', good = 'trainworld/notes/new.md';
  put(main, copy, '{}');
  copyGameJson(tree, main);
  const record = JSON.parse(fs.readFileSync(copiedFile(tree), 'utf8'));
  put(tree, good, 'keep');
  put(tree, '.gitignore', 'ignored\n');
  put(tree, 'trainworld/ignored', 'built');
  put(tree, 'trainworld/staged', 'new');
  git(tree, 'add', 'trainworld/staged');
  fs.symlinkSync(main, path.join(tree, 'trainworld/link'), 'junction');
  for (const [bad, why] of [[NOTE, /git rm/], [copy, /copied/], ['trainworld/link/' + FLAGS, /through a link/],
    ['trainworld/../x', /relative file/], [path.join(tree, good), /relative file/],
    ...['trainworld/staged', 'trainworld/ignored', 'trainworld/notes', 'trainworld/notes/*.md'].map(f => [f, /not an untracked/])]) {
    assert.throws(() => deleteAdded(tree, [good, bad], record), why);
    assert.equal(fs.readFileSync(path.join(tree, good), 'utf8'), 'keep');
  }
  deleteAdded(tree, [good, good.replaceAll('/', '\\')], record);
  assert.ok(!fs.existsSync(path.join(tree, good)));
});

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
  put(tree, FLAGS, '{"a":3}\n');
  assert.match(refusal(), new RegExp(`1 changed files[^]*${FLAGS}`));
  put(tree, FLAGS, '{"a":2}\n');
  put(main, FARES, '[2]\n');
  assert.match(refusal(), new RegExp(`1 changed files[^]*${FARES}`));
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
