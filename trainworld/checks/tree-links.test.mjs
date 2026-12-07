// node --test trainworld/checks/tree-links.test.mjs
import assert from 'node:assert/strict';
import test from 'node:test';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { linkTree, unlinkJunctions } from './agent-tree.mjs';

const isLink = (p) => { try { return fs.lstatSync(p).isSymbolicLink(); } catch { return false; } };

// A fake main tree and an empty tree, both in a temp folder; junctions are unlinked before the folder goes.
function fixture(fn) {
  const base = fs.mkdtempSync(path.join(os.tmpdir(), 'tree-links-'));
  const root = path.join(base, 'maps'), tree = path.join(base, 'tree');
  for (const d of ['trainworld/data/packs', 'trainworld/data/built', 'trainworld/data/work', 'venv', 'artifacts/trainworld']) fs.mkdirSync(path.join(root, d), { recursive: true });
  fs.writeFileSync(path.join(root, 'trainworld/data/work/landing.lock'), 'main');
  fs.writeFileSync(path.join(root, 'trainworld/data/packs/a.pack'), 'pack');
  fs.writeFileSync(path.join(root, 'trainworld/data/notes.txt'), 'a file, not a folder');
  fs.mkdirSync(tree);
  try { fn(root, tree); } finally {
    for (const rel of ['venv', 'artifacts/trainworld', 'trainworld/data', 'trainworld/data/packs', 'trainworld/data/built']) {
      const p = path.join(tree, rel);
      if (isLink(p)) fs.unlinkSync(p);
    }
    fs.rmSync(base, { recursive: true, force: true });
  }
}

test("a tree links each folder of the main data/ but work/, and has an empty work/ of its own", () => fixture((root, tree) => {
  linkTree(tree, root);
  const data = path.join(tree, 'trainworld/data');
  assert.equal(isLink(data), false);
  assert.deepEqual(fs.readdirSync(data).sort(), ['built', 'packs', 'work']);
  assert.ok(isLink(path.join(data, 'packs')) && isLink(path.join(data, 'built')));
  assert.equal(isLink(path.join(data, 'work')), false);
  assert.deepEqual(fs.readdirSync(path.join(data, 'work')), []);
  assert.ok(isLink(path.join(tree, 'venv')) && isLink(path.join(tree, 'artifacts/trainworld')));
  fs.writeFileSync(path.join(data, 'work/landing.lock'), 'tree');
  assert.equal(fs.readFileSync(path.join(root, 'trainworld/data/work/landing.lock'), 'utf8'), 'main');
}));

test('linking again adds only what is missing and keeps the tree\'s own work/', () => fixture((root, tree) => {
  linkTree(tree, root);
  fs.writeFileSync(path.join(tree, 'trainworld/data/work/x'), 'mine');
  fs.unlinkSync(path.join(tree, 'trainworld/data/packs'));
  fs.mkdirSync(path.join(root, 'trainworld/data/raw'));
  linkTree(tree, root);
  assert.deepEqual(fs.readdirSync(path.join(tree, 'trainworld/data')).sort(), ['built', 'packs', 'raw', 'work']);
  assert.ok(isLink(path.join(tree, 'trainworld/data/packs')));
  assert.equal(fs.readFileSync(path.join(tree, 'trainworld/data/work/x'), 'utf8'), 'mine');
  fs.unlinkSync(path.join(tree, 'trainworld/data/raw'));
}));

test("a tree whose whole data/ is still one junction is left as it is", () => fixture((root, tree) => {
  fs.mkdirSync(path.join(tree, 'trainworld'));
  fs.symlinkSync(path.join(root, 'trainworld/data'), path.join(tree, 'trainworld/data'), 'junction');
  linkTree(tree, root);
  assert.ok(isLink(path.join(tree, 'trainworld/data')));
  assert.deepEqual(fs.readdirSync(path.join(root, 'trainworld/data')).sort(), ['built', 'notes.txt', 'packs', 'work']);
}));

test("unlinking and linking again splits such a tree's data/ and leaves the main one whole", () => fixture((root, tree) => {
  fs.mkdirSync(path.join(tree, 'trainworld'));
  fs.symlinkSync(path.join(root, 'trainworld/data'), path.join(tree, 'trainworld/data'), 'junction');
  linkTree(tree, root);
  unlinkJunctions(tree);
  assert.equal(fs.existsSync(path.join(tree, 'trainworld/data')), false);
  linkTree(tree, root);
  assert.equal(isLink(path.join(tree, 'trainworld/data')), false);
  assert.deepEqual(fs.readdirSync(path.join(tree, 'trainworld/data/work')), []);
  assert.equal(fs.readFileSync(path.join(root, 'trainworld/data/work/landing.lock'), 'utf8'), 'main');
  unlinkJunctions(tree);
  assert.deepEqual(fs.readdirSync(path.join(tree, 'trainworld/data')), ['work']);
  assert.deepEqual(fs.readdirSync(path.join(root, 'trainworld/data/packs')), ['a.pack']);
}));
