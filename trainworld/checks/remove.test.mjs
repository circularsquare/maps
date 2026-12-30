// node --test trainworld/checks/remove.test.mjs
import assert from 'node:assert/strict';
import test from 'node:test';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { busyRefusal, removalActivity, copyGameJson, holders, removeRefusal, restoreFiles, shouldStopTreeProcess } from './agent-tree.mjs';
import { copiedFile, treeFiles } from './overlap.mjs';
import { pendingFile, saveTree } from './lib/tree-save.mjs';
import { markFinishing } from './lib/landing-mark.mjs';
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

test('tree process matching stops only exact-tree node/cargo/rustc and target binaries', () => {
  const dir = 'C:\\Users\\anita\\projects\\maps\\.tw-trees\\t79';
  const targetExe = `${dir}\\trainworld\\sim\\target\\agent\\deps\\trainworld_sim-1a2b.exe`;
  const otherExe = `${dir}81\\trainworld\\sim\\target\\agent\\deps\\trainworld_sim-1a2b.exe`;
  const cases = [
    [{ ProcessId: 10, Name: 'node.exe', CommandLine: `node.exe "${dir}\\trainworld\\app\\src\\game\\modes.test.ts"` }, true],
    [{ ProcessId: 11, Name: 'NODE.EXE', CommandLine: `node.exe ${dir.replaceAll('\\', '/')}/trainworld/checks/ts-test.mjs` }, true],
    [{ ProcessId: 12, Name: 'cargo.exe', CommandLine: `cargo.exe test --manifest-path=${dir}\\trainworld\\sim\\Cargo.toml` }, true],
    [{ ProcessId: 13, Name: 'rustc.exe', CommandLine: `rustc.exe --out-dir "${dir}\\trainworld\\sim\\target\\agent"` }, true],
    [{ ProcessId: 14, Name: 'trainworld_sim-1a2b.exe', ExecutablePath: targetExe, CommandLine: `"${targetExe}" --nocapture` }, true],
    [{ ProcessId: 15, Name: 'trainworld_sim-1a2b.exe', CommandLine: `"${targetExe}"` }, true],
    [{ ProcessId: 16, Name: 'node.exe', CommandLine: `node.exe "${dir}81\\trainworld\\app\\src\\game\\modes.test.ts"` }, false],
    [{ ProcessId: 17, Name: 'node.exe', CommandLine: `node.exe "${dir}-fix\\trainworld\\checks\\ts-test.mjs"` }, false],
    [{ ProcessId: 18, Name: 'node.exe', CommandLine: `node.exe "${dir}_old\\trainworld\\checks\\ts-test.mjs"` }, false],
    [{ ProcessId: 19, Name: 'node.exe', CommandLine: `node.exe "${dir}.bak\\trainworld\\checks\\ts-test.mjs"` }, false],
    [{ ProcessId: 20, Name: 'trainworld_sim-1a2b.exe', ExecutablePath: otherExe, CommandLine: `"${otherExe}"` }, false],
    [{ ProcessId: 21, Name: 'trainworld_sim-1a2b.exe', ExecutablePath: 'C:\\other\\trainworld_sim-1a2b.exe', CommandLine: `other.exe "${targetExe}"` }, false],
    [{ ProcessId: 22, Name: 'python.exe', CommandLine: `python.exe "${dir}\\trainworld\\pipeline\\build.py"` }, false],
    [{ ProcessId: 23, Name: 'git.exe', CommandLine: `git.exe -C "${dir}" status` }, false],
    [{ ProcessId: 24, Name: 'node.exe', CommandLine: 'node.exe C:\\unrelated\\script.mjs' }, false],
    [{ ProcessId: 25, Name: 'node.exe', CommandLine: `node.exe "${dir}81\\a.mjs" "${dir}\\b.mjs"` }, true],
    [{ ProcessId: 26, Name: 'node.exe', CommandLine: `node.exe "${dir}\\a.mjs"` }, false],
    [{ ProcessId: 27, Name: 'trainworld_sim-1a2b.exe', ExecutablePath: `${dir}\\trainworld\\sim\\target\\..\\..\\..\\t7981\\x.exe`, CommandLine: '' }, false],
  ];
  const skip = new Set([26, process.pid, process.ppid]);
  for (const [proc, want] of cases) {
    assert.equal(shouldStopTreeProcess(proc, dir, skip), want, `${proc.ProcessId} ${proc.Name}: ${proc.CommandLine}`);
  }
  const listed = holders(dir, false, () => [
    { ProcessId: 16, Name: 'node.exe', CommandLine: `node.exe "${dir}81\\a.mjs"` },
    { ProcessId: 22, Name: 'python.exe', CommandLine: `python.exe "${dir}\\trainworld\\pipeline\\build.py"` },
  ]);
  assert.equal(listed.length, 1);
  assert.match(listed[0], /pid 22 python\.exe/);
});

// docs/orchestrator/handover.md, Handing over
test('removal saves both tips and restores staged, working and untracked files', t => {
  const { main, tree, put } = fake(t);
  const recovery = path.join(path.dirname(main), 'recovery');
  git(main, 'clone', '-q', '--no-local', main, recovery);
  put(tree, NOTE, 'branch\n');
  git(tree, 'commit', '-qm', 'branch', '--', NOTE);
  git(tree, 'checkout', '-q', '--detach', 'master');
  put(tree, NOTE, 'detached\n');
  git(tree, 'commit', '-qm', 'detached', '--', NOTE);
  put(tree, NOTE, 'staged\n');
  git(tree, 'add', NOTE);
  put(tree, NOTE, 'working\n');
  const file = 'trainworld/notes/new item.bin';
  const bytes = Buffer.from([0, 255, 1]);
  put(tree, file, bytes);
  put(tree, '.gitignore', 'ignored.txt\n');
  put(tree, 'ignored.txt', 'output');
  fs.writeFileSync(pendingFile(tree), '["item"]');
  const now = new Date();
  const { out: saved } = saveTree(main, tree, 'tw/tree', now);
  assert.notEqual(saveTree(main, tree, 'tw/tree', now).out, saved);
  const at = file => path.join(saved, file);
  git(recovery, 'apply', '--check', at('commits.patch'));
  git(recovery, 'apply', '--check', at('branch.patch'));
  git(recovery, 'fetch', '-q', at('commits.bundle'), 'HEAD:refs/heads/saved', 'refs/heads/tw/tree:refs/heads/branch');
  assert.equal(git(recovery, 'show', 'branch:' + NOTE).trim(), 'branch');
  git(recovery, 'checkout', '-q', 'saved');
  assert.equal(git(recovery, 'show', 'HEAD:' + NOTE).trim(), 'detached');
  git(recovery, 'apply', '--index', at('staged.patch'));
  git(recovery, 'apply', at('uncommitted.patch'));
  assert.equal(git(recovery, 'show', ':' + NOTE).trim(), 'staged');
  assert.equal(fs.readFileSync(path.join(recovery, NOTE), 'utf8').trim(), 'working');
  assert.deepEqual(fs.readFileSync(at('files/' + file)), bytes);
  assert.equal(fs.readFileSync(at('tw-pending-changelog.json'), 'utf8'), '["item"]');
  assert.match(fs.readFileSync(at('README.txt'), 'utf8'), /ignored\.txt/);
});

test('review leaves no folder for unchanged copies and refuses unfinished operations and large files', t => {
  const { main, tree, put } = fake(t);
  const save = () => saveTree(main, tree, 'tw/tree');
  const admin = path.dirname(pendingFile(tree));
  assert.equal(save().out, null);
  for (const [marker, reason] of [['tw-finish', /landing is still running/], ['rebase-merge', /rebase/],
    ['rebase-apply', /rebase/], ['MERGE_HEAD', /merge/]]) {
    if (marker === 'tw-finish') markFinishing(tree);
    else put(admin, marker, git(tree, 'rev-parse', 'HEAD'));
    assert.throws(save, reason);
    fs.unlinkSync(path.join(admin, marker));
  }
  put(tree, 'huge.bin', '');
  fs.truncateSync(path.join(tree, 'huge.bin'), 20000001);
  assert.throws(save, /20 MB.*huge.bin/);
  assert.ok(!fs.existsSync(path.join(main, 'artifacts/trainworld/tree-patches')));
});

test('review respects process and core holds and warns on fallback to workers', () => {
  for (const reason of ['core claim', 'running process']) {
    const live = removalActivity((since, flag) => {
      assert.equal(flag, '--processes');
      return new Map([['tree', reason]]);
    }, 1);
    assert.match(busyRefusal('Tree', live), new RegExp(reason));
  }
  const warnings = [];
  const quick = new Map([['tree', 'worker']]);
  const live = removalActivity((since, flag) => {
    assert.equal(since, 42);
    return flag ? null : quick;
  }, 42, message => warnings.push(message));
  assert.equal(live, quick);
  assert.equal(warnings.length, 1);
});

// docs/orchestrator/handover.md, Handing over
test('a missing or empty checkout still saves its branch from the main repository', t => {
  const { main, tree, put } = fake(t);
  put(tree, NOTE, 'branch only\n');
  git(tree, 'commit', '-qm', 'branch only', '--', NOTE);
  git(main, 'branch', 'tw/gone', 'tw/tree');
  const gone = path.join(main, '.tw-trees/gone');
  for (const empty of [false, true]) {
    if (empty) fs.mkdirSync(gone);
    const saved = saveTree(main, gone, 'tw/gone');
    saved.verify();
    const bundle = path.join(saved.out, 'commits.bundle');
    assert.equal(git(main, 'bundle', 'list-heads', bundle).trim(), git(tree, 'rev-parse', 'HEAD').trim() + ' refs/heads/tw/gone');
    git(main, 'apply', '--check', path.join(saved.out, 'branch.patch'));
  }
});

test('even changes with the same git status prevent deletion after saving', t => {
  const { main, tree, put } = fake(t);
  const file = 'trainworld/notes/new.md';
  put(tree, file, 'one');
  put(tree, NOTE, 'staged\n');
  git(tree, 'add', NOTE);
  put(tree, NOTE, 'edited\n');
  const saved = saveTree(main, tree, 'tw/tree');
  saved.verify();
  put(tree, file, 'two');
  assert.throws(saved.verify, /changed after saving/);
  put(tree, file, 'one');
  put(tree, NOTE, 'second\n');
  assert.throws(saved.verify, /changed after saving/);
  git(tree, 'add', NOTE);
  put(tree, NOTE, 'edited\n');
  assert.throws(saved.verify, /changed after saving/);
});
