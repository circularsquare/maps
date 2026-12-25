import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { buildLanding, commitWipAndFlattenMerges, ffMerge, rebaseOnto, wantsMainWasm } from './agent-tree.mjs';
import { worldTables } from './landing-checks.mjs';
import { landing } from './lib/landing.mjs';
import { progress } from './lib/progress.mjs';
import { git } from './lib/tree-files.mjs';

const status = progress('landing fixtures');
test.after(() => status.done());

const head = dir => git(dir, 'rev-parse', 'HEAD');
const simAt = (dir, ref) => git(dir, 'rev-parse', ref + ':trainworld/sim');
function write(dir, file, text = 'new') {
  const target = path.join(dir, 'trainworld', file);
  fs.mkdirSync(path.dirname(target), { recursive: true });
  fs.writeFileSync(target, text + '\n');
}

function fixture(t) {
  status.step(t.name);
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'landing-commit-'));
  t.after(() => fs.rmSync(root, { recursive: true, force: true }));
  const main = path.join(root, 'main');
  fs.mkdirSync(main);
  git(main, 'init', '-q', '-b', 'master');
  git(main, 'config', 'user.name', 'fixture');
  git(main, 'config', 'user.email', 'fixture@example.org');
  git(main, 'config', 'core.autocrlf', 'false');
  git(main, 'config', 'core.excludesFile', path.join(root, 'ignore'));
  const advance = (file, text) => {
    write(main, file, text);
    git(main, 'add', '.');
    git(main, 'commit', '-qm', 'other');
    return head(main);
  };
  const note = 'one\n2\n3\n4\n5\n6\n7\n8\n9\nten';
  write(main, 'notes/shared.md', note);
  const base = advance('sim/base.rs');
  const calls = [], logs = [];
  let locked = false;
  const turn = { acquireLanding() { locked = true; } };
  function tree(name = 'one', options = {}) {
    const dir = path.join(root, name), branch = 'tw/' + name;
    git(main, 'worktree', 'add', '-q', '-b', branch, dir, base);
    const spec = { dir, branch, message: 'Land ' + name, coauthor: ['Another <a@example.org>'], ...options };
    write(dir, options.file ?? 'sim/' + name + '.rs');
    const ops = {
      stage() {
        commitWipAndFlattenMerges(dir);
        return git(dir, 'diff', '--name-only', 'master...HEAD').split('\n');
      },
      rebaseOnto,
      build: onto => buildLanding(spec, onto),
      check(onto, files, approvalsOnly) {
        ops.onCheck?.();
        assert.equal(git(dir, 'rev-parse', 'HEAD^'), onto);
        assert.equal(git(dir, 'log', '-1', '--format=%s'), spec.message);
        assert.match(git(dir, 'log', '-1', '--format=%B'), /Co-Authored-By: Another.*\nCo-Authored-By: Claude Opus \d+(\.\d+)? </);
        calls.push({ locked: ops.locked(), commit: head(dir), sim: simAt(dir, 'HEAD'), files, approvalsOnly });
        if (ops.fail) throw new Error('suite failed');
        return { checks: 'passed', publish: spec.pins?.length ? () => approvalsOnly : undefined };
      },
      merge(commit, onto) {
        assert.ok(ops.locked());
        ops.race?.();
        const result = ffMerge(main, commit, onto);
        assert.ok(result.ok || result.moved);
        return result.ok;
      },
      beforeMerge() {},
      jobRefusal() { assert.ok(ops.locked()); },
      locked: () => locked,
      tables: options.tables ?? (() => new Set(['trainworld/pipeline/borders.json'])), simAt, wantsMainWasm,
      waitWasm() { assert.equal(ops.locked(), false); logs.push('wait'); ops.onWait?.(); },
      othersRebuilding: () => ops.rebuilding?.() ?? false,
      releaseLanding() { locked = false; },
      tell: line => logs.push(line),
    };
    return { dir, ops, ...landing(spec, ops) };
  }
  return { root, main, tree, turn, calls, logs, base, advance, note };
}

test('notes before the lock and at fast-forward keep the generated wiki and checks', t => {
  const f = fixture(t), a = f.tree('one', { file: 'wiki/index.md' });
  write(a.dir, 'wiki/index.md', '# Index');
  write(a.dir, 'wiki/.gitignore', 'html/');
  write(a.dir, 'tools/wiki_build.py', fs.readFileSync(new URL('../tools/wiki_build.py', import.meta.url), 'utf8'));
  const tested = a.testCommit();
  assert.match(tested.wiki, /wiki rebuilt/);
  f.advance('notes/other.md');
  let next;
  a.ops.race = () => { next ??= f.advance('notes/late.md'); };
  const result = a.publish(f.turn, tested);
  assert.equal(result.wiki, tested.wiki);
  assert.equal(f.calls.length, 1);
  assert.equal(git(f.main, 'rev-parse', 'HEAD^'), next);
  assert.equal(git(f.main, 'show', 'HEAD:trainworld/wiki/read/index.md'), '# Index');
});

test('the checked squash is published once with no checks under the lock', t => {
  const f = fixture(t), a = f.tree();
  const result = a.publish(f.turn);
  assert.deepEqual(f.calls.map(c => c.locked), [false]);
  assert.equal(head(f.main), f.calls[0].commit);
  assert.equal(result.sim, simAt(f.main, 'HEAD'));
  assert.match(f.logs.join(' '), /tested .*landing.lock held.*checks stand.*publishing/);
});

for (const failure of ['failed suite', 'interruption after testing']) {
  test(failure + ' keeps all work for a fresh invocation', t => {
    const f = fixture(t), a = f.tree();
    if (failure === 'failed suite') {
      a.ops.fail = true;
      assert.throws(() => a.publish(f.turn), /suite failed/);
      assert.equal(head(a.dir), f.base);
    } else {
      a.testCommit();
      assert.equal(head(a.dir), f.calls[0].commit);
    }
    assert.equal(head(f.main), f.base);
    assert.equal(fs.readFileSync(path.join(a.dir, 'trainworld/sim/one.rs'), 'utf8'), 'new\n');
    a.ops.fail = false;
    a.publish(f.turn);
    assert.equal(head(f.main), f.calls[1].commit);
  });
}

for (const [file, locks] of [
  ['notes/other.md', [false]], ['notes/shared.md', [false]],
  ['pipeline/borders.json', [false]], ['../.claude/x', [false]],
  ['app/main.ts', [false, true]], ['sim/other.rs', [false, false]],
]) {
  test('master advances before lock in ' + file, t => {
    const f = fixture(t), a = f.tree();
    write(a.dir, 'notes/shared.md', f.note.replace('one', 'tree'));
    const tested = a.testCommit();
    const next = f.advance(file, f.note.replace('ten', 'master'));
    a.publish(f.turn, tested);
    assert.deepEqual(f.calls.map(c => c.locked), locks);
    if (file === 'notes/shared.md')
      assert.equal(git(f.main, 'show', 'HEAD:trainworld/notes/shared.md'), f.note.replace('one', 'tree').replace('ten', 'master'));
    if (locks.length > 1) assert.ok(f.logs.some(line => line.includes('checks do not stand: master changed trainworld/' + file)));
    assert.equal(git(f.main, 'rev-parse', 'HEAD^'), next);
    assert.equal(simAt(f.main, 'HEAD'), f.calls.at(-1).sim);
  });
}

test('a failed tables command leaves world outputs counted', t => {
  const f = fixture(t), a = f.tree('one', { tables: () => worldTables(f.main) });
  const tested = a.testCommit();
  f.advance('pipeline/borders.json');
  a.publish(f.turn, tested);
  assert.deepEqual(f.calls.map(c => c.locked), [false, true]);
});

test('an edit after testing is included in a new checked commit', t => {
  const f = fixture(t), a = f.tree();
  const tested = a.testCommit();
  write(a.dir, 'sim/edit.rs');
  a.publish(f.turn, tested);
  assert.deepEqual(f.calls.map(c => c.locked), [false, false]);
  assert.ok(f.calls[1].files.includes('trainworld/sim/edit.rs'));
  assert.equal(head(f.main), f.calls[1].commit);
});

test('merge races stop after four attempts with only the competing commits on master', t => {
  const f = fixture(t), a = f.tree();
  let count = 0, last;
  a.ops.race = () => { last = f.advance('app/race.ts', String(++count)); };
  assert.throws(() => a.publish(f.turn), /master kept moving/);
  assert.equal(count, 4);
  assert.equal(head(f.main), last);
  assert.equal(simAt(f.main, 'HEAD'), simAt(f.main, f.base));
});

for (const skipChecks of [false, true]) {
  test('mismatched record, skipChecks=' + skipChecks, t => {
    const f = fixture(t), a = f.tree('one', { skipChecks });
    const tested = { ...a.testCommit(), sim: simAt(f.main, f.base) };
    if (skipChecks) {
      a.publish(f.turn, tested);
      assert.equal(f.calls.length, 0);
      assert.equal(head(f.main), tested.commit);
    } else {
      assert.throws(() => a.publish(f.turn, tested), /refusing to publish/);
      assert.equal(head(f.main), f.base);
    }
  });
}

test('only approvals run again while locked, and the locked verdict is used', t => {
  const f = fixture(t), a = f.tree('one', { pins: ['pin'] });
  assert.equal(a.publish(f.turn).publish(), true);
  assert.deepEqual(f.calls.map(c => [c.locked, c.approvalsOnly]), [[false, false], [true, true]]);
});

test('an app waits for WASM outside the lock before checking', t => {
  const f = fixture(t), a = f.tree('one', { file: 'app/game.ts' });
  a.ops.onWait = () => {
    f.advance('sim/base.rs', 'landed elsewhere');
    write(a.dir, 'notes/shared.md', 'edited while waiting');
  };
  a.publish(f.turn);
  assert.equal(f.logs[0], 'wait');
  assert.deepEqual(f.calls.map(c => c.locked), [false]);
  assert.equal(git(f.main, 'show', 'HEAD:trainworld/sim/base.rs'), 'landed elsewhere');
  assert.equal(git(f.main, 'show', 'HEAD:trainworld/notes/shared.md'), 'edited while waiting');
});

test('WASM waits after acquiring the lock leave all merge attempts available', t => {
  const f = fixture(t), a = f.tree('one', { file: 'app/game.ts' });
  const tested = a.testCommit();
  f.advance('sim/base.rs', 'new simulation');
  let waits = 0;
  a.ops.rebuilding = () => waits < 4;
  a.ops.onWait = () => { waits++; };
  a.publish(f.turn, tested);
  assert.equal(waits, 4);
  assert.deepEqual(f.calls.map(c => c.locked), [false, true]);
  assert.equal(head(f.main), f.calls[1].commit);
});

// Without a finish log, agent-tree reports rebase refusals by exiting the process.
function refusedBuild(dir, main) {
  const module = new URL('./agent-tree.mjs', import.meta.url);
  const script = `import { buildLanding } from ${JSON.stringify(module.href)};
    buildLanding({ dir: process.cwd(), message: 'Land one', skipChecks: true }, process.argv[1]);`;
  const r = spawnSync(process.execPath, ['--input-type=module', '-e', script, head(main)], {
    cwd: dir, env: { ...process.env, TW_TEST_ROOT: main }, encoding: 'utf8', windowsHide: true,
  });
  assert.equal(r.status, 1, r.stderr);
  return r.stderr;
}

test('a refused rebase cannot squash the old base even with --skip-checks', t => {
  const f = fixture(t), a = f.tree('one', { skipChecks: true });
  a.ops.stage();
  const before = head(a.dir), next = f.advance('sim/base.rs', 'landed elsewhere');
  write(a.dir, 'notes/shared.md', 'late edit');
  assert.match(refusedBuild(a.dir, f.main), /failed .* without a conflict/);
  assert.equal(head(a.dir), before);
  assert.equal(head(f.main), next);
  a.publish(f.turn);
  assert.equal(git(f.main, 'show', 'HEAD:trainworld/sim/base.rs'), 'landed elsewhere');
  assert.equal(git(f.main, 'show', 'HEAD:trainworld/notes/shared.md'), 'late edit');
});

for (const file of ['sim/base.rs', 'notes/shared.md']) test('a real rebase conflict keeps both sides of ' + file, t => {
  const f = fixture(t), a = f.tree();
  write(a.dir, file, 'worker');
  a.ops.stage();
  const before = head(a.dir), next = f.advance(file, 'other');
  assert.match(refusedBuild(a.dir, f.main), new RegExp('stopped on a conflict .*trainworld/' + file + '.*continue one'));
  assert.equal(head(f.main), next);
  assert.equal(git(a.dir, 'rev-parse', 'tw/one'), before);
  assert.equal(git(a.dir, 'show', ':2:trainworld/' + file), 'other');
  assert.equal(git(a.dir, 'show', ':3:trainworld/' + file), 'worker');
});

test('a round tests a simulation after an app landing with the lock free, and its failure leaves master at the app commit', async t => {
  const f = fixture(t);
  const previous = process.env.TW_TEST_ROOT;
  process.env.TW_TEST_ROOT = f.main;
  t.after(() => {
    if (previous === undefined) delete process.env.TW_TEST_ROOT;
    else process.env.TW_TEST_ROOT = previous;
  });
  const { runLandingRound } = await import('./agent-tree.mjs?commit-round');
  const lock = path.join(f.main, 'trainworld/data/work/landing.lock');
  const a = f.tree('one', { file: 'app/game.ts' }), b = f.tree('two');
  a.ops.locked = b.ops.locked = () => fs.existsSync(lock);
  b.ops.fail = true;
  assert.throws(() => runLandingRound([a, b], {
    names: ['one', 'two'],
    onTree: (item, turn) => item.publish(turn),
  }), /suite failed/);
  assert.deepEqual(f.calls.map(c => c.locked), [false, false]);
  assert.equal(head(f.main), f.calls[0].commit);
  assert.equal(simAt(f.main, 'HEAD'), f.calls[0].sim);
  assert.equal(fs.existsSync(lock), false);
});
