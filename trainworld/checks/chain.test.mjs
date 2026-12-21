import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { buildLanding, commitWipAndFlattenMerges, ffMerge, holders, notesOnly, pidAlive, targetUse } from './agent-tree.mjs';
import { alignBranch, benchName, buildChain, freeBench, takeBench } from './lib/chain.mjs';
import { landing } from './lib/landing.mjs';
import { git } from './lib/tree-files.mjs';
import { progress, runChild } from './lib/progress.mjs';
import { pythonExe } from './cores.mjs';

const status = progress('chain fixtures');
test.after(() => status.done());
const head = dir => git(dir, 'rev-parse', 'HEAD');
const simAt = (dir, ref) => git(dir, 'rev-parse', ref + ':trainworld/sim');
function write(dir, file, text = file) {
  const p = path.join(dir, file);
  fs.mkdirSync(path.dirname(p), { recursive: true });
  fs.writeFileSync(p, text + '\n');
}
function repo(t) {
  status.step(t.name);
  const main = fs.mkdtempSync(path.join(os.tmpdir(), 'chain-'));
  t.after(() => fs.rmSync(main, { recursive: true, force: true, maxRetries: 3 }));
  git(main, 'init', '-q', '-b', 'master');
  git(main, 'config', 'user.name', 'fixture');
  git(main, 'config', 'user.email', 'fixture@example.org');
  git(main, 'config', 'core.autocrlf', 'false');
  write(main, '.gitignore', '.tw-trees/\nartifacts/\ntrainworld/data/\ntrainworld/sim/target/\ntrainworld/app/src/wasm/');
  write(main, 'trainworld/sim/base.rs');
  const advance = () => {
    git(main, 'add', '.gitignore', 'trainworld');
    git(main, 'commit', '-qm', 'other');
    return head(main);
  };
  const dir = path.join(main, '.tw-trees', benchName);
  function tree(name) {
    const dir = path.join(main, '.tw-trees', name), branch = 'tw/' + name;
    git(main, 'worktree', 'add', '-q', '-b', branch, dir, 'master');
    write(dir, 'trainworld/sim/' + name);
    return { name, dir, branch, message: 'Land ' + name, pins: [] };
  }
  return { main, dir, advance, tree };
}

// A separate main checkout keeps the actual finish command, lock and git operations
// isolated. Only external checks, builds and the board have stand-ins.
function scripts(main) {
  const checks = fileURLToPath(new URL('.', import.meta.url));
  function copy(file) {
    const dest = path.join(main, 'trainworld/checks', path.relative(checks, file));
    if (fs.existsSync(dest)) return;
    const text = fs.readFileSync(file, 'utf8');
    write(main, path.relative(main, dest), text);
    for (const [, rel] of text.matchAll(/from ['"](\.[^'"]+\.mjs)['"]/g)) copy(path.resolve(path.dirname(file), rel));
  }
  copy(path.join(checks, 'agent-tree.mjs'));
  write(main, 'trainworld/checks/finish.mjs', `import { main } from './agent-tree.mjs';
await main(() => [{ ProcessId: 1, CommandLine: 'unrelated' }]);`);
  write(main, 'trainworld/checks/gates.mjs', `export const GATE_FLAGS = {}, gateProblem = () => null;
console.log('gates ok: fixture');`);
  write(main, 'trainworld/pipeline/freeze.py', "print('[]')");
  write(main, 'trainworld/tools/ops/live_trees.py', "print('{}')");
  write(main, 'trainworld/tools/rebuildq.py', '');
  write(main, 'trainworld/tools/reports.py', '');
  write(main, 'trainworld/tools/close_check.py', `import sys, json
with open(sys.argv[sys.argv.index('--result') + 1], 'w') as out:
    json.dump(dict(code=0, message="passed"), out)`);
  write(main, 'trainworld/tools/tasks.py', `import sys, os
if '--dry-run' not in sys.argv:
    if os.getenv('ARCHIVE_FAIL') == sys.argv[2]:
        sys.exit(1)
    with open('archived', 'a') as out:
        print(sys.argv[2], file=out)`);
  write(main, 'trainworld/notes/base.md');
  write(main, 'trainworld/tools/agent_cargo.py', `import os, sys, subprocess
from pathlib import Path
root = Path(os.environ['TW_TEST_ROOT'])
cmd = sys.argv[1]
if cmd == 'check' and Path.cwd().name == os.getenv('FAIL_CHECK'):
    sys.exit(1)
if cmd == 'test':
    assert Path.cwd().name == 'round-bench' and '--full' in sys.argv
    assert not (root / 'trainworld/data/work/landing.lock').exists()
if cmd == 'wasm':
    sim = subprocess.check_output(['git', 'rev-parse', 'HEAD:trainworld/sim'], text=True, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)).strip()
    wasm = Path('trainworld/app/src/wasm')
    for module in ('track', 'demand'):
        (wasm / module).mkdir(parents=True, exist_ok=True)
        (wasm / module / 'sim_bg.wasm').write_text(sim)
        future = os.path.getmtime(wasm / module / 'sim_bg.wasm') + 1
        os.utime(wasm / module / 'sim_bg.wasm', (future, future))
    (wasm / '.sim-tree').write_text(sim)`);
  write(main, 'trainworld/tools/corridor_file.mjs', `import fs from 'node:fs';
if (!fs.existsSync('.tw-trees/round-bench.lock')) throw Error('bench released before WASM copy');
if (process.env.LATE_EDIT) fs.writeFileSync('.tw-trees/t0/trainworld/sim/late', 'keep me');
fs.writeFileSync('copied', 'yes');`);
  write(main, 'trainworld/app/node_modules/typescript/bin/tsc', `const fs = require('fs');
const sim = require('child_process').execFileSync('git', ['rev-parse', 'HEAD:trainworld/sim'], { windowsHide: true }).toString().trim();
if (fs.readFileSync('src/wasm/.sim-tree', 'utf8') !== sim) throw Error('stale bindings');
if (process.env.BAD_TYPES && fs.existsSync('../sim/t1')) process.exit(1);`);
}

async function finish(t, { bad, late, ledgerFailure } = {}) {
  const { main, tree, dir, advance } = repo(t);
  scripts(main);
  advance();
  const workers = (ledgerFailure ? [0] : bad == null ? [0, 1] : [0, 1, 2]).map(i => tree('t' + i));
  if (ledgerFailure) {
    fs.mkdirSync(path.join(main, 'trainworld/notes/landings.jsonl'));
    fs.unlinkSync(path.join(workers[0].dir, 'trainworld/sim/t0'));
    write(workers[0].dir, 'trainworld/docs/one.md');
  } else for (const s of workers) write(s.dir, 'trainworld/app/' + s.name + '.ts');
  const args = workers.flatMap((s, i) => [...(i ? ['--and'] : []), s.name, s.message, '--task', 'T-' + (i + 1), '--outcome', 'ok']);
  const system = Object.fromEntries(Object.entries(process.env).filter(([key]) => /^(path|pathext|systemroot|windir|comspec|temp|tmp|userprofile|localappdata|appdata|programfiles|psmodulepath)$/i.test(key)));
  const env = { ...system, TW_NOPIN: '1', TW_NO_BOARD: '1', TW_PYTHON: pythonExe(), TW_TEST_ROOT: main };
  if (bad === 1) {
    env.BAD_TYPES = '1';
    env.ARCHIVE_FAIL = 'T-1';
  } else if (bad != null) env.FAIL_CHECK = 't' + bad;
  if (late) env.LATE_EDIT = '1';
  const log = path.join(main, 'finish.log');
  const result = await runChild('fixture finish', process.execPath,
    ['trainworld/checks/finish.mjs', 'finish', ...args, '--log', log], { cwd: main, env });
  const trace = fs.existsSync(log) ? fs.readFileSync(log, 'utf8') : '';
  const detail = result.out + trace.slice(-2500);
  return { main, workers, dir, result, trace, detail };
}

test('ledger write failure warns and a lone landing is removed and archived', async t => {
  const { result, trace, detail, workers, main } = await finish(t, { ledgerFailure: true });
  assert.equal(result.code, 0, detail);
  assert.match(trace, /WARNING .*ledger/);
  assert.equal(fs.existsSync(workers[0].dir), false);
  assert.equal(fs.readFileSync(path.join(main, 'archived'), 'utf8').trim(), 'T-1');
});

test('late edits during WASM copy keep the tree, name the files and still archive', async t => {
  const { result, detail, main, workers } = await finish(t, { late: true });
  assert.equal(result.code, 0, detail);
  assert.match(result.out, /trainworld\/sim\/late/);
  assert.equal(fs.readFileSync(path.join(workers[0].dir, 'trainworld/sim/late'), 'utf8'), 'keep me');
  assert.equal(fs.existsSync(workers[1].dir), false);
  assert.deepEqual(fs.readFileSync(path.join(main, 'archived'), 'utf8').trim().split(/\r?\n/), ['T-1', 'T-2']);
});

test('every bench WASM build includes demand on top, prefixes and retry', async t => {
  const { trace, detail } = await finish(t, { bad: 1 });
  const builds = trace.split(/\r?\n/).filter(line => line.startsWith('$ ') && line.includes('agent_cargo.py wasm'));
  assert.ok(builds.length >= 3, detail);
  assert.ok(builds.every(line => line.endsWith('wasm --all')), builds.join('\n'));
});

for (const bad of [0, 1, 2]) test('finish sets aside t' + bad + ' and continues through archiving', async t => {
  const { main, workers, dir, result, trace, detail } = await finish(t, { bad });
  assert.equal(result.code, 1, detail);
  assert.match(result.out, new RegExp('FAILED .* for t' + bad), detail);
  assert.equal(trace.match(/quick check rust tests/g)?.length, bad === 1 ? 2 : 1, detail);
  assert.equal(trace.match(/master is now/g)?.length, 1, detail);
  assert.equal(trace.slice(0, trace.indexOf('landing.lock held')).match(/quick check rust compile/g)?.length, workers.length, detail);
  assert.equal(fs.existsSync(dir + '.lock'), false);
  assert.ok(fs.existsSync(path.join(main, 'copied')), detail);
  const ledger = fs.readFileSync(path.join(main, 'trainworld/notes/landings.jsonl'), 'utf8').trim().split('\n').map(line => JSON.parse(line));
  assert.deepEqual(ledger.map(r => r.tree), workers.filter((_, i) => i !== bad).map(s => s.name));
  for (const row of ledger) assert.equal(git(main, 'log', '-1', '--format=%s', row.commit), 'Land ' + row.tree);
  const archived = fs.readFileSync(path.join(main, 'archived'), 'utf8').trim().split(/\r?\n/);
  for (const [i, s] of workers.entries()) {
    assert.equal(fs.existsSync(s.dir), i === bad, detail);
    assert.equal(archived.includes('T-' + (i + 1)), i !== bad && !(bad === 1 && i === 0), detail);
  }
});

function fixture(t, n = 2) {
  const f = repo(t), { main, dir, tree, advance } = f;
  const base = advance();
  git(main, 'worktree', 'add', '-q', '--detach', dir, base);
  const members = Array.from({ length: n }, (_, i) => tree('t' + i));
  for (const s of members) commitWipAndFlattenMerges(s.dir);
  const runs = path.join(dir, 'trainworld/sim/target/agent-cargo-runs.jsonl');
  fs.mkdirSync(path.dirname(runs), { recursive: true });
  const failed = JSON.stringify({ key: '(full)', exit: 1, failed: ['track::failure'] }) + '\n';
  const calls = [], probes = [], logs = [], aside = [], merges = [];
  let locked = false;
  const turn = { acquireLanding() { locked = true; } };
  const ops = {
    stage(s) {
      commitWipAndFlattenMerges(s.dir);
      return git(s.dir, 'diff', '--name-only', 'master...HEAD').split('\n');
    },
    build: buildLanding,
    check(base, files, owed, approvalsOnly, review) {
      if (approvalsOnly) return { publish: () => review.pins };
      assert.equal(locked, false);
      calls.push(simAt(dir, 'HEAD'));
      const row = ops.fail?.(files);
      if (row) {
        if (row === 'rust tests' && !ops.noRow) fs.appendFileSync(runs, failed);
        throw Object.assign(new Error('failed suite'), { row });
      }
      return { checks: 'passed' };
    },
    probe(input) {
      assert.equal(locked, false);
      probes.push(input);
      return !!ops.fail(input.files);
    },
    jobRefusal() { assert.ok(locked); },
    beforeMerge() {},
    merge(commit, onto) {
      assert.ok(locked);
      assert.equal(simAt(dir, commit), calls.at(-1));
      assert.ok(ffMerge(main, commit, onto).ok);
      merges.push(commit);
      ops.afterMerge?.();
      return true;
    },
    aside(s) { s.aside = true; aside.push(s.name); },
    releaseLanding() { locked = false; },
    tell: msg => logs.push(msg), simAt, notesOnly,
  };
  const publish = tested => landing({ dir, members }, ops).publish(turn, tested);
  const check = () => landing({ dir, members }, ops).testCommit();
  return { ...f, base, members, ops, publish, check, calls, probes, logs, aside, merges, runs, failed, locked: () => locked };
}

const has = (files, i) => files.includes('trainworld/sim/t' + i);
const benchOps = { alive: () => true, wait() { assert.fail('waited for stale owner'); }, holders: () => [], link() {} };

test('reuse clears a stale index lock, staged, unstaged and untracked leftovers, preserving the cache and links', t => {
  const f = fixture(t);
  const indexLock = path.join(git(f.dir, 'rev-parse', '--absolute-git-dir'), 'index.lock');
  write(f.dir, 'trainworld/sim/staged');
  git(f.dir, 'add', 'trainworld/sim/staged');
  write(f.dir, 'trainworld/sim/base.rs', 'dirty');
  write(f.dir, 'trainworld/wiki/read/leftover');
  write(f.dir, 'trainworld/sim/target/warm');
  write(f.main, 'shared/content');
  fs.symlinkSync(path.join(f.main, 'shared'), path.join(f.dir, 'trainworld/data'), 'junction');
  fs.writeFileSync(indexLock, '');
  assert.throws(() => takeBench(f.dir, { ...benchOps, holders: () => ['orphan'] }), /orphan/);
  assert.ok(fs.existsSync(indexLock));
  takeBench(f.dir, benchOps);
  try {
    assert.equal(fs.existsSync(indexLock), false);
    assert.equal(git(f.dir, 'status', '--porcelain'), '');
    assert.ok(fs.existsSync(path.join(f.dir, 'trainworld/sim/target/warm')));
    assert.ok(fs.existsSync(path.join(f.dir, 'trainworld/data/content')));
  } finally { freeBench(f.dir); }
});

test('a reused pid cannot keep an old bench lock alive', t => {
  const f = fixture(t);
  const lock = f.dir + '.lock';
  write(lock, String(process.pid), '');
  const old = new Date(Date.now() - 3600e3);
  fs.utimesSync(path.join(lock, String(process.pid)), old, old);
  takeBench(f.dir, { ...benchOps, alive: pidAlive });
  const marker = path.join(lock, String(process.pid));
  const born = fs.readFileSync(marker, 'utf8');
  assert.ok(Number(born) > 0);
  assert.ok(pidAlive(process.pid, old.getTime() / 1000, born));
  freeBench(f.dir);
  write(lock, String(process.pid), String(Number(born) - 1));
  takeBench(f.dir, { ...benchOps, alive: pidAlive });
  freeBench(f.dir);
});

test('a transient held-save failure gets a top retry and blames nobody', t => {
  const f = fixture(t);
  let first = true;
  f.ops.fail = () => { if (first) { first = false; return 'held saves'; } };
  assert.throws(() => f.publish(), /held saves passed on retry/);
  assert.deepEqual(f.aside, []);
  assert.equal(head(f.main), f.base);
  assert.equal(f.probes.length, 1);
  assert.ok(has(f.probes[0].files, 1));
});

test('a wiki build error names the tree, clears its leftovers and lands the rest', t => {
  const f = fixture(t, 3);
  const errors = [];
  f.ops.aside = (s, e) => { s.aside = true; errors.push([s.name, e.message]); };
  f.ops.build = (s, top) => {
    if (s.name !== 't1') return buildLanding(s, top);
    write(s.dir, 'trainworld/wiki/read/unfinished');
    throw Error('wiki failed');
  };
  const result = f.publish();
  assert.deepEqual(errors, [['t1', 'wiki failed']]);
  assert.deepEqual(result.entries.map(x => x.s.name), ['t0', 't2']);
  assert.equal(git(f.dir, 'status', '--porcelain'), '');
  assert.equal(head(f.main), result.commit);
});

test('a new app commit during a docs-only rebuild cannot reuse the earlier checks', t => {
  const f = fixture(t);
  const tested = f.check();
  write(f.main, 'trainworld/docs/other.md');
  const moved = f.advance();
  f.ops.build = (s, top) => {
    if (s.name === 't0') {
      const worker = f.members[1].dir;
      write(worker, 'trainworld/app/late.ts');
      commitWipAndFlattenMerges(worker);
    }
    return buildLanding(s, top);
  };
  assert.throws(() => f.publish(tested), /t1: tree changed/);
  assert.equal(head(f.main), moved);
});

for (const n of [2, 3, 4]) for (let i = 0; i < n; i++) {
  test(`failure ${i + 1} of ${n} leaves one tested fast-forward`, t => {
    const f = fixture(t, n);
    f.ops.fail = files => has(files, i) && 'rust tests';
    const result = f.publish();
    assert.deepEqual(f.aside, ['t' + i]);
    assert.equal(f.calls.length, 2);
    assert.ok(f.probes.length - 1 <= Math.ceil(Math.log2(n)));
    assert.ok(f.probes.every(p => p.names.join() === 'track::failure'));
    assert.deepEqual(f.merges, [head(f.main)]);
    assert.equal(result.entries.length, n - 1);
    assert.equal(has(result.tw, i), false);
  });
}

test('A needs B, and a failure before publication cannot expose A', t => {
  const f = fixture(t);
  f.ops.fail = files => !has(files, 1) && 'rust tests';
  f.ops.aside(f.members[1]);
  assert.throws(() => f.publish(), /failed suite/);
  assert.equal(head(f.main), f.base);
});

test('interruption after the first squash leaves independent worker tips', t => {
  const f = fixture(t);
  function* interrupted() {
    yield f.members[0];
    assert.equal(git(f.dir, 'log', '-1', '--format=%s'), 'Land t0');
    throw Error('interrupted');
  }
  assert.throws(() => buildChain(f.dir, f.base, interrupted(), buildLanding, f.ops.aside), /interrupted/);
  assert.equal(head(f.main), f.base);
  for (const s of f.members) assert.equal(git(s.dir, 'diff', '--name-only', f.base, 'HEAD'), 'trainworld/sim/' + s.name);
});

test('A and B land as two sentences, approvals together and branches aligned', t => {
  const f = fixture(t);
  f.ops.fail = files => !has(files, 1) && 'rust tests';
  for (const s of f.members) s.pins = [s.name];
  const result = f.publish();
  assert.deepEqual(result.publish(), ['t0', 't1']);
  assert.deepEqual(f.calls, [simAt(f.main, 'HEAD')]);
  assert.equal(git(f.main, 'log', '-2', '--format=%s'), 'Land t1\nLand t0');
  for (const entry of result.entries) {
    alignBranch(entry);
    assert.equal(head(entry.s.dir), entry.commit);
  }
});

test('an edit in a source tree during testing survives and prevents publication', t => {
  const f = fixture(t);
  const tested = f.check();
  write(f.members[1].dir, 'trainworld/sim/late');
  assert.throws(() => f.publish(tested), /t1: tree changed/);
  assert.equal(head(f.main), f.base);
  assert.equal(git(f.members[1].dir, 'show', 'HEAD:trainworld/sim/late'), 'trainworld/sim/late');
});

test('interaction sets aside the later tree and checks prefix approvals', t => {
  const f = fixture(t);
  for (const s of f.members) s.pins = [s.name];
  f.ops.fail = files => has(files, 0) && has(files, 1) && 'held saves';
  f.publish();
  assert.deepEqual(f.aside, ['t1']);
  assert.deepEqual(f.probes.map(p => p.pins), [['t0', 't1'], ['t0']]);
});

for (const mode of ['unsteady', 'old row', 'second failure', 'compile']) {
  test(mode, t => {
    const f = fixture(t);
    f.ops.fail = () => 'rust tests';
    f.ops.noRow = mode === 'old row' || mode === 'compile';
    fs.mkdirSync(path.dirname(f.runs), { recursive: true });
    fs.writeFileSync(f.runs, f.failed);
    if (mode === 'compile') {
      f.ops.fail = files => has(files, 1) && 'rust tests';
      f.publish();
      assert.deepEqual(f.aside, ['t1']);
      assert.ok(f.probes.every(p => p.label === 'rust compile'));
      return;
    }
    if (mode !== 'second failure') f.ops.probe = ({ label }) => {
      assert.equal(label, mode === 'old row' ? 'rust compile' : 'rust tests');
      return false;
    };
    assert.throws(() => f.publish(), mode === 'second failure' ? /failed suite/ : mode === 'old row' ? /compile check passed/ : /track::failure passed/);
    assert.equal(head(f.main), f.base);
    assert.equal(f.aside.length, 0);
    if (mode === 'second failure') {
      assert.match(f.logs.at(-1), /suspect t0, rust tests failed at [0-9a-f]{40}; retest without it failed too \(rust tests\); no tree identified/);
    }
  });
}

test('master simulation movement releases the lock for a fresh suite', t => {
  const f = fixture(t);
  const tested = f.check();
  write(f.main, 'trainworld/sim/other');
  const other = f.advance();
  f.publish(tested);
  assert.equal(f.calls.length, 2);
  assert.notEqual(f.calls[0], f.calls[1]);
  assert.equal(git(f.main, 'rev-parse', 'HEAD^^'), other);
});

for (const mode of ['middle', 'under lock', 'empty']) {
  test('conflict ' + mode, t => {
    const f = fixture(t, 3);
    // In production finish converts git's refusal into an exception via its log.
    f.ops.build = (s, top) => {
      git(s.dir, 'rebase', '-q', top);
      return buildLanding(s, top);
    };
    let tested;
    if (mode === 'middle') {
      for (const s of f.members.slice(0, 2)) {
        write(s.dir, 'trainworld/sim/base.rs', s.name);
        commitWipAndFlattenMerges(s.dir);
      }
    } else {
      tested = f.check();
      for (const s of f.members) if (mode === 'empty' || s.name === 't1') write(f.main, 'trainworld/sim/' + s.name, 'different');
      f.advance();
    }
    const result = f.publish(tested);
    assert.equal(git(f.dir, 'status', '--porcelain'), '');
    if (mode === 'empty') {
      assert.equal(result, null);
      assert.equal(f.locked(), false);
      assert.deepEqual(f.merges, []);
    } else {
      assert.deepEqual(f.aside, ['t1']);
      assert.equal(f.calls.length, tested ? 2 : 1);
      assert.equal(result.entries.length, 2);
    }
  });
}

test('interruption after the fast-forward records both commits and cannot land again', t => {
  const f = fixture(t);
  f.ops.afterMerge = () => { throw Error('interrupted'); };
  assert.throws(() => f.publish(), /interrupted/);
  const tip = head(f.main);
  assert.ok(f.logs.at(-1).includes('t0=' + git(f.main, 'rev-parse', 'HEAD^') + ' t1=' + tip));
  for (const s of f.members) {
    git(s.dir, 'rebase', '-q', 'master');
    assert.equal(head(s.dir), tip);
    assert.equal(git(s.dir, 'diff', '--name-only', 'master'), '');
  }
});

test('bench waits for a live owner, refuses orphans and recovers a stale rebase', t => {
  const f = fixture(t);
  let waited = false;
  const ops = { alive: () => true, wait() { waited = true; freeBench(f.dir); }, holders: () => [], link() {} };
  takeBench(f.dir, ops);
  assert.ok(targetUse(path.dirname(f.runs), Date.now() - 3600000).recent);
  const take = list => takeBench(f.dir, { ...ops, holders: dir => holders(dir, false, () => list) });
  assert.throws(() => take([{ ProcessId: 123, Name: 'python', CommandLine: path.join(f.dir, 'agent_cargo.py') }]), /pid 123/);
  assert.throws(() => take([]), /process listing failed/);
  assert.ok(waited);
  git(f.dir, 'checkout', '--detach', head(f.members[0].dir));
  write(f.main, 'trainworld/sim/t0', 'different');
  assert.throws(() => git(f.dir, 'rebase', f.advance()));
  write(f.dir + '.lock', '123', '');
  takeBench(f.dir, { ...ops, alive: () => false });
  assert.equal(head(f.dir), head(f.members[0].dir));
  assert.equal(git(f.dir, 'status', '--porcelain'), '');
  freeBench(f.dir);
});
