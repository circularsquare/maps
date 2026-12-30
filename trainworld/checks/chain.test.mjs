import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { buildLanding, commitWipAndFlattenMerges, ffMerge, holders, pidAlive, rebaseOnto, stageResolved, workerRefusal } from './agent-tree.mjs';
import { deletedReport, dropDeleted, git, unmergedIn } from './lib/tree-files.mjs';
import { alignBranch, benchName, buildChain, freeBench, takeBench } from './lib/chain.mjs';
import { pendingFile } from './lib/tree-save.mjs';
import { landing } from './lib/landing.mjs';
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
  copy(path.join(checks, 'vite-config.mjs'));
  write(main, 'trainworld/app/vite.config.mjs', 'export default {};');
  write(main, 'trainworld/app/node_modules/vite/index.js', `const { pathToFileURL } = require('node:url');
exports.resolveConfig = () => import(pathToFileURL('vite.config.mjs'));`);
  for (const tool of ['worker_models', 'twpaths', 'master_tests']) copy(path.join(checks, `../tools/${tool}.py`));
  for (const lib of ['shared_lock', 'checkout']) copy(path.join(checks, `../pipeline/${lib}.py`));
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
    assert '--full' in sys.argv and '--force' in sys.argv and Path.cwd().name != 'round-bench'
    assert not (root / 'trainworld/data/work/landing.lock').exists() and not (root / '.tw-trees/round-bench.lock').exists()
    sim = lambda ref: subprocess.check_output(['git', 'rev-parse', ref + ':trainworld/sim'], text=True, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)).strip()
    assert sim('HEAD') == sim('master')
    archived = root / 'archived'
    with open(root / 'tested', 'a') as out:
        print(Path.cwd().name, *(archived.read_text().split() if archived.exists() else []), file=out)
    import master_tests
    failed = ['track::failure'] if os.getenv('FAIL_TESTS') else []
    part = master_tests.needed(sim('HEAD'))
    if part:
        master_tests.record(sim('HEAD'), failed, part=part)
    sys.exit(1 if failed else 0)
if cmd == 'wasm':
    sim = subprocess.check_output(['git', 'rev-parse', 'HEAD:trainworld/sim'], text=True, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)).strip()
    wasm = Path('trainworld/app/src/wasm')
    for module in ('track', 'demand'):
        (wasm / module).mkdir(parents=True, exist_ok=True)
        (wasm / module / 'sim_bg.wasm').write_text(sim)
        future = os.path.getmtime(wasm / module / 'sim_bg.wasm') + 1
        os.utime(wasm / module / 'sim_bg.wasm', (future, future))
    (wasm / '.sim-tree').write_text(sim)`);
  write(main, 'trainworld/tools/inbox.py', `import os
def send(text, roles):
    with open(os.environ['TW_TEST_ROOT'] + '/sent', 'a') as out:
        print(text, file=out)`);
  write(main, 'trainworld/tools/corridor_file.mjs', `import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
if (process.env.NEWER) {
  fs.writeFileSync('trainworld/sim/newer', 'another landing');
  for (const args of [['add', 'trainworld/sim'], ['commit', '-qm', 'newer']]) execFileSync('git', args, { windowsHide: true });
}
else if (!fs.existsSync('.tw-trees/round-bench.lock')) throw Error('bench released before WASM copy');
if (process.env.LATE_EDIT) fs.writeFileSync('.tw-trees/t0/trainworld/sim/late', 'keep me');
fs.writeFileSync('copied', 'yes');`);
  write(main, 'trainworld/app/node_modules/typescript/bin/tsc', `const fs = require('fs');
const sim = require('child_process').execFileSync('git', ['rev-parse', 'HEAD:trainworld/sim'], { windowsHide: true }).toString().trim();
if (fs.readFileSync('src/wasm/.sim-tree', 'utf8') !== sim) throw Error('stale bindings');
if (process.env.BAD_TYPES && fs.existsSync('../sim/t1')) process.exit(1);`);
}

const tested = main => fs.readFileSync(path.join(main, 'tested'), 'utf8').trim().split(/\r?\n/);

test('the production config check fails when the app config throws', async t => {
  const { main } = repo(t);
  scripts(main);
  write(main, 'trainworld/app/vite.config.mjs', 'throw Error("broken fixture config");');
  const result = await runChild('fixture Vite config', process.execPath, ['trainworld/checks/vite-config.mjs'], { cwd: main });
  assert.equal(result.code, 1, result.out);
  assert.match(result.out, /Vite config failed: broken fixture config/);
});

function treeCommand(main, s, command, ...args) {
  return runChild('fixture ' + command, process.execPath, ['trainworld/checks/finish.mjs', command, s.name, ...args],
    { cwd: main, env: { ...workerEnv(s.dir), TW_TEST_ROOT: main, TW_WORKER_RUN: '' } });
}

// docs/orchestrator/handover.md, Handing over
test('remove clears only the named missing registration and new can reuse its name', async t => {
  const { main, tree, advance } = repo(t);
  scripts(main);
  advance();
  const gone = tree('gone'), empty = tree('empty');
  const registered = s => git(main, 'worktree', 'list', '--porcelain').includes('branch refs/heads/' + s.branch);
  for (const s of [gone, empty]) {
    git(s.dir, 'add', 'trainworld/sim');
    git(s.dir, 'commit', '-qm', 'unlanded');
    fs.rmSync(s.dir, { recursive: true });
  }
  fs.mkdirSync(empty.dir);
  for (const s of [gone, empty]) {
    assert.ok(registered(s));
    const tip = git(main, 'rev-parse', s.branch);
    const removed = await treeCommand(main, s, 'remove');
    assert.equal(removed.code, 0, removed.out);
    assert.ok(!registered(s));
    assert.equal(git(main, 'branch', '--list', s.branch), '');
    const patches = path.join(main, 'artifacts/trainworld/tree-patches');
    const day = path.join(patches, fs.readdirSync(patches)[0]);
    const saved = path.join(day, fs.readdirSync(day).find(n => n.startsWith(s.name + '-')));
    assert.equal(git(main, 'bundle', 'list-heads', path.join(saved, 'commits.bundle')), tip + ' refs/heads/' + s.branch);
    const created = await treeCommand(main, s, 'new');
    assert.equal(created.code, 0, created.out);
    assert.equal(head(s.dir), head(main));
  }
});

test('remove refuses work held only by the missing checkout registration', async t => {
  const { main, tree, advance } = repo(t);
  scripts(main);
  advance();
  for (const [name, why] of [['detached', /HEAD outside/], ['staged', /staged changes/], ['pending', /pending changelog/]]) {
    const s = tree(name);
    const admin = git(s.dir, 'rev-parse', '--absolute-git-dir');
    if (name === 'detached') {
      git(s.dir, 'checkout', '-q', '--detach');
      git(s.dir, 'commit', '--allow-empty', '-qm', 'only here');
    } else if (name === 'staged') git(s.dir, 'add', 'trainworld/sim');
    else fs.writeFileSync(pendingFile(s.dir), '["pending"]');
    fs.rmSync(s.dir, { recursive: true });
    const result = await treeCommand(main, s, 'remove');
    assert.equal(result.code, 1, result.out);
    assert.match(result.out, why);
    assert.ok(fs.existsSync(path.join(admin, 'HEAD')));
    assert.equal(git(main, 'branch', '--list', s.branch).slice(-s.branch.length), s.branch);
  }
});

test('remove reports a branch that another checkout still holds', async t => {
  const { main, s } = redRepo(t);
  git(main, 'worktree', 'move', s.dir, path.join(main, 'elsewhere'));
  const result = await treeCommand(main, s, 'remove');
  assert.equal(result.code, 1, result.out);
  assert.match(result.out, /Branch tw\/t0 remains/);
  assert.doesNotMatch(result.out, /removed t0/);
});

async function finish(t, { bad, late, newer, ledgerFailure } = {}) {
  const { main, tree, dir, advance } = repo(t);
  scripts(main);
  advance();
  const workers = (ledgerFailure || newer ? [0] : bad == null ? [0, 1] : [0, 1, 2]).map(i => tree('t' + i));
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
  if (newer) env.NEWER = '1';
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
  assert.deepEqual(tested(main), ['t1 T-1 T-2'], 'one run, in the last tree, after both tasks are archived');
});

test('a newer sim/ landing takes over the full tests', async t => {
  const { result, detail, main, workers } = await finish(t, { newer: true });
  assert.equal(result.code, 0, detail);
  assert.match(result.out, /full Rust tests skipped: a newer sim/);
  assert.equal(fs.existsSync(path.join(main, 'tested')), false);
  for (const s of workers) assert.equal(fs.existsSync(s.dir), false);
});

function redRepo(t) {
  const { main, tree, advance } = repo(t);
  scripts(main);
  advance();
  const s = tree('t0');
  const land = (env, ...more) => runChild('fixture finish', process.execPath, ['trainworld/checks/finish.mjs', 'finish', s.name, s.message, '--no-task', ...more],
    { cwd: main, env: { ...workerEnv(s.dir), TW_TEST_ROOT: main, TW_WORKER_RUN: '', ...env } });
  return { main, s, land, record: path.join(main, 'trainworld/data/work/master-tests.json') };
}

test('an unreadable record refuses a landing, and a failed run after one leaves master red and tells the orchestrator', async t => {
  const { main, s, land, record } = redRepo(t);
  fs.mkdirSync(path.dirname(record), { recursive: true });
  fs.writeFileSync(record, '{half');
  const unread = await land({}, '--fixes-master');
  assert.equal(unread.code, 1, unread.out);
  assert.match(unread.out, /can't tell whether/);
  fs.unlinkSync(record);

  const red = await land({ FAIL_TESTS: '1' });
  assert.equal(red.code, 1, red.out);
  assert.match(red.out, /on master, but the full Rust tests failed on the sim\/ of master \(track::failure\)/);
  assert.ok(red.out.includes(`tree still there: ${s.dir}`), red.out);
  assert.doesNotMatch(red.out, /agent-tree\.mjs remove t0/);
  assert.equal(head(s.dir), head(main));
  assert.match(fs.readFileSync(path.join(main, 'sent'), 'utf8'), /track::failure/);
  assert.match(git(main, 'log', '-1', '--format=%s'), /Land t0/);
  assert.deepEqual(JSON.parse(fs.readFileSync(record, 'utf8')), { [simAt(main, 'master')]: { full: ['track::failure'] } });

  const held = await treeCommand(main, s, 'remove');
  assert.equal(held.code, 1, held.out);
  assert.match(held.out, /kept for the failed full Rust tests/);
  write(s.dir, 'trainworld/sim/repair');
  const repaired = await land({}, '--fixes-master');
  assert.equal(repaired.code, 0, repaired.out);
  assert.equal(fs.existsSync(s.dir), false);
});

test('red master refuses the next sim/ landing until --fixes-master passes', async t => {
  const { main, land, record } = redRepo(t);
  const tip = head(main);
  fs.mkdirSync(path.dirname(record), { recursive: true });
  fs.writeFileSync(record, JSON.stringify({ [simAt(main, 'master')]: ['track::failure'] }));

  const refused = await land({});
  assert.equal(refused.code, 1, refused.out);
  assert.match(refused.out, /no other sim\/ change lands/);
  assert.equal(head(main), tip);

  const fixed = await land({}, '--fixes-master');
  assert.equal(fixed.code, 0, fixed.out);
  assert.match(fixed.out, /full Rust tests passed/);
  assert.deepEqual(JSON.parse(fs.readFileSync(record, 'utf8'))[simAt(main, 'master')], { full: [] });
});

test('a remote pass needs only the local save tests and no GitHub push', async t => {
  const { main, s, land, record } = redRepo(t);
  git(s.dir, 'add', 'trainworld/sim');
  const sim = git(s.dir, 'write-tree', '--prefix=trainworld/sim');
  fs.mkdirSync(path.dirname(record), { recursive: true });
  fs.writeFileSync(record, JSON.stringify({ [sim]: { elsewhere: [] } }));
  const result = await land({});
  assert.equal(result.code, 0, result.out);
  assert.doesNotMatch(result.out, /master not pushed/);
  assert.match(result.out, /full Rust tests passed/);
  assert.equal(simAt(main, 'master'), sim);
  assert.deepEqual(JSON.parse(fs.readFileSync(record, 'utf8'))[sim], { elsewhere: [], saves: [] });
});

for (const bad of [0, 1, 2]) test('finish sets aside t' + bad + ' and continues through archiving', async t => {
  const { main, workers, dir, result, trace, detail } = await finish(t, { bad });
  assert.equal(result.code, 1, detail);
  if (bad === 1) {
    const builds = trace.split(/\r?\n/).filter(line => line.startsWith('$ ') && line.includes('agent_cargo.py wasm'));
    assert.ok(builds.length >= 3, detail);
    assert.ok(builds.every(line => line.endsWith('wasm --all')), builds.join('\n'));
  }
  assert.match(result.out, new RegExp('FAILED .* for t' + bad), detail);
  assert.equal(trace.includes('quick check rust tests'), false, detail);
  assert.equal(tested(main).length, 1, detail);
  assert.equal(trace.match(/master is now/g)?.length, 1, detail);
  assert.equal(trace.slice(0, trace.indexOf('landing.lock held')).match(/quick check rust compile/g)?.length, workers.length + (bad === 1 ? 2 : 1), detail);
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
    build: buildLanding, rebaseOnto,
    check(base, files, approvalsOnly, review) {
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
    tell: msg => logs.push(msg), simAt, tables: () => new Set(),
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

test('records rebase the checked chain once and keep the ledger aligned', t => {
  const f = fixture(t);
  const tested = f.check();
  for (const file of ['TASKS.md', 'ARCHIVE.md', 'DECISIONS.md', 'LINES.md', 'notes/plan.md'])
    write(f.main, 'trainworld/' + file);
  let parent = f.advance();
  f.ops.build = () => assert.fail('rebuilt the tested chain');
  const result = f.publish(tested);
  assert.equal(f.calls.length, 1);
  assert.equal(result.entries.length, f.members.length);
  for (const entry of result.entries) {
    assert.equal(entry.base, parent);
    assert.equal(git(f.main, 'rev-parse', entry.commit + '^'), parent);
    assert.equal(git(f.main, 'log', '-1', '--format=%s', entry.commit), 'Land ' + entry.s.name);
    parent = entry.commit;
  }
  assert.equal(parent, head(f.main));
});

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

test('pidAlive keeps a stored-born owner alive when the Python check fails past 45 minutes', t => {
  const prev = process.env.TW_PYTHON;
  process.env.TW_PYTHON = path.join(os.tmpdir(), 'no-such-python-t7328.exe');
  t.after(() => {
    if (prev === undefined) delete process.env.TW_PYTHON;
    else process.env.TW_PYTHON = prev;
  });
  const old = Date.now() / 1000 - 3600;
  assert.equal(pidAlive(process.pid, old, '12345.67'), true);
  assert.equal(pidAlive(process.pid, old, ''), false);
  assert.equal(pidAlive(process.pid, old, undefined), false);
});

function workerEnv(dir) {
  const system = Object.fromEntries(Object.entries(process.env).filter(([key]) =>
    /^(path|pathext|systemroot|windir|comspec|temp|tmp|userprofile|localappdata|appdata|programfiles|psmodulepath)$/i.test(key)));
  return { ...system, TW_NOPIN: '1', TW_NO_BOARD: '1', TW_PYTHON: pythonExe(), TW_WORKER_RUN: 'run-t7328', TW_WORKER_TREE: dir };
}

test('a changed track rule row lands only with her words or an answered ask, and the ledger keeps them', async t => {
  const { main, tree, advance } = repo(t);
  scripts(main);
  const doc = 'trainworld/docs/track-rules.md', row = (id, rule) => `| ${id} | ${rule} | rule | | none yet |`;
  write(main, doc, row('R1', 'one'));
  write(main, 'trainworld/notes/asks-log.jsonl', [{ event: 'add', id: 'a-2026-12-24-1' }, { event: 'add', id: 'a-2026-12-24-2' },
    { event: 'answer', id: 'a-2026-12-24-2', note: 'yes, keep it' }].map(e => JSON.stringify(e)).join('\n'));
  advance();
  const s = tree('t0');
  fs.unlinkSync(path.join(s.dir, 'trainworld/sim/t0'));
  write(s.dir, doc, row('R1', 'new one'));
  write(main, doc, row('R1', 'one') + '\n' + row('R2', 'from another landing'));
  const base = advance();
  const env = { ...workerEnv(s.dir), TW_TEST_ROOT: main, TW_WORKER_RUN: '' };
  const runAt = (...args) => runChild('fixture finish', process.execPath, ['trainworld/checks/finish.mjs', ...args], { cwd: main, env });
  const finishWith = (...ok) => runAt('finish', 't0', s.message, '--no-task', ...ok);
  for (const refused of [await finishWith(), await finishWith('--rules-ok', ' '), await finishWith('--rules-ok', ' a-2026-12-24-1'), await runAt('land', 't0', s.message)]) {
    assert.equal(refused.code, 1, refused.out);
    assert.match(refused.out, /reworded R1: "one" \(rule\) -> "new one" \(rule\)/);
    assert.doesNotMatch(refused.out, /R2|landing checks/);
  }
  assert.equal(head(main), base);
  const landed = await finishWith('--rules-ok', 'a-2026-12-24-2');
  assert.equal(landed.code, 0, landed.out);
  assert.equal(fs.readFileSync(path.join(main, doc), 'utf8'), row('R1', 'new one') + '\n' + row('R2', 'from another landing') + '\n');
  assert.equal(JSON.parse(fs.readFileSync(path.join(main, 'trainworld/notes/landings.jsonl'), 'utf8')).rulesOk, 'a-2026-12-24-2: yes, keep it');
});

test('a running job refuses a landing before any check starts, and again at the landing itself', async t => {
  const { main, tree, advance } = repo(t);
  scripts(main);
  write(main, 'trainworld/tools/rebuildq.py', `import os, sys
with open('asked', 'a') as out:
    print(sys.stdin.read().split(), file=out)
if len(open('asked').readlines()) >= int(os.environ['BUSY_FROM']):
    print('j1 is running')
    sys.exit(1)`);
  fs.appendFileSync(path.join(main, 'trainworld/tools/close_check.py'), "open('close-checked', 'w').close()\n");
  const base = advance();
  const s = tree('t0');
  fs.unlinkSync(path.join(s.dir, 'trainworld/sim/t0'));
  write(s.dir, 'trainworld/docs/one.md');
  const asked = path.join(main, 'asked'), log = path.join(main, 'finish.log');
  async function refused(from, ...args) {
    fs.rmSync(asked, { force: true });
    const env = { ...workerEnv(s.dir), TW_TEST_ROOT: main, TW_WORKER_RUN: '', BUSY_FROM: String(from) };
    const r = await runChild('fixture landing', process.execPath, ['trainworld/checks/finish.mjs', ...args], { cwd: main, env });
    assert.equal(r.code, 1, r.out);
    assert.match(r.out, /j1 is running/);
    assert.equal(head(main), base);
    assert.deepEqual(fs.readFileSync(asked, 'utf8').trim().split(/\r?\n/), Array(from).fill("['trainworld/docs/one.md']"), r.out);
    return r.out;
  }
  const finishArgs = ['finish', 't0', s.message, '--task', 'T-1', '--outcome', 'ok', '--log', log];
  await refused(1, ...finishArgs);
  assert.doesNotMatch(fs.readFileSync(log, 'utf8'), /running landing checks/);
  assert.equal(fs.existsSync(path.join(main, 'close-checked')), false);
  assert.doesNotMatch(await refused(1, 'land', 't0', s.message), /running landing checks/);
  await refused(2, ...finishArgs);
  assert.match(fs.readFileSync(log, 'utf8'), /running landing checks/);
  assert.ok(fs.existsSync(path.join(main, 'close-checked')));
});

test('rebase prints deleted-on-master diff and continue hint; plain continue keeps it', async t => {
  const { main, tree, advance } = repo(t);
  scripts(main);
  write(main, 'trainworld/sim/gone.rs', 'line1\nline2');
  advance();
  const s = tree('t0');
  write(s.dir, 'trainworld/sim/gone.rs', 'line1-edited\nline2');
  git(s.dir, 'add', 'trainworld');
  git(s.dir, 'commit', '-qm', 'edit gone');
  fs.unlinkSync(path.join(main, 'trainworld/sim/gone.rs'));
  git(main, 'rm', '-q', 'trainworld/sim/gone.rs');
  git(main, 'commit', '-qm', 'delete gone on master');
  const env = workerEnv(s.dir);
  const runAt = (...args) => runChild('agent-tree ' + args[0], process.execPath, ['trainworld/checks/agent-tree.mjs', ...args], { cwd: main, env });

  const keepStop = await runAt('rebase', 't0');
  assert.equal(keepStop.code, 1, keepStop.out);
  assert.match(keepStop.out, /Deleted on master/);
  assert.match(keepStop.out, /-line1\r?\n\+line1-edited/);
  assert.match(keepStop.out, /node trainworld\/checks\/agent-tree\.mjs continue t0 --take-deleted trainworld\/sim\/gone\.rs/);
  assert.match(keepStop.out, /port any needed change after the rebase ends; ask the orchestrator if refused/);
  assert.match(keepStop.out, /Plain `continue t0` brings back the file master deleted\./);
  const refused = await runAt('delete', 't0', 'trainworld/sim/gone.rs');
  assert.notEqual(refused.code, 0);
  assert.match(refused.out, /continue t0 --take-deleted trainworld\/sim\/gone\.rs/);
  const keepDone = await runAt('continue', 't0');
  assert.equal(keepDone.code, 0, keepDone.out);
  assert.equal(fs.readFileSync(path.join(s.dir, 'trainworld/sim/gone.rs'), 'utf8'), 'line1-edited\nline2\n');
});

test('multi-commit and multi-file deleted-on-master conflicts, quoting, diff cap, skip guard and non-trainworld path', async t => {
  const { main, tree, advance } = repo(t);
  scripts(main);
  const long = Array.from({ length: 100 }, (_, i) => `row-${i}`).join('\n');
  write(main, 'trainworld/sim/a.rs', long);
  write(main, 'trainworld/sim/a b.rs', 'space-v0');
  write(main, 'outside.txt', 'out-v0');
  git(main, 'add', 'outside.txt');
  advance();
  const s = tree('t0');
  const b1 = long.replaceAll('row-', 'b1-');
  write(s.dir, 'trainworld/sim/a.rs', b1);
  write(s.dir, 'trainworld/sim/a b.rs', 'space-b1');
  write(s.dir, 'trainworld/sim/keep.rs', 'kept');
  git(s.dir, 'add', 'trainworld');
  git(s.dir, 'commit', '-qm', 'first edit');
  const firstSha = git(s.dir, 'rev-parse', '--short', 'HEAD');
  write(s.dir, 'trainworld/sim/a.rs', b1.replace('b1-99', 'b2-99'));
  git(s.dir, 'add', 'trainworld');
  git(s.dir, 'commit', '-qm', 'second edit');
  git(main, 'rm', '-q', 'trainworld/sim/a.rs', 'trainworld/sim/a b.rs', 'outside.txt');
  git(main, 'commit', '-qm', 'delete all three');
  const env = workerEnv(s.dir);
  const runAt = (...args) => runChild('agent-tree ' + args[0], process.execPath, ['trainworld/checks/agent-tree.mjs', ...args], { cwd: main, env });

  const stop1 = await runAt('rebase', 't0');
  assert.equal(stop1.code, 1, stop1.out);
  assert.match(stop1.out, /-row-0/);
  assert.match(stop1.out, /more lines; run `git diff :1:trainworld\/sim\/a\.rs :3:trainworld\/sim\/a\.rs`/);
  assert.match(stop1.out, /\+space-b1/);
  assert.match(stop1.out, /continue t0 --take-deleted "trainworld\/sim\/a b\.rs" --take-deleted trainworld\/sim\/a\.rs/);
  assert.match(stop1.out, /Plain `continue t0` brings back the files master deleted\./);

  const stop2 = await runAt('continue', 't0', '--take-deleted', 'trainworld/sim/a.rs', '--take-deleted', 'trainworld/sim/a b.rs');
  assert.equal(stop2.code, 1, stop2.out);
  assert.match(stop2.out, /took master's deletion of trainworld\/sim\/a\.rs/);
  assert.match(stop2.out, new RegExp(`more lines omitted; run \`git show ${firstSha} -- trainworld\\/sim\\/a\\.rs\` to see all`));
  assert.match(stop2.out, /\+b2-99/);
  assert.doesNotMatch(stop2.out, /\+b1-0/);
  assert.match(stop2.out, /continue t0 --take-deleted trainworld\/sim\/a\.rs/);

  // Porting into an unstaged tracked file before an empty skip must refuse instead of wiping it,
  // and hand edits made to the deleted file since the stop must be printed before removal.
  write(s.dir, 'trainworld/sim/keep.rs', 'ported edit');
  write(s.dir, 'trainworld/sim/a.rs', b1.replace('b1-99', 'hand-edit'));
  const refused = await runAt('continue', 't0', '--take-deleted', 'trainworld/sim/a.rs');
  assert.equal(refused.code, 1, refused.out);
  assert.match(refused.out, new RegExp(`working-tree edits since the rebase stopped[\\s\\S]*\\+hand-edit`));
  assert.match(refused.out, /would discard unstaged edits to trainworld\/sim\/keep\.rs/);
  assert.equal(fs.readFileSync(path.join(s.dir, 'trainworld/sim/keep.rs'), 'utf8'), 'ported edit\n');
  assert.equal(fs.existsSync(path.join(s.dir, 'trainworld/sim/a.rs')), false);

  // Restoring the unstaged edit lets the empty skip finish cleanly.
  write(s.dir, 'trainworld/sim/keep.rs', 'kept');
  const done = await runAt('continue', 't0');
  assert.equal(done.code, 0, done.out);
  assert.equal(fs.existsSync(path.join(s.dir, 'trainworld/sim/a.rs')), false);
  assert.equal(fs.existsSync(path.join(s.dir, 'trainworld/sim/a b.rs')), false);
  assert.equal(fs.readFileSync(path.join(s.dir, 'trainworld/sim/keep.rs'), 'utf8'), 'kept\n');

  // Outside trainworld/ shows the diff without suggesting an unusable --take-deleted command.
  const sOut = tree('t1');
  git(sOut.dir, 'reset', '-q', '--hard', 'master~1');
  write(sOut.dir, 'outside.txt', 'out-edited');
  git(sOut.dir, 'add', 'outside.txt');
  git(sOut.dir, 'commit', '-qm', 'edit outside');
  assert.throws(() => git(sOut.dir, 'rebase', 'master'));
  const report = deletedReport(sOut.dir, ['outside.txt']);
  assert.match(report, /\+out-edited/);
  assert.doesNotMatch(report, /--take-deleted/);
  git(sOut.dir, 'rebase', '--abort');
});

test('take-deleted validates worker boundary, DU state, diff failure, rename note, links, batch atomicity and merge refusal', async t => {
  const env = { TW_WORKER_RUN: 'run-a', TW_WORKER_TREE: 'C:/m/.tw-trees/mine' };
  assert.equal(workerRefusal(env, 'continue', 'mine', ['--take-deleted', 'trainworld/sim/a.rs']), null);
  assert.equal(workerRefusal(env, 'continue', 'mine', ['--take-deleted', 'trainworld/sim/a.rs', '--take-deleted', 'trainworld/sim/b.rs']), null);
  for (const [cmd, name, rest] of [
    ['continue', 'mine', ['--take-deleted']],
    ['continue', 'mine', ['--take-deleted', '--force']],
    ['continue', 'mine', ['--take-deleted', 'trainworld/sim/a.rs', '--force']],
    ['continue', 'mine', ['--take-deleted', 'trainworld/sim/a.rs', 'extra']],
    ['continue', 'other', ['--take-deleted', 'trainworld/sim/a.rs']],
    ['rebase', 'mine', ['--take-deleted', 'trainworld/sim/a.rs']],
  ]) assert.ok(workerRefusal(env, cmd, name, rest), `${cmd} ${name} ${rest.join(' ')}`);

  const { main, tree, advance } = repo(t);
  scripts(main);
  advance();
  const s = tree('t0');
  const blob = text => execFileSync('git', ['-C', s.dir, 'hash-object', '-w', '--stdin'], { input: text, encoding: 'utf8', windowsHide: true }).trim();
  const du0 = blob('du-v0\n'), duB = blob('du-branch\n'), uu0 = blob('uu-v0\n'), uuM = blob('uu-master\n'), uuB = blob('uu-branch\n');
  const ud0 = blob('ud-v0\n'), udM = blob('ud-master\n'), same = blob('same\n');
  const indexInfo = [
    `100644 ${du0} 1\ttrainworld/sim/du.rs`, `100644 ${duB} 3\ttrainworld/sim/du.rs`,
    `100644 ${uu0} 1\ttrainworld/sim/uu.rs`, `100644 ${uuM} 2\ttrainworld/sim/uu.rs`, `100644 ${uuB} 3\ttrainworld/sim/uu.rs`,
    `100644 ${ud0} 1\ttrainworld/sim/ud.rs`, `100644 ${udM} 2\ttrainworld/sim/ud.rs`,
    `100644 ${same} 1\ttrainworld/sim/same.rs`, `100644 ${same} 3\ttrainworld/sim/same.rs`,
  ].join('\n') + '\n';
  execFileSync('git', ['-C', s.dir, 'update-index', '--index-info'], { input: indexInfo, windowsHide: true });
  write(s.dir, 'trainworld/sim/du.rs', 'du-branch');
  write(s.dir, 'trainworld/sim/uu.rs', '<<<<<<< HEAD\nuu-master\n=======\nuu-branch\n>>>>>>> b');
  write(s.dir, 'trainworld/sim/same.rs', 'same');
  fs.symlinkSync(main, path.join(s.dir, 'trainworld/link'), 'junction');
  const dropped = [];
  for (const bad of ['trainworld/sim/uu.rs', 'trainworld/sim/ud.rs', 'trainworld/sim/none.rs', '../x', 'outside.rs', 'trainworld/link/du.rs']) {
    assert.throws(() => stageResolved(s.dir, ['trainworld/sim/du.rs', bad], m => dropped.push(m)),
      /not a deleted-on-master|relative file|through a link/, bad);
    assert.equal(dropped.length, 0);
    assert.ok(unmergedIn(s.dir).some(([st, rel]) => st === 'DU' && rel === 'trainworld/sim/du.rs'));
  }
  // A diff failure in dropDeleted must throw before removing the file.
  assert.throws(() => dropDeleted(s.dir, [['DU', 'trainworld/sim/no-stage.rs']], ['trainworld/sim/no-stage.rs'], m => dropped.push(m)));
  assert.equal(dropped.length, 0);
  // Valid DU drops (and pure rename warns) while marked UU remains in marked.
  assert.deepEqual(stageResolved(s.dir, ['trainworld/sim/du.rs', 'trainworld/sim/same.rs'], m => dropped.push(m)), ['trainworld/sim/uu.rs']);
  assert.equal(dropped.length, 2);
  assert.match(dropped[0], /\+du-branch/);
  assert.match(dropped[1], /no content diff from base; if this file was renamed/);
  assert.equal(fs.existsSync(path.join(s.dir, 'trainworld/sim/du.rs')), false);
  assert.equal(fs.existsSync(path.join(s.dir, 'trainworld/sim/same.rs')), false);

  // --take-deleted is refused during a merge (MERGE_HEAD).
  fs.writeFileSync(path.join(git(s.dir, 'rev-parse', '--absolute-git-dir'), 'MERGE_HEAD'), head(main) + '\n');
  const mergeRun = await runChild('agent-tree continue merge', process.execPath,
    ['trainworld/checks/agent-tree.mjs', 'continue', 't0', '--take-deleted', 'trainworld/sim/du.rs'],
    { cwd: main, env: workerEnv(s.dir) });
  assert.equal(mergeRun.code, 1, mergeRun.out);
  assert.match(mergeRun.out, /only for a rebase/);
});

// docs/orchestrator/handover.md, Handing over
test('remove keeps the worktree on save failure and saves before deleting it on retry', async t => {
  const { main, s } = redRepo(t);
  const remove = () => treeCommand(main, s, 'remove');
  const patches = path.join(main, 'artifacts/trainworld/tree-patches');
  write(main, 'artifacts/trainworld/tree-patches', 'blocked');
  const failed = await remove();
  assert.equal(failed.code, 1, failed.out);
  assert.ok(fs.existsSync(path.join(s.dir, 'trainworld/sim/t0')));
  fs.unlinkSync(patches);
  const done = await remove();
  assert.equal(done.code, 0, done.out);
  assert.ok(!fs.existsSync(s.dir));
  const day = path.join(patches, fs.readdirSync(patches)[0]);
  const saved = path.join(day, fs.readdirSync(day)[0]);
  assert.equal(fs.readFileSync(path.join(saved, 'files/trainworld/sim/t0'), 'utf8').trim(), 'trainworld/sim/t0');
});

// docs/orchestrator/handover.md, Handing over
test('a worker tree refuses --temp, a new process, and an edit between saving and deletion', async t => {
  const { main, s } = redRepo(t);
  const file = path.join(s.dir, 'trainworld/sim/t0');
  write(main, 'trainworld/tools/ops/live_trees.py', `from pathlib import Path
import sys
assert '--processes' in sys.argv
print('{"t0":"running process"}' if Path('artifacts/trainworld/tree-patches').is_dir() else '{}')`);
  async function refused(reason, ...args) {
    const result = await treeCommand(main, s, 'remove', ...args);
    assert.equal(result.code, 1, result.out);
    assert.match(result.out, reason);
    assert.ok(fs.existsSync(file));
  }
  await refused(/--temp is only for/, '--temp');
  await refused(/running process/);
  write(main, 'trainworld/tools/ops/live_trees.py', `from pathlib import Path
calls = Path('calls')
if calls.exists():
    Path('.tw-trees/t0/trainworld/sim/t0').write_text('late edit')
calls.touch()
print('{}')`);
  await refused(/changed after saving/);
  assert.equal(fs.readFileSync(file, 'utf8'), 'late edit');
});
