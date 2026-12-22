// node --test trainworld/checks/landings.test.mjs
import assert from 'node:assert/strict';
import test from 'node:test';
import { execFileSync, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { commitWipAndFlattenMerges, ffMerge, preflight, settleText, stageResolved, trackRulesNotice, workerRefusal } from './agent-tree.mjs';
import { pythonExe } from './cores.mjs';
import { restarts, worldTables } from './landing-checks.mjs';
import { gitRaw } from './lib/tree-files.mjs';
import { RUST_QUOTED } from './track-rules.mjs';
import { changedFiles, ignoredByMaster } from './line-limit.mjs';
import { appendLedger, dayLine, readLedger } from './landings.mjs';
import { startCloseChecks, joinCloseChecks } from './lib/close-checks.mjs';

test('close checks accept early answers, record goal trades and refuse a crash despite a stale pass', async t => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'close-round-'));
  t.after(() => fs.rmSync(root, { recursive: true, force: true }));
  const tools = path.join(root, 'trainworld/tools'), folder = path.join(root, 'artifacts/trainworld/gemini');
  for (const dir of [tools, folder]) fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(path.join(folder, 'close-third-T-3-result.json'), '{"code":0,"message":"old"}');
  fs.writeFileSync(path.join(tools, 'close_check.py'), `
    const args = process.argv, result = args[args.indexOf('--result') + 1];
    if (args.includes('T-3')) process.exit(1);
    const message = args.includes('--skip') ? 'skipped' : args[args.indexOf('--goal-ok') + 1];
    require('node:fs').writeFileSync(result, JSON.stringify({ code: 0, message }));
  `);
  const first = { dir: root, name: 'first', closeCheck: { 'T-1': null }, 'no-close-check': 'test' };
  const second = { dir: root, name: 'second', closeCheck: { 'T-2': null }, 'goal-ok': 'approved', message: 'land' };
  const third = { dir: root, name: 'third', closeCheck: { 'T-3': null } };
  await startCloseChecks([first, second, third], root, process.execPath);
  const lines = [], tell = line => lines.push(line);
  await joinCloseChecks(first, tell);
  await joinCloseChecks(second, tell);
  assert.deepEqual(lines, ['T-1: skipped', 'T-2: approved']);
  assert.equal(second.message, 'land\n\nT-2: approved');
  await assert.rejects(joinCloseChecks(third, tell), /T-3 refused: no close check result/);
});

const repo = fileURLToPath(new URL('../../', import.meta.url));
const tables = worldTables(repo);

test('the first relevant path depends on the landing and its gates', () => {
  const docs = ['trainworld/notes/asks.json', 'trainworld/docs/map.svg', 'trainworld/wiki/read/index.html',
    'trainworld/TASKS.md', 'trainworld/GOALS.md', 'README.md', 'trainworld/changelog/next.json',
    '.claude/x', '.agents/x', 'other/notes/data'];
  const borders = 'trainworld/pipeline/borders.json', registry = 'trainworld/app/src/game/registry.json';
  assert.ok(tables.has(borders) && tables.has(registry));
  for (const area of ['sim/src', 'app/src', 'pipeline', 'tools', 'board']) {
    const own = ['trainworld/' + area + '/new', 'trainworld/notes/shared.md'];
    const source = area.endsWith('/src');
    assert.equal(restarts(docs, own, tables), undefined);
    function check(file, counts, deletes = false) {
      assert.equal(restarts([...docs, file, ...docs], own, tables, deletes), counts ? file : undefined, area + ' ' + file);
    }
    for (const file of [...own, 'trainworld/app/src/game/countryIncome.json', 'trainworld/pipeline/readsave.py',
      'trainworld/pipeline/other.json', 'trainworld/app/main.ts', 'trainworld/sim/README.md',
      'trainworld/checks/gates.mjs', 'trainworld/docs-old/map.svg', 'trainworld/new', 'README.md.js',
      'trainworld/tools/agent_cargo.py', 'trainworld/tools/progress.py', 'trainworld/tools/twpaths.py', 'trainworld/tools/win_pin.py'])
      check(file, true);
    check(borders, area === 'pipeline');
    check(registry, area === 'app/src' || area === 'pipeline');
    check('trainworld/docs/track-rules.md', source);
    for (const file of ['tools/a.py', 'board/a.js', 'mcp/a.mjs', 'research/a.ts', 'pipeline/a.py']) {
      check('trainworld/' + file, !source);
      check('trainworld/' + file, true, true);
    }
    check('trainworld/pipeline/a.ps1', !source, true);
    check('trainworld/notes/a.py', false, true);
    check('trainworld/docs/a.css', true, true);
  }
});

function activeRust(text) {
  // Braces in strings and comments must not end an ignored test early.
  const code = text.replace(RUST_QUOTED, token => ' '.repeat(token.length));
  let start = 0, active = '';
  for (const match of code.matchAll(/#\s*\[\s*ignore\b[^\]]*\]/g)) {
    const body = code.indexOf('{', match.index);
    assert.ok(body >= 0);
    active += text.slice(start, match.index);
    let depth = 1;
    start = body + 1;
    while (depth && start < code.length) {
      if (code[start] === '{') depth++;
      if (code[start] === '}') depth--;
      start++;
    }
    assert.equal(depth, 0);
  }
  return active + text.slice(start);
}

test('external source inputs restart checks except stamped Rust world tables', () => {
  const tracked = new Set(gitRaw(repo, 'ls-files', '-z').split('\0'));
  const seen = new Set();
  for (const area of ['sim', 'app']) {
    const base = 'trainworld/' + area + '/src';
    for (const file of tracked) {
      if (!file.startsWith(base + '/')) continue;
      if (file.startsWith(base + '/i18n/') || !(area === 'sim' ? /\.rs$/ : /\.tsx?$/).test(file)) continue;
      const source = fs.readFileSync(path.join(repo, file), 'utf8');
      const text = area === 'sim' ? activeRust(source) : source;
      const inputs = area === 'sim'
        ? /"(?:\{root\}\/|(?:\/?(?:\.\.\/)+))([\w./-]+)"/g
        : /(?:\bfrom\s*|\bimport\s*\(?\s*)["'](\.[^"']+)["']/g;
      for (const [, input] of text.matchAll(inputs)) {
        const target = area === 'sim' ? path.posix.join('trainworld', input)
          : path.posix.join(path.posix.dirname(file), input);
        if (target.startsWith(base + '/') && !tables.has(target)) continue;
        if (!tracked.has(target)) continue;
        seen.add(area + ' ' + target);
        if (area === 'sim' && tables.has(target)) continue;
        assert.equal(restarts([target], [file], tables), target, file + ' reads ' + target);
      }
    }
  }
  for (const input of ['sim trainworld/pipeline/readsave.py', 'sim trainworld/pipeline/borders.json',
    'sim trainworld/app/src/game/countryIncome.json', 'app trainworld/pipeline/longhaul.json', 'app trainworld/app/src/game/registry.json'])
    assert.ok(seen.has(input), input);
});

test('dry rounds never land and each non-simulation turn releases its lock', async (t) => {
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
  const round = dry => {
    const events = [];
    runLandingRound(names, {
      names, dry,
      onTree(name, { acquireLanding }) {
        assert.equal(fs.existsSync(lock), false);
        acquireLanding(false, name);
        assert.equal(JSON.parse(fs.readFileSync(lock, 'utf8')).pid, process.pid);
        events.push('land ' + name);
      },
    });
    assert.equal(fs.existsSync(lock), false);
    return events;
  };
  assert.deepEqual(round(false), names.map(n => 'land ' + n));
  assert.deepEqual(round(true), []);
});

test('an old WASM marker is skipped while its owner lives and deleted once its id is reused', async (t) => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'wasm-marker-'));
  const env = { TW_PYTHON: pythonExe(), TW_TEST_ROOT: root, PYTHONPATH: root };
  const previous = Object.fromEntries(Object.keys(env).map((k) => [k, process.env[k]]));
  t.after(() => {
    for (const [k, v] of Object.entries(previous)) if (v === undefined) delete process.env[k]; else process.env[k] = v;
    fs.rmSync(root, { recursive: true, force: true });
  });
  Object.assign(process.env, env);
  const { wasmMarkers } = await import('./agent-tree.mjs?wasm-marker');
  const marker = path.join(root, 'trainworld/data/work/wasm-rebuild', `${process.pid}.json`);
  fs.mkdirSync(path.dirname(marker), { recursive: true });
  fs.writeFileSync(marker, JSON.stringify({ pid: process.pid, t: 1 }));
  const old = new Date(Date.now() - 50 * 60e3);
  fs.utimesSync(marker, old, old);
  // this process is younger than the marker, so Python is told it started long before
  const site = path.join(root, 'sitecustomize.py');
  fs.writeFileSync(site, `import sys\nsys.path.insert(0, ${JSON.stringify(repo)})\nimport cores\ncores.born = lambda pid: 0.0\n`);
  assert.deepEqual(wasmMarkers(), []);
  assert.ok(fs.existsSync(marker));
  fs.rmSync(site);
  assert.deepEqual(wasmMarkers(), []);
  assert.equal(fs.existsSync(marker), false);
});

test('continue stages only resolved conflicts and checks the staged version on retry', (t) => {
  const cwd = fs.mkdtempSync(path.join(os.tmpdir(), 'continue-'));
  t.after(() => fs.rmSync(cwd, { recursive: true, force: true }));
  const git = (args, input) => execFileSync('git', args, { cwd, input, encoding: 'utf8', windowsHide: true }).trim();
  const write = (name, text) => fs.writeFileSync(path.join(cwd, name), text);
  git(['init', '-q']);
  const blob = (text) => git(['hash-object', '-w', '--stdin'], text);
  const ours = blob('ours'), theirs = blob('theirs');
  const names = ['résolu [1]', 'pending', 'deleted'];
  git(['update-index', '--index-info'], names.map((name) =>
    `100644 ${ours} 2\t${name}\n100644 ${theirs} 3\t${name}\n`).join('') +
    `100644 ${blob('<<<<<<< HEAD\n')} 0\tstaged\n`);
  write('résolu [1]', 'resolved');
  write('pending', 'ours\r\n=======\r\ntheirs');
  write('staged', 'different working copy');
  write('unrelated', 'leave alone');
  assert.deepEqual(stageResolved(cwd), ['pending', 'staged']);
  assert.equal(git(['show', ':résolu [1]']), 'resolved');
  assert.equal(git(['ls-files', 'deleted', 'unrelated']), '');
  assert.equal(git(['show', ':2:pending']), 'ours');
  write('pending', 'finished');
  git(['add', 'staged']);
  assert.deepEqual(stageResolved(cwd), []);
  assert.equal(git(['ls-files', '-u']), '');
});

test('rebase merges neighbouring track rules by id and leaves disputed rows and prose unresolved', (t) => {
  const cwd = fs.mkdtempSync(path.join(os.tmpdir(), 'rule-conflict-'));
  t.after(() => fs.rmSync(cwd, { recursive: true, force: true }));
  const git = (args, input) => execFileSync('git', args, { cwd, input, encoding: 'utf8', windowsHide: true }).trim();
  git(['init', '-q']);
  const file = 'trainworld/docs/track-rules.md';
  fs.mkdirSync(path.dirname(path.join(cwd, file)), { recursive: true });
  const row = (id, rule) => `| ${id} | ${rule} | rule | code | check |\n`;
  const one = row('R1', 'one'), two = row('R2', 'two');
  const a = row('R1', 'new one'), b = row('R2', 'new two'), added = row('R3', 'insert');
  const merge = (left, right, ancestor = '') => {
    const entries = [one + two, left, right].map((body, i) => {
      const hash = git(['hash-object', '-w', '--stdin'], body);
      return `100644 ${hash} ${i + 1}\t${file}\n`;
    });
    git(['update-index', '--index-info'], entries.join(''));
    fs.writeFileSync(path.join(cwd, file),
      `Clean edit\n<<<<<<< HEAD\n${left}${ancestor}=======\n${right}>>>>>>> branch\n`.replaceAll('\n', '\r\n'));
    return settleText(cwd, file)?.text.replaceAll('\r\n', '\n');
  };
  assert.equal(merge(a + two, one + b), 'Clean edit\n' + a + b);
  assert.equal(merge(a + two, one + b, '||||||| base\n' + one + two), 'Clean edit\n' + a + b);
  assert.equal(merge(a + two, one + added + b), 'Clean edit\n' + a + added + b);
  assert.equal(merge(a + added + two, one + b), 'Clean edit\n' + a + added + b);
  assert.equal(merge(two, one + b), 'Clean edit\n' + b);
  assert.equal(merge(a + two, a), 'Clean edit\n' + a);
  assert.equal(merge(a + two, row('R1', 'other') + two), undefined);
  assert.equal(merge(a + two, two), undefined);
  assert.equal(merge('Heading\n' + one, 'Other\n' + one), undefined);
});

test('growth in rule rows or words prompts a direct alert with both landed counts', (t) => {
  const cwd = fs.mkdtempSync(path.join(os.tmpdir(), 'landing-rules-'));
  t.after(() => fs.rmSync(cwd, { recursive: true, force: true }));
  const git = (...args) => execFileSync('git', args, { cwd, encoding: 'utf8', windowsHide: true }).trim();
  git('init', '-q');
  const file = 'trainworld/docs/track-rules.md';
  fs.mkdirSync(path.dirname(path.join(cwd, file)), { recursive: true });
  const snapshot = (text) => {
    fs.writeFileSync(path.join(cwd, file), text);
    git('add', file);
    return git('write-tree');
  };
  const base = snapshot('one | two');
  const longer = snapshot('one | two\nthree');
  const same = snapshot('three\t| four');
  const notice = trackRulesNotice(cwd, base, longer);
  assert.match(notice, /Tell Anita .*docs\/track-rules\.md grew from 3 to 4 words/);
  assert.match(notice, /0 to 0 rule rows/);
  const compact = snapshot('|R1|x|rule||none yet|');
  const expanded = snapshot('|R1|x|rule||none yet|\n|E1|y|exception to R1||none yet|');
  assert.match(trackRulesNotice(cwd, base, compact), /Tell Anita .*grew from 0 to 1 rule rows \(3 to 2 words\)/);
  assert.match(trackRulesNotice(cwd, compact, expanded), /grew from 1 to 2 rule rows \(2 to 6 words\)/);
  assert.match(trackRulesNotice(cwd, compact, base), /grew from 2 to 3 words \(1 to 0 rule rows\)/);
  assert.match(trackRulesNotice(cwd, longer, same), /0 to 0 rule rows \(4 to 3 words\)/);
  assert.match(trackRulesNotice(cwd, base, same), /0 to 0 rule rows \(3 to 3 words\)/);
  const replaced = snapshot('|R1|z|rule||none yet|\n|D2|d|divergence||none yet|');
  const plans = path.join(cwd, 'trainworld/notes');
  fs.mkdirSync(plans);
  fs.writeFileSync(path.join(plans, 'T-1-plan.md'), 'R10 E10 D20');
  const finish = { tasks: ['T-1'], left: [{ id: 'T-2' }] };
  const report = () => trackRulesNotice(cwd, expanded, replaced, finish, cwd);
  assert.match(report(), /2 to 2 rule rows .*changed R1 \(z\), removed E1 \(y\), added D2 \(d\)/);
  fs.writeFileSync(path.join(plans, 'T-1-plan.md'), 'Change R1.');
  fs.writeFileSync(path.join(plans, 'T-2-plan.md'), 'Remove E1.');
  assert.match(report(), /plan did not list added D2 \(d\)/);
  fs.writeFileSync(path.join(plans, 'other-plan.md'), 'Add D2.');
  finish.notes = 'notes/other-plan.md';
  assert.doesNotMatch(report(), /did not list/);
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

test('workers run only own-tree commands with the required arguments', () => {
  const env = { TW_WORKER_RUN: 'run-a', TW_WORKER_TREE: 'C:/m/.tw-trees/mine' };
  for (const sub of ['rebase', 'continue']) assert.equal(workerRefusal(env, sub, 'mine', []), null);
  for (const sub of ['restore', 'delete']) {
    assert.equal(workerRefusal(env, sub, 'mine', ['trainworld/x']), null);
    assert.ok(workerRefusal(env, sub, 'mine', []));
    assert.ok(workerRefusal(env, sub, 'other', ['trainworld/x']));
  }
  for (const [cmd, name, rest] of [['finish', 'mine', []], ['remove', 'other', []], ['new', 'x', []], ['rebase', 'other', []],
    ['rebase', 'mine', ['--force']], ['park', undefined, []]]) assert.ok(workerRefusal(env, cmd, name, rest), cmd);
  assert.ok(workerRefusal({ TW_WORKER_RUN: 'run-a' }, 'rebase', '', []));
  assert.equal(workerRefusal({}, 'finish', 'mine', []), null);
  const script = fileURLToPath(new URL('./agent-tree.mjs', import.meta.url));
  const r = spawnSync(process.execPath, [script, 'remove', 'other'], { encoding: 'utf8', windowsHide: true, env: { ...process.env, ...env } });
  assert.equal(r.status, 2, r.stderr);
  assert.match(r.stderr, /a worker runs only rebase, continue, restore or delete/);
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

function ffRepo(t) {
  const cwd = fs.mkdtempSync(path.join(os.tmpdir(), 'ff-merge-'));
  t.after(() => fs.rmSync(cwd, { recursive: true, force: true }));
  const git = (...args) => execFileSync('git', ['-c', 'user.name=t', '-c', 'user.email=t@t', ...args],
    { cwd, encoding: 'utf8', windowsHide: true }).trim();
  git('init', '-q', '-b', 'master');
  fs.writeFileSync(path.join(cwd, 'a.txt'), 'base\n');
  git('add', 'a.txt');
  git('commit', '-q', '-m', 'base');
  const base = git('rev-parse', 'master');
  git('checkout', '-q', '-b', 'tw/feat');
  fs.writeFileSync(path.join(cwd, 'feat.txt'), 'feat\n');
  git('add', 'feat.txt');
  git('commit', '-q', '-m', 'feat');
  const tip = git('rev-parse', 'HEAD');
  git('checkout', '-q', 'master');
  return { cwd, git, base, tip, lock: path.join(cwd, '.git', 'index.lock') };
}

test('ffMerge retries a transient .git/index.lock and fast-forwards master', (t) => {
  const { cwd, git, base, tip, lock } = ffRepo(t);
  fs.writeFileSync(lock, 'held');
  const retries = [], sleeps = [];
  const res = ffMerge(cwd, 'tw/feat', base, {
    attempts: 4, waitMs: 5,
    onRetry: (m) => retries.push(m),
    sleep: (ms) => { sleeps.push(ms); if (sleeps.length === 2) fs.rmSync(lock); },
  });
  assert.deepEqual(res, { ok: true });
  assert.equal(git('rev-parse', 'master'), tip);
  assert.equal(retries.length, 2);
  assert.deepEqual(sleeps, [5, 5]);
});

test('ffMerge stops retrying and reports moved when master advances during an index.lock wait', (t) => {
  const { cwd, git, base, lock } = ffRepo(t);
  fs.writeFileSync(lock, 'held');
  let sleeps = 0;
  let movedTip;
  const res = ffMerge(cwd, 'tw/feat', base, {
    attempts: 5, waitMs: 5,
    onRetry: () => {},
    sleep: () => {
      sleeps++;
      fs.rmSync(lock);
      fs.writeFileSync(path.join(cwd, 'other.txt'), 'other\n');
      git('add', 'other.txt');
      git('commit', '-q', '-m', 'other');
      movedTip = git('rev-parse', 'master');
    },
  });
  assert.deepEqual(res, { ok: false, moved: true });
  assert.equal(sleeps, 1);
  assert.equal(git('rev-parse', 'master'), movedTip);
});

test('ffMerge stops after bounded attempts on a persistent .git/index.lock without deleting it', (t) => {
  const { cwd, git, base, lock } = ffRepo(t);
  fs.writeFileSync(lock, 'still held');
  let sleeps = 0;
  const res = ffMerge(cwd, 'tw/feat', base, {
    attempts: 3, waitMs: 5,
    onRetry: () => {},
    sleep: () => { sleeps++; },
  });
  assert.equal(res.ok, false);
  assert.equal(res.moved, false);
  assert.equal(res.locked, true);
  assert.match(res.detail, /index\.lock/);
  assert.equal(sleeps, 2);
  assert.equal(fs.existsSync(lock), true);
  assert.equal(fs.readFileSync(lock, 'utf8'), 'still held');
  assert.equal(git('rev-parse', 'master'), base);
});

test('ffMerge fails on the first attempt with no retries for non-lock merge errors', (t) => {
  const { cwd, git, base } = ffRepo(t);
  fs.writeFileSync(path.join(cwd, 'feat.txt'), 'untracked conflict\n');
  let retries = 0, sleeps = 0;
  const res = ffMerge(cwd, 'tw/feat', base, {
    attempts: 4, waitMs: 5,
    onRetry: () => { retries++; },
    sleep: () => { sleeps++; },
  });
  assert.equal(res.ok, false);
  assert.equal(res.moved, false);
  assert.equal(res.locked, false);
  assert.ok(res.detail.length > 0);
  assert.equal(retries, 0);
  assert.equal(sleeps, 0);
  assert.equal(git('rev-parse', 'master'), base);
});

function staleIgnoreRepo(t) {
  const cwd = fs.mkdtempSync(path.join(os.tmpdir(), 'stale-ignore-'));
  t.after(() => fs.rmSync(cwd, { recursive: true, force: true }));
  const git = (...args) => execFileSync('git', ['-c', 'user.name=t', '-c', 'user.email=t@t', ...args],
    { cwd, encoding: 'utf8', windowsHide: true }).trim();
  const write = (rel, text) => {
    const p = path.join(cwd, rel);
    fs.mkdirSync(path.dirname(p), { recursive: true });
    fs.writeFileSync(p, text);
  };
  git('init', '-q', '-b', 'master');
  write('.gitignore', '*.pyc\n');
  write('trainworld/.gitignore', 'sim/target/\n');
  write('trainworld/a.txt', 'base\n');
  git('add', '-A');
  git('commit', '-q', '-m', 'before target-demand ignore');
  // Branch created before master added sim/target-demand/, app/dist/, node_modules/, wiki/html/
  git('checkout', '-q', '-b', 'tw/old');
  git('checkout', '-q', 'master');
  write('trainworld/.gitignore', 'node_modules/\nsim/target/\nsim/target-demand/\napp/dist/\n');
  write('trainworld/wiki/.gitignore', 'html/\n');
  git('add', '-A');
  git('commit', '-q', '-m', 'master ignores build output');
  git('checkout', '-q', 'tw/old');
  return { cwd, git, write };
}

test('changedFiles and WIP commit never stage master-ignored build output from an older tree', (t) => {
  const { cwd, git, write } = staleIgnoreRepo(t);
  write('trainworld/a.txt', 'edited\n');
  write('trainworld/new.txt', 'keep\n');
  write('trainworld/sim/target-demand/wasm32/out.o', 'build');
  write('trainworld/app/dist/bundle.js', 'dist');
  write('trainworld/app/node_modules/pkg/index.js', 'dep');
  write('trainworld/wiki/html/page.html', 'html');
  write('trainworld/cache.pyc', 'pyc');

  assert.deepEqual(changedFiles(cwd).sort(), ['trainworld/a.txt', 'trainworld/new.txt']);

  const { committed } = commitWipAndFlattenMerges(cwd);
  assert.equal(committed, true);
  const tracked = git('diff', '--name-only', 'HEAD~1', 'HEAD').split('\n').filter(Boolean).sort();
  assert.deepEqual(tracked, ['trainworld/a.txt', 'trainworld/new.txt']);
});

test('WIP commit still ignores build output even if the tree empties its own .gitignore', (t) => {
  const { cwd, git, write } = staleIgnoreRepo(t);
  write('trainworld/.gitignore', '');
  write('trainworld/sim/target/debug/bin', 'build');
  write('trainworld/sim/target-demand/debug/bin', 'build');
  write('trainworld/keep.txt', 'keep\n');

  commitWipAndFlattenMerges(cwd);
  const tracked = git('diff', '--name-only', 'HEAD~1', 'HEAD').split('\n').filter(Boolean).sort();
  assert.deepEqual(tracked, ['trainworld/.gitignore', 'trainworld/keep.txt']);
});

test('ignoredByMaster and preflight refuse a branch that already tracks master-ignored build output', (t) => {
  const { cwd, git, write } = staleIgnoreRepo(t);
  write('trainworld/sim/target-demand/leaked.o', 'build');
  write('trainworld/keep.txt', 'ok\n');
  git('add', '-f', 'trainworld/sim/target-demand/leaked.o', 'trainworld/keep.txt');
  git('commit', '-q', '-m', 'accidentally committed build output');

  assert.deepEqual(
    ignoredByMaster(cwd, ['trainworld/sim/target-demand/leaked.o', 'trainworld/keep.txt']),
    ['trainworld/sim/target-demand/leaked.o'],
  );
  const pre = preflight(cwd);
  assert.match(pre.error, /master-ignored file\(s\).*trainworld\/sim\/target-demand\/leaked\.o/);
});
