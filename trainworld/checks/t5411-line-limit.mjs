// T-5411: the 2,000-line gate fails growth past 2,000 lines, passes shrinking a file already past it (also when moved), and ignores test files.
// Pure rules plus one real git run in an isolated os.tmpdir() repo.
// Run: node trainworld/checks/t5411-line-limit.mjs

import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { LIMIT, countLines, gated, overLimit, lineLimitIn, lineLimitMessage } from './line-limit.mjs';

let passed = 0;
const test = (name, fn) => { fn(); passed++; console.log(`ok  ${name}`); };
const names = (files) => overLimit(files).map((f) => f.file);

test('line counts', () => {
  assert.equal(countLines(''), 0);
  assert.equal(countLines('a'), 1);
  assert.equal(countLines('a\n'), 1);
  assert.equal(countLines('a\nb'), 2);
  assert.equal(countLines('a\r\nb\r\n'), 2);
});

test('which files are gated', () => {
  for (const f of ['trainworld/sim/src/track/wasm/crossovers.rs', 'trainworld/app/src/ui/panel.tsx', 'trainworld/app/src/game/line.ts',
    'trainworld/pipeline/build.py', 'trainworld/checks/agent-tree.mjs', 'trainworld/app/vite.config.js', 'trainworld/app/src/style.css',
    'trainworld/checks/tool.mjs', 'trainworld/checks/token_usage.py', 'trainworld/sim/src/demand/trip.rs', 'trainworld/sim/src/demand/intercity/market_trip.rs',
    'trainworld/sim/src/demand/t7200x.rs']) assert.ok(gated(f), f);
  for (const f of ['trainworld/sim/src/track/wasm/crossover_tests.rs', 'trainworld/sim/src/track/wasm/tests.rs', 'trainworld/sim/src/track/wasm/tests/drag_tests.rs',
    'trainworld/sim/tests/big.rs', 'trainworld/app/src/game/line.test.ts', 'trainworld/pipeline/test_build.py', 'trainworld/checks/t5149-locks-settle.mjs',
    'trainworld/checks/t2213_interior.py', 'trainworld/checks/t3495-graph-compare.py', 'trainworld/checks/old/safari-save.mjs', 'trainworld/checks/old/step_help.py',
    'trainworld/app/public/track.js', 'trainworld/app/public/rtl/mapbox-gl-rtl-text.min.js', 'trainworld/app/src/vendor/x.min.js',
    'trainworld/sim/src/demand/t720.rs', 'trainworld/sim/src/demand/intercity/t4632.rs',
    'trainworld/app/src/wasm/sim.js', 'trainworld/app/src/game/registry.json', 'trainworld/notes/archive/x/probe.mjs', 'other/big.rs', 'trainworld/TASKS.md']) assert.ok(!gated(f), f);
});

test('growth past the limit fails; growth inside it passes', () => {
  assert.deepEqual(names([{ file: 'trainworld/a.rs', before: LIMIT - 5, after: LIMIT + 1 }]), ['trainworld/a.rs']);
  assert.deepEqual(names([{ file: 'trainworld/new.ts', before: 0, after: LIMIT + 1 }]), ['trainworld/new.ts']);
  assert.deepEqual(names([{ file: 'trainworld/a.rs', before: 100, after: LIMIT }]), []);
});

test('a file already past the limit may shrink or hold, not grow', () => {
  assert.deepEqual(names([{ file: 'trainworld/a.rs', before: LIMIT + 500, after: LIMIT + 400 }]), []);
  assert.deepEqual(names([{ file: 'trainworld/a.rs', before: LIMIT + 500, after: LIMIT + 500 }]), []);
  assert.deepEqual(names([{ file: 'trainworld/a.rs', before: LIMIT + 500, after: LIMIT + 501 }]), ['trainworld/a.rs']);
});

test('test files are ignored however big they grow', () => {
  assert.deepEqual(names([{ file: 'trainworld/sim/src/x_tests.rs', before: 0, after: LIMIT * 3 }, { file: 'trainworld/checks/t1-x.mjs', before: 10, after: LIMIT * 2 }]), []);
});

test('the message names the file and asks for a redesign, not a split', () => {
  const m = lineLimitMessage([{ file: 'trainworld/a.rs', before: 1990, after: 2010 }]);
  assert.match(m, /trainworld\/a\.rs: 1990 -> 2010 lines/);
  assert.match(m, /refactor or simplify the design/);
  assert.match(m, /not just cut it into several files/);
});

test('a real tree: working-copy counts against the merge base', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 't5411-'));
  try {
    const g = (...a) => execFileSync('git', ['-C', dir, ...a], { encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true });
    const put = (rel, n) => { fs.mkdirSync(path.dirname(path.join(dir, rel)), { recursive: true }); fs.writeFileSync(path.join(dir, rel), 'x\n'.repeat(n)); };
    g('init', '-q', '-b', 'master');
    g('config', 'user.email', 't@example.com'); g('config', 'user.name', 't');
    put('trainworld/big.rs', LIMIT + 100); put('trainworld/grow.ts', LIMIT - 10); put('trainworld/sim/x_tests.rs', 10);
    g('add', '.'); g('commit', '-q', '-m', 'base');
    g('checkout', '-q', '-b', 'work');
    put('trainworld/big.rs', LIMIT + 50); put('trainworld/grow.ts', LIMIT + 10); put('trainworld/sim/x_tests.rs', LIMIT * 2); put('trainworld/new.py', LIMIT + 1);
    const files = ['trainworld/big.rs', 'trainworld/grow.ts', 'trainworld/sim/x_tests.rs', 'trainworld/new.py'];
    assert.deepEqual(lineLimitIn(dir, files).map((f) => [f.file, f.before, f.after]), [['trainworld/grow.ts', LIMIT - 10, LIMIT + 10], ['trainworld/new.py', 0, LIMIT + 1]]);
  } finally { fs.rmSync(dir, { recursive: true, force: true }); }
});

test('a real tree: git mv of a long file is measured against its old path', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 't5411-mv-'));
  try {
    const g = (...a) => execFileSync('git', ['-C', dir, ...a], { encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true });
    // distinct content per file, so git pairs each move with its own source
    const put = (rel, n) => { fs.mkdirSync(path.dirname(path.join(dir, rel)), { recursive: true }); fs.writeFileSync(path.join(dir, rel), `${path.basename(rel)}\n`.repeat(n)); };
    g('init', '-q', '-b', 'master');
    g('config', 'user.email', 't@example.com'); g('config', 'user.name', 't');
    for (const f of ['same', 'shrink', 'grow']) put(`trainworld/${f}.rs`, LIMIT + 100);
    g('add', '.'); g('commit', '-q', '-m', 'base');
    g('checkout', '-q', '-b', 'work');
    fs.mkdirSync(path.join(dir, 'trainworld', 'moved'), { recursive: true });
    for (const f of ['same', 'shrink', 'grow']) g('mv', `trainworld/${f}.rs`, `trainworld/moved/${f}.rs`);
    put('trainworld/moved/shrink.rs', LIMIT + 50); put('trainworld/moved/grow.rs', LIMIT + 150);
    const files = ['same', 'shrink', 'grow'].map((f) => `trainworld/moved/${f}.rs`);
    assert.deepEqual(lineLimitIn(dir, files).map((f) => [f.file, f.before, f.after]), [['trainworld/moved/grow.rs', LIMIT + 100, LIMIT + 150]]);
    g('commit', '-q', '-am', 'move');
    assert.deepEqual(lineLimitIn(dir, files).map((f) => f.file), ['trainworld/moved/grow.rs']);
  } finally { fs.rmSync(dir, { recursive: true, force: true }); }
});

console.log(`\n${passed} passed`);
