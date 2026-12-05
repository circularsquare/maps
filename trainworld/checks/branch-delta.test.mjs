// node --test trainworld/checks/branch-delta.test.mjs
import assert from 'node:assert/strict';
import test from 'node:test';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { deltaFailures, deltaLine, deltaOf, metrics, strip, totalsAt } from './branch-delta.mjs';

test('comments and strings are not counted', () => {
  const rs = 'fn f() { let s = "if a && b"; // if x || y T-12\n let c = \'a\'; /* while T-3 */ let r = r#"if "# ; }';
  assert.deepEqual(metrics(rs, 'a.rs'), { decisions: 0, flags: 0, cases: 2 });
  assert.equal(strip('let a = `if ${x ? 1 : 2}`; // hi', 'a.ts').code.includes('if'), false);
  assert.deepEqual(metrics('x = "if" # if a and b T-9\n"""\nif x\n"""\n', 'a.py'), { decisions: 0, flags: 0, cases: 1 });
});

test('Rust decisions and flag parameters', () => {
  const src = 'fn go(a: u8, fast: bool, r: &\'a str) {}\nfn run(x: bool, y: bool) { if a && b || c { } while d { } match e { A => 1, B => 2 } }';
  const m = metrics(src, 'a.rs');
  assert.equal(m.decisions, 1 + 2 + 1 + 2);   // if, && and ||, while, two arms
  assert.equal(m.flags, 3);
});

test('TS decisions and flag parameters', () => {
  const src = 'function f(a: boolean, b = false, c?: string) { if (a && b) return a ? 1 : 2; switch (x) { case 1: break; } return c ?? d?.e; }\n'
    + 'const g = (on: boolean): void => { if (on) {} };\nif (x) {}';
  const m = metrics(src, 'a.ts');
  assert.equal(m.decisions, 6);   // if, &&, ?, case, if, if (`??` and `?.` and `c?:` are not ternaries)
  assert.equal(m.flags, 3);
});

test('Python decisions', () => {
  assert.equal(metrics('if a and b or c:\n  pass\nelif d:\n  pass\nwhile e: pass\n', 'a.py').decisions, 5);
});

test('Python flag parameters', () => {
  const m = metrics('def f(x: bool = False, y=True):\n  if x and y or x:\n    pass\n  elif y:\n    pass\n', 'foo.py');
  assert.deepEqual(m, { decisions: 4, flags: 3, cases: 0 });
});

test('net delta and the rules by change kind', () => {
  const d = deltaOf([{ file: 'a.rs', before: 'fn f() { if a {} if b {} }', after: 'fn f() { if a {} }' }, { file: 'b.rs', before: '', after: 'fn g() {}' }]);
  assert.deepEqual(d, { decisions: -1, flags: 0, cases: 0 });
  assert.equal(deltaLine(d), 'branch delta: decisions -1, flags 0, case-comments 0');
  assert.deepEqual(deltaFailures(d, { change: 'delete' }), []);
  assert.equal(deltaFailures({ decisions: 0, flags: 0, cases: 0 }, { change: 'delete' }).length, 1);
  assert.equal(deltaFailures({ decisions: 4, flags: 1, cases: 1 }, { change: 'fix' }).length, 3);
  assert.deepEqual(deltaFailures({ decisions: 3, flags: 0, cases: 0 }, { change: 'move' }), []);
  assert.equal(deltaFailures({ decisions: 4, flags: 0, cases: 0 }, { change: 'move' }).length, 1);
  assert.deepEqual(deltaFailures({ decisions: 8, flags: 9, cases: 9 }, { maxBranches: 5 }), []);
  assert.equal(deltaFailures({ decisions: 9, flags: 0, cases: 0 }, { maxBranches: 5 }).length, 1);
  assert.deepEqual(deltaFailures({ decisions: 99, flags: 9, cases: 9 }, {}), []);
});

test('totalsAt counts gated source per section with metrics, skipping tests and vendored files', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'bd-totals-'));
  const git = (...a) => execFileSync('git', ['-C', dir, ...a], { windowsHide: true });
  const put = (rel, text) => { fs.mkdirSync(path.dirname(path.join(dir, rel)), { recursive: true }); fs.writeFileSync(path.join(dir, rel), text); };
  const track = 'fn f() { if a && b {} } // T-1\n', ui = 'const x = a ? 1 : 2; // T-2 T-3\n';
  try {
    git('init', '-q');
    put('trainworld/sim/src/track/a.rs', track);
    put('trainworld/sim/src/track/a_tests.rs', track);
    put('trainworld/app/src/ui/b.ts', ui);
    put('trainworld/app/src/ui/b.test.ts', ui);
    put('trainworld/app/public/v.js', ui);
    put('trainworld/checks/t5488.mjs', ui);
    put('trainworld/checks/c.mjs', 'if (a) {}\n');
    put('other/z.rs', track);
    git('add', '-A');
    git('-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-q', '-m', 'x');
    const t = totalsAt(dir, 'HEAD');
    assert.deepEqual(t.sec['sim/track'], metrics(track, 'a.rs'));
    assert.deepEqual(t.sec['app/ui'], metrics(ui, 'b.ts'));
    assert.deepEqual(t.sec.tools, metrics('if (a) {}\n', 'c.mjs'));
    assert.deepEqual(t.sec['sim/demand'], { decisions: 0, flags: 0, cases: 0 });
    assert.equal(t.total.cases, 3);
    assert.equal(t.total.decisions, t.sec['sim/track'].decisions + t.sec['app/ui'].decisions + 1);
  } finally { fs.rmSync(dir, { recursive: true, force: true }); }
});
