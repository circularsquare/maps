// node --test trainworld/checks/branch-delta.test.mjs
import assert from 'node:assert/strict';
import test from 'node:test';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { deltaLine, deltaOf, deltaVerdict, grossBetween, grossOf, metrics, strip, totalsAt } from './branch-delta.mjs';

const broken = (d, opts) => { const v = deltaVerdict(d, opts); return [...v.refuse, ...v.warnings]; };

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
  assert.deepEqual(broken(d, { change: 'delete' }), []);
  assert.equal(broken({ decisions: 0, flags: 0, cases: 0 }, { change: 'delete' }).length, 1);
  assert.deepEqual(broken({ decisions: 6, flags: 0, cases: 0 }, { change: 'fix' }), []);
  assert.equal(broken({ decisions: 7, flags: 1, cases: 1 }, { change: 'fix' }).length, 3);
  assert.deepEqual(broken({ decisions: -107, flags: 0, cases: 0 }, { change: 'refactor' }), []);
  assert.deepEqual(broken({ decisions: 3, flags: 0, cases: 0 }, { change: 'refactor' }), []);
  assert.equal(broken({ decisions: 4, flags: 0, cases: 0 }, { change: 'refactor' }).length, 1);
  assert.deepEqual(broken({ decisions: -9, flags: 0, cases: 4 }, { change: 'docs' }), []);
  assert.equal(broken({ decisions: 4, flags: 1, cases: 0 }, { change: 'docs' }).length, 2);
  assert.deepEqual(broken({ decisions: 40, flags: 2, cases: 2 }, { change: 'tooling', files: ['trainworld/tools/a.py', 'trainworld/docs/x.md'] }), []);
  assert.deepEqual(broken({ decisions: 8, flags: 9, cases: 9 }, { maxBranches: 5 }), []);
  assert.equal(broken({ decisions: 9, flags: 0, cases: 0 }, { maxBranches: 5 }).length, 1);
  assert.deepEqual(broken({ decisions: 99, flags: 9, cases: 9 }, {}), []);
});

test('a broken count rule warns up to +10 decisions and refuses past it', () => {
  const at = (decisions, opts) => { const v = deltaVerdict({ decisions, flags: 0, cases: 0 }, opts); return [v.refuse.length, v.warnings.length]; };
  for (const opts of [{ change: 'fix' }, { change: 'refactor' }, { change: 'docs' }, { change: 'delete' }, { change: 'feature', maxBranches: 1 }, { change: 'feature' }]) {
    assert.deepEqual(at(10, opts), [0, 1]);
    assert.deepEqual(at(11, opts), [1, 0]);
  }
  assert.deepEqual(at(40, { change: 'feature', maxBranches: 40 }), [0, 0]);
  const game = deltaVerdict({ decisions: 0, flags: 0, cases: 0 }, { change: 'tooling', files: ['trainworld/tools/a.py', 'trainworld/sim/src/b.rs'] });
  assert.match(game.refuse[0], /sim\/src\/b\.rs/);
});

test('gross decisions count each file by its own net', () => {
  const pairs = [{ file: 'a.rs', before: 'fn f() { if a {} if b {} }', after: 'fn f() { if a {} }' },
    { file: 'b.rs', before: '', after: 'fn g() { if x && y {} }' }, { file: 'c.rs', before: 'fn h() { if a {} }', after: 'fn h() { if b {} }' }];
  assert.deepEqual(grossOf(pairs), { added: 2, removed: 1 });
  assert.equal(deltaLine({ decisions: 1, flags: 0, cases: 0, gross: grossOf(pairs) }), 'branch delta: decisions +1 (gross +2/-1), flags 0, case-comments 0');
});

test('grossBetween sums gated lines and decisions between commits, following renames', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'bd-gross-'));
  const git = (...a) => execFileSync('git', ['-C', dir, ...a], { windowsHide: true }).toString().trim();
  const put = (rel, text) => { fs.mkdirSync(path.dirname(path.join(dir, rel)), { recursive: true }); fs.writeFileSync(path.join(dir, rel), text); };
  const commit = () => { git('add', '-A'); git('-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-q', '-m', 'x'); return git('rev-parse', 'HEAD'); };
  try {
    git('init', '-q');
    put('trainworld/tools/a.py', 'if a:\n    pass\nif b:\n    pass\nx = 1\ny = 2\nz = 3\n');
    put('trainworld/tools/test_a.py', 'if a:\n    pass\n');
    const c1 = commit();
    fs.rmSync(path.join(dir, 'trainworld/tools/a.py'));
    put('trainworld/tools/moved.py', 'if a:\n    pass\nx = 1\ny = 2\nz = 3\n');
    put('trainworld/tools/new.py', 'if q and r:\n    pass\n');
    put('trainworld/tools/test_a.py', 'if a and b:\n    pass\n');
    const c2 = commit();
    const g = grossBetween(dir, c1, c2);
    assert.deepEqual(g.decisions, { added: 2, removed: 1 });   // new.py +2, moved.py -1 against a.py; the test file not counted
    assert.equal(g.lines.added, 2);
    assert.equal(g.lines.removed, 2);
  } finally { fs.rmSync(dir, { recursive: true, force: true }); }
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
