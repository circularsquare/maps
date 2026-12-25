import test from 'node:test';
import { execFileSync } from 'node:child_process';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { rowIssues, brokenLinks, checkDoc, ruleChanges, unnamedTrackTests, unpointedNewTests, wordCount } from './track-rules.mjs';

const row = (id, rule, kind = 'rule', code = '`a.rs`', check = 'none yet') => ({ id, rule, kind, code, check });
const real = fs.readFileSync(fileURLToPath(new URL('../docs/track-rules.md', import.meta.url)), 'utf8');

test('the real doc parses and has 0 problems', () => {
  assert.deepEqual(checkDoc(real), []);
  assert.equal(wordCount(real), real.trim().split(/\s+/).length);
});

const one = '| R1 | one | rule | `a.rs` | none yet |', two = '| R2 | two | rule | `b.rs` | none yet |';
for (const [shape, rows, expected] of [
  ['an added row', [one, two, '| E1 | but | exception to R1 | | none yet |'], ['added E1: "but" (exception to R1)']],
  ['a reworded row', [one, two.replace('two', 'new two')], ['reworded R2: "two" (rule) -> "new two" (rule)']],
  ['a second row under an id in use', [one.replace('one', 'other'), one, two], ['reworded R1: "one" (rule) -> "other" (rule) and "one" (rule)']],
  ['a dropped row', [two], ['dropped R1: "one" (rule)']],
  ['a moved row with new code and tests', [two, one.replace('a.rs', 'c.rs').replace('none yet', '`t.rs` `new`')], []],
]) test('rule changes: ' + shape, () => assert.deepEqual(ruleChanges([one, two].join('\n'), rows.join('\r\n')), expected));

test('the cap counts names across files but allows whole-file citations', () => {
  const five = '`a.rs` `one`, `two`, `three`; `b.rs`; `c.rs` `four`, `five`';
  const issues = check => rowIssues([{ ...row('R1', 'x'), check }]);
  assert.deepEqual(issues(five), []);
  assert.match(issues(five + ', `six`')[0], /R1: Check names 6 tests \(max 5\)/);
});

test('every track test no row names counts, in changed files and the rest, before and after', t => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'tr-'));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  const pair = (file, before, after) => {
    const p = { file: 'trainworld/sim/src/track/' + file, before, after };
    fs.mkdirSync(path.dirname(path.join(dir, p.file)), { recursive: true });
    if (after) fs.writeFileSync(path.join(dir, p.file), after);
    return p;
  };
  pair('kept.rs', '', '#[test] fn swapped_out() {}\n#[test] fn never_named() {}');
  const moved = '#[test] fn moved() {}';
  const pairs = [
    pair('x.rs', '', moved + `
      // #[test] fn commented() {}
      /* #[test] fn blocked() {} */
      let example = r#"#[test] fn example() {}"#;
      #[test] fn swapped_in() {}
    `),
    pair('old.rs', moved, ''),
    pair('service/tests.rs', '#[test] fn gone() {}', '#[test] #[ignore = "later"] fn service() {}'),
  ];
  const { before, after } = unnamedTrackTests(dir, pairs, [{ check: '`kept.rs` `swapped_out`' }], [{ check: '`x.rs` `swapped_in`' }]);
  assert.deepEqual(before.sort(), ['gone', 'moved', 'never_named']);
  assert.deepEqual(after.sort(), ['moved', 'never_named', 'service', 'swapped_out']);
});

test('new Rust tests outside track and bin cite a whole heading directly above their attributes', t => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'tr-'));
  t.after(() => fs.rmSync(root, { recursive: true, force: true }));
  fs.mkdirSync(path.join(root, 'docs'));
  for (const doc of ['a', 'track-rules']) fs.writeFileSync(path.join(root, 'docs', doc + '.md'), '## New rule  \r\n');
  const pair = (file, after, before = '') => ({ file: 'trainworld/sim/src/' + file, before, after });
  const moved = '#[test] fn moved() {}';
  const added = pair('demand/x.rs', moved + `
    #[test] fn missing() {}
    /// docs/a.md "New rule"
    /// More detail.
    #[cfg(test)]
    #[test] #[ignore = "later"] fn valid() {}
    // docs/a.md "New"
    #[test] fn partial() {}
    // docs/missing.md "New rule"
    #[test] fn absent() {}
    // docs/track-rules.md "New rule"
    #[test] fn track_doc() {}
    // docs/a.md "New rule"

    #[test] fn detached() {}
    #[test] fn named() {}
    // #[test] fn example() {}
    let example = r#"#[test] fn quoted() {}"#;
  `.replaceAll('\n', '\r\n'));
  assert.deepEqual(unpointedNewTests([
    added, pair('shared/old.rs', '', moved), pair('bin/x.rs', '#[test] fn tool() {}'),
    pair('track/x.rs', '#[test] fn track() {}'),
  ], [{ check: '`x.rs` `named`' }], root),
  ['missing', 'partial', 'absent', 'track_doc', 'detached'].map(name => ({ file: added.file, name })));
});

test('new app tests cite a heading at the top unless a Check names the file with either app path', t => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'tr-'));
  t.after(() => fs.rmSync(root, { recursive: true, force: true }));
  fs.writeFileSync(path.join(root, 'SPEC.md'), '# Fares\n');
  const dir = path.join(root, 'app/src/game');
  fs.mkdirSync(dir, { recursive: true });
  const pair = (name, after, before = '') => {
    fs.writeFileSync(path.join(dir, name), after);
    return { file: 'trainworld/app/src/game/' + name, before, after };
  };
  const missing = pair('missing.test.ts', 'import "./x";\n// SPEC.md "Fares"');
  const bare = pair('bare.test.tsx', 'run();');
  assert.deepEqual(unpointedNewTests([
    missing, bare, pair('old.test.ts', 'changed();', 'run();'), pair('helper.ts', 'run();'),
    pair('fare.test.ts', '// Example\n// SPEC.md "Fares"\nimport "./x";'),
    pair('view.test.tsx', '/* SPEC.md "Fares" */\nrun();'),
    pair('short.test.tsx', 'run();'), pair('full.test.ts', 'run();'),
  ], [{ check: '`app/game/short.test.tsx` `app/src/game/full.test.ts`' }], root),
  [missing, bare].map(({ file }) => ({ file, name: file })));
});

test('count standalone pipes and reject duplicate ids', () => {
  assert.equal(wordCount(' | R1 |\tTwo words |\n'), 6);
  assert.match(rowIssues([row('R1', 'a'), row('R1', 'b')])[0], /R1: duplicate id/);
});

test('--file resolves each Code file once in the selected tree', (t) => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'tr-'));
  t.after(() => fs.rmSync(root, { recursive: true, force: true }));
  const page = path.join(root, 'docs', 'track-rules.md');
  const cli = (...args) => execFileSync(process.execPath,
    [fileURLToPath(new URL('track-rules.mjs', import.meta.url)), '--file', page, ...args],
    { windowsHide: true, encoding: 'utf8' }).trim();
  assert.equal(cli('--files'), '');
  for (const dir of ['docs', 'app/src', 'sim/src/track']) fs.mkdirSync(path.join(root, dir), { recursive: true });
  for (const file of ['app/src/new.ts', 'sim/src/track/a.rs', 'sim/src/track/b_tests.rs']) fs.writeFileSync(path.join(root, file), '');
  const text = '| R1 | x | rule | `a.rs` `app/new.ts` `a.rs` | `b_tests.rs` |';
  fs.writeFileSync(page, text);
  assert.equal(cli(), 'track-rules: ok');
  assert.equal(cli('--words'), String(wordCount(text)));
  assert.deepEqual(cli('--files').split(/\r?\n/), ['trainworld/sim/src/track/a.rs', 'trainworld/app/src/new.ts']);
});

test('more than 30 words fails', () => {
  const long = Array(31).fill('word').join(' ');
  assert.equal(rowIssues([row('R1', long)]).length, 1);
  assert.deepEqual(rowIssues([row('R1', Array(30).fill('word').join(' '))]), []);
});

test('multi-sentence and multi-condition rules fail', () => {
  assert.match(rowIssues([row('R1', 'A is B. Then C is D')])[0], /sentence/);
  assert.match(rowIssues([row('R1', 'A; b; c')])[0], /sentence/);
  assert.match(rowIssues([row('R1', 'When a is b, c holds if d')])[0], /condition/);
});

test('an exception needs an existing parent', () => {
  assert.match(rowIssues([row('E1', 'x', 'exception to R9')])[0], /parent R9/);
  assert.deepEqual(rowIssues([row('R9', 'x'), row('D3', 'y', 'divergence'), row('E1', 'x', 'exception to R9'), row('E2', 'y', 'exception to D3')]), []);
});

test('missing file or symbol is a broken link; (target: T-) is exempt', () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'tr-'));
  fs.mkdirSync(path.join(root, 'sim', 'src', 'track'), { recursive: true });
  fs.mkdirSync(path.join(root, 'checks'), { recursive: true });
  fs.writeFileSync(path.join(root, 'sim', 'src', 'track', 'a.rs'), 'fn real_fn() {}\nstruct Ty; impl Ty { fn of() {} }');
  fs.writeFileSync(path.join(root, 'checks', 'x.mjs'), '');
  const links = (code, check = 'none yet') => brokenLinks([row('R1', 'x', 'rule', code, check)], root);
  assert.deepEqual(links('`a.rs` `real_fn`, `Ty::of`'), []);
  assert.match(links('`b.rs`')[0], /file b\.rs not found/);
  assert.match(links('`a.rs` `nope_fn`')[0], /symbol nope_fn/);
  assert.match(links('`a.rs`', '`b_tests.rs`')[0], /Check file/);
  assert.deepEqual(links('`a.rs`', '`checks/x.mjs`'), []);
  assert.match(links('`a.rs`', '`checks/nope.mjs`')[0], /Check file/);
  assert.deepEqual(links('`(target: T-1)`; today `b.rs` `x`'), []);
  assert.match(links('`a.rs`', 'I1; walk.mjs')[0], /walk\.mjs not found/);
});
