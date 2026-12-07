import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseDoc, countRows, rowIssues, brokenLinks, evaluateBudget, parentTriggers, checkDoc } from './track-rules.mjs';

const row = (id, rule, kind = 'rule', code = '`a.rs`', check = 'none yet') => ({ id, rule, kind, code, check });
const real = fs.readFileSync(fileURLToPath(new URL('../docs/track-rules.md', import.meta.url)), 'utf8');

test('the real doc parses and has 0 row issues and 0 broken links', () => {
  const r = checkDoc(real);
  assert.deepEqual(r.issues, []);
  assert.deepEqual(r.broken, []);
  const { rows } = parseDoc(real);
  assert.deepEqual(r.counts, countRows(rows).counts ?? r.counts);
  assert.ok(r.counts.rules > 0 && r.caps.rules > 0);
  assert.equal(r.counts.rules, rows.filter(x => x.kind === 'rule').length);
  assert.equal(r.counts.exceptions, rows.filter(x => x.kind.startsWith('exception')).length);
  const { rules, exceptions, divergences } = r.counts;
  assert.equal(r.line, `track-rules: ${rules}/${r.caps.rules} rules, ${exceptions}/${r.caps.exceptions} exceptions, ${divergences}/${r.caps.divergences} divergences; 0 row issues, 0 broken links`);
});

test('exceptions are counted per parent rule', () => {
  const { rows } = parseDoc(real);
  const perParent = countRows(rows).perParent;
  const ids = new Set(rows.filter(x => x.kind === 'rule').map(x => x.id));
  const expected = {};
  for (const x of rows) {
    const m = /^exception to (R\d+)/.exec(x.kind);
    if (m) expected[m[1]] = (expected[m[1]] || 0) + 1;
  }
  assert.deepEqual(perParent, expected);
  for (const k of Object.keys(perParent)) assert.ok(ids.has(k));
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
  assert.deepEqual(rowIssues([row('R9', 'x'), row('E1', 'x', 'exception to R9')]), []);
});

test('three exceptions on one parent triggers a review', () => {
  assert.deepEqual(parentTriggers({ R3: 3, R4: 2 }), ['Rule review: R3 has 3 exceptions']);
});

test('missing file or symbol is a broken link; (target: T-) is exempt', () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'tr-'));
  fs.mkdirSync(path.join(root, 'sim', 'src', 'track'), { recursive: true });
  fs.writeFileSync(path.join(root, 'sim', 'src', 'track', 'a.rs'), 'fn real_fn() {}\nstruct Ty; impl Ty { fn of() {} }');
  const links = (code, check = 'none yet') => brokenLinks([row('R1', 'x', 'rule', code, check)], root);
  assert.deepEqual(links('`a.rs` `real_fn`, `Ty::of`'), []);
  assert.match(links('`b.rs`')[0], /file b\.rs not found/);
  assert.match(links('`a.rs` `nope_fn`')[0], /symbol nope_fn/);
  assert.match(links('`a.rs`', '`b_tests.rs`')[0], /Check file/);
  assert.deepEqual(links('`(target: T-1)`; today `b.rs` `x`'), []);
  assert.match(links('`a.rs`', 'I1; walk.mjs')[0], /walk\.mjs not found/);
});

test('evaluateBudget: trigger, disarm, 90% re-arm', () => {
  const caps = { rules: 40, exceptions: 20, divergences: 5 };
  const at = (n, state) => evaluateBudget({ rules: n, exceptions: 0, divergences: 0 }, caps, state);
  let r = at(40);
  assert.deepEqual(r.triggers, []);                       // at the cap: no trigger
  r = at(41, r.state);
  assert.deepEqual(r.triggers, ['Rules review: 41 of 40 rules (target <= 36)']);
  r = at(42, r.state);
  assert.deepEqual(r.triggers, []);                       // disarmed: no second task
  r = at(38, r.state);
  assert.deepEqual(r.triggers, []);
  r = at(41, r.state);
  assert.deepEqual(r.triggers, []);                       // still disarmed: 38 is above 36
  r = at(36, r.state);                                    // re-arms
  r = at(41, r.state);
  assert.equal(r.triggers.length, 1);
});
