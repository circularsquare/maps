import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseDoc, rowIssues, brokenLinks, checkDoc } from './track-rules.mjs';

const row = (id, rule, kind = 'rule', code = '`a.rs`', check = 'none yet') => ({ id, rule, kind, code, check });
const real = fs.readFileSync(fileURLToPath(new URL('../docs/track-rules.md', import.meta.url)), 'utf8');

test('the real doc parses and has 0 row issues and 0 broken links', () => {
  const r = checkDoc(real);
  assert.deepEqual(r.issues, []);
  assert.deepEqual(r.broken, []);
  const rows = parseDoc(real);
  assert.ok(r.counts.rules > 0);
  assert.equal(r.counts.rules, rows.filter(x => x.kind === 'rule').length);
  assert.equal(r.counts.exceptions, rows.filter(x => x.kind.startsWith('exception')).length);
  const { rules, exceptions, divergences } = r.counts;
  assert.equal(r.line, `track-rules: ${rules} rules, ${exceptions} exceptions, ${divergences} divergences; 0 row issues, 0 broken links`);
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
