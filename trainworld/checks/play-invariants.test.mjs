// node trainworld/checks/play-invariants.test.mjs
import assert from 'node:assert/strict';
import test from 'node:test';
import { SEE, formatInvariant } from './lib/reads.mjs';

test('the debug rows carry the count and worst separately from the banner identity', (t) => {
  const row = { inv: 'I5', cause: 'drawn gap', opening: true, count: 300, worst: { detail: '2 px' } };
  globalThis.window = { tw: { invariants: () => [row] } };
  t.after(() => { delete globalThis.window; });
  const [first] = SEE.invariants();
  assert.equal(first.count, 300);
  assert.equal(first.worst.detail, '2 px');
  const key = formatInvariant(first);
  assert.equal(key, 'I5 drawn gap, since opening');
  row.count++;
  row.worst.detail = '4 px';
  assert.equal(formatInvariant(SEE.invariants()[0]), key);
  assert.equal(formatInvariant({ ...row, opening: false }), 'I5 drawn gap, after an edit');
  assert.equal(formatInvariant({ inv: 'I3' }), 'I3, after an edit');
});
