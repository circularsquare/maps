// node trainworld/checks/play-invariants.test.mjs
import assert from 'node:assert/strict';
import test from 'node:test';
import { SEE, STATE, formatInvariant } from './lib/reads.mjs';

test('file loads report a fresh refusal in place or on return to the menu', (t) => {
  const tw = { client: { lastLoad: { from: 'file' } }, world: { value: { save: { lines: [] } } }, tools: {}, noticeLog: [] };
  globalThis.window = { tw };
  globalThis.document = { querySelector: () => null };
  t.after(() => { delete globalThis.window; delete globalThis.document; });
  const ready = (post) => STATE.fileReady({ started: 10, post });
  tw.noticeLog.push({ at: 5, bad: true, text: 'old' });
  assert.equal(ready(true), false);
  tw.noticeLog.push({ at: 11, bad: true, text: 'missing city' });
  assert.throws(() => ready(true), /Save refused: missing city/);
  tw.world.value.save.lines.push({});
  assert.equal(ready(true), true);
  tw.client.lastLoad = null;
  assert.throws(() => ready(false), /Save refused: missing city/);
  delete window.tw;
  document.querySelector = () => ({ textContent: 'could not open file' });
  assert.throws(() => ready(false), /Save refused: could not open file/);
});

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
  assert.equal(formatInvariant({ ...row, opening: false }), 'I5 drawn gap, found later');
  assert.equal(formatInvariant({ inv: 'I3' }), 'I3, found later');
});
