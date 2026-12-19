// node trainworld/checks/play-invariants.test.mjs
import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { SEE, STATE, formatInvariant, uncoveredBanners } from './lib/reads.mjs';
import { openTask } from './twpaths.mjs';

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

test('uncoveredBanners covers opening banners only when a task is named', () => {
  const opening = formatInvariant({ inv: 'I5', cause: 'drawn gap', opening: true });
  const later = formatInvariant({ inv: 'I5', cause: 'drawn gap', opening: false });
  assert.deepEqual(uncoveredBanners([opening, later], null), [opening, later]);
  assert.deepEqual(uncoveredBanners([opening, later], 'T-7183'), [later]);
});

test('openTask accepts P1-P3 head lines in TASKS.md and refuses P4 or missing ids', (t) => {
  const root = mkdtempSync(path.join(tmpdir(), 'tw-open-task-'));
  const prev = process.env.TW_TEST_ROOT;
  t.after(() => {
    if (prev === undefined) delete process.env.TW_TEST_ROOT;
    else process.env.TW_TEST_ROOT = prev;
    rmSync(root, { recursive: true, force: true });
  });
  mkdirSync(path.join(root, 'trainworld'), { recursive: true });
  writeFileSync(path.join(root, 'trainworld', 'TASKS.md'), [
    '- T-100 [P1] {L:checks} Active high-priority task',
    '- T-200 [P3] {L:checks} Active normal task',
    '- T-300 [P4] {L:checks} Someday task',
    '  Not a head line: - T-400 [P1] nested',
  ].join('\n'));
  process.env.TW_TEST_ROOT = root;
  assert.equal(openTask('T-100'), true);
  assert.equal(openTask('T-200'), true);
  assert.equal(openTask('T-300'), false);
  assert.equal(openTask('T-400'), false);
  assert.equal(openTask('T-999'), false);
});
