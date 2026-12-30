// node trainworld/checks/play-invariants.test.mjs
import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { playStates } from './lib/play-state.mjs';
import { SEE, STATE, formatInvariant, newBanners, uncoveredBanners } from './lib/reads.mjs';
import { openTask } from './twpaths.mjs';

test('game discovery keeps unreadable processes and removes only confirmed stale files', (t) => {
  const dir = mkdtempSync(path.join(tmpdir(), 'play-state-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  let result;
  const { games, game, statePath, readState } = playStates(dir, () => result);
  const state = { port: 6199, pid: process.pid, phase: 'ready' };
  writeFileSync(statePath(state.port), JSON.stringify(state));
  for (result of [
    { status: 0, stdout: '  \r\n' },
    { status: 1, stdout: 'access denied' },
    { status: null, error: new Error('spawn failed') },
  ]) {
    assert.deepEqual(games(), [{ ...state, owner: 'unknown' }]);
    assert.equal(game(state.port).owner, 'unknown');
    assert.deepEqual(readState(state.port), state);
  }
  result = { status: 0, stdout: 'node "checks/play.mjs" serve {}' };
  assert.equal(game(state.port).owner, 'game');
  result = { status: 0, stdout: 'node other.mjs' };
  assert.deepEqual(games(), []);
  assert.equal(readState(state.port), null);
});

test('discovery preserves a newer game on the port and treats only ESRCH as absent', (t) => {
  const dir = mkdtempSync(path.join(tmpdir(), 'play-state-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const port = 6142;
  const { games, statePath, readState } = playStates(dir, () => {
    writeFileSync(statePath(port), JSON.stringify({ port, pid: 2 }));
    return { status: 0, stdout: 'another command' };
  });
  writeFileSync(statePath(port), JSON.stringify({ port, pid: 1 }));
  const kill = t.mock.method(process, 'kill', () => true);
  assert.deepEqual(games(), []);
  assert.equal(readState(port).pid, 2);
  for (const code of ['EPERM', 'EACCES', 'ESRCH']) {
    kill.mock.mockImplementation(() => { throw Object.assign(new Error(), { code }); });
    assert.equal(games()[0]?.owner, code === 'ESRCH' ? undefined : 'unknown');
  }
  assert.equal(readState(port), null);
});

test('file loads report a fresh refusal in place or on return to the menu', (t) => {
  const tw = { client: { lastLoad: { from: 'file' } }, world: { value: { save: { lines: [{}] } } }, moneyState: { value: { game: 3 } }, tools: {}, noticeLog: [] };
  globalThis.window = { tw };
  globalThis.document = { querySelector: () => null };
  t.after(() => { delete globalThis.window; delete globalThis.document; });
  const before = STATE.opened();
  const ready = (post, on = before) => STATE.fileReady({ started: 10, post, before: on });
  // "loaded" comes before the saved game's first state: the page still holds the game before it, lines or none
  assert.equal(ready(true), false);
  tw.world.value.save.lines = [];
  assert.equal(ready(true), false);
  // its state is in, without a line (also where the page had no money record before)
  tw.moneyState.value = { game: 4 };
  assert.equal(ready(true), true);
  assert.equal(ready(false, { ...before, game: null }), true);
  // the panel loads the page again, where the first game counts from the same number
  tw.moneyState.value = { game: 3 };
  const reloaded = { ...before, page: before.page - 1 };
  assert.equal(ready(false, reloaded), true);
  const { value } = tw.world;
  tw.world.value = tw.moneyState.value = null;
  assert.equal(ready(false, reloaded), false);
  tw.world.value = value;
  // refused: the game before stays, and its lines do not count
  tw.moneyState.value = { game: 3 };
  tw.world.value.save.lines = [{}];
  tw.noticeLog.push({ at: 5, bad: true, text: 'old' });
  assert.equal(ready(true), false);
  tw.noticeLog.push({ at: 11, bad: true, text: 'missing city' });
  assert.throws(() => ready(true), /Save refused: missing city/);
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
  const reported = [];
  assert.deepEqual(newBanners([opening, later, 'unknown'], text => reported.push(text)), [later, 'unknown']);
  assert.deepEqual(reported, [opening]);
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
