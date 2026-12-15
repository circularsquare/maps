// Save loading changes trigger the held-save check, including edits inside shared Rust helpers.
import test from 'node:test';
import assert from 'node:assert/strict';
import { fileURLToPath } from 'node:url';
import { acceptedRoutes, loadSaveLayout, saveLoadReason } from './held-saves.mjs';

test('a route approval keeps the other lines and cannot approve changed stops or stopped lines', () => {
  const original = { name: 'A', stops: 3, length: 500, runs: [[[0, 0]], []] };
  const moved = { ...original, name: 'B', length: 700, runs: [[[5, 8]], []] };
  const before = { 0: original, 1: original };
  assert.deepEqual(acceptedRoutes(before, { 0: moved, 1: moved }, ['0']), {
    0: { ...original, length: moved.length, runs: moved.runs }, 1: original,
  });
  assert.throws(() => acceptedRoutes(before, {}, ['0']), /must run/);
  assert.throws(() => acceptedRoutes(before, { 0: { ...moved, stops: 4 } }, ['0']), /Stop count/);
});

test('the app frame and row layouts load in Node without a browser', async () => {
  const { trackFrameKind, frameKindNumber, NEW_GAME_FRAME, ...layout } = await loadSaveLayout();
  assert.equal(typeof trackFrameKind, 'function');
  assert.ok(Number.isInteger(frameKindNumber(NEW_GAME_FRAME.kind)));
  assert.ok(structuredClone(layout).LINE_INFO_STRIDE > layout.LINE_COL.length);
});

const dir = fileURLToPath(new URL('../..', import.meta.url));
for (const [head, expected] of [
  ['a4458a453', /save-levels/],
  ['3fd43c4c4', /wasm\/mend\.rs/],
  ['0d3c0c090', 'init_legacy_spreads'],
  ['575a7abd6', null],
  ['14b401939', null],
  ['726d0dd72', null],
]) test(head, () => {
  const reason = saveLoadReason(dir, head + '^', head);
  if (expected instanceof RegExp) assert.match(reason, expected);
  else assert.equal(reason, expected);
});
