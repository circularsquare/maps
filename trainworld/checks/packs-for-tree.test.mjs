import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { packsForTree } from './lib/packs-for-tree.mjs';

function fixture(t) {
  const main = mkdtempSync(join(tmpdir(), 'tw-packs-'));
  t.after(() => rmSync(main, { recursive: true, force: true }));
  const app = join(main, 'tree/app');
  function game(dir, registry = '1', rows = '2') {
    mkdirSync(dir, { recursive: true });
    writeFileSync(join(dir, 'registry.json'), registry);
    writeFileSync(join(dir, 'market-rows.json'), rows);
  }
  game(join(app, 'src/game'));
  game(join(main, 'app/src/game'));
  const live = join(main, 'data/packs');
  mkdirSync(live, { recursive: true });
  function freeze(stamp, registry, rows) {
    const dir = join(main, 'data/frozen', stamp);
    game(join(dir, 'game'), registry, rows);
    mkdirSync(join(dir, 'packs'));
    return join(dir, 'packs');
  }
  return { main, app, live, freeze, choose: (busy = '', env = {}) => packsForTree(app, env, main, () => busy) };
}

test('newest complete freeze matching both files wins even during a solve', (t) => {
  const { freeze, choose } = fixture(t);
  freeze('01');
  const expected = freeze('02');
  freeze('03', '1', '3');
  freeze('04', '4', '2');
  freeze('05.part');
  assert.equal(choose('packs'), expected);
});

test('matching main packs require an idle working copy', (t) => {
  const { choose, live, app, main } = fixture(t);
  assert.equal(packsForTree(app, {}, main), live);
  assert.throws(() => choose('batch-test'), /batch-test/);
});

test('a mismatch names both files, newest freeze and remedies', (t) => {
  const { choose, main, freeze } = fixture(t);
  freeze('01', '9');
  freeze('02', '1', '8');
  writeFileSync(join(main, 'app/src/game/market-rows.json'), '0');
  assert.throws(() => choose(), /registry\.json.*market-rows\.json.*Newest freeze: 02.*Rebase.*TW_PACKS/);
});

test('manual packs override even a gate copy, which otherwise uses its sibling data', (t) => {
  const { choose, main, freeze } = fixture(t);
  const gate = { TW_APP_DIR: join(main, 'gate/app') };
  const manual = freeze('01', '9');
  assert.equal(choose('packs', gate), join(main, 'gate/data/packs'));
  assert.equal(choose('packs', { ...gate, TW_PACKS: manual }), manual);
});
