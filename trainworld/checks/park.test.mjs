// node --test trainworld/checks/park.test.mjs
import assert from 'node:assert/strict';
import test from 'node:test';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { parkVerdict, targetUse } from './agent-tree.mjs';

const H = 3600e3;
const now = Date.parse('2026-12-07T12:00:00Z');
const old = { bytes: 5e9, newest: now - 7 * H, recent: false };

test('parkVerdict parks only an old target with no live agent and no landing', () => {
  assert.equal(parkVerdict('a', old, new Set(), null, now), null);
  assert.equal(parkVerdict('a', old, new Set(['a']), null, now), 'a worker runs in it');
  assert.equal(parkVerdict('A', old, new Set(['a']), null, now), 'a worker runs in it');
  assert.match(parkVerdict('a', { ...old, newest: now - 5 * H }, new Set(), null, now), /written in the last 6 h/);
  assert.match(parkVerdict('a', { ...old, recent: true }, new Set(), null, now), /written/);
  assert.match(parkVerdict('a', old, new Set(), { pid: 1 }, now), /landing\.lock/);
  assert.equal(parkVerdict('_seed', old, new Set(), null, now), 'seed');
  assert.equal(parkVerdict('seed-copies', old, new Set(), null, now), 'seed');
});

test('targetUse sees a new file deep in the folder, not only the folder itself', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'park-'));
  try {
    const deep = path.join(dir, 'agent', 'deps');
    fs.mkdirSync(deep, { recursive: true });
    const file = path.join(deep, 'x.rlib');
    fs.writeFileSync(file, 'x'.repeat(100));
    const long = new Date(Date.now() - 10 * H);
    fs.utimesSync(file, long, long);
    for (const d of [deep, path.join(dir, 'agent'), dir]) fs.utimesSync(d, long, long);
    const u = targetUse(dir, Date.now() - 6 * H);
    assert.equal(u.bytes, 100);
    assert.equal(u.recent, false);
    fs.utimesSync(file, new Date(), new Date());
    assert.equal(targetUse(dir, Date.now() - 6 * H).recent, true);
  } finally { fs.rmSync(dir, { recursive: true, force: true }); }
});
