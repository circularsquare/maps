// node --test trainworld/checks/play-cap.test.mjs
import assert from 'node:assert/strict';
import test from 'node:test';
import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const play = fileURLToPath(new URL('./play.mjs', import.meta.url));
// port 1 has no game, so a counted `do` fails after the cap check; the cap is all these tests look at
const run = (env, cmd = 'do') => spawnSync('node', [play, cmd, '1', '--port', '1'], {
  encoding: 'utf8', windowsHide: true, env: { ...process.env, TW_PLAY_COUNT_FILE: '', ...env },
});

test('cap: silent through 2, warns from 3 to 10, refuses the 11th', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'tw-playcap-'));
  const file = path.join(dir, 'play-count.txt');
  try {
    for (let n = 1; n <= 11; n++) {
      const r = run({ TW_PLAY_COUNT_FILE: file });
      if (n <= 2) assert.doesNotMatch(r.stderr, /WARNING/, `call ${n}`);
      else if (n <= 10) assert.match(r.stderr, new RegExp(`WARNING: play.mjs call ${n}/10 `), `call ${n}`);
      else {
        assert.equal(r.status, 1);
        assert.match(r.stdout, /play\.mjs cap reached \(10\/10 calls in this worker run\); stop probing and report/);
        assert.doesNotMatch(r.stderr, /WARNING/);
      }
    }
    assert.equal(fs.readFileSync(file, 'utf8'), '10');
    // commands that don't use the game are not counted
    run({ TW_PLAY_COUNT_FILE: file }, 'status');
    assert.equal(fs.readFileSync(file, 'utf8'), '10');
  } finally { fs.rmSync(dir, { recursive: true, force: true }); }
});

test('cap: unaffected when TW_PLAY_COUNT_FILE is unset', () => {
  for (let n = 0; n < 12; n++) {
    const r = run({});
    assert.doesNotMatch(r.stderr, /WARNING/);
    assert.doesNotMatch(r.stdout, /cap reached/);
  }
});
