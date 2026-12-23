import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { existsSync, mkdtempSync, rmSync, utimesSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { NIGHTLY, takeRun, outcome, confirm, fileFailures } from './standing.mjs';

test('every listed file exists', () => {
  assert.deepEqual(Object.keys(NIGHTLY).filter(file => !existsSync(new URL(file, import.meta.url))), []);
});

test('a live owner keeps the run, a dead one or a reused id does not', t => {
  const dir = mkdtempSync(join(tmpdir(), 'standing-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const lock = join(dir, 'run.lock');
  assert.equal(takeRun(lock), true);
  assert.equal(takeRun(lock), false);
  utimesSync(lock, 1e9, 1e9);   // written long before this process started
  assert.equal(takeRun(lock), true);
  writeFileSync(lock, String(spawnSync(process.execPath, ['-e', ''], { windowsHide: true }).pid));
  assert.equal(takeRun(lock), true);
});

test('only two failures file,including timeouts', () => {
  assert.deepEqual([0, 1, 2, 3, null].map(outcome), ['ok', 'failed', 'could not run', 'failed', 'failed']);
  assert.equal(confirm('failed', 'failed'), 'FAIL');
  assert.equal(confirm('failed', 'could not run'), 'could not run');
  assert.equal(confirm('could not run', 'failed'), 'failed');
  const status = confirm('failed', 'ok');
  assert.equal(status, 'flaky');
  assert.deepEqual(fileFailures([{ status }], '.', assert.fail), []);
});

test('two failures file two tasks, each context fits tasks.py', t => {
  const dir = mkdtempSync(join(tmpdir(), 'standing-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  writeFileSync(join(dir, 'check.log'), 'ignored\none\ntwo\n' + 'word '.repeat(100));
  const rows = ['a.mjs', 'b.mjs'].map(file => ({ file, status: 'FAIL', commit: 'abcd', lastPass: '1234', log: 'check.log' }));
  const filed = fileFailures(rows, dir, (key, title, context) => {
    assert.ok(context.split(/\s+/).length <= 60);
    assert.match(context, /\.mjs.*abcd.*1234.*check\.log one two/);
    return key;
  });
  assert.deepEqual(filed, ['standing:a.mjs', 'standing:b.mjs']);
});
