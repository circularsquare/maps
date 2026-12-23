import assert from 'node:assert/strict';
import { existsSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { MARK, runChild } from './lib/progress.mjs';

test('a child marker reaches the parent before exit, ordinary output stays in the tail', async (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'tw-progress-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const end = join(dir, 'end');
  const lines = [];
  t.mock.method(console, 'log', (line) => lines.push([line, existsSync(end)]));
  const result = await runChild('probe', process.execPath, ['-e', `
    console.log('private');
    process.stderr.write('prog');
    console.error('ress halfway');
    setTimeout(() => require('node:fs').writeFileSync(process.argv[1], 'done'), 2000);
  `, end]);
  assert.deepEqual(result, { code: 0, out: 'private\n' });
  assert.ok(existsSync(end));
  assert.equal(lines.length, 1);
  assert.ok(lines[0][0].startsWith(MARK + 'probe halfway'));
  assert.equal(lines[0][1], false);
});

test('a quiet child gets a heartbeat', async (t) => {
  const log = t.mock.method(console, 'log', () => {});
  const result = await runChild('quiet', process.execPath, ['-e', 'setTimeout(() => {}, 850)'], { every: 0.5 });
  assert.equal(result.code, 0);
  assert.ok(log.mock.calls.some(({ arguments: [s] }) => s.startsWith(MARK + 'quiet still running')));
});

test('a timeout stops what the child started too', async (t) => {
  t.mock.method(console, 'log', () => {});
  const result = await runChild('late', process.execPath, ['-e', `
    const c = require('node:child_process').spawn(process.execPath, ['-e', 'setTimeout(() => {}, 20000)'], { stdio: 'ignore', windowsHide: true });
    console.log(c.pid);
    setTimeout(() => {}, 20000);
  `], { timeout: 1500 });
  assert.equal(result.code, null);
  const alive = () => { try { process.kill(Number(result.out), 0); return true; } catch { return false; } };
  for (let k = 0; k < 20 && alive(); k++) await new Promise((r) => setTimeout(r, 100));
  assert.equal(alive(), false);
});

test('wait ignores both success and failure patterns in progress lines', async (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'tw-wait-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const file = join(dir, 'log');
  const wait = fileURLToPath(new URL('./wait.mjs', import.meta.url));
  writeFileSync(file, '\ufeff' + MARK + 'error\n' + MARK + 'done early\ndone now\n', 'utf16le');
  const result = await runChild('wait', process.execPath, [wait, file, 'done', '2', '--fail', 'error']);
  assert.deepEqual(result, { code: 0, out: 'done now\n' });
});
