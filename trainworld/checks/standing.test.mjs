import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { invocation, outcome, confirm, fileFailures, failureKey } from './standing.mjs';

test('invocations keep private servers and numeric seed counts off the shared port', () => {
  for (const [file, mode] of Object.entries({
    't1811-track-tool.mjs': 'url', 't1053-load-check.mjs': 'own Vite', 'loadfail.mjs': 'own Vite',
    't1007-panic.mjs': 'BASE', 'smoke.mjs': 'own Vite', 't5453-standin.mjs': 'bare',
    't2125-edit-note.mjs': 'port', 'held-saves.mjs': 'bare', 'settings-matrix.mjs': 'own Vite',
    'incremental-complexes.mjs': 'bare', 'incremental-labels.mjs': 'bare', 'incremental-strokes.mjs': 'bare',
  })) assert.equal(invocation(file), mode, file);
});

test('only two failures file, including timeouts', () => {
  assert.deepEqual([0, 1, 2, 3, null].map(outcome), ['ok', 'failed', 'could not run', 'not due', 'failed']);
  assert.equal(confirm('failed', 'failed'), 'FAIL');
  assert.equal(confirm('failed', 'could not run'), 'could not run');
  assert.equal(confirm('could not run', 'failed'), 'failed');
  const status = confirm('failed', 'ok');
  assert.equal(status, 'flaky');
  assert.deepEqual(fileFailures([{ status }], '.', assert.fail), []);
});

test('first pass groups failures, smoke stands alone, later contexts fit tasks.py', t => {
  const dir = mkdtempSync(join(tmpdir(), 'standing-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  writeFileSync(join(dir, 'check.log'), 'ignored\none\ntwo\n' + 'word '.repeat(100));
  const rows = first => ['a.mjs', 'b.mjs'].map(file => ({
    file, status: 'FAIL', commit: 'abcd', lastPass: '1234', log: 'check.log', key: failureKey(file, first),
  }));
  const fake = (key, title, context) => {
    assert.ok(context.split(/\s+/).length <= 60);
    assert.ok(!context.includes('ignored'));
    return key;
  };
  assert.deepEqual(fileFailures(rows(true), dir, fake), ['standing:first-pass']);
  const list = readFileSync(join(dir, 'first-pass.md'), 'utf8');
  assert.match(list, /a\.mjs.*abcd.*1234.*check\.log.*one two/);
  assert.match(list, /b\.mjs/);
  assert.equal(failureKey('smoke.mjs', true), 'standing:smoke.mjs');
  assert.deepEqual(fileFailures(rows(false), dir, fake), ['standing:a.mjs', 'standing:b.mjs']);
});
