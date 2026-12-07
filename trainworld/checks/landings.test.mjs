// node --test trainworld/checks/landings.test.mjs
import assert from 'node:assert/strict';
import test from 'node:test';
import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { retryMachine } from './agent-tree.mjs';
import { MACHINE_EXIT } from './cores.mjs';
import { appendLedger, dayLine, readLedger } from './landings.mjs';

test('dayLine sums only the given day, by kind, gross and net', () => {
  const rows = [
    { t: '2026-12-05T09:00:00Z', change: 'fix', decisions: { added: 3, removed: 1 }, lines: { added: 40, removed: 10 } },
    { t: '2026-12-05T11:00:00Z', change: 'delete', decisions: { added: 0, removed: 9 }, lines: { added: 2, removed: 300 } },
    { t: '2026-12-05T12:00:00Z', change: 'fix', decisions: { added: 2, removed: 0 }, lines: { added: 5, removed: 0 } },
    { t: '2026-12-04T23:59:00Z', change: 'feature', decisions: { added: 50, removed: 0 }, lines: { added: 900, removed: 0 } },
  ];
  assert.equal(dayLine(rows, '2026-12-05'),
    'landings 2026-12-05 UTC: 3 (2 fix, 1 delete); decisions +5/-10 gross (net -5), lines +47/-310 (net -263)');
  assert.equal(dayLine([], '2026-12-05'), 'landings 2026-12-05 UTC: 0 (none); decisions +0/-0 gross (net 0), lines +0/-0 (net 0)');
});

test('agent-tree.mjs finish refuses, before anything changes, without a known --change', () => {
  const script = fileURLToPath(new URL('./agent-tree.mjs', import.meta.url));
  for (const extra of [[], ['--change', 'move']]) {
    const r = spawnSync(process.execPath, [script, 'finish', 'no-such-tree-t5502', 'a sentence', '--no-task', ...extra], { encoding: 'utf8', windowsHide: true });
    assert.equal(r.status, 2, r.stderr);
    assert.match(r.stderr, /--change fix\|feature\|delete\|refactor\|docs\|tooling is required/);
  }
});

test('a check stopped by the machine runs once more, a failed or passed one does not', () => {
  const runs = (...codes) => { let n = 0; const r = retryMachine(() => ({ status: codes[n++] })); return [r.status, n]; };
  assert.deepEqual(runs(0), [0, 1]);
  assert.deepEqual(runs(1), [1, 1]);
  assert.deepEqual(runs(MACHINE_EXIT, 0), [0, 2]);
  assert.deepEqual(runs(MACHINE_EXIT, MACHINE_EXIT), [MACHINE_EXIT, 2]);
});

test('the ledger appends rows and skips a torn line', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'landings-'));
  const file = path.join(dir, 'landings.jsonl');
  try {
    assert.deepEqual(readLedger(file), []);
    appendLedger(file, { t: '2026-12-05T01:00:00Z', change: 'docs' });
    fs.appendFileSync(file, '{"t": "torn\n');
    appendLedger(file, { t: '2026-12-05T02:00:00Z', change: 'tooling' });
    assert.deepEqual(readLedger(file).map((r) => r.change), ['docs', 'tooling']);
  } finally { fs.rmSync(dir, { recursive: true, force: true }); }
});
