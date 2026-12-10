// node trainworld/checks/play-invariants.test.mjs
import assert from 'node:assert/strict';
import test from 'node:test';
import { SEE, formatInvariant } from './lib/reads.mjs';

test('formatInvariant: matches InvariantPill layout and includes detail when distinct', () => {
  assert.equal(
    formatInvariant({ inv: 'I5', line: 1, name: 'Line 2', node: 419, detail: 'stand point 3.2 m off line', count: 1 }),
    'I5 line 1 "Line 2", node 419: stand point 3.2 m off line',
  );
  assert.equal(
    formatInvariant({ inv: 'I5', line: 0, name: '', node: 0, detail: '' }),
    'I5 line 0, node 0',
  );
  assert.equal(
    formatInvariant({ inv: 'I5', line: null, node: null, detail: "kept drawn rows differ from the sim's" }),
    "I5 kept drawn rows differ from the sim's",
  );
  assert.equal(
    formatInvariant({ inv: 'I2', line: 7, name: 'Line 4', node: null, detail: 'missing stop' }),
    'I2 line 7 "Line 4": missing stop',
  );
  assert.equal(formatInvariant(null), '');
});

test('formatInvariant: DOM fallback shape avoids duplicating detail when where equals detail', () => {
  assert.equal(
    formatInvariant({ inv: 'I5', where: 'line 1 "Line 2", node 419', detail: 'run 0 entries 0 -> 1' }),
    'I5 line 1 "Line 2", node 419: run 0 entries 0 -> 1',
  );
  assert.equal(
    formatInvariant({ inv: 'I5', where: 'kept drawn rows differ', detail: 'kept drawn rows differ' }),
    'I5 kept drawn rows differ',
  );
});

test('SEE.invariants: falls back to .invariant-pill DOM element when /src module is unavailable', async () => {
  const prevDoc = globalThis.document;
  try {
    globalThis.document = { querySelector: () => null };
    assert.deepEqual(await SEE.invariants(), []);

    const pill = {
      querySelector: (sel) => (sel === 'b' ? { textContent: 'I5' } : sel === 'span' ? { textContent: 'line 1 "Line 2", node 419' } : null),
      getAttribute: (k) => (k === 'title' ? 'stand point 3.2 m off line' : null),
    };
    globalThis.document = { querySelector: (sel) => (sel === '.invariant-pill' ? pill : null) };
    const raw = await SEE.invariants();
    assert.equal(raw.length, 1);
    assert.equal(formatInvariant(raw[0]), 'I5 line 1 "Line 2", node 419: stand point 3.2 m off line');
  } finally {
    if (prevDoc === undefined) delete globalThis.document;
    else globalThis.document = prevDoc;
  }
});
