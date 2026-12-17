import assert from 'node:assert/strict';
import test from 'node:test';
import { setReadyWait } from '../checks/lib/ready.mjs';

test('a slow save can exceed the command timeout and the default loader wait', () => {
  const env = { TW_READY_MS: '300000' };
  setReadyWait(env, '600');
  assert.equal(env.TW_READY_MS, '600000');
});

test('missing or invalid seconds cannot silently shorten the wait', () => {
  for (const value of [undefined, true, '0', '-1', 'abc', 'Infinity', '3000000']) {
    assert.throws(() => setReadyWait({}, value), /--ready/);
  }
});
