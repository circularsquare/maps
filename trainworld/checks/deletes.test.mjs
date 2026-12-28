// node --test trainworld/checks/deletes.test.mjs
import assert from 'node:assert/strict';
import test from 'node:test';
import { deleteFailures, parseDeletes } from './deletes.mjs';

const BRIEF = '# Brief\n\n## Deletes\nsymbols: partner_back, keep_backs\nfiles: sim/src/back.rs\nnet lines: <= -5   (non-test source)\n\n## Other\nsymbols: nope\n';
const none = () => [];
const lines = (n) => 'a\n'.repeat(n);

test('parses the Deletes block only', () => {
  assert.deepEqual(parseDeletes(BRIEF), { symbols: ['partner_back', 'keep_backs'], files: ['sim/src/back.rs'], net: { op: '<=', n: -5 } });
  assert.equal(parseDeletes('# nothing'), null);
  assert.deepEqual(parseDeletes('## Deletes\nfiles: (paths that must not exist)\n').files, []);
  const nothing = parseDeletes('## Deletes\nsymbols: none\nfiles:\n');
  assert.deepEqual(nothing, { symbols: [], files: [], net: null });
  assert.deepEqual(deleteFailures(nothing, { hits: none, exists: () => false, pairs: [] }), []);
  const net = (value) => deleteFailures(parseDeletes(`## Deletes\nnet lines: ${value}\n`), { hits: none, exists: () => false, pairs: [] });
  assert.match(net('minus 50')[0], /net lines: minus 50/);
  assert.deepEqual(net('none'), []);
});

test('CRLF line endings parse identically to LF', () => {
  const crlf = parseDeletes(BRIEF.replace(/\n/g, '\r\n'));
  assert.deepEqual(crlf, parseDeletes(BRIEF));
  assert.deepEqual(crlf.symbols, ['partner_back', 'keep_backs']);
  assert.deepEqual(crlf.files, ['sim/src/back.rs']);
  assert.deepEqual(crlf.net, { op: '<=', n: -5 });
});

test('symbols, files and net lines', () => {
  const spec = parseDeletes(BRIEF);
  const pairs = [{ file: 'trainworld/sim/src/x.rs', before: lines(20), after: lines(10) }];
  assert.deepEqual(deleteFailures(spec, { hits: none, exists: () => false, pairs }), []);
  const bad = deleteFailures(spec, { hits: (s) => (s === 'keep_backs' ? ['x.rs:3'] : []), exists: () => true, pairs: [{ file: 'a.rs', before: lines(2), after: lines(3) }] });
  assert.equal(bad.length, 3);
  assert.match(bad[0], /keep_backs still has 1 hit/);
  assert.match(bad[1], /still exists/);
  assert.match(bad[2], /net non-test source lines are 1/);
});

test('rename dodge: newly added old_/legacy_/compat_/_old/_new/_v2 words fail, existing ones do not', () => {
  const spec = { symbols: [], files: [], net: null };
  const run = (before, after) => deleteFailures({ ...spec, net: { op: '<=', n: 99 } }, { hits: none, exists: () => false, pairs: [{ file: 'a.rs', before, after }] });
  for (const id of ['old_route', 'legacy_x', 'compat_y', 'route_old', 'route_new', 'route_v2']) assert.equal(run('fn a() {}', `fn ${id}() {}`).length, 1, id);
  assert.deepEqual(run('fn old_route() {}', 'fn old_route() {}'), []);
  assert.deepEqual(run('// old_route', 'fn old_route() {}'), []);
});
