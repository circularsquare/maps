// node --test trainworld/checks/l10n-write.test.mjs
import assert from 'node:assert/strict';
import test from 'node:test';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { editJson, gluedColons, mergeKeyed } from './l10n-write.mjs';

const I18N = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'app', 'src', 'i18n');
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'l10n-write-'));
test.after(() => fs.rmSync(tmp, { recursive: true, force: true }));

function edited(before, changes) {
  const p = path.join(tmp, 'x.json');
  fs.writeFileSync(p, before);
  editJson(p, changes);
  return fs.readFileSync(p, 'utf8');
}

test('a key with no space after its colon is flagged; a colon inside a key or text is not', () => {
  assert.deepEqual(gluedColons('{\r\n  "a:b": "x:y",\r\n  "c":"d",\r\n  "e\\":f": "g"\r\n}\r\n'), [3]);
});

test('only the changed keys differ: order, indentation and newlines stay', () => {
  const before = '{\r\n\t"b.two":"2",\r\n\t"a.one": "1",\r\n\t"c.three": "3"\r\n}\r\n';
  assert.equal(edited(before, { 'b.two': '2', 'a.one': '1' }), before);
  assert.equal(edited(before, { 'a.one': 'uno' }), before.replace('"1"', '"uno"'));
  assert.equal(edited(before, { 'a.one': null }), before.replace('\t"a.one": "1",\r\n', ''));
  assert.equal(edited(before, { 'c.three': null }), before.replace(',\r\n\t"c.three": "3"', ''));
  assert.equal(edited(before, { 'b.zed': 'z' }), before.replace('"2",\r\n', '"2",\r\n\t"b.zed": "z",\r\n'));
  assert.equal(edited('{\n    "a.one": "1"\n}', { 'b.two': '2' }), '{\n    "a.one": "1",\n    "b.two": "2"\n}');
  assert.equal(edited('{\n}\n', { 'a.one': '1' }), '{\n  "a.one": "1"\n}\n');
});

test('two sides of a message file merge by key, and one key changed both ways is refused', () => {
  const base = '{\n  "a.one": "1",\n  "c.three": "3"\n}\n';
  const ours = base.replace('"3"', '"3",\n  "d.ours": "o"');
  const theirs = base.replace('"3"', '"3",\n  "d.theirs": "t"').replace('  "a.one": "1",\n', '');
  assert.equal(mergeKeyed(base, ours, theirs), '{\n  "c.three": "3",\n  "d.ours": "o",\n  "d.theirs": "t"\n}\n');
  assert.equal(mergeKeyed(base, base.replace('"1"', '"uno"'), base.replace('"1"', '"uno"')), base.replace('"1"', '"uno"'));
  assert.equal(mergeKeyed(base, base.replace('"1"', '"uno"'), base.replace('"1"', '"un"')), null);
  assert.equal(mergeKeyed(null, '{\n  "a": "1"\n}\n', '{\n  "b": "2"\n}\n'), '{\n  "a": "1",\n  "b": "2"\n}\n');
  assert.equal(mergeKeyed(base, null, theirs), null);
});

test('rewriting any message file with its own values leaves its bytes', () => {
  const files = ['context.json', ...['messages', 'sources'].flatMap((d) => fs.readdirSync(path.join(I18N, d)).filter((f) => f.endsWith('.json')).map((f) => `${d}/${f}`))];
  for (const f of files) {
    const raw = fs.readFileSync(path.join(I18N, f), 'utf8');
    const was = raw.split('\n'), now = edited(raw, JSON.parse(raw)).split('\n');
    const i = was.findIndex((l, n) => l !== now[n]);
    assert.ok(i < 0 && was.length === now.length, `${f}:${i + 1} was ${JSON.stringify(was[i])}, written ${JSON.stringify(now[i])}`);
  }
});
