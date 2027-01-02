// T-8743, docs/code-map.md "Benches, deploy and tables": an error line leads to the line of code by a release's maps.
//   node --test trainworld/tools/error_line.test.mjs

import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { after, describe, it } from 'node:test';
import { explain } from './error_line.mjs';

const B64 = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
function vlq(n) {
  let v = n < 0 ? (-n << 1) | 1 : n << 1, out = '';
  do {
    const digit = v & 31;
    v >>>= 5;
    out += B64[v ? digit | 32 : digit];
  } while (v);
  return out;
}
/** Source Map v3 mappings for [generated column, source line, name index] by generated line, all in source 0 column 0 */
function mappings(lines) {
  let srcLine = 0, nameIdx = 0;
  return lines.map((segments) => {
    let column = 0;
    return segments.map(([genCol, line, name]) => {
      let seg = vlq(genCol - column) + vlq(0) + vlq(line - 1 - srcLine) + vlq(0);
      if (name !== undefined) { seg += vlq(name - nameIdx); nameIdx = name; }
      column = genCol;
      srcLine = line - 1;
      return seg;
    }).join(',');
  }).join(';');
}

const code = ['function Wb(a){return Ib(a)}const Ib=e=>{throw new RangeError(e)};', 'class q{Wb(){return 1}}'];
const col = (line, text) => code[line].indexOf(text);
const store = mkdtempSync(join(tmpdir(), 'error-line-'));
after(() => rmSync(store, { recursive: true, force: true }));
const assets = join(store, 'mzzzzzz1', 'assets');
mkdirSync(assets, { recursive: true });
writeFileSync(join(store, 'mzzzzzz1', 'release.json'), JSON.stringify({ commit: 'abc123' }));
writeFileSync(join(assets, 'StartLogo-AbC1_-45.js'), code.join('\n'));
writeFileSync(join(assets, 'StartLogo-AbC1_-45.js.map'), JSON.stringify({
  version: 3,
  sources: ['../../../.tw-snap/trainworld/app/src/map/strokes.ts'],
  names: ['staged', 'paint', 'draw'],
  mappings: mappings([
    [[col(0, 'Wb'), 3, 0], [col(0, 'Ib(a)'), 4], [col(0, 'Ib=e'), 7, 1], [col(0, 'throw'), 8]],
    [[col(1, 'Wb'), 12, 2]],
  ]),
}));

const asked = [];
const read = (version, line) => explain(version, line, {
  store,
  builds: { mzzzzzz1: 'v9.1', mzzzzzz0: 'v9.1', myyyyyyy: 'v9.0' },
  sourceLine: (commit, path) => {
    asked.push(`${commit} ${path}`);
    return Array.from({ length: 20 }, (_, i) => `  text of line ${i + 1}`).join('\n');
  },
}).join('\n');

describe('error_line', () => {
  it('reads a position to its file, line, function and code', () => {
    const at = `StartLogo-AbC1_-45.js:1:${col(0, 'throw') + 1}`;
    const out = read('mzzzzzz1', `RangeError: x (at paint (https://a.example/assets/${at}))`);
    assert.ok(out.includes(`${at}\n  src/map/strokes.ts:8 in paint\n    text of line 8`), out);
    assert.equal(asked.at(-1), 'abc123 trainworld/app/src/map/strokes.ts');
  });

  it('reads a counted line, naming every function a name fits', () => {
    const out = read('v9.1', 'page error in StartLogo Wb < Ib < index Qn: RangeError: offset is out of bounds');
    assert.ok(out.startsWith('2 builds are v9.1: reading the newest, mzzzzzz1\nbuild mzzzzzz1 (v9.1), commit abc123'), out);
    for (const [line, name] of [[3, 'staged'], [12, 'draw'], [7, 'paint']]) assert.ok(out.includes(`src/map/strokes.ts:${line} in ${name}`), out);
    assert.ok(out.includes('index Qn\n  no function of that name'), out);
  });

  it('says which versions have maps when this one has none', () => {
    const out = read('v9.0', 'page error in StartLogo Wb');
    assert.ok(out.includes('no maps for v9.0. Maps are kept for: mzzzzzz1 (v9.1).'), out);
  });
});
