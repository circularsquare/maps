import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { count, DEMAND_PAGE, named } from './demand-rules.mjs';
import { parseDoc } from './track-rules.mjs';

const row = (n, code, check = 'none yet') => `| M${n} | rule ${n} | Anita | ${code} | ${check} |`;

test('the page has every rule number once, in order', () => {
  const rows = parseDoc(fs.readFileSync(fileURLToPath(new URL('../docs/demand-rules.md', import.meta.url)), 'utf8'), DEMAND_PAGE);
  assert.ok(rows.length >= 210);
  assert.deepEqual(rows.map((r) => r.id), rows.map((_, i) => `M${i + 1}`));
});

test('each rule counts once, by the best thing that names it', (t) => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'dr-'));
  t.after(() => fs.rmSync(root, { recursive: true, force: true }));
  const files = {
    'docs/demand-rules.md': [
      row(1, '`a.rs` `SHARE`', '`a/tests.rs` `shares`'),
      row(2, '`a.rs` `SHARE`'),
      row(3, '`a.rs`'),
      row(4, '`a.rs` `GONE`', '`a/tests.rs` `helper`, `lost`'),
      row(5, '`none.rs` `SHARE`', '`pipeline/test_b.py` `test_b`'),
      row(6, '`a.rs`'), row(7, '`a.rs`'), row(8, '`a.rs`'), row(9, '`a.rs`'), row(10, '`pipeline/b.csv` `nearby`'),
    ].join('\n'),
    'sim/src/demand/a.rs': '// M99 was dropped\npub const SHARE: f64 = 0.1;\n',
    'sim/src/demand/a/tests.rs': '/// M6–M7\n#[test]\nfn shares() {}\nfn helper() {}\n',
    'app/src/game/c.ts': '// docs/demand-market.md M8\nconst path = "M9 0L5 5";\n// M9 is a motorway\n',
    'pipeline/b.csv': 'name,nearby\n',
    'pipeline/test_b.py': 'def test_b():\n    pass\n',
  };
  for (const [file, text] of Object.entries(files)) {
    fs.mkdirSync(path.dirname(path.join(root, file)), { recursive: true });
    fs.writeFileSync(path.join(root, file), text);
  }
  const got = count(root), ids = (rows) => rows.map((r) => r.id);
  assert.deepEqual([got.rules, got.tested, ids(got.onlyCode), ids(got.nothing)], [10, 4, ['M2', 'M8', 'M10'], ['M3', 'M4', 'M9']]);
  assert.deepEqual(got.dead, [
    'M4: Code name GONE not in a.rs',
    'M4: Check name helper in a/tests.rs is not a test',
    'M4: Check name lost not in a/tests.rs',
    'M5: Code file none.rs not found',
  ]);
  assert.deepEqual(got.unknown, ['sim/src/demand/a.rs:1: M99']);
});

test('a comment on or in a test names it by a test, one beside it by code', () => {
  const src = '/// M1\n#[test]\n#[ignore]\nfn on() {}\n/// M2\npub fn beside() {}\nconst S: &str = "M3";\n#[cfg(test)]\nmod tests {\n    // M4\n}\n';
  assert.deepEqual(named('sim/src/demand/x.rs', src).map((m) => [m.id, m.line, m.test]), [['M1', 1, true], ['M2', 5, false], ['M4', 10, true]]);
  assert.deepEqual(named('sim/src/track/x.rs', src), []);
  assert.deepEqual(named('pipeline/test_x.py', '"""docs/demand-rules.md M5"""\nx = "M6"  # M7\n').map((m) => [m.id, m.test]), [['M5', true]]);
});
