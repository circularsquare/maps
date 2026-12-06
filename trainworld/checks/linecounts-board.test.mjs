// node --test trainworld/checks/linecounts-board.test.mjs   (T-5502: board/linecounts.js's track breakdown and daily gross views)
import assert from 'node:assert/strict';
import test from 'node:test';
import fs from 'node:fs';
import vm from 'node:vm';

// linecounts.js is a page script on board.js's globals: a tiny element stand-in is enough to render into.
function load() {
  const node = (tag, attrs = {}, ...kids) => ({ tag, attrs, kids: kids.flat(), append(...k) { this.kids.push(...k.flat()); }, replaceChildren() { this.kids = []; }, addEventListener() {}, setAttribute() {} });
  const box = node('section');
  const ctx = { localStorage: { getItem: () => null, setItem() {} }, el: node, svg: node, $: () => box, Date, Math, Number, Object, String, JSON };
  vm.runInNewContext(`${fs.readFileSync(new URL('../board/linecounts.js', import.meta.url), 'utf8')}\nthis.api = { lcTrackSeries, lcGrossDays, renderLineCounts, set: (lc, m) => { LC = lc; LC_METRIC = m; } };`, ctx);
  return { ...ctx.api, box };
}
const texts = (n) => (typeof n === 'string' ? [n] : (n.kids || []).flatMap(texts));

test('gross rows sum per UTC day', () => {
  const { lcGrossDays } = load();
  const rows = [
    { t: '2026-12-04T10:00Z', gross: { lines: { added: 5, removed: 1 } } },
    { t: '2026-12-05T01:00Z', gross: { lines: { added: 10, removed: 20 }, dec: { added: 1, removed: 2 } } },
    { t: '2026-12-05T09:00Z', gross: { lines: { added: 3, removed: 4 } } },
    { t: '2026-12-05T10:00Z' },
  ];
  assert.deepEqual(JSON.parse(JSON.stringify(lcGrossDays(rows, 'lines'))), [
    { day: '2026-12-04', added: 5, removed: 1 }, { day: '2026-12-05', added: 13, removed: 24 }]);
  assert.equal(lcGrossDays(rows, 'dec').length, 1);
});

test('track series keep the biggest parts and fold the rest into other', () => {
  const { lcTrackSeries } = load();
  const track = Object.fromEntries(Array.from({ length: 10 }, (_, i) => [`p${i}`, 100 - i]));
  const s = lcTrackSeries({ track });
  assert.equal(s.length, 8);
  assert.equal(s[0].key, 'p0');
  assert.deepEqual([...s[7].of], ['p7', 'p8', 'p9']);
});

test('each view renders, and the lines view shows game vs tools', () => {
  const lc = { sections: [{ slug: 'sim/track', name: 'Sim: track' }, { slug: 'tools', name: 'Tools' }], milestones: {}, overrides: [], rows: [
    { t: '2026-12-04T00:00Z', c: 'a', sec: { 'sim/track': 10, tools: 5 }, test: 1, track: { net: 10 } },
    { t: '2026-12-05T00:00Z', c: 'b', sec: { 'sim/track': 12, tools: 9 }, test: 1, track: { net: 12 }, gross: { lines: { added: 6, removed: 0 }, dec: { added: 1, removed: 0 } } },
  ] };
  const api = load();
  for (const m of ['lines', 'decisions', 'cases', 'track', 'grosslines', 'grossdec']) {
    api.set(lc, m);
    api.renderLineCounts();
    assert.ok(api.box.kids.length, m);
    if (m === 'lines') assert.ok(texts(api.box).some((t) => t.startsWith('game 12, tools 9')));
    if (m === 'grosslines') assert.ok(texts(api.box).includes('+6 / -0 over 1 day(s)'));
  }
});
