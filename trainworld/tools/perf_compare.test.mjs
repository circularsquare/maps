import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { FIGURES, badOptions, drift, faults, findBuild, judge, liveGame, refusal, report, unlike } from './perf_compare.mjs';

const facts = (over = {}) => ({ converted: false, lines: 109, running: 109, trains: 900, zones: ['bri', 'nyc', 'phl', 'tre'], markets: ['a', 'b', 'c'], workers: 2, shared: 2,
  flags: '?published=1', graphics: 'D3D11', drawn: { map: 1, lines: 0.04 }, missing: [], errors: [], unopened: [], ...over });
const run = (k = 1) => ({ wall: { trackShown: 10 * k, firstMap: 19 * k, trips: 160 * k, editShows: 1.3 * k, editTrips: 110 * k }, cpu: { load: 280 * k },
  mem: { tabPeak: 2270 * k, settled: { total: 1893 * k } }, work: { solves: 1, railTripsPerDay: 1 }, facts: facts() });

describe('two sides are alike', () => {
  it('refuses a build that opened no intercity markets, and says how to fix it', () => {
    const why = unlike('v0474', facts({ markets: [] }), 'new', facts());
    assert.equal(why.length, 1);
    assert.match(why[0], /^intercity markets opened: 0 in v0474, 3 in new\. To fix: .*data made for it/);
    const text = refusal('nyc', why);
    assert.equal(text.match(/not comparable: intercity markets opened: 0 in v0474/g).length, FIGURES.length);
  });
  it('refuses other lines, workers, flags or graphics, and a fact neither side has', () => {
    for (const over of [{ lines: 108 }, { running: 100 }, { workers: 3 }, { flags: '' }, { graphics: 'SwiftShader' }, { zones: ['nyc'] }]) assert.equal(unlike('a', facts(over), 'b', facts()).length, 1, JSON.stringify(over));
    assert.equal(unlike('a', facts({ graphics: null }), 'b', facts({ graphics: null })).length, 1);
    assert.deepEqual(unlike('a', facts({ shared: 1, trains: 880 }), 'b', facts()), []);
  });
  it('finds a converted save, missing and unreadable files and a page error in one opening', () => {
    assert.equal(faults(facts({ converted: true, missing: ['packs/nyc.bin'], errors: ['pageerror: x'], unopened: ['demand: market pack nyc would not open: x'] })).length, 4);
    assert.deepEqual(faults(facts({ converted: true }), { converts: true }), []);
  });
  it('compares which cities and markets opened, not how many', () => {
    const [why] = unlike('a', facts({ markets: ['a', 'b', 'd'] }), 'b', facts());
    assert.match(why, /^intercity markets opened: 3 \(d\) in a, 3 \(c\) in b\./);
    assert.match(unlike('a', facts({ zones: ['bri', 'nyc', 'phl', 'xxx'] }), 'b', facts())[0], /^cities opened: 4 \(xxx\)/);
    assert.equal(drift(facts(), facts({ markets: ['a', 'b', 'd'] })).length, 1);
  });
  it('a side with nothing loaded is at fault even when the other has nothing too', () => {
    for (const over of [{ zones: [] }, { zones: null }, { running: 0 }, { workers: 0 }, { graphics: 'none' }]) assert.equal(faults(facts(over)).length, 1, JSON.stringify(over));
    assert.deepEqual(faults(facts({ markets: [] })), []);
  });
  it('refuses a side that drew no map or lines, also when neither did', () => {
    assert.deepEqual(faults(facts({ drawn: { map: 0, lines: 0 } })), ['it drew no map', 'it drew no lines']);
    assert.equal(faults(facts({ drawn: undefined })).length, 2);
  });
  it('drops a run whose city went to fewer workers than before timing', () => assert.equal(drift(facts(), facts({ shared: 1 })).length, 1));
});

describe('the verdict', () => {
  const [track, , trips] = FIGURES, of = (a) => a.map((x) => ({ wall: { trackShown: x, trips: x } }));
  it('one build against itself is the same in every figure', () => assert.ok(FIGURES.every((f) => judge([run(), run(1.01), run(0.99)], [run(1.01), run(), run()], f, 'laptop').say === 'same')));
  it('slower only outside the normal range of the computer it ran on', () => {
    const [a, b] = [of([7.3, 7.6, 7.6]), of([10.2, 11.6, 10.7])];
    assert.equal(judge(a, b, track, 'laptop').say, 'slower');
    assert.notEqual(judge(a, b, track, 'pc').say, 'slower');
    assert.equal(judge(b, a, track, 'laptop').say, 'faster');
  });
  it('can\'t tell when one build\'s runs reach the other\'s', () => assert.equal(judge(of([87, 88, 87]), of([109, 67, 119]), trips, 'laptop').say, 'can\'t tell'));
  it('a missing reading is never a number', () => assert.deepEqual(judge(of([1]), [{ wall: {} }], track, 'pc'), { say: 'not comparable', change: null }));
  it('gives no verdict when the timing was spoiled', () => {
    const text = report({ title: 't', oldName: 'a', newName: 'b', base: [run()], head: [run(2)], machine: 'pc', unfair: 'too many cores' });
    assert.match(text, /NOT FAIR, so no verdict: too many cores/);
    assert.equal(text.match(/\| not fair \|/g).length, FIGURES.length);
    assert.doesNotMatch(text, /Slower|slower|\+100%/);
  });
  it('the report says what kind of comparison it is', () => assert.match(report({ title: 't', oldName: 'a', newName: 'b', base: [run()], head: [run(2)], machine: 'pc' }), /code and data together[\s\S]*Slower or more: track shown \+100%/));
});

it('refuses --first-open with --setup, and options that let the sides differ', () => {
  assert.match(badOptions(['--first-open', '--setup']), /give one of them/);
  assert.match(badOptions(['--query', 'x']), /no --query/);
  assert.equal(badOptions(['--first-open', '--pairs', '3']), null);
});
it('gives no verdict on what waits for files when a side is the live game', () => {
  const text = (live) => report({ title: 't', oldName: 'v1 live', newName: 'b', base: [{ ...run(), filesIn: 9 }], head: [{ ...run(2), filesIn: 2 }], machine: 'pc', live });
  const one = text(['v1 live']), both = text(['v1 live', 'b']);
  for (const t of [one, both]) {
    for (const name of ['track shown', 'lines shown', 'trips calculated']) assert.match(t, new RegExp('\\| ' + name + ' \\|.*\\| - \\|.*\\| not fair: downloads \\|'));
    assert.match(t, /\| trips calculated, after the last city file \| 151 s \| 318 s \| - \| - \| no verdict \|/);
    assert.match(t, /Slower or more: edit shows up \+100%/);
  }
  assert.match(one, /v1 live downloads its files over the internet and the other side reads them from this computer/);
  assert.match(both, /Both sides download their files over the internet/);
  assert.doesNotMatch(both, /from this computer/);
  assert.doesNotMatch(text([]), /not fair|last city file|over the internet/);
});
it('opens no address but the live game\'s', () => assert.rejects(liveGame('https://example.com/trainsworld/'), /is not the live game/));
it('a side must be a release or a build', () => assert.throws(() => findBuild('v0474-nothing'), /neither a build's folder nor a release/));
