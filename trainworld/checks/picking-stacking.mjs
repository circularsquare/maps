// Picking follows visible instance/layer stacking, including smaller bubbles drawn over large
// ones. Run from maps: node trainworld/checks/picking-stacking.mjs
import assert from 'node:assert/strict';
import { loadApp } from './lib.mjs';
import { PROFILES_PER_LINE } from './lib/profiles.mjs';
class Element {
  style = {}; children = []; childNodes = []; content = { childNodes: [] }; listeners = {}; offsetWidth = 40; offsetHeight = 20;
  classList = { add() {}, remove() {}, toggle() {} };
  appendChild(el) { this.children.push(el); }
  replaceChildren(...els) { this.children = els; }
  getBoundingClientRect() { return { left: 20, top: 30, bottom: 50 }; }
  querySelectorAll() { return []; }
  addEventListener(type, f) { (this.listeners[type] ??= []).push(f); }
}
globalThis.location = { search: '' };
globalThis.document = { visibilityState: 'visible', documentElement: { dataset: {}, style: { setProperty() {}, removeProperty() {} } }, addEventListener() {}, createElement: () => new Element(), createDocumentFragment: () => new Element(), fonts: { ready: Promise.resolve() } };
const { NetworkRenderer, pick, trackAt, discAt, startClock, CapacityMarkers, selection, tool, addFinder, startHover, HOME_ANCHOR, toLngLat, packMeta } = await loadApp(`
  export { NetworkRenderer } from '@app/src/map/renderer.ts';
  export { pick, trackAt } from '@app/src/map/pick.ts';
  export { discAt } from '@app/src/map/demandHover.ts';
  export { startClock } from '@app/src/game/clock.ts';
  export { CapacityMarkers } from '@app/src/map/capacityMarkers.ts';
  export { selection, tool } from '@app/src/game/ui.ts';
  export { addFinder, startHover } from '@app/src/map/demandHover.ts';
  export { HOME_ANCHOR, toLngLat } from '@app/src/map/geo.ts';
  export { packMeta } from '@app/src/map/profiles.ts';`);
startClock(0).setRunning(false);
const F = a => new Float32Array(a);
const strokes = (ys, colours, edges = colours) => ({ count: ys.length, seg: F(ys.flatMap(y => [-30, y, 30, y])), colour: new Uint32Array(colours), edge: new Uint32Array(edges), flags: new Float32Array(ys.length) });
const n = {
  stations: F([0, 0, 0, 3, 0, 0]), stationIds: ['under', 'over'], stationCount: 2,
  lines: strokes([0, 3], [1, 2]), track: strokes([0, 3], [10, 20]),
  junctionIds: [], junctions: F([]),
  meta: packMeta(2, [[0, 0, 1, 100, 100], [PROFILES_PER_LINE, 0, 1, 100, 100]]),
  phases: F([0, 0, 0, 0]), lineTable: F([0, 2, 100, 100, 2, 2, 100, 100, 0, 0, 0, 0, 0, 0, 0, 0]),
  samples: F([0, 0, 100, 0, 3, 0, 103, 0]),
  vehicles: F([100, 100, 1, 0, 100, 100, 1, 0]),   // per line: length, capacity, cars, LineKind (networkTypes.ts)
};
const ov = { camMatrix: [], toScreen: (x, y) => [x, y], toScreenInto: (x, y, out, at = 0) => { out[at] = x; out[at + 1] = y; }, renderer: Object.assign(new NetworkRenderer(), {
  net: n, slotPx: 6, trips: F([0, 0, PROFILES_PER_LINE, 0]), tripEpoch: 0, tripCount: 2, detailedTrains: false,
}) };
// a station under the pointer wins over a train there (T-1414); trains stay clickable elsewhere
assert.equal(pick(ov, 0, 0, true).station, 'under', 'a station wins over a train at the same spot');
ov.renderer.net = { ...n, stationCount: 0 };
assert.equal(pick(ov, 0, 0, true).line, '1', 'last train wins even if another is closer');
ov.renderer.net = n;
// overlapping platforms: the last drawn wins; overlapping dots: the nearest centre (T-313)
assert.equal(pick(ov, 0, 0, false).station, 'under', 'dots: the nearest centre wins');
assert.equal(pick(ov, 3, 0, false).station, 'over', 'dots: each picks its own station');
const dotStyle = ov.renderer.stationStyle;
ov.renderer.stationStyle = { ...dotStyle, boxes: true };
assert.equal(pick(ov, 0, 0, false).station, 'over', 'platforms: last station wins overlapping hits');
ov.renderer.stationStyle = dotStyle;
ov.renderer.net = { ...n, stationCount: 0 };
assert.equal(pick(ov, 0, 0, false).line, '2', 'last line stroke wins');
// track strokes are thinner than the slop: the track under the pointer, not one drawn after it 3 px off (T-5823)
assert.equal(pick(ov, 0, 0, false, { kind: 'line', line: '2' }).edge, 10, 'selected line still cycles to the track under the pointer');
assert.equal(pick(ov, 0, 0, false, { kind: 'line', line: '1' }).edge, 10, 'selected highlight pass beats later ordinary line strokes');
assert.equal(pick(ov, 0, 3, false, { kind: 'line', line: '2' }).edge, 20, 'and on the other track, that one');
ov.renderer.slotPx = 0;
assert.equal(pick(ov, 0, 0, false).edge, 10, 'hidden line strokes cannot win in height/speed mode');
// T-5823: Select (pick) and Delete (trackAt) take the same track, in either order drawn; on track drawn on top of
// track, the last drawn first, and a click again there with it picked (nothing to narrow) the next, then round
ov.screenToLocal = (x, y) => [x, y];
for (const [ys, edges] of [[[0, 3], [10, 20]], [[3, 0], [20, 10]]]) {
  ov.renderer.net = { ...n, stationCount: 0, track: strokes(ys, edges) };
  for (const [y, want] of [[0, 10], [1, 10], [2, 20], [3, 20]]) {
    assert.equal(pick(ov, 0, y, false).edge, want, `Select takes track ${want} at y ${y}, drawn ${edges}`);
    assert.equal(trackAt(ov, 0, y), want, `Delete takes track ${want} at y ${y}, drawn ${edges}`);
  }
}
ov.renderer.net = { ...n, stationCount: 0, track: strokes([0, 0, 0], [10, 20, 30]) };
let sel = pick(ov, 0, 0, false, null, true);
const seen = [sel.edge];
for (let k = 0; k < 4; k++) seen.push((sel = pick(ov, 0.5, 0, false, sel, true)).edge);
assert.deepEqual(seen, [30, 20, 10, 30, 20], 'Select: track drawn on top of track, the last drawn first, a click again the next, then round');
sel = pick(ov, 20, 0, false, sel, true);
assert.equal(sel.edge, 30, 'Select: a click elsewhere starts at the first again');
assert.equal(pick(ov, 20, 0, false, sel, true, undefined, () => true).edge, 30, 'Select: a pick that narrows there does not step');
sel = pick(ov, 20, 0, false, sel, true);
assert.equal(sel.edge, 20, 'Select: once narrowed, the next');
assert.equal(pick(ov, 20, 0, false, sel, true, undefined, () => true).edge, 20, 'Select: the next, while it narrows, stays');
assert.deepEqual([0, 1, 2, 3].map(() => trackAt(ov, 0, 0, () => true, true)), [30, 20, 10, 30], 'Delete: a click again where the track stays takes the next');
assert.equal(trackAt(ov, 0, 0, () => true), 20, 'Delete: the hover shows what the next click takes');
assert.equal(trackAt(ov, 0, 0), 30, 'without a tool rule, the first');
ov.renderer.net = { ...n, stationCount: 0 };
assert.equal(pick(ov, 500, 500, true), null, 'empty map remains empty');
const discs = F([0, 0, 10, 0, 0, 0, 1, 0, 3, 0, 4, 0, 0, 0, 1, 0]);
// discAt takes the pointer on the ground and the discs' draw anchor (T-317)
const P = (x, y) => { const [lng, lat] = toLngLat(x, y, HOME_ANCHOR); return { lng, lat }; };
assert.equal(discAt(discs, P(0, 0), HOME_ANCHOR), 1, 'top smaller disc beats closer underlying centre');
assert.equal(discAt(discs, P(-8, 0), HOME_ANCHOR), 0, 'exposed part of underlying disc remains selectable');
assert.equal(discAt(discs, P(13, 0), HOME_ANCHOR, 3), 1, 'hit radius follows size control');
assert.equal(discAt(discs, P(50, 50), HOME_ANCHOR), -1);
const container = new Element();
const map = { getContainer: () => container, getZoom: () => 13, on() {}, unproject: () => ({ lng: -73.98, lat: 40.73 }) };
const markers = new CapacityMarkers(container, { ...ov, afterMapFrame: [], canvas: { clientWidth: 1000, clientHeight: 1000 } }, map);
markers.set({ capacity: [[{ x: 100, y: 100, rho: 0.95, delayS: 60, kind: 4 }]], nodes: new Map([[42, { id: 42, ports: 3, lng: -73.98, lat: 40.73 }]]) }, 0);
// the tags sit in the box's pan plane (T-1207)
const mark = container.children[0].children[0].children[0];
const event = { clientX: 145, clientY: 140, shiftKey: true, buttons: 0, target: { closest: () => mark }, stopPropagation() { this.stopped = true; } };
let covered = true;
addFinder(100, () => covered ? ['Top bubble'] : null);
const topSelection = { kind: 'commuters', end: 'home', cells: [3], areas: 1 };
markers.demandClick = (x, y, add) => { assert.deepEqual([x, y, add], [125, 110, true]); return covered ? topSelection : undefined; };
mark.onclick(event);
assert.equal(selection.peek(), topSelection, 'bubble above DOM capacity tag wins click');
assert.equal(event.stopped, true);
mark.onmousemove(event);
assert.equal(container.children[1].style.display, 'none', 'covered capacity tooltip is suppressed');
startHover(map);
container.listeners.mousemove[0](event);
assert.equal(container.children[2].style.display, '', 'demand hover still works over a DOM capacity target');
covered = false;
mark.onclick(event);
assert.deepEqual(selection.peek(), { kind: 'junction', node: 42 }, 'exposed capacity tag retains junction link');
mark.onmousemove(event);
assert.equal(container.children[1].style.display, '', 'exposed capacity tooltip remains available');
tool.value = 'station'; selection.value = null;
mark.onclick(event);
assert.equal(selection.peek(), null, 'construction tools are not overridden by a capacity junction link');
console.log('T-133 picking checks passed: network/disc stacking, hidden layers, selected highlights, capacity clicks/hover, and tool priority.');
