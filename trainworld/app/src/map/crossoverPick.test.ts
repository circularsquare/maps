// T-5460: a crossover drawn between double track's two tracks, once they are drawn apart, is picked (select, hover,
// delete) where it is the track drawn nearest the pointer; either of the double's own tracks picks the double, and zoomed
// out, before the tracks part, the double is picked as one stroke. Built and blueprint, in either drawing order.
// Run with: npx vite-node src/map/crossoverPick.test.ts
import "./testLocation";
import { LineKind } from "../workers/demandProtocol";
import { LANE_ONE, F_BLUEPRINT, type NetworkBuffers } from "./networkTypes";
import type { Overlay } from "./overlay";
import { CELL_SIDES } from "./cellIndex";
import { joinStrokes } from "./lineAhead";
import { PLACE_STRIDE, placeAt, placeReach, placeScale } from "./linePlace";
import { placeRows } from "./testPlaces";
import { LINE_K, trafficWidth } from "./strokeWidth";
import { StrokeBuilder } from "./trackStrokes";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

// (what `pick` imports touches the page when loaded, as picking-stacking.mjs stands it in)
const g = globalThis as Record<string, unknown>;
g.document ??= { visibilityState: "visible", documentElement: { dataset: {}, style: { setProperty() {}, removeProperty() {} } }, addEventListener() {}, fonts: { ready: Promise.resolve() } };
const { startClock } = await import("../game/clock");
startClock(500);
const { hoverOnly, cacheableHover, carryGrids, pick, trackAt, linesAt, topSeg, SLOP_PX } = await import("./pick");

const HOST = 1, CROSS = 2;
// local units are metres here: the double's centre line y = 0, the crossover from its y = -2 track to its y = +2 one
const host = { edge: HOST, seg: [-50, 0, 50, 0], lane: LANE_ONE };
const cross = { edge: CROSS, seg: [-10, -2, 10, 2], lane: 0 };

function overlay(pieces: (typeof host)[], flags: number, pxPerM: number): Overlay {
  const n = pieces.length;
  const track = {
    count: n,
    seg: Float32Array.from(pieces.flatMap((p) => p.seg)),
    edge: Uint32Array.from(pieces.map((p) => p.edge)),
    flags: new Float32Array(n).fill(flags),
    lane: Uint8Array.from(pieces.flatMap((p) => [p.lane, p.lane])),
  };
  const net = { track, lines: { count: 0, seg: new Float32Array(0) }, stationIds: [], junctionIds: [], junctions: new Float32Array(0) };
  // as the renderer works them out from 4 m on screen (`laneState`): apart from 7 px
  const gap = 4 * pxPerM, apart = gap >= 7;
  const renderer = {
    net: net as unknown as NetworkBuffers,
    laneReachPx: apart ? 0.5 * 1.6 * gap : 0,
    laneOffPx: apart ? 0.5 * gap : 0,
    hasBlueprint: (flags & F_BLUEPRINT) !== 0,
    movePlanSrc: null,
    movePlanStCount: 0,
    trainsHidden: true,
    slotPx: 0,
    pickBandPx: 0,
    pickBand: null,
    lineWidths: null,
    buses: { any: false },
    stationAt: () => -1,
    lotAt: () => -1,
    floors: { zoom: 0 },
  };
  return {
    camMatrix: new Float64Array(16),
    globe: false,
    renderer,
    toScreen: (x: number, y: number) => [x * pxPerM, y * pxPerM],
    toScreenInto: (x: number, y: number, out: Float64Array, at = 0) => {
      out[at] = x * pxPerM;
      out[at + 1] = y * pxPerM;
    },
    screenToLocal: (px: number, py: number) => [px / pxPerM, py / pxPerM],
  } as unknown as Overlay;
}

/** the track a click at (x, y) metres selects, checked against what the delete tool takes there */
function at(ov: Overlay, pxPerM: number, x: number, y: number, name: string): number {
  const sel = pick(ov, x * pxPerM, y * pxPerM, false);
  assert(sel?.kind === "track", `${name}: a track picked at (${x}, ${y})`);
  const del = trackAt(ov, x * pxPerM, y * pxPerM);
  assert(del === sel.edge, `${name}: select (${sel.edge}) and delete (${del}) agree at (${x}, ${y})`);
  return sel.edge;
}

let checks = 0;
for (const [kind, flags] of [["built", 0], ["blueprint", F_BLUEPRINT]] as const) {
  for (const [order, pieces] of [["double first", [host, cross]], ["crossover first", [cross, host]]] as const) {
    const name = `${kind}, ${order}`;
    // zoomed in: 4 m is 20 px, the two tracks drawn 10 px either side of the centre line
    const close = overlay([...pieces], flags, 5);
    const near: [number, number, number, string][] = [
      [0, 0, CROSS, "the crossover's middle, between the two tracks"],
      [5, 1, CROSS, "on the crossover off its middle"],
      [-30, 2, HOST, "one of the double's tracks away from the crossover"],
      [30, -2, HOST, "the other of the double's tracks"],
      [-12, -2, HOST, "the double's track just short of the crossover"],
      [13, 2, HOST, "the double's track just past the crossover"],
      [-30, 0, HOST, "between the double's tracks away from the crossover"],
    ];
    for (const [x, y, want, what] of near) {
      const got = at(close, 5, x, y, name);
      assert(got === want, `${name}: ${what} picks ${want === HOST ? "the double" : "the crossover"} (got edge ${got})`);
    }
    // zoomed out: 4 m is 2 px, double track one stroke
    const far = overlay([...pieces], flags, 0.5);
    assert(at(far, 0.5, 30, 0, name) === HOST, `${name}: zoomed out, the double`);
    assert(at(far, 0.5, -30, 1, name) === HOST, `${name}: zoomed out, beside the double`);
    checks += near.length + 2;
  }
}

const island = overlay([{ ...host, lane: 2.5 * LANE_ONE }], 0, 8);
const rnd = island.renderer;
rnd.net!.lines = { ...rnd.net!.track, colour: new Uint32Array([7]) } as NetworkBuffers["lines"];
rnd.slotPx = 8;
rnd.stationStyle = { halfPitchPx: 16 } as typeof rnd.stationStyle;
for (const y of [-40, 40]) assert(linesAt(island, 0, y, null, 1)[0] === "7", "line missed at island rail");
assert(!linesAt(island, 0, 0, null, 1).length, "picked a line through the island");
for (const y of [15, -15, 60, -60]) assert(!linesAt(island, 0, y, null, 1).length, "picked a line away from the island rail at " + y);

// Two lines on one track at their stored places (linePlace.ts), either way along, on single track and on a double whose
// halves close as the line narrows into its slot: a click where a line is drawn takes that line, at no distance
const HALF_PX = 10, STEP = 40, points = 12;
let placedChecks = 0;
for (const [LINE_PX, scale, flags] of [[8, placeScale(14.6, 1), 0], [16, placeScale(14.6, 2), 0], [8, placeScale(14.6, 1), F_BLUEPRINT]]) for (const lane of [0, LANE_ONE]) for (const reverse of [false, true]) for (const closed of [1, 0.6]) {
  const rows = [3, -3].map((side) => placeRows(points, (i) => [0.4 * Math.sin(i / 3), side - 0.05 * i, 0.3 + 0.05 * i]));
  const lines = joinStrokes(rows.map((places, line) => {
    const b = new StrokeBuilder(true);
    b.add(Array.from({ length: points }, (_, i) => [i * STEP, 0, 0]).flat(), line, HOST, flags, reverse, 0, 0, lane, undefined, undefined, places);
    return b.build();
  }));
  const ov = overlay([host], 0, 1), r = ov.renderer;
  r.net!.lines = lines as NetworkBuffers["lines"];
  const moved = closed * LINE_PX, place = { table: lines.places!, scale, closed, width: moved };
  Object.assign(r, { slotPx: LINE_PX, bandPx: moved, pickBandPx: moved, pickBand: lines, bandOn: closed, placesClosed: closed, place, placeReach: placeReach(place.table, scale), stationStyle: { halfPitchPx: HALF_PX } });
  for (const line of [0, 1]) for (let i = 0; i < points - 1; i++) for (const t of [0.25, 0.5, 0.75]) {
    const [p, q] = [i, i + 1].map((k) => placeAt(rows[line], k, scale)), mix = (k: number) => p[k] + (q[k] - p[k]) * t;
    const x = (i + t) * STEP + mix(0) * moved, y = mix(1) * moved, half = lane ? HALF_PX * (1 - closed * mix(2)) : 0;
    for (const rail of new Set([-half, half])) {
      const [at, d2, under] = topSeg(ov, lines.seg, lines.count, x, y + rail, SLOP_PX ** 2, lines, moved, undefined, null, LINE_PX);
      assert(at >= 0 && lines.colour[at] === line && under && d2 < 1e-2, `line ${line} (lane ${lane}, reverse ${reverse}) at point ${i + t}, rail ${rail}: got ${at < 0 ? "none" : lines.colour[at]}, ${d2} px2`);
      assert(linesAt(ov, x, y + rail, null, 1)[0] === String(line), "the hover's list takes the same line");
      placedChecks++;
    }
  }
}
const looksOf = (side: number) => placeRows(points, () => [0, side, 1]);
// In Traffic each line is at Traffic's places, not Line view's, and is hit all across the wider of its solid line and its
// riders' width, also while bundles open
for (const closed of [1, 0.6]) {
  const LINE_PX = 8, scale = placeScale(14.6, 1), widths = [2.4, 0.4], sides = [-2, 2];
  const lines = joinStrokes(sides.map((side, line) => {
    const looks = [-side, side].map(looksOf);
    const places = new Int16Array(2 * points * PLACE_STRIDE);
    for (let i = 0; i < points; i++) looks.forEach((rows, look) => places.set(rows.subarray(i * PLACE_STRIDE, (i + 1) * PLACE_STRIDE), (2 * i + look) * PLACE_STRIDE));
    const b = new StrokeBuilder(true);
    b.add(Array.from({ length: points }, (_, i) => [i * STEP, 0, 0]).flat(), line, HOST, 0, false, 0, 0, 0, undefined, undefined, places);
    return b.build();
  }));
  const ov = overlay([host], 0, 1), r = ov.renderer, wide = Float32Array.from(lines.colour, (line) => widths[line]);
  r.net!.lines = lines as NetworkBuffers["lines"];
  const moved = closed * LINE_PX, place = { table: lines.places!, scale, closed, width: moved, look: 1 as const };
  Object.assign(r, { slotPx: LINE_PX, bandPx: moved, pickBandPx: moved, pickBand: lines, bandOn: closed, placesClosed: closed, place, placeReach: placeReach(place.table, scale), stationStyle: { halfPitchPx: 0 }, lineWidths: wide, trafficWidths: true });
  for (const line of [0, 1]) for (const across of [-0.95, 0, 0.95]) {
    const drawn = Math.max(widths[line], trafficWidth(LINE_K, widths[line], closed));
    const y = moved * placeAt(looksOf(sides[line]), 0, scale)[1] + LINE_PX * across * drawn / 2;
    const [at, , under] = topSeg(ov, lines.seg, lines.count, 60, y, SLOP_PX ** 2, lines, moved, undefined, wide, LINE_PX);
    assert(at >= 0 && lines.colour[at] === line && under, `Traffic's line ${line}, closed ${closed}, ${across} of the way to its edge: got ${at < 0 ? "none" : lines.colour[at]}`);
    placedChecks++;
  }
}
// One line drawn far from its track makes every search reach that far. Only segments within that reach are looked at,
// however big the grid's cells, and the answers are a full scan's
let searches = 0;
{
  const LINE_PX = 8, FAR = 16, scale = placeScale(14.6, 1), rowsApart = 60;
  const lines = joinStrokes(Array.from({ length: 30 }, (_, line) => {
    const b = new StrokeBuilder(true);
    b.add(Array.from({ length: points }, (_, i) => [20 + i * STEP, 20 + line * rowsApart, 0]).flat(), line, HOST, 0, false, 0, 0, 0, undefined, undefined, looksOf(line === 15 ? FAR : 0));
    return b.build();
  }));
  const ov = overlay([host], 0, 1), r = ov.renderer, { seg, count } = lines;
  r.net!.lines = lines as NetworkBuffers["lines"];
  const place = { table: lines.places!, scale, closed: 1, width: LINE_PX };
  Object.assign(r, { slotPx: LINE_PX, bandPx: LINE_PX, pickBandPx: LINE_PX, pickBand: lines, bandOn: 1, placesClosed: 1, place, placeReach: placeReach(place.table, scale), stationStyle: { halfPitchPx: 0 } });
  const search = (x: number, y: number, accept?: (i: number) => boolean, only?: Int32Array) => topSeg(ov, seg, count, x, y, SLOP_PX ** 2, lines, LINE_PX, accept, null, LINE_PX, only);
  const lookedAt = (x: number, y: number) => {
    const seen: number[] = [];
    search(x, y, (i) => (seen.push(i), false));
    return seen;
  };
  // (the first search asks for the grid, which is built on a timer)
  for (let i = 0; i < 200 && lookedAt(5000, 5000).length; i++) await new Promise((ok) => setTimeout(ok, 10));
  assert(!lookedAt(5000, 5000).length, "the grid is built");
  const reach = 1.25 * (SLOP_PX + r.placeReach * LINE_PX + 1), all = Int32Array.from({ length: count }, (_, k) => count - 1 - k);
  assert(2 * reach > CELL_SIDES[0] && 2 * reach <= CELL_SIDES[1], `a reach of ${reach} searches the cells that hold every line`);
  for (let x = 5; x < 480; x += 47) for (let y = 5; y < 1850; y += 23) {
    const seen = lookedAt(x, y);
    for (const i of seen) {
      const [ax, ay, bx, by] = seg.subarray(4 * i, 4 * i + 4);
      assert(Math.min(ax, bx) <= x + reach && Math.max(ax, bx) >= x - reach && Math.min(ay, by) <= y + reach && Math.max(ay, by) >= y - reach, `segment ${i} is out of reach of (${x}, ${y})`);
    }
    const got = search(x, y), want = search(x, y, undefined, all);
    assert(got[0] === want[0] && got[1] === want[1] && !!got[2] === !!want[2], `(${x}, ${y}): got ${got}, a full scan ${want}`);
    searches++;
  }
  const [far, , under] = search(200, 20 + 15 * rowsApart + placeAt(looksOf(FAR), 0, scale)[1] * LINE_PX);
  assert(far >= 0 && lines.colour[far] === 15 && under, "the far line is found where it is drawn");
}
console.log(`crossoverPick: ${checks} crossover checks, 7 island checks, ${placedChecks} placed line checks and ${searches} searches passed`);

// docs/ui-map.md "Picking"
{
  const ov = overlay([host], 0, 1), other = overlay([host], 0, 1);
  let calls = 0;
  for (const o of [ov, other]) {
    o.renderer.net!.stationIds[0] = "before";
    o.renderer.stationAt = () => { calls++; return 0; };
  }
  const first = new Event("mousemove"), next = new Event("mousemove");
  const read = (move?: Event, x = 0, y = 0, trains = true, o = ov) =>
    hoverOnly(() => pick(o, x, y, trains), move);
  const count = (n: number) => assert(calls === n, `expected ${n} picks, got ${calls}`);
  read(first);
  read(first);
  count(1);
  read(next);
  read(next, 1);
  read(next, 1, 2);
  read(next, 1, 2, false);
  read(next, 1, 2, false, other);
  count(6);
  read(next);
  pick(ov, 0, 0, true);
  count(8);
  // hoverWith reprojects the saved mouse after an edit without sharing its original pick.
  ov.renderer.net!.stationIds[0] = "after";
  const replay = read();
  assert(replay?.kind === "station" && replay.station === "after", "saved mouse sees the edited station");
  read();
  count(10);
}

// docs/ui-map.md "Picking"
{
  const ov = overlay([host, cross], 0, 5);
  let net = ov.renderer.net!;
  carryGrids(null, net);
  const move = new Event("mousemove");
  let calls = 0;
  ov.renderer.stationAt = () => { calls++; return -1; };
  for (let i = 0; i < 2; i++) hoverOnly(() => pick(ov, 0, 0, false), move);
  assert(calls === 2, "a pending pick must be retried on the same move");
  function edit() {
    const old = net;
    const runs = Int32Array.of(0, 2, 0);
    net = { ...old, track: { ...old.track, seg: old.track.seg.slice() },
      patch: { base: old.serial, track: runs, lines: new Int32Array() } } as NetworkBuffers;
    ov.renderer.net = net;
    carryGrids(old, net);
  }
  function query(slop = SLOP_PX, only?: Int32Array) {
    let visits = 0;
    const [i] = topSeg(ov, net.track.seg, 2, 0, 0, slop ** 2, null, 0, () => { visits++; return true; }, null, 0, only);
    return { i, visits };
  }
  for (let k = 0; k < 2; k++) {
    if (k) edit();
    hoverOnly(() => {
      assert(cacheableHover() && query().visits === 0 && !cacheableHover(), "pending hover never scans or caches");
      assert(query(SLOP_PX, Int32Array.of(0)).i === 0, "explicit candidates remain exact");
      assert(query(CELL_SIDES[3] * 5).i === 1, "unsupported reach scans");
    });
    assert(!cacheableHover() && query().i === 1 && at(ov, 5, 0, 0, "pending") === CROSS, "early clicks keep priority");
  }
  await new Promise((resolve) => setTimeout(resolve, 10));
  for (let k = 0; k < 2; k++) {
    if (k) edit();
    const hit = hoverOnly(() => query());
    assert(hit.i === 1 && hit.visits > 0, "built and carried grids agree with clicks");
  }
}

// docs/ui-map.md "Picking"
{
  const ov = overlay([host], 0, 1);
  const seg = Float32Array.of(-10, 0, 10, 0);
  Object.assign(ov.renderer.buses, { pickSegments: seg });
  const query = () => topSeg(ov, seg, 1, 0, 0, SLOP_PX ** 2)[0];
  assert(hoverOnly(query) === -1 && query() === 0, "the first bus hover queues a grid and a click still hits");
  await new Promise((resolve) => setTimeout(resolve, 10));
  assert(hoverOnly(query) === 0, "the bus hover hits once the grid is ready");
}

// docs/ui-map.md "Trains"
{
  const { packMeta, profileOf } = await import("./profiles");
  const { tripAt } = await import("./networkEval");
  const ov = overlay([host], 0, 1), profile = profileOf(0, 0, 0), time = 50, lag = 10;
  Object.assign(ov, { lastDrawnTime: time, camMatrix: Float64Array.of(0, 0, 0, 1) });
  const n = ov.renderer.net!;
  Object.assign(n, {
    phases: Float32Array.of(0, 0, 10, 0, 90, 900, 10, -0.5),
    vehicles: Float32Array.of(160, 8, 8, LineKind.Train),
    meta: packMeta(1, [[profile, 0, 2, 110, 1000]]),
    lineTable: Float32Array.of(0, 5, 1000, 250, 0, 0, 0, 0), samples: Float32Array.of(0, 0, 250, 0, 500, 0, 750, 0, 1000, 0),
  });
  Object.assign(ov.renderer, { trainsHidden: false, trips: [profile, 0], tripCount: 1, tripsEpoch: 0,
    tripLag: () => lag, tripOnOffLevel: () => false });
  const train = tripAt(n, profile, 0, time - lag)!;
  assert(pick(ov, train.x, train.y, true)?.kind === "train", "a held train is picked at its pictured position");
}
