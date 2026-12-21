// T-5836: the track tool hits a track as drawn (`railHit`): on a double whose tracks are drawn apart (pushed aside at a
// station) the track under the pointer, the empty middle out of reach; a double drawn as one stroke zoomed out, its
// middle with no one track told; once its tracks part on screen (`laneOffPx`), each.
// Run with: npx vite-node src/map/railHit.test.ts
import "./testLocation";
import { laneState, LANE_M } from "./rendererParts";
import { pxPerUnitAt } from "./geo";
import { railHalfPx, railHitPx } from "./strokeWidth";
import { LANE_ONE } from "./networkTypes";
import { putShownNet, railHit, setPatchedNetReader } from "./trackStrokes";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

// local units: a piece along x, a to b, y south; 0.5 units to a CSS px
const line = (y: number) => Float32Array.from([-50, y, 0, 0, y, 0, 50, y, 0]);
const perPx = 0.5, near = (a: number, b: number) => Math.abs(a - b) < 1e-4;

// tracks pushed 6 units either side at a station, drawn each on its own (slot 0 the left, north)
const spreadPts = line(0), spread = { id: 1, tracks: 2, spread: [1] };
putShownNet({ edgePts: new Map([[1, spreadPts]]), edgeDraw: new Map([[1, { rails: [line(-6), line(6)], order: [0, 1], lane: 0 }]]) });
let r = railHit(spreadPts, spread, 0, -5.5, perPx, 0);
assert(r && r.slot === 0 && near(r.y, -6) && near(r.px, 1) && !r.same, `on the left track: ${JSON.stringify(r)}`);
r = railHit(spreadPts, spread, 10, 6.5, perPx, 0);
assert(r && r.slot === 1 && near(r.y, 6) && near(r.x, 10) && !r.same, `on the right track: ${JSON.stringify(r)}`);
r = railHit(spreadPts, spread, 0, 0, perPx, 0);
// (12 px, past the track tool's TRACK_EDGE_PX: the middle is open ground)
assert(r && near(r.px, 12), `the empty middle measures 12 px to the nearer track, not 0 to the centre line: ${JSON.stringify(r)}`);

// a plain double whose two sim rails average to y = 1 (off the centre line y = 0), with non-identity slot order
const plainPts = line(0), plain = { id: 2, tracks: 2 };
putShownNet({ edgePts: new Map([[2, plainPts]]), edgeDraw: new Map([[2, { rails: [line(-1), line(3)], order: [1, 0], lane: LANE_ONE }]]) });
r = railHit(plainPts, plain, 0, 0, perPx, 0);
assert(r && r.same && near(r.y, 1) && near(r.px, 2), `zoomed out, one stroke: cached mean at y=1, no one track: ${JSON.stringify(r)}`);
r = railHit(plainPts, plain, 0, -0.4, perPx, 3);
assert(r && r.slot === 0 && near(r.y, -0.5) && !r.same, `parted 3 px either side of y=1: the left track: ${JSON.stringify(r)}`);
r = railHit(plainPts, plain, 0, 2.2, perPx, 3);
assert(r && r.slot === 1 && near(r.y, 2.5) && !r.same, `parted 3 px either side of y=1: the right track: ${JSON.stringify(r)}`);
// probed at its end vertex (pickNodeTrack's query): one stroke gives same, parted gives that end's slot
r = railHit(plainPts, plain, -50, -1, perPx, 0);
assert(r && r.same && near(r.x, -50) && near(r.y, 1), `one-stroke end vertex with laneOffPx 0 gives same on the stroke: ${JSON.stringify(r)}`);
r = railHit(plainPts, plain, -50, -1, perPx, 3);
assert(r && !r.same && r.slot === 0 && near(r.x, -50) && near(r.y, -0.5), `one-stroke end vertex with laneOffPx 3 gives that end's slot: ${JSON.stringify(r)}`);

// A 100 CSS px gap at zoom 20.5, as in the New York branch check.
const scale = 100 / (LANE_M * pxPerUnitAt(20.5));
const reach = (zoom: number, blueprint: boolean) => railHitPx(8, railHalfPx(zoom, 1, 1, laneState(zoom, scale), blueprint, false));
assert(reach(17.5, true) === 8, "thin rails keep the minimum hit area");
const planned = reach(20.5, true), built = reach(20.5, false);
assert(near(planned, 24) && Math.abs(built - 9.59) < 0.01, "built and planned rails have distinct widths");
assert(Math.abs(reach(22, false) - 24.9) < 0.1, "built rails grow at close zoom");
for (const [offset, onPlan, onBuilt] of [[22, true, false], [-22, true, false], [32, false, false], [7.6, true, true], [12, true, false]] as const) {
  const hit = railHit(plainPts, plain, 0, 1 - (50 + offset) * perPx, perPx, 50);
  assert(hit && hit.slot === 0 && (hit.px <= planned) === onPlan && (hit.px <= built) === onBuilt,
    `rail pick ${offset} px from the upper track`);
}

// a single drawn off its centre line (eased into a lead): hit where it is drawn
const leadPts = line(0), lead = { id: 3, tracks: 1 };
putShownNet({ edgePts: new Map([[3, leadPts]]), edgeDraw: new Map([[3, { rails: [line(-4)], order: [0], lane: 0 }]]) });
r = railHit(leadPts, lead, 5, -4.5, perPx, 0);
assert(r && r.slot === 0 && near(r.y, -4) && near(r.px, 1), `a single eased off its centre line: on its drawn track: ${JSON.stringify(r)}`);

// a patched double (e.g. station spread right after an edit) overrides shownNet via setPatchedNetReader
const patchPts = line(0), patchEdge = { id: 4, tracks: 2, spread: [1] };
putShownNet({ edgePts: new Map([[4, line(0)]]), edgeDraw: new Map([[4, { rails: [line(-2), line(2)], order: [0, 1], lane: LANE_ONE }]]) });
const patchedView = { edgePts: new Map([[4, patchPts]]), edgeDraw: new Map([[4, { rails: [line(-8), line(8)], order: [0, 1], lane: 0 }]]) };
setPatchedNetReader(() => patchedView);
r = railHit(patchPts, patchEdge, 0, -7.5, perPx, 0);
setPatchedNetReader(undefined);
assert(r && r.slot === 0 && near(r.y, -8) && near(r.px, 1) && !r.same, `patched view overrides shownNet: ${JSON.stringify(r)}`);

// T-6143 (track-rules R38): a four-track piece drawn track by track has its tracks at their true places at every zoom: a
// pointer on the outer track hits it however few px it is from the next, and tracks under a pixel apart are told as one
const quadPts = line(0), quad = { id: 5, tracks: 4 };
putShownNet({ edgePts: new Map([[5, quadPts]]), edgeDraw: new Map([[5, { rails: [line(-6), line(-2), line(2), line(6)], order: [0, 1, 2, 3], lane: 0 }]]) });
let quadN = 0;
for (const p of [0.5, 2, 8]) {
  r = railHit(quadPts, quad, 0, -6, p, 0);
  assert(r && r.slot === 0 && near(r.y, -6) && near(r.px, 0) && r.same === 4 / p < 1, `at ${p} units a px, the outer track where it lies: ${JSON.stringify(r)}`);
  quadN++;
}
console.log(`railHit: ${11 + quadN} cases hit the track as drawn; ok`);
