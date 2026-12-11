// T-5836: the track tool hits a track as drawn (`railHit`): on a double whose tracks are drawn apart (pushed aside at a
// station) the track under the pointer, the empty middle out of reach; a double drawn as one stroke zoomed out, its
// middle with no one track told; once its tracks part on screen (`laneOffPx`), each.
// Run with: npx vite-node src/map/railHit.test.ts
import { drawnSlotLines, putShownNet, putTrackSpread, railHit, setPatchedNetReader } from "./trackStrokes";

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
putShownNet({ edgePts: new Map([[2, plainPts]]), edgeDraw: new Map([[2, { rails: [line(-1), line(3)], order: [1, 0], lane: 255 }]]) });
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

// a single drawn off its centre line (eased into a lead): hit where it is drawn
const leadPts = line(0), lead = { id: 3, tracks: 1 };
putShownNet({ edgePts: new Map([[3, leadPts]]), edgeDraw: new Map([[3, { rails: [line(-4)], order: [0], lane: 0 }]]) });
r = railHit(leadPts, lead, 5, -4.5, perPx, 0);
assert(r && r.slot === 0 && near(r.y, -4) && near(r.px, 1), `a single eased off its centre line: on its drawn track: ${JSON.stringify(r)}`);

// a patched double (e.g. station spread right after an edit) overrides shownNet via setPatchedNetReader
const patchPts = line(0), patchEdge = { id: 4, tracks: 2, spread: [1] };
putShownNet({ edgePts: new Map([[4, line(0)]]), edgeDraw: new Map([[4, { rails: [line(-2), line(2)], order: [0, 1], lane: 255 }]]) });
const patchedView = { edgePts: new Map([[4, patchPts]]), edgeDraw: new Map([[4, { rails: [line(-8), line(8)], order: [0, 1], lane: 0 }]]) };
setPatchedNetReader(() => patchedView);
r = railHit(patchPts, patchEdge, 0, -7.5, perPx, 0);
setPatchedNetReader(undefined);
assert(r && r.slot === 0 && near(r.y, -8) && near(r.px, 1) && !r.same, `patched view overrides shownNet: ${JSON.stringify(r)}`);

// T-6116: a four-track piece drawn track by track has its tracks at `spread` of their offsets: halfway its outer track
// is drawn at -3, where the true -2 track would be the nearer; far out all four are on the centre line, none told
const quadPts = line(0), quad = { id: 5, tracks: 4 };
putShownNet({ edgePts: new Map([[5, quadPts]]), edgeDraw: new Map([[5, { rails: [line(-6), line(-2), line(2), line(6)], order: [0, 1, 2, 3], lane: 0 }]]) });
putTrackSpread(0.5);
r = railHit(quadPts, quad, 0, -3, perPx, 0);
assert(r && r.slot === 0 && near(r.y, -3) && near(r.px, 0) && !r.same, `halfway, the outer track where it is drawn: ${JSON.stringify(r)}`);
// the track pickers' ends and lines are the same drawn tracks (`drawnSlotLines`)
const ends = drawnSlotLines(quadPts, quad).map((l) => l[1]);
assert(ends.length === 4 && near(ends[0], -3) && near(ends[1], -1) && near(ends[2], 1) && near(ends[3], 3), `halfway, the tracks drawn at -3, -1, 1, 3: ${ends}`);
putTrackSpread(0);
r = railHit(quadPts, quad, 0, -0.5, perPx, 0);
assert(r && r.same && near(r.y, 0), `far out, the four tracks on the centre line: ${JSON.stringify(r)}`);
// the eased single keeps its place far out
putShownNet({ edgePts: new Map([[3, leadPts]]), edgeDraw: new Map([[3, { rails: [line(-4)], order: [0], lane: 0 }]]) });
r = railHit(leadPts, lead, 5, -4.5, perPx, 0);
assert(r && r.slot === 0 && near(r.y, -4) && near(r.px, 1), `far out, a single eased off its centre line stays on its drawn track: ${JSON.stringify(r)}`);
putTrackSpread(1);
console.log("railHit: 14 cases hit the track as drawn; ok");
