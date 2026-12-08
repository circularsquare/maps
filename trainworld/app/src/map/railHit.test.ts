// T-5836: the track tool hits a track as drawn (`railHit`): on a double whose tracks are drawn apart (pushed aside at a
// station) the track under the pointer, the empty middle out of reach; a double drawn as one stroke zoomed out, its
// middle with no one track told; once its tracks part on screen (`laneOffPx`), each.
// Run with: npx vite-node src/map/railHit.test.ts
import { putShownNet, railHit } from "./trackStrokes";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

// local units: a piece along x, a to b, y south; 0.5 units to a CSS px
const line = (y: number) => Float32Array.from([-50, y, 0, 0, y, 0, 50, y, 0]);
const perPx = 0.5, near = (a: number, b: number) => Math.abs(a - b) < 1e-4;

// tracks pushed 6 units either side at a station, drawn each on its own (slot 0 the left, north)
const spreadPts = line(0), spread = { id: 1, tracks: 2, spread: [1] };
putShownNet({ edgePts: new Map([[1, spreadPts]]), edgeDraw: new Map([[1, { pts: [line(-6), line(6)], lane: 0 }]]) });
let r = railHit(spreadPts, spread, 0, -5.5, perPx, 0);
assert(r && r.slot === 0 && near(r.y, -6) && near(r.px, 1) && !r.same, `on the left track: ${JSON.stringify(r)}`);
r = railHit(spreadPts, spread, 10, 6.5, perPx, 0);
assert(r && r.slot === 1 && near(r.y, 6) && near(r.x, 10) && !r.same, `on the right track: ${JSON.stringify(r)}`);
r = railHit(spreadPts, spread, 0, 0, perPx, 0);
// (12 px, past the track tool's TRACK_EDGE_PX: the middle is open ground)
assert(r && near(r.px, 12), `the empty middle measures 12 px to the nearer track, not 0 to the centre line: ${JSON.stringify(r)}`);

// a plain double (no drawn tracks of its own: one stroke on its centre line)
const plainPts = line(0), plain = { id: 2, tracks: 2 };
r = railHit(plainPts, plain, 0, -1, perPx, 0);
assert(r && r.same && near(r.y, 0) && near(r.px, 2), `zoomed out, one stroke: its middle, no one track: ${JSON.stringify(r)}`);
r = railHit(plainPts, plain, 0, -1.4, perPx, 3);
assert(r && r.slot === 0 && near(r.y, -1.5) && !r.same, `parted 3 px either side: the left track: ${JSON.stringify(r)}`);
r = railHit(plainPts, plain, 0, 1.2, perPx, 3);
assert(r && r.slot === 1 && near(r.y, 1.5) && !r.same, `parted 3 px either side: the right track: ${JSON.stringify(r)}`);

// a single drawn off its centre line (eased into a lead): hit where it is drawn
const leadPts = line(0), lead = { id: 3, tracks: 1 };
putShownNet({ edgePts: new Map([[3, leadPts]]), edgeDraw: new Map([[3, { pts: [line(-4)], lane: 0 }]]) });
r = railHit(leadPts, lead, 5, -4.5, perPx, 0);
assert(r && r.slot === 0 && near(r.y, -4) && near(r.px, 1), `a single eased off its centre line: on its drawn track: ${JSON.stringify(r)}`);
console.log("railHit: 7 cases hit the track as drawn; ok");
