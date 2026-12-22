// T-5443: the track ghost between the worker's answers is the tangent route laid from the start's own point and heading
// to the pointer, for every start, track kind and width: it leaves along the heading, turns one way only (no S behind
// the pointer), ends at the pointer, and depends on nothing but those (never on the ghost shown before).
import "./testLocation";
import { TRACK_SPECS } from "../game/trackSpecs";
import { facing, ghostTangent, ghostLocalReady, laidStrokes, leaveOf, LOCAL_PX, sameRoute, warmGhostLocal, type Leave, type Plane, type TangentSpec } from "./ghostLocal";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

// (the app has no Node types: the module named at run time)
const fs = "node:fs";
const { readFileSync } = await import(/* @vite-ignore */ fs);
await warmGhostLocal({ module_or_path: readFileSync(new URL("../wasm/track/sim_bg.wasm", import.meta.url)) });
assert(ghostLocalReady(), "the track model's code loaded");

// local units as the track model's plane, metres
const plane: Plane = { pack: (x, y) => ({ x, y }), local: (x, y) => [x, y], merc: false };
const screen = (x: number, y: number): [number, number] => [x, y];
const rail: TangentSpec = { level: 0, design: 160, kind: TRACK_SPECS.regular.id, tracks: 2, spacing: 4 };
const specs: [string, TangentSpec][] = [
  ["double", rail],
  ["single", { ...rail, tracks: 1 }],
  ["high speed", { ...rail, kind: TRACK_SPECS.highSpeed.id, design: 300 }],
  ["slow", { ...rail, design: 80 }],
  ["tram", { ...rail, kind: TRACK_SPECS.tram.id, design: 50 }],
  ["busway", { ...rail, kind: TRACK_SPECS.busway.id, design: 60 }],
  ["quad", { ...rail, tracks: 4 }],
  ["three", { ...rail, tracks: 3, spacing: 5 }],
  ["wide double", { ...rail, spacing: 6 }],
];
const unit = (deg: number): [number, number] => [Math.cos((deg * Math.PI) / 180), Math.sin((deg * Math.PI) / 180)];
const starts: [string, Leave][] = [
  // on a double track's end, the route's start moved onto its line 2 m aside (T-5128)
  ["double-track end", { lx: 0, ly: 2, dir: [1, 0], z: 0 }],
  ["station / node on track", { lx: 120, ly: -40, dir: unit(35), z: 8 }],
  ["chained free end", { lx: -300, ly: 500, dir: unit(-110), z: 0 }],
];

const wrap = (a: number) => Math.atan2(Math.sin(a), Math.cos(a));
const TURN_TOLERANCE = 1e-3;
/** the turn of each step of `pts` (x, y, z) after the first, rad */
function turns(pts: Float32Array): number[] {
  const t: number[] = [];
  let prev: number | null = null;
  let start = 0;
  for (let k = 3; k < pts.length; k += 3) {
    const dx = pts[k] - pts[start], dy = pts[k + 1] - pts[start + 1];
    // A millimetre remainder at the end of a long arc can lose its heading to Float32 rounding.
    // Accumulate steps until the coordinate precision resolves the test's angular tolerance.
    const error = Math.max(Math.hypot(pts[start], pts[start + 1]), Math.hypot(pts[k], pts[k + 1])) * 2 ** -23;
    if (Math.hypot(dx, dy) <= error / TURN_TOLERANCE) continue;
    start = k;
    const h = Math.atan2(dy, dx);
    if (prev !== null) t.push(wrap(h - prev));
    prev = h;
  }
  return t;
}

function splitParts(pts: Float32Array, speeds: Float32Array): Float32Array[] {
  const m = pts.length / 3;
  const out: Float32Array[] = [];
  for (let start = 0; start < m; ) {
    let end = start;
    while (end + 1 < m && speeds[end] >= 0) end++;
    out.push(pts.subarray(start * 3, (end + 1) * 3));
    start = end + 1;
  }
  return out;
}

let checked = 0;
for (const [sn, o] of starts) {
  for (const [kn, s] of specs) {
    const perTrack = s.kind !== 4 && (s.tracks > 2 || (s.tracks === 2 && Math.abs(s.spacing - 4) > 1e-3));
    for (const reach of [60, 400, 3000]) {
      // the pointer swept round the start, from right behind on one side to right behind on the other
      for (let off = -178; off <= 178; off += 4) {
        const head = Math.atan2(o.dir![1], o.dir![0]) * (180 / Math.PI);
        const [ux, uy] = unit(head + off), ex = o.lx + ux * reach, ey = o.ly + uy * reach;
        const g = ghostTangent(o, ex, ey, 4, s, plane);
        const what = `${sn}, ${kn}, ${reach} m at ${off} deg`;
        if (Math.abs(off) > 175) {
          assert(!g, `${what}: refused as the worker refuses it (TANGENT_MAX_OFF)`);
          continue;
        }
        assert(g, `${what}: laid`);
        const lv = leaveOf(g.a)!;
        assert(Math.abs(wrap(Math.atan2(lv.dir![1], lv.dir![0]) - Math.atan2(o.dir![1], o.dir![0]))) < 1e-3, `${what}: leaves along the heading`);
        if (perTrack) {
          const parts = splitParts(g.a.pts, g.a.speeds!);
          assert(parts.length === s.tracks, `${what}: ${parts.length} parts, expected ${s.tracks}`);
          assert(g.a.member === true, `${what}: member set`);
          assert(g.a.lanes!.every((v) => v === 0), `${what}: per-track lanes are 0`);
          for (let slot = 0; slot < parts.length; slot++) {
            const p = parts[slot], n = p.length / 3;
            const slotOff = Math.abs(((s.tracks - 1) / 2 - slot) * s.spacing);
            assert(Math.abs(Math.hypot(p[0] - o.lx, p[1] - o.ly) - slotOff) < 1e-3, `${what} slot ${slot}: starts at slot offset ${slotOff}`);
            assert(Math.abs(Math.hypot(p[(n - 1) * 3] - ex, p[(n - 1) * 3 + 1] - ey) - slotOff) < 0.01, `${what} slot ${slot}: ends at slot offset ${slotOff}`);
            const t = turns(p);
            assert(t.every((x) => Math.abs(x) < TURN_TOLERANCE || Math.sign(x) === Math.sign(off)), `${what} slot ${slot}: turns one way only, toward the pointer (no S)`);
            assert(Math.abs(p[2] - o.z) < 1e-4 && Math.abs(p[p.length - 1] - 4) < 1e-4, `${what} slot ${slot}: heights from the start's to the end's`);
          }
        } else {
          const p = g.a.pts, n = p.length / 3;
          assert(!g.a.member, `${what}: member not set`);
          assert(Math.hypot(p[0] - o.lx, p[1] - o.ly) < 1e-3, `${what}: starts on the start`);
          assert(Math.hypot(p[(n - 1) * 3] - ex, p[(n - 1) * 3 + 1] - ey) < 0.01, `${what}: ends at the pointer`);
          const t = turns(p), sum = t.reduce((a, b) => a + b, 0);
          assert(t.every((x) => Math.abs(x) < TURN_TOLERANCE || Math.sign(x) === Math.sign(off)), `${what}: turns one way only, toward the pointer (no S)`);
          assert(Math.abs(sum) <= (2 * Math.abs(off) * Math.PI) / 180 + 0.02, `${what}: turns no more than the arc through the pointer`);
          assert(Math.abs(p[2] - o.z) < 1e-4 && Math.abs(p[p.length - 1] - 4) < 1e-4, `${what}: heights from the start's to the end's`);
          assert(g.a.lanes!.every((v) => v === (s.tracks === 1 ? 0 : 255)), `${what}: its track count`);
        }
        checked++;
      }
    }
  }
}
assert(checked > 2000, "the sweep was checked");

// over 90 degrees round the start's heading, still one arc (T-442's wider turns)
{
  const g = ghostTangent(starts[0][1], -100, 300, 0, rail, plane)!;
  const sum = turns(g.a.pts).reduce((a, b) => a + b, 0);
  assert(sum > Math.PI / 2, "a pointer behind and to the side: one arc turning past a quarter");
}

// a start on open ground with no heading lays a straight segment, as the worker does
{
  const g = ghostTangent({ lx: 10, ly: 10, z: 0 }, 210, 160, 0, rail, plane)!;
  assert(turns(g.a.pts).every((x) => Math.abs(x) < TURN_TOLERANCE), "no heading: straight");
}

// nothing but the start, heading and pointer: the same spot gives the same ghost whatever came before it
{
  const o = starts[1][1], a = ghostTangent(o, 500, 300, 0, rail, plane)!;
  ghostTangent(o, -50, 900, 0, rail, plane);
  const b = ghostTangent(o, 500, 300, 0, rail, plane)!;
  assert(a.a.pts.length === b.a.pts.length && a.a.pts.every((v, i) => v === b.a.pts[i]), "no state carried between ghosts");
}

// the ghosts laid while a sweep waits on the worker all leave as its answer did, from its exact first point
{
  const answer = ghostTangent(starts[0][1], 400, 150, 0, rail, plane)!.a, lv = leaveOf(answer)!;
  assert(lv.lx === answer.verts[0] && lv.ly === answer.verts[1] && Math.hypot(lv.dir![0] - 1, lv.dir![1]) < 1e-3, "an answer's leave: its first point and heading");
  for (let k = 0; k < 20; k++) {
    const g = ghostTangent(lv, 400 - k * 30, 150 + k * 40, 0, rail, plane)!;
    assert(Math.hypot(g.a.pts[0] - answer.pts[0], g.a.pts[1] - answer.pts[1]) < 1e-3, "every ghost of the sweep starts where the answer does");
  }
  assert(sameRoute(answer.verts, ghostTangent(lv, 400, 150, 0, rail, plane)!.a.verts, screen, 0.05), "laid again from its own leave, the answer's route");
  assert(!sameRoute(answer.verts, ghostTangent({ ...lv, dir: unit(20) }, 400, 150, 0, rail, plane)!.a.verts, screen, 2), "another heading, another route");
}

// drawn as the worker's preview draws each width: one stroke for a single or plain double, each track for more or a wider double
{
  const at = (s: TangentSpec) => laidStrokes(ghostTangent(starts[0][1], 600, 300, 0, s, plane)!.a, s).count;
  const one = at(rail);
  assert(at({ ...rail, tracks: 1 }) === one, "single: one stroke along the route");
  assert(at({ ...rail, tracks: 4 }) >= 4 * one - 4, "quad: four tracks");
  assert(at({ ...rail, spacing: 6 }) >= 2 * one - 2, "a wide double: each track");
}

// a setting changed under a still pointer lays that setting's ghost, never the one laid before for the same spot
{
  const o = starts[0][1], slow: TangentSpec = { ...rail, design: 80 }, fast: TangentSpec = { ...rail, design: 300, kind: TRACK_SPECS.highSpeed.id };
  const a = ghostTangent(o, 900, 600, 0, slow, plane)!, b = ghostTangent(o, 900, 600, 0, fast, plane)!;
  assert(!sameRoute(a.a.verts, b.a.verts, screen, 2), "another design speed at the same spot: another route");
  assert(ghostTangent(o, 900, 600, 0, fast, plane) === b, "asked again unchanged: the ghost already laid");
  const c = ghostTangent(o, 900, 600, 0, slow, plane)!;
  assert(c !== b && sameRoute(a.a.verts, c.a.verts, screen, 1e-6), "switched back: the first setting's ghost");
  const one = ghostTangent(o, 900, 600, 0, { ...slow, tracks: 1 }, plane)!;
  assert(one.a.lanes!.every((v) => v === 0) && c.a.lanes!.every((v) => v === 255), "the track count switched under a still pointer");
}

// track that runs both ways (mid-track, a through node or station): swept right round, the ghost leaves the way nearer
// the pointer as the worker does, never a U-turn the wrong way, from the start moved aside to that way's side
{
  const startRows = new Float64Array([0, 2, 3, 0, 60, 0, -2, -3, 0, 60, 0]);
  const answer: Leave = { lx: 0, ly: 2, dir: [1, 0], z: 0 };
  const plain = ghostTangent(answer, 400, 2, 0, rail, plane)!.a;
  const eased = leaveOf({ ...plain, startRows })!;
  const spread = ghostTangent(eased, 400, 2, 0, rail, plane)!.a;
  assert(!plain.member && spread.member && spread.lanes?.every(x => x === 0), "spread double draws individual rails");
  assert(!facing(eased, 0, 0, -400, 0).startRows, "ramps belong to the original direction");
  const shifted = { ...answer, startRows: new Float64Array([7, 5, -3, 0, 80, 0, 9, 3, 0, 80, 0]) };
  assert(!ghostTangent(shifted, 0.0001, 2, 0, rail, plane), "an end rounded onto the start has no centre line to shift");
  for (let deg = 0; deg < 360; deg += 3) {
    const [ux, uy] = unit(deg), ex = 400 * ux, ey = 400 * uy, o = facing(answer, 0, 0, ex, ey);
    const what = `both ways, pointer at ${deg} deg`;
    assert(o.dir![0] * ux + o.dir![1] * uy >= 0, `${what}: leaves toward the pointer's side`);
    assert(Math.abs(Math.hypot(o.lx, o.ly) - 2) < 1e-9 && Math.abs(o.lx) < 1e-9 && Math.sign(o.ly) === Math.sign(o.dir![0]), `${what}: moved aside left of the way out (on_track)`);
    const g = ghostTangent(o, ex, ey, 0, rail, plane);
    assert(g, `${what}: laid (never past TANGENT_MAX_OFF)`);
    const sum = Math.abs(turns(g.a.pts).reduce((s, t) => s + t, 0));
    assert(sum <= Math.PI + 0.05, `${what}: turns no more than a half circle`);
  }
  const back = facing(answer, 0, 0, -400, 0);
  assert(back.lx === 0 && back.ly === -2 && back.dir![0] === -1, "right behind: the heading reversed, the start on the other side");
  assert(facing(answer, 0, 0, 400, 30) === answer, "ahead: as the answer left");
}

// a sweep: every answer lands after the pointer has moved on and the next requests are sent; held against the ghost laid
// for its own request (trackDraw.ts `requestPreview`), each answer that is that route lays the ghost on the page again
// after an earlier one (a ramp) was another route
{
  const o = starts[1][1], spot = (k: number): [number, number] => [o.lx + 300 + k * 25, o.ly + 400 - k * 30];
  const held: Float64Array[] = [];
  for (let k = 0; k < 12; k++) {
    held.push(ghostTangent(o, ...spot(k), 0, rail, plane)!.a.verts);
    if (k < 3) continue;
    const asked = k - 3, ans = ghostTangent(o, ...spot(asked), 0, rail, plane)!.a;
    assert(!sameRoute(held[k], ans.verts, screen, LOCAL_PX), "the newest request's ghost is not the answer's route");
    assert(sameRoute(held[asked], ans.verts, screen, LOCAL_PX), `answer ${asked} during the sweep: laid on the page again`);
  }
}

// a start eased or tapered aside, or far out (drawn points in f32): the leave is the heading the route was laid on
{
  for (const [o, off] of [[{ lx: 123456.7, ly: -98765.4, dir: unit(35), z: 0 }, 60], [{ lx: 50, ly: 50, dir: unit(-80), z: 0 }, 0]] as [Leave, number][]) {
    const [ux, uy] = unit(Math.atan2(o.dir![1], o.dir![0]) * (180 / Math.PI) + off);
    const g = ghostTangent(o, o.lx + 500 * ux, o.ly + 500 * uy, 0, rail, plane)!.a;
    const pts = g.pts.slice();
    // the drawn rail's second point moved 0.8 m across the way, as a taper from one track to two does
    pts[3] += -o.dir![1] * 0.8;
    pts[4] += o.dir![0] * 0.8;
    const lv = leaveOf({ ...g, pts })!;
    assert(Math.hypot(lv.dir![0] - o.dir![0], lv.dir![1] - o.dir![1]) < 1e-5, `a tapered start ${off ? "curving" : "straight"}: leaves along the heading`);
    assert(lv.lx === g.verts[0] && lv.ly === g.verts[1], "from the centre line's first vertex");
  }
}

console.log(`ghostLocal: ${checked} swept ghosts and the rest OK`);
