// docs/ui-map.md "Platform crowds" (Riders changing trains): inside a complex people walk along platforms, passages, touching boxes and
// building floors, by the shortest way, and never off them.
// Run with: npm run test:ts --prefix trainworld/app src/map/stationWalks.test.ts
import "./testLocation";
import type { WalkJoins, WalkPlatform } from "./stationWalks";

const { complexWalks, walksOf } = await import("./stationWalks");
const { BOX_TOUCH_M, segmentGap } = await import("../game/complexes");
const { insideOutline } = await import("../game/buildings");

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}
const near = (got: number, want: number, msg: string, by = 0.01) => assert(Math.abs(got - want) <= by, `${msg}: ${got}, expected ${want}`);

const POINTS = 13;
/** A platform `length` m long at (x, y), heading `deg`, its centre line as the network has it. */
const straight = (id: number, x: number, y: number, deg: number, length = 120): WalkPlatform => {
  const a = (deg * Math.PI) / 180;
  return { id, x, y, line: Array.from({ length: POINTS }, (_, i) => (i / (POINTS - 1) - 0.5) * length).flatMap((s) => [s * Math.cos(a), s * Math.sin(a)]) };
};
/** One on a quarter circle of radius `r` about (x, y - r), its middle at (x, y). */
const curved = (id: number, x: number, y: number, r: number): WalkPlatform => ({
  id, x, y, line: Array.from({ length: POINTS }, (_, i) => ((i / (POINTS - 1) - 0.5) * Math.PI) / 2).flatMap((t) => [r * Math.sin(t), r * (Math.cos(t) - 1)]),
});
const passage = (a: number, b: number, ...ends: [number, number, number, number]) => ({ a, b, ends });

/** The walks as absolute points by "a-b", every metre of each checked to be on the white. */
function walks(plats: WalkPlatform[], joins: Partial<WalkJoins>) {
  const j: WalkJoins = { passages: [], touching: [], floors: [], ...joins };
  const { rows, pts } = complexWalks(plats, j, 1);
  const gap = (x: number, y: number, c: ArrayLike<number>, ox = 0, oy = 0) => {
    let d = Infinity;
    for (let i = 0; i + 3 < c.length; i += 2) d = Math.min(d, segmentGap(x, y, x, y, ox + c[i], oy + c[i + 1], ox + c[i + 2], oy + c[i + 3]));
    return d;
  };
  const touched = new Set(j.touching);
  // (bends under 0.5 m are dropped)
  const white = (x: number, y: number) => plats.some((p, i) => gap(x, y, p.line, p.x, p.y) <= (touched.has(i) ? BOX_TOUCH_M / 2 : 0.5) + 1e-6)
    || j.passages.some((p) => gap(x, y, p.ends) <= 0.5 + 1e-6) || j.floors.some((f) => insideOutline(f.corners, x, y));
  const out = new Map<string, { xy: [number, number][]; length: number }>();
  let first = 0;
  for (let r = 0; r < rows.length; r += 3) {
    const a = plats.find((p) => p.id === rows[r])!, b = plats.find((p) => p.id === rows[r + 1])!, name = `${a.id}-${b.id}`;
    const xy = Array.from({ length: rows[r + 2] }, (_, k): [number, number] => [a.x + pts[(first + k) * 2], a.y + pts[(first + k) * 2 + 1]]);
    first += rows[r + 2];
    let length = 0;
    for (let k = 1; k < xy.length; k++) {
      const [x0, y0] = xy[k - 1], [x1, y1] = xy[k], l = Math.hypot(x1 - x0, y1 - y0);
      length += l;
      for (let s = 0; s <= l; s++) assert(white(x0 + ((x1 - x0) * s) / l, y0 + ((y1 - y0) * s) / l), `walk ${name} leaves the white between ${xy[k - 1]} and ${xy[k]}`);
    }
    const ends = [xy[0], xy[xy.length - 1]];
    [a, b].forEach((p, e) => {
      near(Math.hypot(ends[e][0] - p.x - p.line[12], ends[e][1] - p.y - p.line[13]), 0, `walk ${name} ends at the middle of platform ${p.id}`);
    });
    out.set(name, { xy, length });
  }
  assert(first * 2 === pts.length, "the rows name every point");
  return out;
}
const passes = (w: { xy: [number, number][] } | undefined, x: number, y: number, msg: string, by = 0.01) =>
  assert(w?.xy.some(([a, b]) => Math.hypot(a - x, b - y) <= by), `${msg}: turns at (${x}, ${y}), got ${JSON.stringify(w?.xy)}`);

// one passage, and two in a row
{
  const plats = [straight(1, 0, 0, 0), straight(2, 0, 100, 0), straight(3, 0, 200, 0)];
  const w = walks(plats, { passages: [passage(0, 1, 50, 0, 50, 100), passage(1, 2, -40, 100, -40, 200)] });
  passes(w.get("1-2"), 50, 0, "one passage");
  passes(w.get("1-2"), 50, 100, "one passage");
  near(w.get("1-2")!.length, 200, "one passage");
  passes(w.get("1-3"), 50, 100, "two passages");
  passes(w.get("1-3"), -40, 200, "two passages");
  near(w.get("1-3")!.length, 50 + 100 + 90 + 100 + 40, "two passages");
}
// of two passages the shorter way, on either side
{
  const plats = [straight(1, 0, 0, 0), straight(2, 0, 100, 0)], far = passage(0, 1, 50, 0, 50, 100), close = passage(0, 1, -10, 0, -10, 100);
  for (const passages of [[far, close], [close, far]]) near(walks(plats, { passages }).get("1-2")!.length, 120, "the shorter of two passages");
}
// parallel platforms that touch, one further along: crossed between their middles, not at an end
{
  const w = walks([straight(1, 0, 0, 0), straight(2, 60, 12, 0)], { touching: [0, 1] }).get("1-2")!;
  assert(w.length <= 60 + 12 && w.xy.every(([x]) => x >= 0 && x <= 60), `parallel platforms are crossed between their middles: ${JSON.stringify(w.xy)}`);
}
// the same on long platforms whose centre-line points lie further apart than boxes touch, and do not line up
for (const [length, gap, stagger] of [[400, 12, 16.7], [400, 12, -16.7], [200, 14, 8.3]]) {
  const w = walks([straight(1, 0, 0, 0, length), straight(2, stagger, gap, 0, length)], { touching: [0, 1] }).get("1-2")!;
  assert(w.length <= gap + Math.abs(stagger) + 0.01, `${length} m platforms ${gap} m apart are crossed between their middles: ${w.length} m`);
}
// platforms that cross: at the crossing where that is both middles' way, else within one step of it
{
  const w = walks([straight(1, 0, 0, 0), straight(2, 33, 27, 90)], { touching: [0, 1] }).get("1-2")!;
  assert(w.xy.slice(1, -1).every(([x, y]) => Math.hypot(x - 33, y) <= BOX_TOUCH_M), `crossed at the crossing: ${JSON.stringify(w.xy)}`);
  assert(w.length <= 60, "no longer than by the crossing itself");
  const mid = walks([straight(1, 0, 0, 0), straight(2, 33, 0, 90)], { touching: [0, 1] }).get("1-2")!;
  near(mid.length, 33, "crossed where the second's middle is");
}
// along a curved platform: on its centre line, not across its bend
{
  const r = 100, t = Math.PI / 4, end = [r * Math.sin(t), r * (Math.cos(t) - 1)] as const;
  const w = walks([curved(1, 0, 0, r), straight(2, end[0], end[1] + 80, 0)], { passages: [passage(0, 1, end[0], end[1], end[0], end[1] + 80)] }).get("1-2")!;
  assert(w.xy.length > 3, "follows the bend");
  near(w.length, r * t + 80, "along a curved platform", 0.5);
}
// a floor with a notch between its two platforms: round the notch by a third platform, never across it
{
  const notched = [-70, -20, 70, -20, 70, 120, 30, 120, 30, 20, -30, 20, -30, 120, -70, 120];
  const west = straight(1, -50, 80, 90, 60), east = straight(2, 50, 80, 90, 60), south = straight(3, 0, 0, 0);
  const all = walks([west, east, south], { floors: [{ corners: notched, members: [0, 1, 2] }] });
  assert(all.has("1-3") && all.has("2-3") && all.get("1-2")!.length > 200, "round the notch");
  assert(!walks([west, east], { floors: [{ corners: notched, members: [0, 1] }] }).has("1-2"), "no way across the notch");
  // a member that only touches the floor's outside, and a pair with no join, have no walk
  const off = walks([west, south, straight(4, 200, 0, 90), straight(5, 0, 400, 0)], { floors: [{ corners: notched, members: [0, 1, 2] }] });
  assert(off.size === 1 && off.has("1-3"), `only the two on the floor are joined, got ${[...off.keys()]}`);
}
// walksOf reads a stored walk in either direction in local units, and gives null where no row exists
{
  const plats = [straight(10, 100, 200, 0), straight(20, 100, 300, 0), straight(30, 500, 500, 0)];
  const { rows, pts } = complexWalks(plats, { passages: [passage(0, 1, 150, 200, 150, 300)], touching: [], floors: [] }, 1);
  const walkRows: number[] = [];
  for (let r = 0, first = 0; r < rows.length; r += 3) {
    walkRows.push(rows[r], rows[r + 1], first, rows[r + 2]);
    first += rows[r + 2];
  }
  const read = walksOf({
    stationIds: plats.map((p) => String(p.id)),
    stations: plats.flatMap((p) => [p.x, p.y, 0]),
    stationWalkRows: walkRows,
    stationWalkPts: pts,
  });
  const fwd = read("10", "20"), rev = read("20", "10");
  assert(fwd && rev && fwd.length === rev.length && fwd.length === 4, `expected 4-point walk both ways, got ${JSON.stringify({ fwd, rev })}`);
  near(Math.hypot(fwd[0][0] - 100, fwd[0][1] - 200), 0, "forward starts at 10");
  near(Math.hypot(fwd[fwd.length - 1][0] - 100, fwd[fwd.length - 1][1] - 300), 0, "forward ends at 20");
  near(Math.hypot(rev[0][0] - 100, rev[0][1] - 300), 0, "reverse starts at 20");
  near(Math.hypot(rev[rev.length - 1][0] - 100, rev[rev.length - 1][1] - 200), 0, "reverse ends at 10");
  for (let i = 0; i < fwd.length; i++) {
    near(fwd[i][0], rev[rev.length - 1 - i][0], `reversed x at ${i}`);
    near(fwd[i][1], rev[rev.length - 1 - i][1], `reversed y at ${i}`);
  }
  assert(read("10", "30") === null && read("30", "10") === null, "unjoined pair gives null");
  assert(read("10", "999") === null, "unknown station gives null");
  assert(walksOf(null)("10", "20") === null, "null network gives null");
}
console.log("PASS  station walks stay on platforms, passages, touching boxes and floors");
