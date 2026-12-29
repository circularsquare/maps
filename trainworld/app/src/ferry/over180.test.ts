// docs/world.md "Demand packs and the market" ("Over 180", T-4248). A ferry over 180 degrees is searched, drawn and laid out as the same ferry is anywhere
// else: each answer has to be the one for the same water half a world away.
Object.assign(globalThis, { location: { hash: "" } });
import type { LegPart, LinePoint, LonLat, TileLoad } from "./route";
import type { WaterTile } from "./waterTiles";
const { assembleLine, KIND_PORT, KIND_WAYPOINT, probe, routeLeg, runOn, snapPort } = await import("./route");
const { lonGap, lonHome, metresBetween } = await import("../game/frame");
const { EARTH_C, makeAnchor, toLocal, tornAt, WORLD_ANCHOR } = await import("../map/geo");
const { besideRegion, busFrame, busGraph, nearBox, ranOn } = await import("../diagram/busGraph");
const { nodeLngLat, regionGroups } = await import("../diagram/regions");
const { busRuns } = await import("../diagram/cut");
const { maskPixel } = await import("../diagram/waterReal");

function ok(yes: boolean, msg: string) { if (!yes) throw new Error(msg); }
const close = (got: number, want: number, by: number, msg: string) => ok(Math.abs(got - want) <= by, `${msg}: got ${got}, want ${want}`);

// the sea round the middle, with one island on it, west, south, east, north of the middle in degrees
const ISLAND = [-0.021, -17.034, 0.033, -16.968];
const merc = (lat: number) => 0.5 - Math.log(Math.tan(Math.PI / 4 + (lat * Math.PI) / 360)) / (2 * Math.PI);
const waterAt = (middle: number): TileLoad => async () => (x, y, z): WaterTile => {
  const nt = 2 ** z, E = 4096, B = 80, box = (a: number[]) => Int32Array.of(a[0], a[1], a[2], a[1], a[2], a[3], a[0], a[3], a[0], a[1]);
  const lon = middle + lonGap(middle, (x / nt) * 360 - 180), px = (d: number) => Math.round((((middle + d - lon) * nt) / 360) * E), py = (lat: number) => Math.round((merc(lat) * nt - y) * E);
  const hole = [Math.max(-B, px(ISLAND[0])), Math.max(-B, py(ISLAND[3])), Math.min(E + B, px(ISLAND[2])), Math.min(E + B, py(ISLAND[1]))];
  return { extent: E, polys: [[box([-B, -B, E + B, E + B]), ...(hole[2] > hole[0] && hole[3] > hole[1] ? [box(hole)] : [])]], bridges: [] };
};

const MIDDLES = [0, 180];
/** a line's route, its longitudes from the middle, and its metres */
async function line(middle: number, pts: [number, number, number][]) {
  const load = waterAt(middle), at = runOn(pts.map(([d, lat, kind]) => ({ at: [lonHome(middle + d), lat], kind }) as LinePoint)), parts: LegPart[] = [];
  for (let k = 0; k + 1 < at.length; k++) {
    const r = await routeLeg(load, at[k].at, at[k + 1].at);
    ok(r.ok, `leg ${k} at ${middle}: ${r.ok ? "" : r.reason}`);
    parts.push(r as LegPart);
  }
  const r = assembleLine(at, parts);
  ok(r.ok, `the line at ${middle}`);
  return { m: r.m, ll: r.ll.map((v, i) => (i % 2 ? v : lonGap(middle, lonHome(v)))), kinds: r.kinds, speeds: r.speeds };
}
/** degrees from a place to a leg */
function toLeg(x: number, y: number, [ax, ay, bx, by]: number[]): number {
  const dx = bx - ax, dy = by - ay, l = dx * dx + dy * dy, t = l ? Math.max(0, Math.min(1, ((x - ax) * dx + (y - ay) * dy) / l)) : 0;
  return Math.hypot(ax + t * dx - x, ay + t * dy - y);
}
const P = KIND_PORT, W = KIND_WAYPOINT;
const lines: [string, [number, number, number][]][] = [
  ["round the island", [[-0.1, -17.004, P], [0.12, -16.999, P]]],
  ["back round it", [[0.12, -16.999, P], [-0.1, -17.004, P]]],
  ["by waypoints on 180", [[-0.1, -17, P], [0, -16.93, W], [0, -16.9, W], [0.12, -16.95, P], [-0.05, -17.1, P]]],
  ["over open sea", [[-3, -10, P], [2, -11, P]]],
  ["over an ocean", [[-40.4, 35.4, P], [57.6, 47.6, P]]],
];
for (const [what, pts] of lines) {
  const [home, over] = [await line(0, pts), await line(180, pts)];
  // (float ties send a search one cell this side or that)
  close(over.m, home.m, 1e-3 * home.m, `${what}: metres`);
  for (const [a, b] of [[home, over], [over, home]]) for (let i = 0; i < a.ll.length; i += 2) {
    const d = b.ll.reduce((m, _, k) => k < 2 || k % 2 ? m : Math.min(m, toLeg(a.ll[i], a.ll[i + 1], b.ll.slice(k - 2, k + 2))), Infinity);
    close(d, 0, 5e-4, `${what}: point ${i / 2}`);
  }
  ok(home.m < 1.6 * pts.slice(1).reduce((m, p, i) => m + metresBetween(pts[i][0], pts[i][1], p[0], p[1]), 0), `${what}: ${home.m} m is no way round the world`);
}
// a port on each shore of the island, and one on the meridian itself
for (const [d, lat] of [[-0.0202, -17], [0.0322, -17.01], [0.0001, -16.9688], [-0.0001, -17.0332]]) {
  const [home, over] = await Promise.all(MIDDLES.map((m) => snapPort(waterAt(m), [lonHome(m + d), lat])));
  if (!home.ok || !over.ok) throw new Error(`a port at ${d}, ${lat}: ${JSON.stringify([home, over])}`);
  for (const k of ["landing", "berth"] as const) close(metresBetween(home[k][0], home[k][1], lonHome(over[k][0] - 180), over[k][1]), 0, 2, `a port's ${k} at ${d}, ${lat}`);
  const [a, b] = await Promise.all(MIDDLES.map((m) => probe(waterAt(m), [lonHome(m + d), lat])));
  ok(!!a && JSON.stringify(a) === JSON.stringify(b), `what is under ${d}, ${lat}`);
}

// a leg over the edge of the world as an anchor holds it leaves and comes back at one latitude, its two pieces as long as it
for (const a of [WORLD_ANCHOR, makeAnchor(-120, 40, 0), makeAnchor(140, 35, 0)]) {
  const p = toLocal(-179.5, 10, a), q = toLocal(179, 12, a), cut = tornAt(...p, ...q, a), back = tornAt(...q, ...p, a);
  if (!cut || !back) throw new Error("a leg over 180 is not cut");
  const long = Math.hypot(cut.out - p[0], cut.y - p[1]) + Math.hypot(q[0] - cut.back, q[1] - cut.y);
  close(long, Math.hypot((1.5 / 360) * EARTH_C, q[1] - p[1]), 1e-3, "the two pieces");
  close(cut.y, back.y, 1e-3, "the same leg the other way");
  close(cut.out, back.back, 1e-6, "out where the other comes in");
  ok(!tornAt(...toLocal(-90, 10, a), ...toLocal(80, 10, a), a), "a leg that stays inside is whole");
}
ok(!tornAt(...toLocal(-179.5, 10, makeAnchor(180, 0, 0, true)), ...toLocal(179, 12, makeAnchor(180, 0, 0, true)), makeAnchor(180, 0, 0, true)), "round 180 it is whole");
{ // from a point on 180 itself
  const p = toLocal(180, 5, WORLD_ANCHOR), q = toLocal(-179, 6, WORLD_ANCHOR), cut = tornAt(...p, ...q, WORLD_ANCHOR)!;
  ok(cut.out === p[0] && Number.isFinite(cut.y), "from 180 itself");
}

// the schematic: ferries' ports lie as near each other on their sheet as on the ground, and make a region of their own
type Port = { id: number; lng: number; lat: number; station: number };
const ferry = (middle: number, id: number, at: LonLat[], by: LonLat[] = at) => ({
  id, colour: "#123456",
  bus: { ferry: {}, stops: at.map(([d, lat], i): Port => ({ id: 10 * id + i, lng: lonHome(middle + d), lat, station: 10 * id + i })), routeLL: by.flatMap(([d, lat]) => [lonHome(middle + d), lat]) },
});
const sheet = (middle: number) => {
  const ls = [ferry(middle, 1, [[-0.1, -17], [0.12, -17.1]], [[-0.1, -17], [0, -17.2], [0.12, -17.1]]), ferry(middle, 2, [[-40, 35], [10, 40], [57, 47]]), ferry(middle, 3, [[-90, 36], [-91, 37]])];
  const g = busGraph(ls, new Uint32Array(0), busFrame(ls)), groups = regionGroups(g).map((v) => [...v].map((i) => g.key[i]));
  const one = ls.map((l) => busGraph([l], new Uint32Array(0), busFrame([l])));
  return { groups, one, far: one.map((o) => o.x.map((x, i) => Math.hypot(x - o.x[0], o.y[i] - o.y[0]))), hop: one.map((o) => o.hop!) };
};
const [flat, round] = MIDDLES.map(sheet);
ok(JSON.stringify(flat.groups) === JSON.stringify(round.groups) && flat.groups.length === 3, `the regions: ${JSON.stringify([flat.groups, round.groups])}`);
flat.far.forEach((f, l) => f.forEach((d, i) => close(round.far[l][i], d, 1, `line ${l + 1}, port ${i} on the sheet`)));
flat.hop.forEach((h, l) => h.forEach((v, i) => close(round.hop[l][i], v, 2, `line ${l + 1}, its way on the sheet`)));
{
  const { lng } = nodeLngLat(round.one[0]);
  close(Math.abs(lng[0] - lng[1]), 0.22, 1e-6, "the ports' longitudes run on");
  ok(nearBox({ lng: -179.9, lat: -17 }, [179.8, -17.1, 180.2, -16.9]) && !nearBox({ lng: -179, lat: -17 }, [179.8, -17.1, 180.2, -16.9]), "a stop in a box over 180");
  const b = ferry(180, 2, [[-40, 35], [10, 40], [57, 47]]).bus;
  const west = ranOn(b, 0, 140), east = ranOn(b, 2, -123);
  ok(west.stops.map((s) => Math.round(s.lng)).join() === "140,190,237" && east.stops.map((s) => Math.round(s.lng)).join() === "-220,-170,-123", "a ferry on a region's sheet goes out from it the short way");
  ok(west.routeLL.filter((_, i) => i % 2 === 0).map(Math.round).join() === "140,190,237", "and its route");
  // a line wholly across 180 from its region is moved to it whole, and one on its side is left as it is
  const bus = { stops: [{ lng: -179.99, lat: -17 }, { lng: -179.95, lat: -17 }], routeLL: [-179.99, -17, -179.97, -17.01, -179.95, -17] };
  const moved = besideRegion(bus, 0, 179.9), end = moved.routeLL.filter((_, i) => i % 2 === 0);
  close(moved.stops[1].lng, 180.05, 1e-9, "a bus across 180 from its region"), close(end[0], 180.01, 1e-9, "its route's start"), close(end[2], 180.05, 1e-9, "its route's end");
  ok(besideRegion(bus, 0, -179.9) === bus, "a bus on its region's side");
  const cut = busRuns(b, (s) => s.id !== 22);
  ok(cut !== "all" && cut.length === 1 && cut[0].cutB![0] > 0.9, "a cut ferry goes on the short way");
}
{
  // a water mask 10 by 10 km, its west half water, read from sheets on either side of its middle
  const rows = new Uint32Array(101), runs = new Uint32Array(200);
  for (let r = 0; r <= 100; r++) rows[r] = 2 * r;
  for (let r = 0; r < 100; r++) runs[2 * r + 1] = 50;
  const EARTH = 2 * Math.PI * 6371008.8, k = EARTH;
  const read = (lon: number, from: number) => {
    const mask = { cell: 100, x0: -5000, y0: -5000, w: 100, h: 100, rows, runs, lon, lat: 0 };
    // (another mask, 30 km north, is asked first)
    const at = maskPixel([{ ...mask, lat: 0.3 }, mask] as unknown as Parameters<typeof maskPixel>[0], [(from + 180) / 360, 0.5, k]);
    // 6 km west of the middle of the mask to 6 km east of it, in the sheet's metres
    const middle = (lonGap(from, lon) / 360) * k;
    return [-6000, -4000, -1000, 1000, 4000, 6000].map((dx) => at(middle + dx, 0)).join();
  };
  const flat = read(0.05, -0.2);
  ok(flat === "-1,1,1,0,0,-1", `the water at 0: ${flat}`);
  for (const [lon, from] of [[-179.95, 179.8], [179.95, -179.8], [180, 179.8], [-180, 179.8]]) ok(read(lon, from) === flat, `the water at ${lon} from ${from}: ${read(lon, from)}`);
}
console.log("PASS over180");
