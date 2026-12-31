// docs/world.md "Clock worker, renderer and pick", docs/ui-diagram.md "Regions". The same water half a world away must give the same crossing.
import "../game/bubbleTestEnv";
import { lonGap, lonHome, lonMiddle, makeFrame, metresBetween } from "../game/frame";
import { groundDist } from "../game/coords";
import { EARTH_C, makeAnchor, setAnchor, toLocal, toMerc01, tornAt, WORLD_ANCHOR } from "../map/geo";
import { assembleLine, KIND_PORT, KIND_WAYPOINT, probe, routeLeg, snapPort, type LinePoint, type TileLoad } from "./route";
import type { WaterTile } from "./waterTiles";
import { FerryWater } from "./ferryWater";
import type { NetworkBuffers } from "../map/networkTypes";
import { LineKind } from "../workers/lineKind";
import { packMeta } from "../map/profiles";
import { lineAt } from "../map/trainEval";
import { lineBlocks } from "../map/trainCull";
import { boxVisibility } from "../map/strokeLod";

function ok(yes: boolean, msg: string) { if (!yes) throw new Error(msg); }
const close = (got: number, want: number, by: number, msg: string) => ok(Math.abs(got - want) <= by, `${msg}: got ${got}, want ${want}`);

const island = [-0.021, -17.034, 0.033, -16.968];
const merc = (lat: number) => 0.5 - Math.log(Math.tan(Math.PI / 4 + (lat * Math.PI) / 360)) / (2 * Math.PI);
const waterAt = (middle: number): TileLoad => async () => (x, y, z): WaterTile => {
  const nt = 2 ** z, E = 4096, B = 80;
  const box = ([l, t, r, b]: number[]) => Int32Array.of(l, t, r, t, r, b, l, b, l, t);
  const lon = middle + lonGap(middle, (x / nt) * 360 - 180);
  const px = (d: number) => Math.round((((middle + d - lon) * nt) / 360) * E);
  const py = (lat: number) => Math.round((merc(lat) * nt - y) * E);
  const hole = [Math.max(-B, px(island[0])), Math.max(-B, py(island[3])), Math.min(E + B, px(island[2])), Math.min(E + B, py(island[1]))];
  return { extent: E, polys: [[box([-B, -B, E + B, E + B]), ...(hole[2] > hole[0] && hole[3] > hole[1] ? [box(hole)] : [])]], bridges: [] };
};

type Point = [number, number, LinePoint["kind"]];
async function line(middle: number, pts: Point[]) {
  const load = waterAt(middle);
  const water = new FerryWater(null as never);
  // Keep both sides of the worker boundary in the test, with the same island in place of the basemap.
  Object.assign(water, {
    async ask({ points }: { points: LinePoint[] }) {
      const legs = await Promise.all(points.slice(1).map((p, i) => routeLeg(load, points[i].at, p.at)));
      return { kind: "line", route: assembleLine(points, legs) };
    },
  });
  const result = await water.line(pts.map(([d, lat, kind]) => ({ at: [lonHome(middle + d), lat], kind })));
  if (!result?.route.ok) throw new Error(`no route at ${middle}`);
  const { m, ll } = result.route;
  ok(ll.every((v, i) => i % 2 || (v >= -180 && v < 180)), "canonical points");
  return { m, ll: ll.map((v, i) => i % 2 ? v : lonGap(middle, v)) };
}
function toLeg(x: number, y: number, [ax, ay, bx, by]: number[]): number {
  const dx = bx - ax, dy = by - ay, l = dx * dx + dy * dy, t = l ? Math.max(0, Math.min(1, ((x - ax) * dx + (y - ay) * dy) / l)) : 0;
  return Math.hypot(ax + t * dx - x, ay + t * dy - y);
}
const P = KIND_PORT, W = KIND_WAYPOINT;
const lines: [string, Point[]][] = [
  ["round the island", [[-0.1, -17.004, P], [0.12, -16.999, P]]],
  ["back round it", [[0.12, -16.999, P], [-0.1, -17.004, P]]],
  ["by waypoints on 180", [[-0.1, -17, P], [0, -16.93, W], [0, -16.9, W], [0.12, -16.95, P], [-0.05, -17.1, P]]],
  ["over open sea", [[-3, -10, P], [2, -11, P]]],
  ["over an ocean", [[-40.4, 35.4, P], [57.6, 47.6, P]]],
];
for (const [what, pts] of lines) {
  const [home, over] = [await line(0, pts), await line(180, pts)];
  // Floating point ties can send a search one cell to either side.
  close(over.m, home.m, 1e-3 * home.m, `${what}: metres`);
  for (const [a, b] of [[home, over], [over, home]]) for (let i = 0; i < a.ll.length; i += 2) {
    const d = b.ll.reduce((m, _, k) => k < 2 || k % 2 ? m : Math.min(m, toLeg(a.ll[i], a.ll[i + 1], b.ll.slice(k - 2, k + 2))), Infinity);
    close(d, 0, 5e-4, `${what}: point ${i / 2}`);
  }
  ok(home.m < 1.6 * pts.slice(1).reduce((m, p, i) => m + metresBetween(pts[i][0], pts[i][1], p[0], p[1]), 0), what);
}
for (const [d, lat] of [[-0.0202, -17], [0.0322, -17.01], [0.0001, -16.9688], [-0.0001, -17.0332]]) {
  const [home, over] = await Promise.all([0, 180].map((m) => snapPort(waterAt(m), [lonHome(m + d), lat])));
  if (!home.ok || !over.ok) throw new Error(`a port at ${d}, ${lat}`);
  for (const k of ["landing", "berth"] as const) close(metresBetween(...home[k], lonHome(over[k][0] - 180), over[k][1]), 0, 2, k);
  const [a, b] = await Promise.all([0, 180].map((m) => probe(waterAt(m), [lonHome(m + d), lat])));
  ok(!!a && JSON.stringify(a) === JSON.stringify(b), "same shore");
}

for (const a of [WORLD_ANCHOR, makeAnchor(-120, 40, 0), makeAnchor(140, 35, 0)]) {
  const p = toLocal(-179.5, 10, a), q = toLocal(179, 12, a), cut = tornAt(...p, ...q, a), back = tornAt(...q, ...p, a);
  if (!cut || !back) throw new Error("a leg over 180 is not cut");
  const length = Math.hypot(cut.out - p[0], cut.y - p[1]) + Math.hypot(q[0] - cut.back, q[1] - cut.y);
  close(length, Math.hypot((1.5 / 360) * EARTH_C, q[1] - p[1]), 1e-3, "the two pieces");
  close(cut.y, back.y, 1e-3, "the same leg the other way");
  close(cut.out, back.back, 1e-6, "out where the other comes in");
  ok(!tornAt(...toLocal(-90, 10, a), ...toLocal(80, 10, a), a), "a leg that stays inside is whole");
}
const round = makeAnchor(180, 0, 0, true);
ok(!tornAt(...toLocal(-179.5, 10, round), ...toLocal(179, 12, round), round), "round 180 it is whole");
const p = toLocal(180, 5, WORLD_ANCHOR), q = toLocal(-179, 6, WORLD_ANCHOR), cut = tornAt(...p, ...q, WORLD_ANCHOR)!;
ok(cut.out === p[0] && Number.isFinite(cut.y), "from 180 itself");

const frame = makeFrame({ kind: "merc", lon: 0, lat: 0 });
const ground = (x: number, y: number) => groundDist(...frame.fromLonLat(x, -17), ...frame.fromLonLat(y, -17));
close(ground(179.9, -179.9), ground(-0.1, 0.1), 1e-3, "world metres");
close(metresBetween(179.9, -17, -179.9, -17), metresBetween(-0.1, -17, 0.1, -17), 1e-3, "degrees");
const { boxOf } = await import("../ui/locate");
const fiji = boxOf([179.9, -178.8], [-17, -18]);
close(fiji[1][0] - fiji[0][0], 1.3, 1e-6, "Taveuni to Lau");
ok(boxOf([-0.12, 139.7], [51.5, 35.7])[0][0] === -0.12, "London to Tokyo");
const { tooFar } = await import("../map/trackDraw");
setAnchor(round);
const [lx, ly] = toLocal(-179.9955, 0);
ok(tooFar({ lx, ly }, { lng: 179.9955, lat: 0 }) === "meridian", "1 km of track over 180");

const { drawnReversed, leftToRightReversed } = await import("../game/northUp");
for (const order of [drawnReversed, leftToRightReversed]) {
  for (const [a, b] of [[-0.1, 1.2], [1.2, -0.1]]) {
    const port = (lng: number) => ({ lng: lonHome(lng), lat: -17 });
    ok(order(port(a + 180), port(b + 180)) === order(port(a), port(b)), "same port order across 180");
  }
}

setAnchor(WORLD_ANCHOR);
const half = EARTH_C / 2;
const net = {
  anchor: WORLD_ANCHOR, lineTable: Float32Array.of(0, 4, 150, 50, 0, 0, 0, 0),
  samples: Float32Array.of(half - 75, 0, half - 25, 0, 25 - half, 0, 75 - half, 0),
  sampleBend: Float32Array.of(0, 1, 0, 0), bends: Float32Array.of(0, 2, 0),
  vehicles: Float32Array.of(20, 1, 1, LineKind.Ferry), phases: Float32Array.of(0, 0, 1, 0),
  meta: packMeta(1, [[0, 0, 1, 150, 150]]),
} as unknown as NetworkBuffers;
const [midX, midY] = lineAt(net, 0, 75);
ok(Math.min(...[2, 4].map(i => Math.hypot(midX - net.samples[i], midY))) <= 50, "boat stays by the edge halfway between samples");
const { pick } = await import("../map/pick");
const { startClock } = await import("../game/clock");
startClock(0);
const blocks = lineBlocks(net);
for (const side of [-1, 1]) {
  const x = side * (half - 50);
  const edges = [-1, 1].map(sign => ({ x: sign, y: 0, offset: 10 - sign * x, sx: 0, sy: 0, sz: 0, norm: 0 }));
  ok(boxVisibility(blocks.box, 0, { at: new Float32Array(4), edges }) !== "outside", "block visible at either edge");
  const ov = {
    camMatrix: new Float32Array(16), lastDrawnTime: side === 1 ? 25 : 125,
    toScreen: (u: number, v: number) => [u - x, v],
    toScreenInto(u: number, v: number, out: number[], i: number) { out[i] = u - x; out[i + 1] = v; },
    renderer: {
      net, stationAt: () => -1, bandReach: 0, tripCount: 1, trips: [0, 0], tripsEpoch: 0,
      tripLag: () => 0, tripOnOffLevel: () => false,
    },
  };
  ok(pick(ov as never, 0, 0, true)?.kind === "train" && blocks.mark[0] === 1, "boat picked at either edge");
}

// the schematic
type LL = [number, number];
const { diagramGraphs } = await import("../workers/clockPost");
const { lineBeside } = await import("../diagram/busGraph");
const { maskPixel, masksBeside } = await import("../diagram/waterReal");
type In = Parameters<typeof diagramGraphs>[0];
const suez: LL[] = [[-74, 40], [-40, 40], [-6, 36], [33, 30], [43, 12], [75, 5], [103, 1], [139.6, 35]];
const suezLL = suez.flat();

close(lonGap(180, lonMiddle([179.93, -179.88, 179.99])), 0.025, 1e-9, "the middle of Fiji");
close(lonMiddle(suez.map((p) => p[0])), 32.8, 1e-9, "New York to Yokohama by Suez");
ok(lonMiddle([12.3, -4.7, 1.1]) === (12.3 + -4.7) / 2, "the plain middle");

const boat = (id: number, pts: LL[], stops = pts) => ({
  id, colour: "#123456", ok: true, path: [], stops: stops.map((_, i) => id * 10 + i),
  bus: { ferry: true, routeLL: pts.flat(), stops: stops.map(([lng, lat], i) => ({ id: id * 10 + i, lng, lat, station: -1 })) },
});
/** rail lines, each of one piece between two stations; `complex` each station's */
const draw = (boats: ReturnType<typeof boat>[], rails: [LL, LL][] = [], complex: number[] = []) => {
  const edges = rails.map((_, i) => ({ id: i, a: 2 * i, b: 2 * i + 1, lengthM: 1000 }));
  const pts = new Map(rails.map((r, i) => [i, Float64Array.from(r.flatMap(([lng, lat]) => [...toLocal(lng, lat, WORLD_ANCHOR), 0]))]));
  const lines = [...rails.map((_, i) => ({ id: i, colour: "#654321", ok: true, path: [2 * i], stops: [2 * i, 2 * i + 1] })), ...boats];
  return diagramGraphs({ lines, edges, pts } as unknown as In, Uint32Array.from(complex), new Map(edges.map((e) => [e.id, e])) as never, new Map(), new Map())
    .filter((g) => g.key.length); // the rail network's comes first, empty without track
};
const wide = (x: ArrayLike<number>) => Math.max(...Array.from(x)) - Math.min(...Array.from(x));
/** the same drawing at 0 and at 180 */
const same = (what: string, at: (middle: number) => ReturnType<typeof draw>) => {
  const [home, over] = [at(0), at(180)];
  ok(home.length === over.length, `${what}: ${over.length} regions, ${home.length} at 0`);
  home.forEach((g, r) => {
    const h = over[r];
    ok(String(g.key) === String(h.key), `${what}: stations`);
    for (const k of ["x", "y", "hop"] as const) (g[k] ?? []).forEach((v: number, i: number) => close(h[k]![i], v, 1, `${what}: ${k} ${i}`));
  });
  return over;
};
const put = (middle: number, pts: LL[]): LL[] => pts.map(([d, lat]) => [lonHome(middle + d), lat]);
const [taveuni] = same("a ferry", (m) => draw([boat(1, put(m, [[-0.07, -16.8], [0, -16.7], [0.12, -16.75]]))]));
close(wide(taveuni.x), 20_200, 200, "metres wide");
same("two ferries far apart", (m) => draw([boat(1, put(m, [[-0.07, -16.8], [0.12, -16.7]])), boat(2, put(m, [[-34, -16.78], [-33.9, -16.75]]))]));
const [long] = draw([boat(1, suez, [suez[0], suez[7]])]);
ok(long.origin[0] === 33 && long.x[0] < 0 && long.x[1] > 0, "by Suez, New York to the left");
// the ports 175 degrees apart, the route between them 185 the other way
const panama: LL[] = [[175, -37], [-160, -30], [-120, -10], [-80, 9], [-40, 30], [0, 51]];
const [east] = draw([boat(1, panama, [panama[0], panama[5]])]), hop = Array.from(east.hop!).filter((_, i) => i % 2 === 0);
ok(east.x[0] < east.x[1] && hop.every((x, i) => !i || x > hop[i - 1]), "Auckland east to London by Panama");

const taveuniRail = (m: number): [LL, LL][] => [put(m, [[-0.1, -16.8], [-0.03, -16.85]]), put(m, [[0.02, -16.8], [0.08, -16.85]])] as [LL, LL][];
const [rail] = same("track on both sides", (m) => draw([], taveuniRail(m), [0, 1, 2, 3]));
ok([0, 1, 2, 3].every((i) => !i || rail.x[i] > rail.x[i - 1]), "west to east");
// stations on either side that share a complex, with a network far away
same("a complex across it", (m) => draw([], [...taveuniRail(m), put(m, [[100, 40], [100.1, 40]]) as [LL, LL]], [0, 1, 1, 2, 3, 4]));
const beside = same("a ferry from a place with trains", (m) => draw([boat(9, put(m, [[0.081, -16.85], [0.4, -16.9]]))], taveuniRail(m), [0, 1, 2, 3]));
ok(beside.length === 1, "drawn thin");

const mx = (lng: number) => toMerc01(lng, 0)[0], at = (pts: LL[]) => pts.map(([lng, lat]) => ({ lng, lat }));
const ferry: LL[] = [[179.95, -16.8], [-179.99, -16.8], [-179.8, -16.8]];
for (const [mid, home, first] of [[179.9, 0, 179.95], [-179.7, 2, -180.05]]) {
  const { route, stops } = lineBeside(ferry.flat(), at([ferry[0], ferry[2]]), home && 1, mid);
  close(route[0], mx(first), 1e-12, "from the region's side");
  close(route[4] - route[0], 0.25 / 360, 1e-12, "east by its own length");
  ok(stops[0] === route[0] && stops[2] === route[4], "its stops with it");
}
const whole = lineBeside([-179.9, -16.8, -179.8, -16.8], at([[-179.9, -16.8], [-179.8, -16.8]]), 0, 179.9);
close(whole.route[0], mx(180.1), 1e-12, "moved whole");
close(whole.route[2], mx(180.2), 1e-12, "moved whole");
for (const [home, mid] of [[0, -74], [1, 139.6]]) {
  const { route, stops } = lineBeside(suezLL, at([suez[0], suez[7]]), home, mid);
  ok(suez.every((p, i) => route[2 * i] === mx(p[0])) && stops[0] === mx(-74) && stops[2] === mx(139.6), "by Suez as given");
}

// a mask 40 km wide with its west half water
for (const lon of [179.9, -179.9]) {
  const h = 400, mask = { cell: 100, x0: -20_000, y0: -20_000, w: h, h, rows: Uint32Array.from({ length: h + 1 }, (_, i) => 2 * i), runs: Uint16Array.from({ length: 2 * h }, (_, i) => (i % 2 ? h / 2 : 0)), lon, lat: 0 };
  for (const mid of [179.9, -179.9]) {
    const f: [number, number, number] = [mx(mid), 0.5, EARTH_C], pixel = maskPixel(masksBeside([mask], f), f), x = (lonGap(mid, lon) / 360) * EARTH_C;
    ok(pixel(x - 5000, 0) === 1 && pixel(x + 5000, 0) === 0, `the water at ${lon} from ${mid}`);
  }
}
