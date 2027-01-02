// The train guard against another version of it, over 1,000 random single-track layouts (notes/T-8234.md, "Run it again").
// It ends by throwing: ts-test.mjs prints a file's output only when it fails.
import type { LocalCamera } from "./gl";
import { TrainGuard } from "./trainGuard";
import { TrainGuard as OldGuard } from "./trainGuardOld";
import { LineKind } from "../workers/lineKind";
import type { NetworkBuffers } from "./networkTypes";
import { packMeta, profileOf } from "./profiles";

/** path: edge * 2 + direction; stops: metres along it, seconds standing there, metres on that it leaves from (a turn partway) */
type Trip = { dep: number; path: number[]; stops: [at: number, stand: number, jump?: number][] };
/** `NetworkBuffers.singles`, each of `singles` a stretch of its own */
const passesOf = (edges: number[], singles: number[], paths: number[][]) => new Float64Array([paths.length * 2, ...paths.flatMap((path) => {
  const out: number[] = [];
  let s = 0;
  path.forEach((e, k) => {
    const from = s, at = out.length - 4;
    s += edges[e >> 1];
    if (k && path[k - 1] === (e ^ 1) && out[at] === e >> 1) { out[at + 2] = s; out[at + 3] = 2; }
    else if (singles.includes(e >> 1)) out.push(e >> 1, from, s, e & 1);
  });
  return [out.length / 4, ...out, 0];
})]);
/** Edges by length, those that are single track, and one line for each train: 10 m/s, 1 m/s2. */
function lay(edges: number[], singles: number[], trips: Trip[], trainM = 40) {
  const count = trips.length, phases: number[] = [], rows: [number, number, number, number, number][] = [], table: number[] = [], entry: number[] = [], from: number[] = [], len: number[] = [];
  trips.forEach(({ path, stops }, k) => {
    const first = phases.length / 4;
    let t = 0, s = 0;
    table.push(entry.length, path.length);
    for (const e of path) { entry.push(e); from.push(s); len.push(edges[e >> 1]); s += edges[e >> 1]; }
    for (let j = 0; j + 1 < stops.length; j++) {
      const [x, stand, jump = 0] = stops[j], a = x + jump, b = stops[j + 1][0];
      if (stand) phases.push(t, a, 0, 0);
      t += stand;
      phases.push(t, a, 0, 1, t + 10, a + 50, 10, 0, t + (b - a) / 10, b - 50, 10, -1);
      t += (b - a) / 10 + 10;
    }
    rows.push([profileOf(k, 0, 0), first, phases.length / 4 - first, t, s]);
  });
  const lineTable = new Float32Array(count * 8);
  rows.forEach((r, k) => lineTable.set([k * 5, 5, r[4], r[4] / 4], k * 4));
  const net = {
    samples: new Float32Array(count * 10), phases: new Float32Array(phases), meta: packMeta(count, rows), lineTable,
    vehicles: Float32Array.from(trips.flatMap(() => [trainM, 2, 2, LineKind.Train])),
    pathTable: new Int32Array(table), pathEntry: new Int32Array(entry), pathFrom: new Float32Array(from), pathLen: new Float32Array(len),
    singles: passesOf(edges, singles, trips.map((x) => x.path)),
  } as unknown as NetworkBuffers;
  return { net, trips: new Float32Array(trips.flatMap((x, k) => [profileOf(k, 0, 0), x.dep])), lasts: rows.map((r) => r[3]), paths: trips.map((x) => x.path), edges, singles };
}
type World = ReturnType<typeof lay>;
/** The old guard is from before T-8234 landed, and reads `singles` as [stretches, per stretch: pieces, its pieces] */
const OLD_READS_PIECES = !OldGuard.toString().includes("singleChains");
function play(G: typeof TrainGuard, w: World, dt: number, until = 4000) {
  const guard = new G(), camera = { m: [], globe: [], plane: [], at: [] } as unknown as LocalCamera;
  guard.setNetwork(G === Old && OLD_READS_PIECES ? { ...w.net, singles: new Float64Array([w.singles.length, ...w.singles.flatMap((e) => [1, e])]) } : w.net);
  const arrive = w.lasts.map(() => Infinity);
  for (let time = dt; time <= until; time += dt) {
    guard.draw({ epoch: 0, trips: w.trips, ends: null, nexts: null, project: null, w: 0, h: 0, time }, camera, 0);
    arrive.forEach((a, i) => { if (a === Infinity && time - w.trips[i * 2 + 1] - guard.lag[i] >= w.lasts[i]) arrive[i] = time; });
  }
  const late = arrive.map((a, i) => a - w.trips[i * 2 + 1] - w.lasts[i]);
  return { dropped: guard.droppedCount, late: late.map((x) => Math.round(x)), sum: late.reduce((a, b) => a + Math.min(b, 4000), 0) };
}
const Old = OldGuard as unknown as typeof TrainGuard;

// random lines over random trees of track, some edges double, some trains stopping at a junction
let seed = 7;
const rnd = (n: number) => { seed = (Math.imul(seed, 1103515245) + 12345) & 0x7fffffff; return (seed >> 8) % n; };
const random = () => {
  const nodes = 4 + rnd(5), ends: [number, number][] = [], edges: number[] = [];
  for (let k = 1; k < nodes; k++) { ends.push([k < 3 ? k - 1 : rnd(k), k]); edges.push(400 + 200 * rnd(5)); }
  const singles = edges.map((_, e) => e).filter(() => rnd(6) > 0), leaf = [...Array(nodes).keys()].filter((v) => ends.filter((e) => e.includes(v)).length === 1);
  const way = (a: number, b: number, from = -1): number[] | null => {
    if (a === b) return [];
    for (let e = 0; e < ends.length; e++) if (e !== from && ends[e].includes(a)) {
      const fwd = ends[e][0] === a, rest = way(ends[e][fwd ? 1 : 0], b, e);
      if (rest) return [e * 2 + (fwd ? 0 : 1), ...rest];
    }
    return null;
  };
  const trips: Trip[] = [];
  for (let k = 2 + rnd(4); k > 0; k--) {
    const a = leaf[rnd(leaf.length)], others = leaf.filter((x) => x !== a), path = way(a, others[rnd(others.length)])!;
    const stops: [number, number][] = [[0, 0]];
    let s = 0;
    path.forEach((e, j) => { s += edges[e >> 1]; if (j + 1 === path.length || rnd(3) === 0) stops.push([s, j + 1 === path.length ? 0 : 20]); });
    trips.push({ dep: 10 * rnd(30), path, stops });
  }
  // (as the game sends them: of two standing at one stop the guard takes the earlier in the list for the one in front)
  return lay(edges, singles, trips.sort((a, b) => a.dep - b.dep));
};
const all = Array.from({ length: 1000 }, () => { const w = random(); return { w, o: play(Old, w, 1), g: play(TrainGuard, w, 1) }; });
const line = (dep: number, path: number[], m: number): Trip => ({ dep, path, stops: [[0, 0], [m, 0]] });
const turn = (dep: number, path: number[]): Trip => ({ dep, path, stops: [[0, 0], [1980, 60, 40], [4000, 0]] });
const K = [1000, 1000, 1000, 1000];
for (const [name, w] of [
  ["switchback", lay(K, [0, 1, 2], [turn(0, [0, 2, 3, 4]), turn(20, [5, 2, 3, 1])])],
  ["stem and branches", lay(K, [0, 1, 2], [line(0, [0, 2], 2000), line(10, [3, 1], 2000)])],
  ["A-J-C against C-J-B", lay(K, [0, 1, 2], [{ dep: 10, path: [0, 2], stops: [[0, 0], [1000, 20], [2000, 0]] }, line(0, [3, 4], 2000)])],
  ["three from C, one from A", lay(K, [0, 1, 2], [turn(0, [5, 2, 3, 1]), turn(60, [0, 2, 3, 4]), turn(120, [5, 2, 3, 1]), turn(240, [5, 2, 3, 1])])],
  ["plain stretch, two from each end", lay(K, [0], [line(0, [0], 1000), line(20, [1], 1000), line(40, [0], 1000), line(50, [1], 1000)])],
  ["shared middle", lay(K, [0, 1, 2, 3], [line(0, [0, 2, 4], 3000), line(10, [5, 3, 6], 3000)])],
] as [string, World][]) console.log(name, "old", JSON.stringify(play(Old, w, 1)), "new", JSON.stringify(play(TrainGuard, w, 1)));
const sum = (f: (x: (typeof all)[0]) => number) => all.reduce((a, x) => a + f(x), 0);
const worse = (a: "o" | "g", b: "o" | "g") => all.filter((x) => x[a].dropped > x[b].dropped || (x[a].dropped === x[b].dropped && x[a].sum > x[b].sum + 60));
const drops = all.filter((x) => x.g.dropped > x.o.dropped).sort((x, y) => x.w.lasts.length - y.w.lasts.length);
console.log("trains dropped: old", sum((x) => x.o.dropped), "new", sum((x) => x.g.dropped));
console.log("delay, hours: old", Math.round(sum((x) => x.o.sum) / 3600), "new", Math.round(sum((x) => x.g.sum) / 3600));
console.log(`worse: new than old ${worse("g", "o").length} (${drops.length} by drops), old than new ${worse("o", "g").length}`);
for (const { w, o, g } of drops) console.log(JSON.stringify({ edges: w.edges, singles: w.singles, paths: w.paths, dep: [...w.trips].filter((_, i) => i % 2), old: o, new: g }));

// a tick's cost: 60 trains over 15 switchbacks (two arms of 300 m and a stub of 1 km, all single)
const edges: number[] = [], trips: Trip[] = [];
for (let k = 0; k < 15; k++) {
  const e = edges.length * 2;
  edges.push(300, 1000, 300);
  for (let j = 0; j < 4; j++) trips.push({ dep: j * 40 + k, path: (j % 2 ? [5, 2, 3, 1] : [0, 2, 3, 4]).map((x) => x + e), stops: [[0, 0], [1250, 180, 100], [2600, 0]] });
}
const busy = lay(edges, edges.map((_, e) => e), trips);
for (let round = 0; round < 3; round++) for (const [name, G] of [["old", Old], ["new", TrainGuard]] as const) {
  const t0 = performance.now();
  for (let k = 0; k < 4; k++) play(G, busy, 1, 1000);
  console.log("a tick,", name, ((performance.now() - t0) / 4000).toFixed(3), "ms");
}
setTimeout(() => { throw new Error("done: the figures are above"); }, 0);
