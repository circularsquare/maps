// Which track runs beside which, by samples (corridors.ts#besideSamples): what a call keeps from the last one gives the
// same samples as working every edge out again, after a piece is moved in or away, bent, deleted or cut from its neighbour.
// Run with: npm run test:ts --prefix trainworld/app src/map/corridors.test.ts
import { besideSamples, type RawBeside } from "./corridors";
import { makeAnchor, setAnchor } from "./geo";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

// (local units are metres on the equator; local y points south)
setAnchor(makeAnchor(0, 0, 0));
const pts = new Map<number, Float32Array>(), ends = new Map<number, { a: number; b: number }>();
/** edge `id` from node a to b, points [east, north] in metres, each case `row` 10 km further north */
const edge = (id: number, a: number, b: number, row: number, p: number[][]) => {
  pts.set(id, Float32Array.from(p.flatMap(([x, n]) => [x, -(n + row * 10000), 0])));
  ends.set(id, { a, b });
};
// 1: track 2 comes within 15 m of track 1 for about 150 m
edge(1, 1, 2, 0, [[0, 0], [2000, 0]]);
edge(2, 3, 4, 0, [[0, 300], [900, 15], [950, 15], [1850, 300]]);
// 2: track 40 beside three pieces 41, 42, 43, the middle one 40 m out for 1.5 km
edge(40, 40, 41, 4, [[0, 0], [3000, 0]]);
edge(41, 42, 43, 4, [[0, 10], [500, 10], [600, 40]]);
edge(42, 43, 44, 4, [[600, 40], [2100, 40]]);
edge(43, 44, 45, 4, [[2100, 40], [2200, 10], [3000, 10]]);
// 3: branch 53 leaves track 50-51 at node 51 southwards; track 52 starts 12 m north of 51 just past the junction
edge(50, 50, 51, 5, [[0, 0], [1000, 0]]);
edge(51, 51, 52, 5, [[1000, 0], [3000, 0]]);
edge(52, 53, 54, 5, [[1050, 12], [3000, 12]]);
edge(53, 51, 55, 5, [[1000, 0], [1600, -60]]);
// 4: track 61-62 12 m north of track 60 for 600 m, then splaying, cut into a new piece 62 where 40 m out
edge(60, 60, 61, 6, [[0, 0], [1200, 0]]);
edge(61, 62, 63, 6, [[0, 12], [600, 12], [712, 40]]);
edge(62, 63, 64, 6, [[712, 40], [952, 100]]);

/** the samples of edge e that see edge f */
const seeing = (b: RawBeside, e: number, f: number) => {
  const s = b.edges.get(e)!, v: number[] = [];
  for (let i = 0; i < s.n; i++) for (let x = s.first[i]; x < s.first[i + 1]; x++) if (s.edge[x] === f) v.push(i);
  return v;
};
let checked = 0;
const check = (cond: unknown, msg: string) => (assert(cond, msg), checked++);

const samples = () => besideSamples([...pts.keys()], pts, ends);
/** the samples after an edit, the same as with nothing kept */
const edited = (what: string) => {
  const kept = samples();
  besideSamples([], pts, ends);
  const whole = samples();
  check([...kept.edges.keys()].join() === [...whole.edges.keys()].join(), `${what}: the same edges have samples`);
  for (const [e, s] of whole.edges) {
    const t = kept.edges.get(e)!;
    check(t !== s && t.n === s.n && (["first", "edge", "off", "at", "rel"] as const).every((k) => s[k].join() === t[k].join()), `${what}: edge ${e}'s samples equal those worked out again`);
  }
  return kept;
};

const first = samples();
for (const [a, b] of [[1, 2], [2, 1], [40, 41], [52, 51], [53, 52], [61, 60]]) check(seeing(first, a, b).length > 0, `edge ${a} sees ${b} beside it`);
check(!seeing(first, 40, 42).length && !seeing(first, 62, 60).length, "track 40 m out is not beside");
check(samples() === first, "nothing changed: the last answer again");

edge(42, 43, 44, 4, [[600, 40], [700, 10], [2000, 10], [2100, 40]]);
let now = edited("moved in");
check(seeing(now, 40, 42).length && seeing(now, 42, 40).length, "a piece moved in is seen from both tracks");
edge(42, 43, 44, 4, [[600, 40], [2100, 40]]);
now = edited("moved away");
check(!seeing(now, 40, 42).length && seeing(now, 40, 41).length, "a piece moved away is seen no more, its neighbour still");

pts.delete(53);
now = edited("deleted");
check(!now.edges.has(53) && !seeing(now, 52, 53).length, "nothing is left of a deleted branch");

edge(62, 63, 64, 6, [[712, 40], [790, 10], [952, 10]]);
now = edited("bent in");
check(seeing(now, 60, 62).length, "a piece bent in is beside the track");
check(!seeing(now, 61, 62).length, "a piece that carries on from a track is not beside it");
ends.set(62, { a: 99, b: 64 });
now = edited("cut");
check(seeing(now, 62, 60).length, "a piece cut from its neighbour stays beside the track");
console.log(`corridors: ${checked} checks passed`);
