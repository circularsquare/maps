// T-6079: side-by-side tracks steadied once per pair (corridors.ts#steadyBeside): a brief graze dropped, a platform splay
// and a long gap within HOLD_M held on both tracks, a gap past it not, and a piece reshaped inside a held gap redone on
// both tracks as a whole pass would; a branch's graze with the track beside its trunk dropped, and its delete leaving
// no pairs behind.
// Run with: npx vite-node src/map/corridors.test.ts
import { besideSamples, newBesideState, steadyBeside, type Beside } from "./corridors";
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
// 2: track 11 splays 40 m out from track 10 round a 300 m platform
edge(10, 10, 11, 1, [[0, 0], [2000, 0]]);
edge(11, 12, 13, 1, [[0, 10], [800, 10], [900, 40], [1100, 40], [1200, 10], [2000, 10]]);
// 3 and 4: track 21 (31) 45 m (60 m) out from track 20 (30) for about 1.5 km
edge(20, 20, 21, 2, [[0, 0], [3000, 0]]);
edge(21, 22, 23, 2, [[0, 10], [500, 10], [600, 45], [2100, 45], [2200, 10], [3000, 10]]);
edge(30, 30, 31, 3, [[0, 0], [3000, 0]]);
edge(31, 32, 33, 3, [[0, 10], [500, 10], [600, 60], [2100, 60], [2200, 10], [3000, 10]]);
// 5: track 40 beside three pieces 41, 42, 43, the middle one 40 m out for 1.5 km
edge(40, 40, 41, 4, [[0, 0], [3000, 0]]);
edge(41, 42, 43, 4, [[0, 10], [500, 10], [600, 40]]);
edge(42, 43, 44, 4, [[600, 40], [2100, 40]]);
edge(43, 44, 45, 4, [[2100, 40], [2200, 10], [3000, 10]]);
// 6: branch 53 leaves track 50-51 at node 51 southwards; track 52 starts 12 m north of 51 just past the junction
edge(50, 50, 51, 5, [[0, 0], [1000, 0]]);
edge(51, 51, 52, 5, [[1000, 0], [3000, 0]]);
edge(52, 53, 54, 5, [[1050, 12], [3000, 12]]);
edge(53, 51, 55, 5, [[1000, 0], [1600, -60]]);
const ids = [...pts.keys()];

const st = newBesideState();
const raw = besideSamples(ids, pts, ends, undefined, st);
const raw1 = { n: raw.edges.get(1)!.edge.length, n10: raw.edges.get(10)!.n };
const out = steadyBeside(raw, pts, ends, st);
/** the samples of edge e that see edge f */
const seeing = (b: Beside, e: number, f: number) => {
  const s = b.edges.get(e)!, v: number[] = [];
  for (let i = 0; i < s.n; i++) for (let x = s.first[i]; x < s.first[i + 1]; x++) if (s.edge[x] === f) v.push(i);
  return v;
};
let checked = 0;
const check = (cond: unknown, msg: string) => (assert(cond, msg), checked++);

check(raw1.n > 0, "1: the raw records see the graze");
check(!seeing(out, 1, 2).length && !seeing(out, 2, 1).length, "1: the graze is dropped on both tracks");
for (const [a, b] of [[10, 11], [11, 10], [20, 21], [21, 20]]) {
  const n = out.edges.get(a)!.n;
  check(seeing(out, a, b).length === n, `${a < 20 ? 2 : 3}: every sample of ${a} sees ${b} (${seeing(out, a, b).length} of ${n})`);
}
check(raw1.n10 === out.edges.get(10)!.n, "2: the samples are the raw ones");
const mid30 = seeing(out, 30, 31);
check(mid30.length && mid30.length < out.edges.get(30)!.n * 0.6, `4: a gap 60 m out is not held (${mid30.length} of ${out.edges.get(30)!.n})`);
check(seeing(out, 40, 42).length > 40 && seeing(out, 42, 40).length === out.edges.get(42)!.n, "5: the middle piece is held on both tracks");
// (checked before the edits below, which change `raw` and `out` in place)
check(seeing(raw, 53, 52).length > 0, `6: the raw records see the branch's graze with 52 (${seeing(raw, 53, 52).length})`);
check(!seeing(out, 53, 52).length && !seeing(out, 52, 53).length, "6: the branch's graze is dropped on both tracks, though 52 runs on beside the trunk piece the branch meets");
check(seeing(out, 52, 51).length > 60, "6: 52 still sees the trunk piece beside it");

// 5: the middle piece moved 60 m out: redone on both tracks, as a whole pass gives it, the other cases' samples untouched
const before = new Map(out.edges);
pts.set(42, Float32Array.from([[600, 40], [700, 60], [2000, 60], [2100, 40]].flatMap(([x, n]) => [x, -(n + 40000), 0])));
const changes = { edges: [[42]], has: (e: number) => pts.has(e) };
const inc = steadyBeside(besideSamples(ids, pts, ends, undefined, st, changes), pts, ends, st, changes.edges);
const fresh = newBesideState(), whole = steadyBeside(besideSamples(ids, pts, ends, undefined, fresh), pts, ends, fresh);
check(!seeing(inc, 40, 42).length && !seeing(inc, 42, 40).length, "5: the moved piece is no longer held on either track");
check(inc.remade && inc.remade.includes(40), `5: track 40 is among those remade (${inc.remade})`);
for (const [e, s] of whole.edges) {
  const t = inc.edges.get(e)!;
  const same = t && t.n === s.n && ["first", "edge", "off", "at", "rel"].every((k) => {
    const x = s[k as "edge"], y = t[k as "edge"];
    return x.length === y.length && x.every((v, i) => Object.is(v, y[i]));
  });
  check(same, `5: edge ${e}'s samples after the edit equal a whole pass's`);
  if (e < 40) check(t === before.get(e), `5: edge ${e}, far from the edit, keeps its samples object`);
}
const pairText = (b: Beside) => [...b.pair].map(([e, m]) => `${e}:${[...m].map(([f, x]) => `${f}=${x.join(",")}`).sort().join(";")}`).sort().join("|");
check(pairText(inc) === pairText(whole), `5: the pairs after the edit equal a whole pass's\n${pairText(inc)}\n${pairText(whole)}`);

// 6: the branch deleted: no samples or pairs of it left, and every edge's pairs as a whole pass gives them
pts.delete(53);
const gone = { edges: [[53]], has: (e: number) => pts.has(e) };
const inc2 = steadyBeside(besideSamples(ids, pts, ends, undefined, st, gone), pts, ends, st, gone.edges);
const fresh2 = newBesideState(), whole2 = steadyBeside(besideSamples(ids, pts, ends, undefined, fresh2), pts, ends, fresh2);
check(!inc2.edges.has(53) && !inc2.pair.has(53), "6: the deleted branch has no samples or pairs left");
check(pairText(inc2) === pairText(whole2), `6: the pairs after the delete equal a whole pass's\n${pairText(inc2)}\n${pairText(whole2)}`);
console.log(`corridors: ${checked} checks passed`);
