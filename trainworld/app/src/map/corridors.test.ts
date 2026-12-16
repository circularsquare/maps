// T-6079: side-by-side tracks steadied once per pair (corridors.ts#steadyBeside): a brief graze dropped, a platform splay
// and a long gap within HOLD_M held on both tracks, a gap past it not, and a piece reshaped inside a held gap redone on
// both tracks as a whole pass would; a branch's graze with the track beside its trunk dropped, and its delete leaving
// no pairs behind. T-6181, with a hold reach: a 14-degree splay held through a plain joint out to 70 m on both tracks
// and not past a track's end, a 31-degree one not, and a piece bent out, in and deleted redone as a whole pass would.
// T-6261: a piece moved beside a long held pair redone as a whole pass would, the pair still held there, and a track's
// points in a new array of the same values remaking nothing. T-6275: a moved line's unchanged edges steadied again
// nowhere, and a piece whose ends alone changed named as changed and steadied as a whole pass would.
// Run with: npx vite-node src/map/corridors.test.ts
import { besideSamples, newBesideState, steadyBeside, type Beside, type RawBeside } from "./corridors";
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
const seeing = (b: RawBeside, e: number, f: number) => {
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
const inc = steadyBeside(besideSamples(ids, pts, ends, undefined, st, changes), pts, ends, st);
const fresh = newBesideState(), whole = steadyBeside(besideSamples(ids, pts, ends, undefined, fresh), pts, ends, fresh);
check(!seeing(inc, 40, 42).length && !seeing(inc, 42, 40).length, "5: the moved piece is no longer held on either track");
check(inc.remade && inc.remade.includes(40), `5: track 40 is among those remade (${inc.remade})`);
const pairText = (b: Beside) => [...b.pair].map(([e, m]) => `${e}:${[...m].map(([f, x]) => `${f}=${x.join(",")}`).sort().join(";")}`).sort().join("|");
/** every edge's samples and the pairs after an edit's call equal a whole pass's */
const asWhole = (inc: Beside, whole: Beside, what: string) => {
  for (const [e, s] of whole.edges) {
    const t = inc.edges.get(e)!;
    const same = t && t.n === s.n && ["first", "edge", "off", "at", "rel"].every((k) => {
      const x = s[k as "edge"], y = t[k as "edge"];
      return x.length === y.length && x.every((v, i) => Object.is(v, y[i]));
    });
    check(same, `${what}: edge ${e}'s samples equal a whole pass's`);
  }
  check(pairText(inc) === pairText(whole), `${what}: the pairs equal a whole pass's\n${pairText(inc)}\n${pairText(whole)}`);
};
asWhole(inc, whole, "5: after the edit");
for (const e of whole.edges.keys()) if (e < 40) check(inc.edges.get(e) === before.get(e), `5: edge ${e}, far from the edit, keeps its samples object`);

// 6: the branch deleted: no samples or pairs of it left, and every edge's pairs as a whole pass gives them
pts.delete(53);
const gone = { edges: [[53]], has: (e: number) => pts.has(e) };
const inc2 = steadyBeside(besideSamples(ids, pts, ends, undefined, st, gone), pts, ends, st);
const fresh2 = newBesideState(), whole2 = steadyBeside(besideSamples(ids, pts, ends, undefined, fresh2), pts, ends, fresh2);
check(!inc2.edges.has(53) && !inc2.pair.has(53), "6: the deleted branch has no samples or pairs left");
check(pairText(inc2) === pairText(whole2), `6: the pairs after the delete equal a whole pass's\n${pairText(inc2)}\n${pairText(whole2)}`);

// ---- T-6181: with a hold reach (the pack's SPAN_M), on a state of their own
// 7: track 61-62 12 m north of track 60 for 600 m, then splaying 0.25 m a metre (14 degrees) out to 100 m, cut into a
// new piece 62 where 40 m out (a plain joint): 70 m out at 832 m
edge(60, 60, 61, 6, [[0, 0], [1200, 0]]);
edge(61, 62, 63, 6, [[0, 12], [600, 12], [712, 40]]);
edge(62, 63, 64, 6, [[712, 40], [952, 100]]);
// 8: the same splay at 0.6 m a metre (31 degrees)
edge(70, 70, 71, 7, [[0, 0], [1200, 0]]);
edge(71, 72, 73, 7, [[0, 12], [600, 12], [646.67, 40]]);
edge(72, 73, 74, 7, [[646.67, 40], [746.67, 100]]);
const ids7 = [...pts.keys()];
const SPAN = 70;
const st7 = newBesideState(), out7 = steadyBeside(besideSamples(ids7, pts, ends, undefined, st7), pts, ends, st7, SPAN);
const off7 = newBesideState(), out0 = steadyBeside(besideSamples(ids7, pts, ends, undefined, off7), pts, ends, off7);
/** the east metres of edge e's samples (case rows 6 and 7 run west to east) */
const eastOf = (e: number, i: number) => {
  const p = pts.get(e)!, m = p.length / 3, cum = [0];
  for (let j = 1; j < m; j++) cum.push(cum[j - 1] + Math.hypot(p[j * 3] - p[j * 3 - 3], p[j * 3 + 1] - p[j * 3 - 2]));
  const want = ((i + 0.5) / out7.edges.get(e)!.n) * cum[m - 1];
  let j = 0;
  while (j < m - 2 && cum[j + 1] < want) j++;
  return p[j * 3] + ((p[j * 3 + 3] - p[j * 3]) * (want - cum[j])) / (cum[j + 1] - cum[j]);
};
/** the samples of edge e seeing any of `of` */
const seeingAny = (b: Beside, e: number, of: number[]) => [...new Set(of.flatMap((f) => seeing(b, e, f)))].sort((x, y) => x - y);
for (const [e, of] of [[60, [61, 62]], [62, [60]]] as [number, number[]][]) {
  const seen = new Set(seeingAny(out7, e, of));
  for (let i = 0; i < out7.edges.get(e)!.n; i++) {
    const x = eastOf(e, i);
    if (x < 832 - 25) check(seen.has(i), `7: edge ${e}'s sample at ${x.toFixed(0)} m, under 70 m out, sees the other track`);
    if (x > 832 + 25) check(!seen.has(i), `7: edge ${e}'s sample at ${x.toFixed(0)} m, past 70 m out, sees nothing`);
  }
}
check(seeing(out7, 62, 60).length > 0, "7: the new piece is held");
check(!seeing(out0, 62, 60).length, "7: with no reach the new piece sees nothing");
for (const [e, of] of [[70, [71, 72]], [71, [70]], [72, [70]]] as [number, number[]][]) {
  check(seeingAny(out7, e, of).join() === seeingAny(out0, e, of).join(), `8: edge ${e} at 31 degrees sees no more than the raw records (${seeingAny(out7, e, of)} vs ${seeingAny(out0, e, of)})`);
}

// 9: the new piece bent out (27 degrees to 80 m), back in (to 60 m, then straight), then deleted: each call with
// `changes` equals a whole pass
for (const [what, p] of [["bent out", [[712, 40], [790, 80], [952, 100]]], ["bent in", [[712, 40], [790, 60], [952, 60]]], ["deleted", null]] as [string, number[][] | null][]) {
  if (p) edge(62, 63, 64, 6, p);
  else pts.delete(62);
  const ch = { edges: [[62]], has: (e: number) => pts.has(e) };
  const inc9 = steadyBeside(besideSamples(ids7, pts, ends, undefined, st7, ch), pts, ends, st7, SPAN);
  const fresh9 = newBesideState(), whole9 = steadyBeside(besideSamples(ids7, pts, ends, undefined, fresh9), pts, ends, fresh9, SPAN);
  check(inc9.remade !== null, `9, ${what}: the call kept its last state`);
  asWhole(inc9, whole9, `9, ${what}`);
  if (what !== "bent in") continue;
  check(seeing(inc9, 62, 60).length === inc9.edges.get(62)!.n, `9, bent in: every sample of the piece 60 m out is held (${seeing(inc9, 62, 60).length} of ${inc9.edges.get(62)!.n})`);
  // (track 60 within 70 m of the piece's last point out to 988 m, but past its end)
  const past = seeing(inc9, 60, 62).filter((i) => eastOf(60, i) > 952 + 25);
  check(!past.length, `9, bent in: track 60 sees nothing past the piece's end (samples ${past})`);
}

// ---- T-6261: an edit re-records only the samples near what changed, and an unchanged edge in a new array is unchanged
// 10: track 81 25 m north of track 80 for 3 km but 15 m for 300 m near the west end (so held all along); piece 82 10 m
// south of 80 near the east end, moved to 40 m south; piece 83 25 m south of 80 around it, never within 20 m of 80 (so
// dropped by the hold there)
edge(80, 80, 81, 8, [[0, 0], [3000, 0]]);
edge(81, 82, 83, 8, [[0, 25], [200, 25], [250, 15], [550, 15], [600, 25], [3000, 25]]);
edge(82, 84, 85, 8, [[2500, -10], [2800, -10]]);
edge(83, 86, 87, 8, [[2300, -25], [2900, -25]]);
const ids10 = [...pts.keys()];
const st10 = newBesideState();
const out10 = steadyBeside(besideSamples(ids10, pts, ends, undefined, st10), pts, ends, st10);
const before10 = new Map(out10.edges);
/** the samples of edge e east of `x` m */
const eastIs = (e: number, x: number) => {
  const p = pts.get(e)!, n = out10.edges.get(e)!.n, x0 = p[0], x1 = p[p.length - 3], v: number[] = [];
  for (let i = 0; i < n; i++) if (x0 + ((i + 0.5) / n) * (x1 - x0) > x) v.push(i);
  return v;
};
const east80 = eastIs(80, 2400);
check(east80.every((i) => seeing(out10, 80, 81).includes(i)), "10: track 80 sees 81 at 25 m by its east end before the edit");
edge(82, 84, 85, 8, [[2500, -40], [2800, -40]]);
const ch10 = { edges: [[82]], has: (e: number) => pts.has(e) };
const inc10 = steadyBeside(besideSamples(ids10, pts, ends, undefined, st10, ch10), pts, ends, st10);
const fresh10 = newBesideState(), whole10 = steadyBeside(besideSamples(ids10, pts, ends, undefined, fresh10), pts, ends, fresh10);
check(inc10.remade !== null, "10: the call kept its last state");
asWhole(inc10, whole10, "10: after the edit");
check(east80.every((i) => seeing(inc10, 80, 81).includes(i)), `10: track 80 still sees 81 at 25 m by the moved piece (${seeing(inc10, 80, 81).filter((i) => east80.includes(i)).length} of ${east80.length})`);
check(!seeing(inc10, 80, 82).length, "10: track 80 no longer sees the moved piece");
for (const e of whole10.edges.keys()) if (e < 80) check(inc10.edges.get(e) === before10.get(e), `10: edge ${e}, of another case, keeps its samples object`);

// 11: track 80's points in a new array of the same values
const before11 = new Map(inc10.edges);
pts.set(80, Float32Array.from(pts.get(80)!));
const ch11 = { edges: [[80]], has: (e: number) => pts.has(e) };
const raw11 = besideSamples(ids10, pts, ends, undefined, st10, ch11);
check(raw11.remade?.length === 0, `11: no raw samples remade (${raw11.remade})`);
const inc11 = steadyBeside(raw11, pts, ends, st10);
check(inc11.remade?.length === 0, `11: no samples remade (${inc11.remade})`);
for (const [e, s] of inc11.edges) check(s === before11.get(e), `11: edge ${e} keeps its samples object`);
const fresh11 = newBesideState(), whole11 = steadyBeside(besideSamples(ids10, pts, ends, undefined, fresh11), pts, ends, fresh11);
asWhole(inc11, whole11, "11: after the new array");

// ---- T-6275: steadied again only where the raw samples, points or ends changed, not along a moved line's whole path
// 12: case 7's state, with the reach, given the edges of lines whose paths moved but whose points did not
const before12 = new Map(st7.steady!.out.edges);
const ch12 = { edges: [[60, 61, 70, 71, 72]], has: (e: number) => pts.has(e) };
const raw12 = besideSamples(ids7, pts, ends, undefined, st7, ch12);
check(raw12.remade?.length === 0, `12: no raw samples remade (${raw12.remade})`);
const inc12 = steadyBeside(raw12, pts, ends, st7, SPAN);
check(inc12.remade?.length === 0, `12: no samples remade (${inc12.remade})`);
for (const [e, s] of inc12.edges) check(s === before12.get(e), `12: edge ${e} keeps its samples object`);
const fresh12 = newBesideState(), whole12 = steadyBeside(besideSamples(ids7, pts, ends, undefined, fresh12), pts, ends, fresh12, SPAN);
asWhole(inc12, whole12, "12: after the moved lines");
// 13: case 7's new piece put back, its far end's node renamed (its ends changed, its points and samples not), then its
// joint with 61 cut: held, held, then not, each call as a whole pass gives it
edge(62, 63, 64, 6, [[712, 40], [952, 100]]);
for (const [what, a, b] of [["put back", 63, 64], ["far end renamed", 63, 98], ["cut", 99, 98]] as [string, number, number][]) {
  ends.set(62, { a, b });
  const ch = { edges: [[62]], has: (e: number) => pts.has(e) };
  const raw13 = besideSamples(ids7, pts, ends, undefined, st7, ch);
  check(raw13.remade?.includes(62), `13, ${what}: the piece is named as changed (${raw13.remade})`);
  const inc13 = steadyBeside(raw13, pts, ends, st7, SPAN);
  const fresh13 = newBesideState(), whole13 = steadyBeside(besideSamples(ids7, pts, ends, undefined, fresh13), pts, ends, fresh13, SPAN);
  check(inc13.remade !== null, `13, ${what}: the call kept its last state`);
  asWhole(inc13, whole13, `13, ${what}`);
  check(!!seeing(inc13, 62, 60).length === (what !== "cut"), `13, ${what}: the new piece is ${what !== "cut" ? "" : "not "}held`);
}
console.log(`corridors: ${checked} checks passed`);
