// T-5464: a track's own lines sit side by side, with no slot of a line on another track between them (docs/ui-map.md
// "Along each line"). A: her Kaubamaja shape, two lines round a one-way single-track loop off a 3-line double, each with
// its first run ending mid-loop. B: two lines off the double for a single-track stretch shorter than a change curve.
// Run with: npx vite-node src/map/lineBands.test.ts
import { BAND_SHARE, profileAt, type BandEdge } from "./bandConstants";
import { makeAnchor, setAnchor } from "./geo";
import { lineBands, newBandState, setBandCheck, type BandLine, type LineBands } from "./lineBands";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

// (local units are metres on the equator; local y points south)
setAnchor(makeAnchor(0, 0, 0));
type Net = { pts: Map<number, Float32Array>; edges: BandEdge[]; len: Map<number, number> };
/** edges as [id, a, b, points north-up in metres] */
const net = (list: [number, number, number, number[][]][]): Net => {
  const pts = new Map<number, Float32Array>(), edges: BandEdge[] = [], len = new Map<number, number>();
  for (const [id, a, b, p] of list) {
    pts.set(id, Float32Array.from(p.flatMap(([x, n]) => [x, -n, 0])));
    edges.push({ id, a, b });
    let m = 0;
    for (let i = 1; i < p.length; i++) m += Math.hypot(p[i][0] - p[i - 1][0], p[i][1] - p[i - 1][1]);
    len.set(id, m);
  }
  return { pts, edges, len };
};
const fwd = (e: number) => e << 1, rev = (e: number) => (e << 1) | 1;
/** line `id`'s band at f along entry k of its first run (`of`) or return run (`back`): shift and metres to the middle */
const at = (b: LineBands, id: number, run: "of" | "back", k: number, f: number) => {
  const p = b[run].get(id);
  return p ? profileAt(p, k, f) : [0, 0, 0];
};
const TOL = 1e-4;
let checked = 0;
const errors: string[] = [];
const was = console.error;
console.error = (...a: unknown[]) => errors.push(a.join(" "));
setBandCheck(true);

// ---- A: trunk 18 (W to J, lines 1, 7, 22). Line 1 goes on along 4 through the loop's middle; 7 and 22 go one way round
// the loop 19, 48, 46, 21, 17 (J back to J), their first runs ending at K, and back along 18. They part beyond W.
const W = [-800, 0], J = [0, 0], A = [70, 70], K = [150, 95], B = [400, 80], C = [330, -280];
const a = net([
  [1, 1, 4, [[-1300, 0], W]], [2, 2, 4, [[-1300, 300], W]], [3, 3, 4, [[-1300, -300], W]],
  [18, 4, 5, [W, J]], [4, 5, 10, [J, [300, 0]]],
  [19, 5, 6, [J, A]], [48, 6, 7, [A, K]], [46, 7, 8, [K, B]], [21, 8, 9, [B, C]], [17, 9, 5, [C, J]],
]);
const LOOP = [19, 48, 46, 21, 17], ROUND = LOOP.map(fwd), line1: BandLine = { id: 1, ok: true, path: [fwd(1), fwd(18), fwd(4)] };
/** 7 and 22 with their first runs ending at node K, `cut` edges round */
const aLines = (cut: number): BandLine[] => [line1, ...[[7, 2], [22, 3]].map(([id, tail]) => ({ id, ok: true, path: [fwd(tail), fwd(18), ...ROUND.slice(0, cut)], back: [...ROUND.slice(cut), rev(18), rev(tail)] }))];
/** her save's shape: the stop mid-piece on 46, which both runs list; 22 runs to it and on round, 7 runs on round from it */
const stopLines: BandLine[] = [
  line1,
  { id: 7, ok: true, path: [...ROUND.slice(2), rev(18), rev(2)], back: [fwd(2), fwd(18), ...ROUND.slice(0, 3)] },
  { id: 22, ok: true, path: [fwd(3), fwd(18), ...ROUND.slice(0, 3)], back: [...ROUND.slice(2), rev(18), rev(3)] },
];
/** line `l`'s band at f along its entry on edge e: its first run's, else its return run's */
const onEdge = (b: LineBands, l: BandLine, e: number, f: number) => {
  const k = l.path.indexOf(fwd(e));
  return k >= 0 ? at(b, l.id, "of", k, f) : at(b, l.id, "back", l.back!.indexOf(fwd(e)), f);
};
const checkLoop = (b: LineBands, lines: BandLine[], what: string) => {
  const l7 = lines.find((l) => l.id === 7)!, l22 = lines.find((l) => l.id === 22)!;
  let m0 = 0, sign = 0;
  const round = LOOP.reduce((s, e) => s + a.len.get(e)!, 0);
  for (const e of LOOP) {
    for (let q = 0; q < 20; q++) {
      const f = (q + 0.5) / 20, m = m0 + f * a.len.get(e)!, v7 = onEdge(b, l7, e, f)[0], v22 = onEdge(b, l22, e, f)[0];
      // (never apart; inside the change curves at J they may cross, as a loop that turns the lines round has them do once)
      assert(Math.abs(v7 - v22) < BAND_SHARE + TOL, `${what}: no gap between 7 and 22 ${m.toFixed(0)} m round the loop (7 ${v7.toFixed(3)}, 22 ${v22.toFixed(3)})`);
      // (outside the two change curves, at most SMOOTH_M + SMOOTH_PER_LINE_M long, with a margin for lining up)
      if (m > 350 && m < round - 350) {
        sign ||= Math.sign(v7 - v22);
        assert(Math.abs(Math.abs(v7 - v22) - BAND_SHARE) < TOL && Math.sign(v7 - v22) === sign && Math.abs(v7 + v22) < TOL, `${what}: 7 and 22 side by side in one order, centred, ${m.toFixed(0)} m round the loop (7 ${v7.toFixed(3)}, 22 ${v22.toFixed(3)})`);
      }
      checked++;
    }
    m0 += a.len.get(e)!;
  }
  // where one run hands over to the other: the same band either side
  for (const l of [l7, l22]) {
    const P = l.path, Q = l.back!, same = (x: number[], y: number[], where: string) => {
      assert(Math.abs(x[0] - y[0]) < TOL && Math.abs(x[2] - y[2]) < TOL, `${what}: line ${l.id} meets itself ${where} (${x[0].toFixed(3)} then ${y[0].toFixed(3)})`);
      checked++;
    };
    if (P.at(-1) === Q[0]) for (const f of [0, 0.5, 1]) same(at(b, l.id, "of", P.length - 1, f), at(b, l.id, "back", 0, f), `on its stop's piece at ${f}`);
    else if (Q.at(-1) === P[0]) for (const f of [0, 0.5, 1]) same(at(b, l.id, "back", Q.length - 1, f), at(b, l.id, "of", 0, f), `on its stop's piece at ${f}`);
    else same(at(b, l.id, "of", P.length - 1, 1), at(b, l.id, "back", 0, 0), "at K");
  }
};
const ends = new Map(a.edges.map((e) => [e.id, e]));
const stA = newBandState();
checkLoop(lineBands(aLines(2), a.edges, a.pts, { state: stA }), aLines(2), "A");
// (a whole pass after an edit equals the kept one: K moved along the loop, the same chain cut elsewhere; then edge 4 moved)
checkLoop(lineBands(aLines(3), a.edges, a.pts, { state: stA, changed: { pts: a.pts, ends, edges: new Set() } }), aLines(3), "A, its first run ending one edge on");
const pts2 = new Map(a.pts);
pts2.set(4, Float32Array.from([0, 0, 0, 300, -5, 0]));
lineBands(aLines(3), a.edges, pts2, { state: stA, changed: { pts: a.pts, ends, edges: new Set([4]) } });
checkLoop(lineBands(stopLines, a.edges, a.pts, { state: newBandState() }), stopLines, "A, cut at a stop mid-piece");

// ---- B: trunk 1 (W to J) and 4 (Q to Z), lines 1, 7 and 22; between J and Q, 7 and 22 on single track 2 (150 m), line
// 1 on its own track 3 bowed 45 m off it. Beyond Z they part: 1 to the north, 7 straight on, 22 to the south.
const Q = [150, 0], Z = [800, 0];
const b = net([
  [1, 1, 2, [W, J]], [2, 2, 3, [J, Q]], [3, 2, 3, [J, [75, 45], Q]], [4, 3, 4, [Q, Z]],
  [5, 4, 5, [Z, [1300, 300]]], [6, 4, 6, [Z, [1300, 0]]], [7, 4, 7, [Z, [1300, -300]]],
]);
const bLines: BandLine[] = [
  { id: 1, ok: true, path: [fwd(1), fwd(3), fwd(4), fwd(5)] },
  { id: 7, ok: true, path: [fwd(1), fwd(2), fwd(4), fwd(6)] },
  { id: 22, ok: true, path: [fwd(1), fwd(2), fwd(4), fwd(7)] },
];
const bB = lineBands(bLines, b.edges, b.pts, { state: newBandState() });
for (let q = 0; q < 20; q++) {
  const f = (q + 0.5) / 20, v7 = at(bB, 7, "of", 1, f)[0], v22 = at(bB, 22, "of", 1, f)[0];
  assert(Math.abs(v7 - v22 - BAND_SHARE) < TOL && Math.abs(v7 + v22) < TOL, `B: 7 and 22 side by side and centred on the single track at ${f} (7 ${v7.toFixed(3)}, 22 ${v22.toFixed(3)})`);
  checked++;
}
// on the double either side, each line between its 3-line slot (far from the stretch) and its 2-line one (on it)
for (const id of [7, 22]) {
  const s3 = at(bB, id, "of", 0, 0)[0], s2 = at(bB, id, "of", 1, 0.5)[0], lo = Math.min(s2, s3) - TOL, hi = Math.max(s2, s3) + TOL;
  assert(Math.abs(s3 - s2) > 0.1 && Math.abs(at(bB, id, "of", 2, 1)[0] - s3) < TOL, `B: line ${id} has its 3-line slot away from the stretch`);
  for (const k of [0, 2]) for (let q = 0; q <= 40; q++) {
    const v = at(bB, id, "of", k, q / 40)[0];
    assert(v >= lo && v <= hi, `B: line ${id} at ${q / 40} along entry ${k}: ${v.toFixed(3)} outside ${s3.toFixed(3)} to ${s2.toFixed(3)}`);
    checked++;
  }
}

console.error = was;
assert(!errors.length, `the kept passes differ from whole ones: ${errors.join(" | ")}`);
console.log(`lineBands: ${checked} checks passed`);
