// T-6077: line slots from drawn strokes (ribbonSlots.ts, notes/draw-redesign-design.md L3) on seven small shapes: a double
// split into one-way side tracks used by a return run alone (Bastioni), a tram loop off a double (Kaubamaja), a line drawn
// both ways on one station piece, a chain of 5-15 m pieces at a throat, a straight trunk where one line leaves, a circle
// line whose ribbon changes at its seam, and a single-track stretch shorter than an ease (shape B).
// Everywhere: each line's strokes meet at one place at every joint, in the Line view and the Traffic view alike, every
// Traffic knot's recipe weights stay in 0..1 and sum to 1, and a ribbon read clear of eases holds only lines drawn on that
// track or one linked to it, track beside track. Then each shape's own rule.
// Run with: npm run test:ts --prefix trainworld/app -- src/map/ribbonSlots.test.ts
import { BAND_SHARE, BEND_FLOATS, FIT_UNITS, knotBand, knotBends, pitchUnits, KNOT, RECIPE, SMOOTH_M, SMOOTH_PER_LINE_M, SPAN_M, bandKnots, readSlotTable, slotShift, type BandEdge } from "./bandConstants";
import { makeAnchor, setAnchor } from "./geo";
import { lineBands, newBandState, setBandCheck, type BandLine } from "./lineBands";
import { newSlotState, ribbonSlots, type LineSlots, type RibbonRead, type SlotState, type SlotStroke } from "./ribbonSlots";
import fixedProfiles from "./ribbonSlots.z15.json";
import { PAIR_COVER_M } from "./trackStrokes";
import { LINE_K, TRAM_WIDTH } from "./strokeWidth";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

// (local units are metres on the equator; local y points south)
setAnchor(makeAnchor(0, 0, 0));
const TOL = 1e-4;
let checked = 0, clearChecked = 0;
const errors: string[] = [];
const was = console.error;
console.error = (...a: unknown[]) => errors.push(a.join(" "));
setBandCheck(true);

type Pt = number[];
interface Net { pts: Map<number, Float32Array>; edges: BandEdge[]; ends: Map<number, BandEdge>; len: Map<number, number> }
/** edges as [id, a, b, points north-up in metres] */
const net = (list: [number, number, number, Pt[]][]): Net => {
  const pts = new Map<number, Float32Array>(), edges: BandEdge[] = [], len = new Map<number, number>();
  for (const [id, a, b, p] of list) {
    pts.set(id, Float32Array.from(p.flatMap(([x, n]) => [x, -n, 0])));
    edges.push({ id, a, b });
    let m = 0;
    for (let i = 1; i < p.length; i++) m += Math.hypot(p[i][0] - p[i - 1][0], p[i][1] - p[i - 1][1]);
    len.set(id, m);
  }
  return { pts, edges, ends: new Map(edges.map((e) => [e.id, e])), len };
};
const fwd = (e: number) => e << 1, rev = (e: number) => (e << 1) | 1;

// Three tied lines on a trunk. The east split puts 21 before 13 before 68, but
// 21 and 68 head west and split there, where 68 beats 21.
{
  const n = net([
    [1, 0, 1, [[0, 0], [500, 0]]],
    [2, 1, 2, [[500, 0], [1000, 0]]],
    [3, 1, 3, [[500, 0], [1000, 500]]],
    [4, 1, 4, [[500, 0], [1000, 200]]],
    [5, 1, 5, [[500, 0], [1000, -200]]],
    [6, 0, 6, [[0, 0], [-500, -200]]],
    [7, 0, 7, [[0, 0], [-500, 200]]],
  ]);
  const lines = [
    { id: 13, ok: true, path: [fwd(1), fwd(2)] },
    { id: 14, ok: true, path: [fwd(1), fwd(3)] },
    { id: 21, ok: true, path: [rev(4), rev(1), fwd(6)] },
    { id: 68, ok: true, path: [rev(5), rev(1), fwd(7)] },
  ];
  const state = newBandState();
  const read = () => lineBands(lines, n.edges, n.pts, { state });
  const initial = read();
  assert(initial.rule(1, 13, 21) > 0 && initial.rule(1, 13, 68) < 0 && initial.rule(1, 21, 68) > 0, "cyclic partings");
  assert(initial.order.get(1)?.join() === "14,21,13,68", "fixed order for a three-way tie");
  const last = lines.pop()!;
  read();
  lines.unshift(last);
  assert(read().order.get(1)?.join() === "14,21,13,68", "same order after removing and restoring a tied line");
}

/** a line's strokes: each entry of its first run, then of its return run, a whole piece each, on a stretch of its own */
const strokesOf = (l: BandLine): SlotStroke[] => [...l.path, ...(l.back ?? [])].map((p, k) => ({ e: p >> 1, w0: 0, w1: 1, rev: (p & 1) === 1, stretch: k, key: k }));

interface Run { n: Net; lines: BandLine[]; strokes: Map<number, SlotStroke[]>; order: Map<number, number[]>; read: RibbonRead; st: SlotState; out: Map<number, LineSlots> }
const run = (n: Net, lines: BandLine[], strokes = new Map(lines.map((l) => [l.id, strokesOf(l)])), within?: number): Run => {
  const { order, ribbon: read } = lineBands(lines, n.edges, n.pts, { state: newBandState(), within });
  const st = newSlotState();
  const out = ribbonSlots(strokes, read, n.pts, (e) => n.len.get(e)!, st, true).lines;
  return { n, lines, strokes, order, read, st, out };
};

/** stroke k's knots in its travel: place (share of its piece), shift, out, recipe (-1 inside an ease), metres, and its first Traffic knot */
const knotsOf = (o: LineSlots, k: number, pitch?: number) => {
  const p = o.prof[k];
  if (!p) return [];
  const [x, c] = bandKnots(p, 0), rows: { n: number; f: number; v: number; q: number; moves: number; thinnings: number; rec: number; m: number; t: number }[] = [];
  for (let i = 0; i < c; i++) {
    const at = x + i * KNOT, band = knotBand(p, at, pitch);
    let moves = 0, thinnings = 0;
    knotBends(p, at, (i, count) => {
      for (let j = 0; j < count; j++, i += BEND_FLOATS) {
        if (p[i + 2] || p[i + 3]) thinnings++;
        else moves++;
      }
    });
    rows.push({ n: band.n, f: p[at], v: band.slot, q: band.widthLoss, moves, thinnings, rec: band.recipe, m: band.metres, t: o.base[k] + i });
  }
  return rows;
};
/** a stroke's Line shift at place f along its piece, between its knots (0 where it has none: alone all along) */
const shiftAt = (ks: ReturnType<typeof knotsOf>, f: number) => {
  if (!ks.length) return 0;
  if (f <= ks[0].f) return ks[0].v;
  for (let i = 1; i < ks.length; i++) if (f <= ks[i].f) { const d = ks[i].f - ks[i - 1].f; return d > 0 ? ks[i - 1].v + ((ks[i].v - ks[i - 1].v) * (f - ks[i - 1].f)) / d : ks[i].v; }
  return ks[ks.length - 1].v;
};
/** ribbon r's lines (`SlotState.ribs`) */
const membersOf = (st: SlotState, r: number) => {
  const v = st.ribs[r], ids: number[] = [];
  for (let i = 0; i < v.length; i += 2 + v[i + 1]) ids.push(v[i]);
  return ids;
};
/** line `o`'s Traffic knot t: its (ribbon, slot, sign, weight) mix */
const trafficKnot = (o: LineSlots, t: number) => {
  const T = o.traffic, nRec = T[0];
  let x = 2 + nRec * RECIPE;
  for (let k = 0; k < t; k++) x += 1 + 2 * T[x];
  const mix: { rib: number; slot: number; s: number; w: number }[] = [];
  for (let i = 0; i < T[x]; i++) {
    const r = 1 + T[x + 1 + 2 * i] * RECIPE;
    mix.push({ rib: T[r], slot: T[r + 1], s: T[r + 2], w: T[x + 2 + 2 * i] });
  }
  return mix;
};
/** riders' width of a line on a stretch, made up, unequal (line widths) */
const widthOf = (line: number, stretch: number) => 0.5 + ((line * 37 + stretch * 13 + 1300) % 10) / 4;
/** the Traffic view's shift of a knot, left of its stroke's travel, as trafficBands.ts places it: each slot of a ribbon as
 * wide as its line on the widest of its stretches there, the slot's middle from the ribbon's */
const trafficShift = (st: SlotState, o: LineSlots, t: number) =>
  trafficKnot(o, t).reduce((v, x) => {
    const R = st.ribs[x.rib], left: number[] = [0];
    for (let i = 0; i < R.length; i += 2 + R[i + 1]) left.push(left[left.length - 1] + Math.max(...R.slice(i + 2, i + 2 + R[i + 1]).map((s) => widthOf(R[i], s))));
    return v + x.w * x.s * (left[left.length - 1] / 2 - (left[x.slot] + left[x.slot + 1]) / 2);
  }, 0);

/** stroke k's values at its end `end` (0 its start, 1 its end, in its travel), left of its travel: Line shift, metres, Traffic */
const endOf = (r: Run, o: LineSlots, k: number, end: number) => {
  const ks = knotsOf(o, k);
  const pitches = [8.8, 21.4, 36];
  if (!ks.length) return Array(3 + pitches.length).fill(0) as number[];
  const i = end ? ks.length - 1 : 0, x = ks[i];
  return [x.v, x.m, trafficShift(r.st, o, x.t), ...pitches.map((p) => {
    const b = knotsOf(o, k, p)[i];
    return b.m + b.v * p / BAND_SHARE;
  })];
};
/** the point `f` of the way along edge e and the way it runs there, a to b */
const pointOn = (n: Net, e: number, f: number): { p: Pt; u: Pt } => {
  const P = n.pts.get(e)!, c = P.length / 3, L = n.len.get(e)!;
  let m = 0;
  for (let i = 0; i + 1 < c; i++) {
    const dx = P[i * 3 + 3] - P[i * 3], dy = P[i * 3 + 4] - P[i * 3 + 1], l = Math.hypot(dx, dy);
    if (m + l >= f * L - 1e-9 || i + 2 === c) { const t = l > 0 ? Math.min(1, Math.max(0, (f * L - m) / l)) : 0; return { p: [P[i * 3] + dx * t, P[i * 3 + 1] + dy * t], u: [dx / l, dy / l] }; }
    m += l;
  }
  return { p: [P[0], P[1]], u: [1, 0] };
};

// Master 6b0f778fb (b27655ee2 for the cap and overlapping eases), default fit for each checkAll case.
// At Bastioni's branch pins and the balloon's turnaround A, f315026cd makes the middle follow the slot's ease.
// A splay can need extra knots at other zooms. Both drawings are linear between
// knots, so comparing at the union of their breakpoints covers the entire stroke.
const reference = new Map<string, number[][]>(Object.entries(fixedProfiles));
function checkFixed(r: Run, what: string) {
  const value = (rows: number[][], f: number, field: number) => {
    if (!rows.length) return 0;
    const i = rows.findIndex((row) => row[0] >= f);
    if (i < 0) return rows[rows.length - 1][field];
    if (!i || rows[i][0] === f) return rows[i][field];
    const a = rows[i - 1], b = rows[i];
    return a[field] + (b[field] - a[field]) * (f - a[0]) / (b[0] - a[0]);
  };
  // The old zoom-15 drawing remains the oracle within a walk. Across walks
  // the new middle follows the slot, tested against the recipes below.
  const walks = new Map<number, Set<string>>();
  for (const [id, strokes] of r.strokes) {
    const shapes = new Set<string>();
    for (const { e } of strokes) for (let i = 0; i < (r.read.samples.get(e)?.n ?? 1); i++) {
      const code = r.read.at(e, i);
      if (code >= 0) shapes.add([...new Set(Array.from(r.read.ids(code >> 1)))].join(","));
    }
    walks.set(id, shapes);
  }
  for (const [id, line] of r.out) line.prof.forEach((_, k) => {
    const key = `${what}/${id}/${k}`, rows = reference.get(key);
    assert(rows, `no zoom-15 reference for ${key}`);
    reference.delete(key);
    if (walks.get(id)!.size > 1) return;
    const before = rows.map((row) => row.map(Math.fround));
    const after = knotsOf(line, k).map(({ f, v, q, m }) => [f, v, q, m]);
    const positions = new Set([...before, ...after].map((row) => row[0]));
    for (const f of [...positions].sort((a, b) => a - b)) for (const field of [1, 2, 3]) {
      const want = value(before, f, field), got = value(after, f, field);
      assert(Math.abs(got - want) <= TOL, `${key} at ${f}, zoom-15 ${["", "slot", "width loss", "metres"][field]}: expected ${want}, got ${got}`);
      checked++;
    }
  });
}

/** every line's strokes meet at one place at each joint, both views; a ribbon read clear of eases holds only lines drawn there */
const checkAll = (r: Run, what: string) => {
  checkFixed(r, what);
  // (one slot per line: a line on two tracks of one ribbon is in it once)
  r.st.ribs.forEach((_, rib) => {
    const ids = membersOf(r.st, rib);
    assert(new Set(ids).size === ids.length, `${what}: ribbon ${rib} has a line twice (${ids.join(", ")})`);
    checked++;
  });
  for (const [id, ss] of r.strokes) {
    const o = r.out.get(id)!;
    // per joint, each stroke end there: its values left of the way it leaves the joint, and that way
    const joints = new Map<string, { vals: number[]; u: Pt; k: number }[]>();
    ss.forEach((s, k) => {
      for (const end of [0, 1]) {
        const w = (end === 0) === !s.rev ? s.w0 : s.w1, ed = r.n.ends.get(s.e)!, key = w <= 1e-6 ? `n${ed.a}` : w >= 1 - 1e-6 ? `n${ed.b}` : `p${s.e}:${Math.round(w * r.n.len.get(s.e)! * 2)}`;
        const into = w === s.w0 ? 1 : -1, u = pointOn(r.n, s.e, Math.min(Math.max(w, 1e-3), 1 - 1e-3)).u, way = [u[0] * into, u[1] * into];
        // (a stroke arriving at the joint leaves it against its travel)
        const vals = endOf(r, o, k, end).map((v) => (end === 1 ? -v : v));
        (joints.get(key) ?? joints.set(key, []).get(key)!).push({ vals, u: way, k });
      }
    });
    // (where two ends meet the line runs on through, however sharply the track turns there: one's left of the way it
    // leaves is the other's right; where three or more meet, each takes the split's place turned to its own way off it,
    // the same side for ends leaving the same way, as ribbonSlots' pin)
    for (const [key, v] of joints) for (let i = 1; i < v.length; i++) {
      const a = v[0], b = v[i], s = v.length === 2 ? -1 : a.u[0] * b.u[0] + a.u[1] * b.u[1] >= 0 ? 1 : -1;
      ["Line shift", "metres", "Traffic shift", "8.8 m", "21.4 m", "36 m"].forEach((name, x) => {
        assert(Math.abs(b.vals[x] - s * a.vals[x]) < 1e-3, `${what}: line ${id}'s strokes ${a.k} and ${b.k} meet at one place at ${key} (${name} ${(s * a.vals[x]).toFixed(4)} and ${b.vals[x].toFixed(4)})`);
        checked++;
      });
    }
    // (every knot's Traffic recipe weights lie in 0..1 and sum to 1; a knot wholly in one ribbon, inside a stroke: every
    // line of it is drawn on this track or one beside it)
    ss.forEach((s, k) => {
      // (beside it, or beside one beside it, however many tracks away: what a ribbon's walk links)
      const near = new Set<number>([s.e]), queue = [s.e];
      for (let q = 0; q < queue.length; q++) {
        const S = r.read.samples.get(queue[q]);
        if (S) for (let j = 0; j < S.edge.length; j++) if (!near.has(S.edge[j])) near.add(S.edge[j]), queue.push(S.edge[j]);
      }
      const ks = knotsOf(o, k);
      for (let i = 0; i < ks.length; i++) {
        const mix = trafficKnot(o, ks[i].t);
        let sum = 0;
        for (const x of mix) {
          assert(x.w >= -TOL && x.w <= 1 + TOL, `${what}: line ${id} stroke ${k} knot ${i} weight ${x.w.toFixed(4)} outside 0..1`);
          sum += x.w;
        }
        assert(Math.abs(sum - 1) < TOL, `${what}: line ${id} stroke ${k} knot ${i} weights sum to ${sum.toFixed(4)}`);
        checked++;
        if (i === 0 || i + 1 === ks.length || ks[i].rec < 0 || mix.length !== 1) continue;
        for (const m of membersOf(r.st, mix[0].rib)) {
          assert(r.strokes.get(m)!.some((x) => near.has(x.e)), `${what}: line ${m} has a slot on piece ${s.e} (line ${id}'s stroke ${k}) though it is drawn on no track there`);
          checked++;
          clearChecked++;
        }
      }
    });
  }
};
/** where along stroke k (m from its start) its shift and width reach their last values and stay there */
const settlesAt = (r: Run, id: number, k: number) => {
  const ks = knotsOf(r.out.get(id)!, k), L = r.n.len.get(r.strokes.get(id)![k].e)!, z = ks[ks.length - 1];
  let i = ks.length - 1;
  while (i > 0 && Math.abs(ks[i - 1].v - z.v) < TOL && Math.abs(ks[i - 1].q - z.q) < TOL) i--;
  return { m: ks[i].f * L, ks, L };
};
const strokeOn = (r: Run, id: number, p: number) => r.strokes.get(id)!.findIndex((s) => s.e === p >> 1 && s.rev === ((p & 1) === 1));
/** line id's Line shift halfway along its stroke on entry p, left of the piece's a to b */
const leftOf = (r: Run, id: number, p: number) => shiftAt(knotsOf(r.out.get(id)!, strokeOn(r, id, p)), 0.5) * (p & 1 ? -1 : 1);
/** T-6117: line 1 on one side of line 2 on every entry listed: in each piece's order (a to b) and, halfway along, in their
 * shifts (each pair of entries: line 1's, line 2's) */
const oneSide = (r: Run, what: string, ps: [number, number][]) => {
  const sides = ps.map(([p]) => r.order.get(p >> 1)!.indexOf(1) - r.order.get(p >> 1)!.indexOf(2));
  assert(sides.every((s) => Math.sign(s) === Math.sign(sides[0])), `${what}: line 1 on one side of line 2 in the order of pieces ${ps.map(([p]) => `${p >> 1} (${r.order.get(p >> 1)!.join(",")})`).join(", ")}`);
  const gaps = ps.map(([p1, p2]) => leftOf(r, 1, p1) - leftOf(r, 2, p2));
  assert(gaps.every((g) => Math.abs(g) > 0.1 && Math.sign(g) === Math.sign(gaps[0])), `${what}: line 1's band on one side of line 2's halfway along pieces ${ps.map(([p]) => p >> 1).join(", ")} (line 1 left of line 2 by ${gaps.map((g) => g.toFixed(3)).join(", ")})`);
  checked += 2;
};

// ---- 1. Bastioni: trunk 1 (W to J) and 4 (Q to Z), lines 1, 2 and 4; between J and Q a double parts into two single tracks
// 10 m apart, 2 straight and 3 bowed south, one ribbon. Lines 1 and 2 run one way along 2; line 4 runs out on 2 and back on
// 3, the side track 3 used by its return run alone, so four of its stroke ends meet at J and at Q. Line 4 is on both tracks
// of the ribbon: it has one slot in it, so the ribbon is three lines wide.
{
  const W = [-600, 0], J = [0, 0], Q = [300, 0], Z = [900, 0];
  // (the side track leaves and rejoins over short pieces 7 and 8: tracks that meet at a node are not side by side)
  const n = net([[5, 5, 1, [[-1100, 0], W]], [1, 1, 2, [W, J]], [2, 2, 3, [J, Q]], [7, 2, 7, [J, [30, -10]]], [3, 7, 8, [[30, -10], [270, -10]]], [8, 8, 3, [[270, -10], Q]], [4, 3, 4, [Q, Z]], [6, 4, 6, [Z, [1400, 0]]]]);
  const trunk = [fwd(5), fwd(1), fwd(2), fwd(4), fwd(6)];
  const lines: BandLine[] = [{ id: 1, ok: true, path: trunk }, { id: 2, ok: true, path: trunk }, { id: 4, ok: true, path: trunk, back: [rev(6), rev(4), rev(8), rev(3), rev(7), rev(1), rev(5)] }];
  const r = run(n, lines);
  checkAll(r, "Bastioni");
  const mid = r.read.samples.get(2)!.n >> 1, code = r.read.at(2, mid), eds = code >= 0 ? Array.from(r.read.edges(code >> 1)) : [];
  assert(eds.includes(3), `Bastioni: the two tracks are one ribbon halfway along (tracks ${eds.join(", ")})`);
  for (const id of [1, 2, 4]) {
    const v = shiftAt(knotsOf(r.out.get(id)!, strokeOn(r, id, fwd(2))), 0.5);
    assert([0, BAND_SHARE].some((x) => Math.abs(Math.abs(v) - x) < TOL), `Bastioni: line ${id} halfway along has a slot of a three-line ribbon (${v.toFixed(3)})`);
  }
  checked += 4;
}

// ---- 2. Kaubamaja: trunk 18 (W to J, lines 1, 7, 22). Line 1 goes on along 4; 7 and 22 go one way round the single-track
// loop 19, 48, 46, 21, 17 (J back to J), their first runs ending at K, and back along 18. The loop turns 28 degrees at A,
// 99 m from J: 7's and 22's eases onto it end there, inside the first turn, not 300 m round.
{
  const W = [-800, 0], J = [0, 0], A = [70, 70], K = [150, 95], B = [400, 80], C = [330, -280];
  const n = net([
    [1, 1, 4, [[-1300, 0], W]], [2, 2, 4, [[-1300, 300], W]], [3, 3, 4, [[-1300, -300], W]],
    [18, 4, 5, [W, J]], [4, 5, 10, [J, [300, 0]]],
    [19, 5, 6, [J, A]], [48, 6, 7, [A, K]], [46, 7, 8, [K, B]], [21, 8, 9, [B, C]], [17, 9, 5, [C, J]],
  ]);
  const ROUND = [19, 48, 46, 21, 17].map(fwd);
  const lines: BandLine[] = [{ id: 1, ok: true, path: [fwd(1), fwd(18), fwd(4)] }, ...[[7, 2], [22, 3]].map(([id, tail]) => ({ id, ok: true, path: [fwd(tail), fwd(18), ...ROUND.slice(0, 2)], back: [...ROUND.slice(2), rev(18), rev(tail)] }))];
  const r = run(n, lines);
  checkAll(r, "Kaubamaja");
  for (const id of [7, 22]) {
    // (at A it has its place on the loop, and halfway to A it is still under way there: an S-curve, not a step)
    const o = r.out.get(id)!, ks = knotsOf(o, strokeOn(r, id, fwd(19))), loop = shiftAt(knotsOf(o, strokeOn(r, id, fwd(48))), 0.5);
    const atJ = shiftAt(ks, 0), half = shiftAt(ks, 0.5), atA = shiftAt(ks, 1);
    assert(Math.abs(atA - loop) < TOL && (Math.abs(atJ - atA) < TOL || (half - atJ) * (atA - half) > 0), `Kaubamaja: line ${id}'s ease onto the loop ends inside its first turn, 99 m from J (${atJ.toFixed(3)} at J, ${half.toFixed(3)} halfway, ${atA.toFixed(3)} at A, ${loop.toFixed(3)} on the loop)`);
    checked++;
  }
  // (round the loop, clear of J's eases, a ribbon of its own two lines: line 1 takes no room there)
  for (const e of [48, 46]) {
    const a = shiftAt(knotsOf(r.out.get(7)!, strokeOn(r, 7, fwd(e))), 0.5), b = shiftAt(knotsOf(r.out.get(22)!, strokeOn(r, 22, fwd(e))), 0.5);
    assert(Math.abs(Math.abs(a - b) - BAND_SHARE) < TOL && Math.abs(a + b) < TOL, `Kaubamaja: 7 and 22 side by side and centred on loop piece ${e} (${a.toFixed(3)}, ${b.toFixed(3)})`);
    checked++;
  }
}

// ---- 3. A line drawn both ways on one station piece: trunk 1 (W to J) and station piece 2 (J to Z), lines 1 and 2; line 1
// runs out and back, two strokes on piece 2. It has one slot there: the ribbon is two lines wide, its two strokes at one place.
{
  const W = [-800, 0], J = [0, 0], Z = [400, 0];
  const n = net([[1, 1, 2, [W, J]], [2, 2, 3, [J, Z]]]);
  const lines: BandLine[] = [{ id: 1, ok: true, path: [fwd(1), fwd(2)], back: [rev(2), rev(1)] }, { id: 2, ok: true, path: [fwd(1), fwd(2)] }];
  const r = run(n, lines);
  checkAll(r, "station piece");
  // (the middle of the piece is place 0.5 both ways; the way back's left is the way out's right)
  const o = r.out.get(1)!, a = shiftAt(knotsOf(o, strokeOn(r, 1, fwd(2))), 0.5), b = shiftAt(knotsOf(o, strokeOn(r, 1, rev(2))), 0.5);
  assert(Math.abs(Math.abs(a) - BAND_SHARE / 2) < TOL && Math.abs(a + b) < TOL, `station piece: line 1 has one slot of a two-line ribbon, both strokes at it (out ${a.toFixed(3)}, back ${b.toFixed(3)})`);
  checked++;

  // (line 2 stops halfway along piece 2, then, an edit later, a quarter of the way: its stroke's window is cut mid-piece, and
  // the second pass, kept from the first, equals a whole one, `check`. Line 1 is in a two-line ribbon up to the stop and
  // eases towards the middle after it, on the side with fewer lines)
  const at = (w1: number) => new Map(lines.map((l) => [l.id, strokesOf(l).map((s) => (l.id === 2 && s.e === 2 ? { ...s, w1 } : s))]));
  const half = run(n, lines, at(0.5));
  checkAll(half, "a stop mid-piece");
  const strokes = at(0.25), out = ribbonSlots(strokes, { ...half.read, changed: new Set() }, n.pts, (e) => n.len.get(e)!, half.st, true).lines;
  const quarter: Run = { ...half, strokes, out };
  checkAll(quarter, "a stop moved along the piece");
  const k = strokeOn(half, 1, fwd(2)), h = knotsOf(half.out.get(1)!, k), q = knotsOf(out.get(1)!, k);
  assert(Math.abs(Math.abs(shiftAt(h, 0.2)) - BAND_SHARE / 2) < TOL && Math.abs(Math.abs(shiftAt(q, 0.2)) - BAND_SHARE / 2) < TOL && Math.abs(shiftAt(h, 0.45) - shiftAt(q, 0.45)) > 0.01, `a stop mid-piece: line 1 two lines wide before the stop, easing after it (${shiftAt(h, 0.2).toFixed(3)}, ${shiftAt(q, 0.2).toFixed(3)} at 0.2; ${shiftAt(h, 0.45).toFixed(3)}, ${shiftAt(q, 0.45).toFixed(3)} at 0.45)`);
  checked++;
}

// ---- 4. A throat: trunk 1 (W to J, lines 1 and 2); line 2 leaves at J on 2, line 1 goes on over pieces of 8, 12, 6 and
// 15 m (10 to 13) to 14. Line 1's ease to the middle runs over them as distance along: still under way where they end.
{
  const W = [-600, 0], J = [0, 0];
  const n = net([[1, 1, 2, [W, J]], [2, 2, 3, [J, [400, 300]]], [10, 2, 4, [J, [8, 0]]], [11, 4, 5, [[8, 0], [20, 0]]], [12, 5, 6, [[20, 0], [26, 0]]], [13, 6, 7, [[26, 0], [41, 0]]], [14, 7, 8, [[41, 0], [700, 0]]]]);
  const lines: BandLine[] = [{ id: 1, ok: true, path: [fwd(1), fwd(10), fwd(11), fwd(12), fwd(13), fwd(14)] }, { id: 2, ok: true, path: [fwd(1), fwd(2)] }];
  const r = run(n, lines);
  checkAll(r, "throat");
  const o = r.out.get(1)!, at0 = endOf(r, o, 0, 1)[0], at41 = endOf(r, o, strokeOn(r, 1, fwd(13)), 1)[0];
  assert(Math.abs(at0) > 0.1 && Math.abs(at41) > 0.01 && Math.abs(at41) < Math.abs(at0) - 1e-3, `throat: line 1 eases gently over the short pieces (${at0.toFixed(3)} at J, ${at41.toFixed(3)} 41 m on)`);
  const { m } = settlesAt(r, 1, strokeOn(r, 1, fwd(14)));
  assert(Math.abs(m + 41 - SMOOTH_M) < 1, `throat: line 1's ease is the full ${SMOOTH_M} m (settles ${(m + 41).toFixed(1)} m from J)`);
  checked += 2;
}

// ---- 5. A straight trunk where one line leaves: 1 (W to J, lines 1, 2, 3), 2 (J to Z, lines 1 and 2) straight on, 3 off to
// the north-east (line 3 alone). On the straight the ease is the full S-curve, 250 m and 50 more for the third line; line 3
// alone on its track is a line's width.
{
  const W = [-1000, 0], J = [0, 0], Z = [1000, 0];
  const n = net([[1, 1, 2, [W, J]], [2, 2, 3, [J, Z]], [3, 2, 4, [J, [700, 700]]]]);
  const lines: BandLine[] = [{ id: 1, ok: true, path: [fwd(1), fwd(2)] }, { id: 2, ok: true, path: [fwd(1), fwd(2)] }, { id: 3, ok: true, path: [fwd(1), fwd(3)] }];
  const r = run(n, lines);
  checkAll(r, "straight trunk");
  const full = SMOOTH_M + SMOOTH_PER_LINE_M;
  for (const id of [1, 2]) {
    const { m } = settlesAt(r, id, strokeOn(r, id, fwd(2)));
    assert(Math.abs(m - full) < 1, `straight trunk: line ${id}'s ease is the full ${full} m on straight track (settles ${m.toFixed(1)} m on)`);
    checked++;
  }
  const ks = knotsOf(r.out.get(3)!, strokeOn(r, 3, fwd(3))), z = ks[ks.length - 1];
  assert(!ks.length || (Math.abs(z.v) < TOL && Math.abs(z.q) < TOL), `straight trunk: line 3 alone on its track is a line's width, centred (${z?.v.toFixed(3)}, out ${z?.q.toFixed(3)})`);
  checked++;
}

// ---- 6. A circle line: line 1 round the loop 1, 2, 3, 4 (A, B, C, D, back to A), its strokes starting at A; line 2 joins
// it on 1 from the south-west and leaves at B. The ribbon changes at the loop's seam A (alone on 4, two lines on 1): the
// loop has no ends, so line 1 eases across A as across B, its two strokes there at one place.
{
  const A = [0, 0], B = [1000, 0], C = [1000, 600], D = [0, 600];
  const n = net([[1, 1, 2, [A, B]], [2, 2, 3, [B, C]], [3, 3, 4, [C, D]], [4, 4, 1, [D, A]], [10, 5, 1, [[-500, -500], A]], [11, 2, 6, [B, [1500, -500]]]]);
  const lines: BandLine[] = [{ id: 1, ok: true, path: [fwd(1), fwd(2), fwd(3), fwd(4)] }, { id: 2, ok: true, path: [fwd(10), fwd(1), fwd(11)] }];
  const r = run(n, lines);
  checkAll(r, "circle line");
  const o = r.out.get(1)!, into = endOf(r, o, strokeOn(r, 1, fwd(4)), 1), out = endOf(r, o, strokeOn(r, 1, fwd(1)), 0), on1 = shiftAt(knotsOf(o, strokeOn(r, 1, fwd(1))), 0.5);
  assert(Math.abs(Math.abs(on1) - BAND_SHARE / 2) < TOL && into.every((v, x) => Math.abs(v - out[x]) < 1e-3) && Math.abs(into[0]) > 1e-3, `circle line: line 1 eases across its seam A onto its slot beside line 2 (arriving ${into.map((v) => v.toFixed(3))}, leaving ${out.map((v) => v.toFixed(3))}, ${on1.toFixed(3)} along 1)`);
  checked++;
}

// ---- 7. A single-track stretch shorter than an ease (T-5464's shape B): trunk 1 (W to J) and 4 (Q to Z), lines 1, 7 and 22;
// between J and Q, 7 and 22 on single track 2 (150 m), line 1 on its own track 3 bowed 45 m off it. Beyond Z they part: 1 to
// the north, 7 straight on, 22 to the south. A track's own lines sit side by side, with no slot of a line on another track
// between them, and on the double either side each line stays between its three-line slot and its two-line one.
{
  const W = [-800, 0], J = [0, 0], Q = [150, 0], Z = [800, 0];
  const n = net([
    [1, 1, 2, [W, J]], [2, 2, 3, [J, Q]], [3, 2, 3, [J, [75, 45], Q]], [4, 3, 4, [Q, Z]],
    [5, 4, 5, [Z, [1300, 300]]], [6, 4, 6, [Z, [1300, 0]]], [7, 4, 7, [Z, [1300, -300]]],
  ]);
  const lines: BandLine[] = [
    { id: 1, ok: true, path: [fwd(1), fwd(3), fwd(4), fwd(5)] },
    { id: 7, ok: true, path: [fwd(1), fwd(2), fwd(4), fwd(6)] },
    { id: 22, ok: true, path: [fwd(1), fwd(2), fwd(4), fwd(7)] },
  ];
  const r = run(n, lines);
  checkAll(r, "short single track");
  const ksOf = (id: number, e: number) => knotsOf(r.out.get(id)!, strokeOn(r, id, fwd(e)));
  for (let q = 0; q < 20; q++) {
    const f = (q + 0.5) / 20, v7 = shiftAt(ksOf(7, 2), f), v22 = shiftAt(ksOf(22, 2), f);
    assert(Math.abs(Math.abs(v7 - v22) - BAND_SHARE) < TOL, `short single track: 7 and 22 side by side on the single track at ${f} (7 ${v7.toFixed(3)}, 22 ${v22.toFixed(3)})`);
    checked++;
  }
  // (the three-line slot at W, far from the stretch; the two-line one is the same order, half a slot either side of the middle)
  const s3 = new Map([7, 22].map((id) => [id, shiftAt(ksOf(id, 1), 0)])), d = Math.sign(s3.get(7)! - s3.get(22)!);
  // (the two eases cancel across a stretch shorter than an ease: halfway along it, 7 keeps its three-line slot)
  const mid7 = shiftAt(ksOf(7, 2), 0.5);
  assert(Math.abs(mid7 - s3.get(7)!) < TOL, `short single track: halfway along the single track line 7 keeps its three-line slot (${mid7.toFixed(3)} vs ${s3.get(7)!.toFixed(3)})`);
  checked++;
  for (const id of [7, 22]) {
    const a = s3.get(id)!, b = ((id === 7 ? d : -d) * BAND_SHARE) / 2, lo = Math.min(a, b) - TOL, hi = Math.max(a, b) + TOL;
    assert(Math.abs(a - b) > 0.1 && Math.abs(shiftAt(ksOf(id, 4), 1) - a) < TOL, `short single track: line ${id} has its three-line slot away from the stretch (${a.toFixed(3)} at W)`);
    for (const e of [1, 4]) for (let q = 0; q <= 40; q++) {
      const v = shiftAt(ksOf(id, e), q / 40);
      assert(v >= lo && v <= hi, `short single track: line ${id} at ${q / 40} along piece ${e}: ${v.toFixed(3)} outside ${a.toFixed(3)} to ${b.toFixed(3)}`);
      checked++;
    }
  }
}

// ---- 8. Kaupmehe (T-6117, her day-105 save's Lines 19 and 20): double 1 (W to J); between J and Q a double 2 and a single
// 3 on the same two nodes; double 4 (Q to Z). Line 1 runs out on 1, 3, 4 and back on 4, 2, 1, so it is on 2 only on its
// way back; line 2 runs 1, 2, 4 both ways. The two never part: line 1 keeps one side of line 2 along 1, 2 and 4.
{
  const W = [-1000, 0], J = [0, 0], Q = [1000, 0], Z = [2000, 0];
  const n = net([[1, 1, 2, [W, J]], [2, 2, 3, [J, Q]], [3, 2, 3, [J, [40, 8], [960, 8], Q]], [4, 3, 4, [Q, Z]]]);
  const lines: BandLine[] = [
    { id: 1, ok: true, path: [fwd(1), fwd(3), fwd(4)], back: [rev(4), rev(2), rev(1)] },
    { id: 2, ok: true, path: [fwd(1), fwd(2), fwd(4)], back: [rev(4), rev(2), rev(1)] },
  ];
  const r = run(n, lines);
  checkAll(r, "Kaupmehe");
  oneSide(r, "Kaupmehe", [[fwd(1), fwd(1)], [rev(2), fwd(2)], [fwd(4), fwd(4)]]);
}

// ---- 9. Toompuiestee (T-6117, her Lines 40 and 41): two single tracks 4 m apart from J to Q, one ribbon, each cut once
// halfway, the north track's piece the lower numbered on the first half and the south track's on the second; terminal
// pieces 5 (W to J) and 6 (Q to Z). Lines 1 and 2 have the same stops, out on the north track and back on the south: each
// keeps one ground side and one slot on all four.
{
  const W = [-300, 0], J = [0, 0], Q = [1600, 0], Z = [1900, 0];
  const n = net([[5, 5, 1, [W, J]], [1, 1, 2, [J, [20, 2], [800, 2]]], [4, 2, 3, [[800, 2], [1580, 2], Q]], [2, 1, 4, [J, [20, -2], [800, -2]]], [3, 4, 3, [[800, -2], [1580, -2], Q]], [6, 3, 6, [Q, Z]]]);
  const lines: BandLine[] = [1, 2].map((id) => ({ id, ok: true, path: [fwd(5), fwd(1), fwd(4), fwd(6)], back: [rev(6), rev(3), rev(2), rev(5)] }));
  const r = run(n, lines);
  checkAll(r, "Toompuiestee");
  oneSide(r, "Toompuiestee", [[fwd(1), fwd(1)], [fwd(4), fwd(4)], [rev(3), rev(3)], [rev(2), rev(2)]]);
  for (const id of [1, 2]) {
    const v = [fwd(1), fwd(4), rev(3), rev(2)].map((p) => leftOf(r, id, p));
    assert(v.every((x) => Math.abs(x - v[0]) < TOL), `Toompuiestee: line ${id} has one slot on all four pieces (${v.map((x) => x.toFixed(3)).join(", ")} left of a to b)`);
    checked++;
  }
}

// ---- 10. A balloon (T-6117): a stem of two single tracks, 1 (north) and 2 (south), from A to the loop station B, and the
// loop 5, 6, 7 (B, C, D, back to B). Lines 1 and 2 run out on 1, round the loop and back on 2, one run each (T-5464). The
// stem keeps one order, its return leg read the way out; the loop keeps one order in their travel, past B too.
{
  const A = [0, 0], B = [1000, 0], C = [1800, 600], D = [1800, -600];
  const n = net([[1, 1, 2, [A, [40, 3], [960, 3], B]], [2, 1, 2, [A, [40, -3], [960, -3], B]], [5, 2, 3, [B, C]], [6, 3, 4, [C, D]], [7, 4, 2, [D, B]]]);
  const lines: BandLine[] = [1, 2].map((id) => ({ id, ok: true, path: [fwd(1), fwd(5)], back: [fwd(6), fwd(7), rev(2)] }));
  const r = run(n, lines);
  checkAll(r, "balloon");
  oneSide(r, "balloon stem", [[fwd(1), fwd(1)], [rev(2), rev(2)]]);
  oneSide(r, "balloon loop", [[fwd(5), fwd(5)], [fwd(6), fwd(6)], [fwd(7), fwd(7)]]);
}

/** T-6147: line id's band middle (its track plus its metres, m north) at each knot of its one stroke, with its shift there
 * and where (m east) */
const middles = (r: Run, id: number, yAt: (x: number) => number, at = 0, pitch?: number) => {
  const s = r.strokes.get(id)![at];
  return knotsOf(r.out.get(id)!, at, pitch).map((k) => {
    const { p, u } = pointOn(r.n, s.e, k.f);
    // (local y points south: the travel's left in north-up is (u[1], u[0]))
    const x = p[0] + k.m * u[1], n = -p[1] + k.m * u[0];
    return { x, v: k.v, mid: n, want: yAt(x) };
  });
};

// ---- 11. Times Square (T-6147, her 12-11 NYC day-506 save, 1/1X/2/3 beside N/Q/R/W): four straight tracks 900 m long on
// their own nodes, two pairs 8 m apart with 19 m between the pairs, so an outer track is never directly beside the far
// pair; two lines on each, as there (eight lines would not fit on their own tracks). Every line reads the ribbon's one
// middle, the mean of the four tracks, and the bands sit one slot apart.
{
  const ys = [0, 8, 27, 35], mean = ys.reduce((a, b) => a + b) / ys.length;
  const n = net(ys.map((y, k) => [k + 1, 2 * k + 1, 2 * k + 2, [[0, y], [900, y]]] as [number, number, number, Pt[]]));
  const lines: BandLine[] = [...ys, ...ys].map((_, k) => ({ id: k + 1, ok: true, path: [fwd((k % 4) + 1)] }));
  const r = run(n, lines);
  checkAll(r, "Times Sq");
  for (const l of lines) for (const k of middles(r, l.id, () => mean)) {
    assert(Math.abs(k.mid - k.want) < 1e-3, `Times Sq: line ${l.id}'s middle ${k.mid.toFixed(3)} m north at ${k.x.toFixed(1)} m is the four tracks' mean ${k.want}`);
    checked++;
  }
  for (let q = 0; q < 36; q++) {
    const f = (q + 0.5) / 36, v = lines.map((l) => shiftAt(knotsOf(r.out.get(l.id)!, 0), f)).sort((a, b) => a - b);
    for (let i = 1; i < v.length; i++) assert(Math.abs(v[i] - v[i - 1] - BAND_SHARE) < TOL, `Times Sq: neighbouring bands one slot apart at ${f.toFixed(3)} (${v.map((x) => x.toFixed(3)).join(", ")})`);
    checked++;
  }
}

/** Two lines sharing a walk can each move at most half the added pitch. On parallel
 * stretches their separation is the greater of the pitch and the track spacing. */
function checkPair(r: Run, spacing: (x: number) => number | undefined) {
  for (const id of [1, 2]) {
    const o = r.out.get(id)!, p = o.prof[0];
    assert(p, `line ${id} needs a profile even where it fits at zoom 15`);
    const [start, count] = bandKnots(p, 0);
    for (let i = 0; i < count; i++) {
      const at = start + i * KNOT, x = pointOn(r.n, id, p[at]).p[0], gap = spacing(x);
      const shift = (pitch: number) => {
        const b = knotBand(p, at, pitch);
        return b.metres + b.slot * pitch / BAND_SHARE;
      };
      for (const pitch of [8.8, 12.4, 21.4, 36]) {
        const m = shift(pitch);
        assert(Math.abs(shift(pitch + 0.1) - m) <= 0.05 + 1e-6, `line ${id} jumps at ${pitch} m, x=${x}`);
        if (gap !== undefined) {
          const want = (id === 1 ? -1 : 1) * Math.max(0, pitch - gap) / 2;
          assert(Math.abs(m - want) < 1e-3, `line ${id} at pitch ${pitch}, x=${x}: ${m} vs ${want}`);
        }
        checked++;
      }
    }
  }
}

// ---- 12. W 4 St splay (T-6147): track 1 straight, lines 1 and 2; track 2, lines 3 and 4, 6 m north of it, splaying to 18 m
// over 400 m (300 to 700 m east), then parallel. Every line's middle is the mean of its lines' tracks at that place, all the
// way along (not eased over a 350 m S-curve of its own), and no line changes slot. (0.02 m: track 2's offsets are measured
// across its own slant)
{
  const yB = (x: number) => (x <= 300 ? 6 : x >= 700 ? 18 : 6 + ((x - 300) * 12) / 400);
  const n = net([[1, 1, 2, [[0, 0], [1200, 0]]], [2, 3, 4, [[0, 6], [300, 6], [700, 18], [1200, 18]]]]);
  const lines: BandLine[] = [1, 2, 3, 4].map((id) => ({ id, ok: true, path: [fwd(id < 3 ? 1 : 2)] }));
  const r = run(n, lines);
  checkAll(r, "W 4 St splay");
  for (const l of lines) {
    const ks = middles(r, l.id, (x) => yB(x) / 2);
    assert(ks.length > 2, `W 4 St splay: line ${l.id} has knots along the splay (${ks.length})`);
    for (const k of ks) {
      assert(Math.abs(k.mid - k.want) < 0.02, `W 4 St splay: line ${l.id}'s middle ${k.mid.toFixed(3)} m north at ${k.x.toFixed(1)} m is its lines' tracks' mean ${k.want.toFixed(3)}`);
      assert(Math.abs(k.v - ks[0].v) < TOL, `W 4 St splay: line ${l.id} keeps one slot (${k.v.toFixed(3)} at ${k.x.toFixed(1)} m, ${ks[0].v.toFixed(3)} at its start)`);
      checked += 2;
    }
  }
}

// ---- 13. Times Square's approach (T-6147, her day-506 save, lines 1/1X and 2/3 before the N/Q/R/W tracks join): track 1
// from 0 to 2000 m east (lines 1 and 4), track 2 8 m north of it from 900 m (lines 2 and 5, starting there), track 3 19 m
// north of that from 1000 m (lines 3 and 6). The pair's ribbon becomes six lines wide at 1000 m; line 1 eases its slot
// over a longer distance than line 2. Their middles must use precisely their own slot weights.
{
  const n = net([[1, 1, 2, [[0, 0], [2000, 0]]], [2, 3, 4, [[900, 8], [2000, 8]]], [3, 5, 6, [[1000, 27], [2000, 27]]]]);
  const lines: BandLine[] = [1, 2, 3, 4, 5, 6].map((id) => ({ id, ok: true, path: [fwd(((id - 1) % 3) + 1)] }));
  const r = run(n, lines);
  checkAll(r, "Times Sq approach");
  const ys = [0, 8, 27], mid = (id: number, x: number) => {
    const s = r.strokes.get(id)![0], L = r.n.len.get(s.e)!, x0 = id === 1 ? 0 : id === 2 ? 900 : 1000;
    const ks = knotsOf(r.out.get(id)!, 0), f = (x - x0) / L;
    let m = ks[0].m;
    for (let i = 1; i < ks.length; i++) if (f <= ks[i].f) { const d = ks[i].f - ks[i - 1].f; m = d > 0 ? ks[i - 1].m + ((ks[i].m - ks[i - 1].m) * (f - ks[i - 1].f)) / d : ks[i].m; break; } else m = ks[i].m;
    return ys[id - 1] + m;
  };
  const eased = (x: number) => Math.abs(shiftAt(knotsOf(r.out.get(1)!, 0), x / 2000) - shiftAt(knotsOf(r.out.get(1)!, 0), 1)) > TOL;
  assert(eased(800), `Times Sq approach: line 1 still easing its slot at 800 m, where line 2 is not yet there`);
  for (const { id } of lines) {
    const o = r.out.get(id)!;
    for (const k of knotsOf(o, 0)) {
      const want = trafficKnot(o, k.t).reduce((m, x) => {
        const ids = membersOf(r.st, x.rib);
        return m + x.w * ids.reduce((sum, j) => sum + ys[(j - 1) % 3], 0) / ids.length;
      }, 0);
      assert(Math.abs(ys[(id - 1) % 3] + k.m - want) < TOL, `Times Sq approach: middle misses slot weight at ${k.f}`);
      checked++;
    }
  }
  for (let x = 1005; x <= 1995; x += 10) {
    const a = mid(1, x), b = mid(2, x);
    assert(Math.abs(a - b) < 0.2, `Times Sq approach: lines 1 and 2 read one middle at ${x} m (${a.toFixed(3)} and ${b.toFixed(3)} m north)`);
    assert(Math.abs(mid(3, x) - a) < 0.2, `Times Sq approach: line 3 reads it too at ${x} m (${mid(3, x).toFixed(3)} and ${a.toFixed(3)})`);
    checked += 2;
  }
}

// ---- 14. Her rule (T-6147, 12-11): "lines sitting 20 m off their tracks is fine and desired as long as there are other
// lines that are drawn in the way". Two straight tracks 18 m apart for 900 m (beside: CORRIDOR_M): one line on each fits
// on its own track (a band's pitch at zoom 15 is 16.4 m on the equator), so each is drawn there; four on each do not, so
// the eight are one ribbon round the tracks' mean. T-6163: with one line each at a pitch of 20 m they do not fit either.
for (const [per, pitch] of [[1, undefined], [4, undefined], [1, 20]]) {
  const ys = [0, 18], n = net(ys.map((y, k) => [k + 1, 2 * k + 1, 2 * k + 2, [[0, y], [900, y]]] as [number, number, number, Pt[]]));
  const lines: BandLine[] = Array.from({ length: 2 * per! }, (_, k) => ({ id: k + 1, ok: true, path: [fwd((k % 2) + 1)] }));
  const r = run(n, lines), own = per === 1 && !pitch;
  if (own) checkPair(r, () => 18);
  checkAll(r, `fit ${per} at ${pitch ?? "zoom 15"}`);
  for (const l of lines) for (const k of middles(r, l.id, () => (own ? ys[(l.id - 1) % 2] : 9), 0, pitch)) {
    assert(Math.abs(k.mid - k.want) < 1e-3, `fit: ${per} line(s) a track at pitch ${pitch ?? "zoom 15"}, line ${l.id}'s middle ${k.mid.toFixed(3)} m north at ${k.x.toFixed(1)} m is ${own ? "its own track" : "the tracks' mean"} ${k.want}`);
    if (own) assert(Math.abs(k.v) < TOL, `fit: line ${l.id} alone on its track has no slot (${k.v.toFixed(3)})`);
    else if (per === 1) assert(Math.abs(Math.abs(k.v) - BAND_SHARE / 2) < TOL, `fit: line ${l.id} at pitch ${pitch} has a slot of two (${k.v.toFixed(3)})`);
    checked++;
  }
}

// Two lines sharing track pick up a third on the next track as the pitch grows.
{
  const n = net([[1, 1, 2, [[0, 0], [900, 0]]], [2, 3, 4, [[0, 18], [900, 18]]]]);
  const r = run(n, [1, 2, 3].map(id => ({ id, ok: true, path: [fwd(id === 3 ? 2 : 1)] })));
  for (const id of [1, 2, 3]) {
    const count = (pitch: number) => knotsOf(r.out.get(id)!, 0, pitch)[0].n;
    assert(count(7) === (id === 3 ? 1 : 2) && count(14) === 3, "pool size follows the merge");
    const touch = 36 / (2 + LINE_K / BAND_SHARE);
    assert(count(10) === count(7) && Math.abs(count(touch) - count(7)) < TOL && count(11) > count(7) &&
      count(11) < 3 && count(12) === 3, "a pair meets the lone line at its full width and finishes at band contact");
  }
}

// ---- 17. Her rule for a ribbon of several tracks (T-6147, Neon's second review 2): four single tracks 4 m apart, one line
// each, and a fifth 17 m beyond them. Its line fits beside the fourth track's alone, but the four drawn as one ribbon round
// their mean are four pitches wide and reach over it: all five are one ribbon round the five tracks' mean.
{
  const ys = [0, 4, 8, 12, 29], mean = ys.reduce((a, b) => a + b) / ys.length;
  const n = net(ys.map((y, k) => [k + 1, 2 * k + 1, 2 * k + 2, [[0, y], [900, y]]] as [number, number, number, Pt[]]));
  const lines: BandLine[] = ys.map((_, k) => ({ id: k + 1, ok: true, path: [fwd(k + 1)] }));
  const r = run(n, lines);
  checkAll(r, "fit, merged ribbon");
  for (const l of lines) for (const k of middles(r, l.id, () => mean)) {
    assert(Math.abs(k.mid - k.want) < 1e-3, `fit, merged ribbon: line ${l.id}'s middle ${k.mid.toFixed(3)} m north at ${k.x.toFixed(1)} m is the five tracks' mean ${k.want}`);
    checked++;
  }
}

// ---- 15. A stop on a splay (T-6147, Neon's review 3): shape 12 with every line stopping at 500 m, both tracks cut there.
// The stop splits each line's pieces though its ribbon's lines stay the same: the middle runs straight on through it,
// the tracks' mean at every knot of both strokes, not an S-curve between the pieces' ends.
{
  const yB = (x: number) => (x <= 300 ? 6 : x >= 700 ? 18 : 6 + ((x - 300) * 12) / 400);
  const n = net([[1, 1, 2, [[0, 0], [500, 0]]], [2, 2, 3, [[500, 0], [1200, 0]]], [3, 4, 5, [[0, 6], [300, 6], [500, 12]]], [4, 5, 6, [[500, 12], [700, 18], [1200, 18]]]]);
  const lines: BandLine[] = [1, 2, 3, 4].map((id) => ({ id, ok: true, path: id < 3 ? [fwd(1), fwd(2)] : [fwd(3), fwd(4)] }));
  const r = run(n, lines);
  checkAll(r, "stop on a splay");
  // (within a sample of where track 2 bends the middle is drawn straight between the samples' centres)
  for (const l of lines) for (const at of [0, 1]) for (const k of middles(r, l.id, (x) => yB(x) / 2, at)) {
    if (Math.abs(k.x - 300) < 25 || Math.abs(k.x - 700) < 25) continue;
    assert(Math.abs(k.mid - k.want) < 0.02, `stop on a splay: line ${l.id}'s middle ${k.mid.toFixed(3)} m north at ${k.x.toFixed(1)} m is its lines' tracks' mean ${k.want.toFixed(3)}`);
    checked++;
  }
}

// ---- 16. A stop just before a ribbon widens (T-6147, Neon's review 1): track 1 (lines 1 and 2, both stopping at 500 m),
// track 2 6 m north (lines 3 and 4) splaying from 500 to 550 m, track 3 6 m south from 550 m (lines 5 and 6). The stop is no
// move of the middle; the widening's move is all before 550 m, so from there every line reads the six lines' tracks' mean.
// (Neon's second review: the splay right after the stop is what made the stop's unordered window show from 560 to 600 m)
{
  const yB = (x: number) => (x <= 500 ? 6 : x >= 550 ? 18 : 6 + (x - 500) * 0.24);
  const n = net([[1, 1, 2, [[0, 0], [500, 0]]], [2, 2, 3, [[500, 0], [1200, 0]]], [3, 4, 5, [[0, 6], [500, 6], [550, 18], [1200, 18]]], [4, 6, 7, [[550, -6], [1200, -6]]]]);
  const lines: BandLine[] = [1, 2, 3, 4, 5, 6].map((id) => ({ id, ok: true, path: id < 3 ? [fwd(1), fwd(2)] : id < 5 ? [fwd(3)] : [fwd(4)] }));
  const r = run(n, lines);
  checkAll(r, "stop before a widening");
  const want = (x: number) => (x >= 550 ? (2 * yB(x) - 12) / 6 : x <= 550 - (SMOOTH_M + 4 * SMOOTH_PER_LINE_M) ? yB(x) / 2 : NaN);
  for (const l of lines) for (const at of l.id < 3 ? [0, 1] : [0]) for (const k of middles(r, l.id, want, at)) {
    // (and within half a sample of where track 2 bends, or a sample of where track 3 starts on its lines, the middle is
    // drawn straight between samples' centres)
    if (Number.isNaN(k.want) || [500, 550].some((b) => Math.abs(k.x - b) < 12.5) || (l.id > 4 && k.x < 575)) continue;
    assert(Math.abs(k.mid - k.want) < 0.02, `stop before a widening: line ${l.id}'s middle ${k.mid.toFixed(3)} m north at ${k.x.toFixed(1)} m is its ribbon's mean ${k.want.toFixed(3)}`);
    checked++;
  }
}

// ---- 18. Her W 4th St (T-6148, day-506 save): four tracks beside each other for 1000 m, none joins or leaves; the C/A track
// (lines 1, 2) is cut at 400 m and the B/D track (lines 4, 5) at 600 m, E (3) 8 m north and F (6) 2 m south of C/A, B/D 12 m
// south. Far off, A alone and B alone run 8 m apart for 2000 m with B north, so the pair rules go round (A/F coincide: A
// first; F/B the ground: F first; A/B: B first). The ribbon's order must be one sequence all the way, not turn at the cuts.
{
  const n = net([
    [1, 1, 2, [[0, 0], [400, 0]]], [2, 2, 3, [[400, 0], [1000, 0]]], [3, 4, 5, [[0, 8], [1000, 8]]],
    [4, 6, 7, [[0, -12], [600, -12]]], [5, 7, 8, [[600, -12], [1000, -12]]], [6, 9, 10, [[0, -2], [1000, -2]]],
    [7, 11, 12, [[0, 5000], [3000, 5000]]], [8, 13, 14, [[0, 5016], [3000, 5016]]],
  ]);
  const lines: BandLine[] = [
    { id: 1, ok: true, path: [fwd(1), fwd(2), fwd(7)] }, { id: 2, ok: true, path: [fwd(1), fwd(2)] }, { id: 3, ok: true, path: [fwd(3)] },
    { id: 4, ok: true, path: [fwd(4), fwd(5), fwd(8)] }, { id: 5, ok: true, path: [fwd(4), fwd(5)] }, { id: 6, ok: true, path: [fwd(6)] },
  ];
  const r = run(n, lines);
  checkAll(r, "W 4th St");
  let first = "";
  for (const e of [1, 2, 3, 4, 5, 6]) for (let i = 0; i < r.read.samples.get(e)!.n; i++) {
    const code = r.read.at(e, i);
    if (code < 0) continue;
    const ids = Array.from(r.read.ids(code >> 1));
    const seq = [...new Set(code & 1 ? ids.reverse() : ids)].join(" ");
    if (!first) first = seq;
    assert(seq === first, `W 4th St: track ${e} sample ${i} reads the lines in order ${seq}, not ${first} as elsewhere`);
    checked++;
  }
}

// ---- 19. Times Sq north end (T-6163, her 12-11 "yellow line wiggle" on the day-506 save), at z15.5's pitch in New York
// (8.8 m): four tracks straight and side by side for 200 m, two lines each, Q/W at 0, N/R 12 m north, 2/3 27 m, 1/1X 35 m
// (its track cut 22 m before the splay); then N/R splays 0.25 m a metre off Q/W, 2/3 and 1/1X 0.6 m a metre. Wherever a
// line eases between two clear places at the fit, it stays between them within a tenth of a line width. At other
// pitches the pool's centre can drift before it splits at SPAN_M, so the fit's clear places no longer bound it.
{
  const n = net([
    [1, 1, 2, [[0, 0], [700, 0]]], [2, 3, 4, [[0, 12], [200, 12], [700, 137]]],
    [3, 5, 6, [[0, 27], [200, 27], [700, 327]]], [4, 7, 8, [[0, 35], [178, 35]]], [5, 8, 9, [[178, 35], [200, 35], [700, 335]]],
  ]);
  const lines: BandLine[] = [1, 2, 3, 4, 5, 6, 7, 8].map((id) => ({ id, ok: true, path: id < 7 ? [fwd((id + 1) >> 1)] : [fwd(4), fwd(5)] }));
  const r = run(n, lines);
  checkAll(r, "Times Sq north");
  // Solve just one pitch from the track positions. The tightest neighbours
  // have the greatest fractional overlap, which matters when the cap binds.
  const poolAt = (e: number, i: number, id: number, pitch: number) => {
    const shape = r.read.at(e, i) >> 1, tracks = r.read.place(e, i);
    const ids = Array.from(r.read.ids(shape)), edges = r.read.edges(shape);
    const off = new Map(Array.from(tracks.edges, (edge, j) => [edge, tracks.off[j]] as const));
    // Both halves of the split track can be present.
    const positionsByLine = new Map<number, number[]>();
    ids.forEach((line, j) => {
      const positions = positionsByLine.get(line) ?? [];
      positions.push(off.get(edges[j])!);
      positionsByLine.set(line, positions);
    });
    const pools = Array.from(positionsByLine, ([line, ys]) => {
      const places = Math.max(...ys) - Math.min(...ys) < PAIR_COVER_M ? [ys.reduce((sum, y) => sum + y, 0) / ys.length] : ys;
      return places.map(y => [{ line, y }]);
    }).flat().sort((a, b) => Math.round(b[0].y * 100) - Math.round(a[0].y * 100));
    const mean = (pool: typeof pools[number]) => pool.reduce((sum, x) => sum + x.y, 0) / pool.length;
    for (;;) {
      let best = -1, overlap = 0;
      for (let j = 1; j < pools.length; j++) {
        const a = pools[j - 1], b = pools[j], positions = a.concat(b).map((x) => x.y);
        assert(Math.max(...positions) - Math.min(...positions) <= SPAN_M + TOL, "walk exceeds span cap");
        const width = positions.length * pitch / 2;
        const fraction = (width - (mean(a) - mean(b))) / width;
        if (fraction > overlap) best = j, overlap = fraction;
      }
      if (best < 0) break;
      pools.splice(best - 1, 2, pools[best - 1].concat(pools[best]));
    }
    const pool = pools.find((p) => p.some((x) => x.line === id))!;
    const slot = pool.findIndex((x) => x.line === id);
    return { members: pool.map((x) => x.line).join(","), shift: mean(pool) + ((pool.length - 1) / 2 - slot) * pitch };
  };
  for (const { id } of lines) r.strokes.get(id)!.forEach(({ e }, at) => {
    const count = r.read.samples.get(e)?.n ?? 1;
    const fit = Array.from({ length: count }, (_, i) => poolAt(e, i, id, FIT_UNITS).members);
    for (const pitch of [8.8, 21.6, pitchUnits(18)]) {
      const lw = pitch / BAND_SHARE;
      const shifts = fit.map((_, i) => poolAt(e, i, id, pitch).shift);
      for (const k of knotsOf(r.out.get(id)!, at, pitch)) {
        // During a walk transition the two runs can be sampled on opposite
        // sides of a cut. Bound each contribution by that pool's own samples.
        if (k.rec < 0) {
          let low = 0, high = 0;
          for (const x of trafficKnot(r.out.get(id)!, k.t)) {
            const ids = membersOf(r.st, x.rib).join(",");
            const possible = shifts.filter((_, j) => fit[j] === ids);
            if (!possible.length) for (const other of r.strokes.get(id)!) {
              for (let j = 0; j < (r.read.samples.get(other.e)?.n ?? 1); j++) {
                if (poolAt(other.e, j, id, FIT_UNITS).members === ids) possible.push(poolAt(other.e, j, id, pitch).shift);
              }
            }
            assert(possible.length, `no source for pool ${ids}`);
            low += x.w * Math.min(...possible);
            high += x.w * Math.max(...possible);
          }
          const drawn = k.m + k.v * lw;
          assert(drawn >= low - 0.1 * lw && drawn <= high + 0.1 * lw, `Times Sq north: ${id} outside its walk mix at ${k.f}, pitch ${pitch}`);
          checked++;
          continue;
        }
        const sample = Math.max(0, Math.min(count - 1, k.f * count - 0.5));
        const a = Math.floor(sample), b = Math.ceil(sample), t = sample - a;
        // At the very start or end of a walk ease only one pool contributes,
        // even when the knot falls halfway between the two sample centres.
        const source = membersOf(r.st, trafficKnot(r.out.get(id)!, k.t)[0].rib).join(",");
        assert(source === fit[a] || source === fit[b], `Times Sq north: missing pool ${source} at ${k.f}`);
        const weight = fit[a] === fit[b] ? t : source === fit[a] ? 0 : 1;
        const want = shifts[a] + weight * (shifts[b] - shifts[a]), got = k.m + k.v * lw;
        assert(Math.abs(got - want) <= 0.1 * lw, `Times Sq north: line ${id}, piece ${e} at ${k.f}, pitch ${pitch}: expected ${want} m, got ${got} m`);
        checked++;
      }
    }
  });
  let moves = 0;
  for (const l of lines) {
    const lw = FIT_UNITS / BAND_SHARE, tolerance = 0.1 * lw;
    // (per knot along the chain: its metres and shift, and its pack where clear of eases)
    const o = r.out.get(l.id)!, ks = r.strokes.get(l.id)!.flatMap((s, at) => knotsOf(o, at).map((k) => {
      const mix = trafficKnot(o, k.t);
      return { ...k, e: s.e, rib: k.rec >= 0 && mix.length === 1 ? mix[0].rib : -1 };
    }));
    let eases = false, steps = 0;
    for (let i = ks.findIndex((k) => k.rib >= 0) + 1; i > 0 && i < ks.length; ) {
      if (ks[i].rib >= 0) { i++; continue; }
      let j = i;
      while (j < ks.length && ks[j].rib < 0) j++;
      const A = ks[i - 1], B = ks[j];
      eases = true;
      if (B) {
        steps++;
        const drawn = (k: { m: number; v: number }) => k.m + k.v * lw, a = drawn(A), b = drawn(B);
        for (let q = i; q < j; q++) {
          assert(drawn(ks[q]) >= Math.min(a, b) - tolerance && drawn(ks[q]) <= Math.max(a, b) + tolerance, `Times Sq north: line ${l.id} at a line width of ${lw} m stays between ${a.toFixed(2)} and ${b.toFixed(2)} m off its track as it eases (${drawn(ks[q]).toFixed(2)} at ${ks[q].f.toFixed(3)} along piece ${ks[q].e})`);
          checked++;
        }
      }
      i = j;
    }
    assert(!eases || steps > 0, `Times Sq north: line ${l.id} eases but no ease of it lies between two clear places`);
    moves += steps;
  }
  assert(moves > 0, `Times Sq north: some line eases between two clear places`);
}

// ---- 20. A splay inside one walk (T-6163): track 1 straight, line 1; track 2 8 m north, line 2, splaying to 26 m over
// 300-450 m (beside all the way). At the pitch the packs are judged at, the two are one pack while they would overlap and
// each on its own track after, so each line is drawn where the pack puts it at every place, within a metre (the samples
// are 25 m apart), and moves to its own track over no more than two samples: the pack moves with the tracks, with no ease
// of a line's own.
{
  const d = (x: number) => (x <= 300 ? 8 : x >= 450 ? 26 : 8 + (x - 300) * 0.12);
  const n = net([[1, 1, 2, [[0, 0], [900, 0]]], [2, 3, 4, [[0, 8], [300, 8], [450, 26], [900, 26]]]]);
  const lines: BandLine[] = [1, 2].map((id) => ({ id, ok: true, path: [fwd(id)] }));
  const r = run(n, lines), P = FIT_UNITS, lw = P / BAND_SHARE;
  assert(r.read.pack, `splay in one walk: the pack is on here (a dev build)`);
  checkAll(r, "splay in one walk");
  checkPair(r, (x) => x < 275 || x > 475 ? d(x) : undefined);
  for (const l of lines) {
    const ks = knotsOf(r.out.get(l.id)!, 0), L = r.n.len.get(l.id)!, s = l.id === 1 ? -1 : 1;
    let moving: number[] = [];
    for (const k of ks) {
      const { p, u } = pointOn(r.n, l.id, k.f), x = p[0], want = (s * Math.max(0, P - d(x))) / 2, got = (k.m + k.v * lw) * u[0];
      assert(Math.abs(got - want) < 1, `splay in one walk: line ${l.id} at ${x.toFixed(1)} m is drawn ${got.toFixed(2)} m north of its track, where the pack puts it ${want.toFixed(2)} m`);
      if (Math.abs(k.v - ks[0].v) > TOL && Math.abs(k.v - ks[ks.length - 1].v) > TOL) moving.push(k.f * L);
      checked++;
    }
    moving = moving.length ? [Math.min(...moving), Math.max(...moving)] : [0, 0];
    assert(moving[1] - moving[0] <= 50, `splay in one walk: line ${l.id} moves to its own track over ${(moving[1] - moving[0]).toFixed(1)} m (${moving.map((m) => m.toFixed(1)).join(" to ")})`);
    checked++;
  }

  // Line 3 ends at 300 m. The other two split while line 1 is still easing
  // away from it. Equal-width Traffic slots must give the same shift as Line.
  const trunk = [...lines, { id: 3, ok: true, path: [fwd(1)] }];
  const strokes = new Map(trunk.map((l) => [l.id, strokesOf(l)]));
  strokes.get(3)![0].w1 = 1 / 3;
  const overlap = run(n, trunk, strokes), o = overlap.out.get(1)!;
  checkAll(overlap, "pack move in departure");
  let shared = 0;
  for (const k of knotsOf(o, 0)) {
    const mix = trafficKnot(o, k.t);
    if (mix.length !== 3) continue;
    const want = mix.reduce((v, x) => v + x.w * x.s * slotShift(membersOf(overlap.st, x.rib).length, x.slot), 0);
    assert(Math.abs(k.v - want) < TOL, `overlapping eases at ${k.f}: expected slot ${want}, got ${k.v}`);
    shared++;
    checked++;
  }
  assert(shared > 0, "pack move and departure must overlap");
}

// ---- 21. Secaucus. Symmetric doubles, two lines each. Compare in the walk's
// transverse frame so the slope of the track cannot shorten the measured width.
{
  const ys = [-1, 1], points = [[0, 15], [300, 15], [600, 45], [900, 15], [1200, 15]];
  const n = net(ys.map((s, i) => [i + 1, i * 2 + 1, i * 2 + 2, points.map(([x, d]) => [x, d * s / 2])]));
  const lines = [1, 2, 3, 4].map((id) => ({ id, ok: true, path: [fwd(id <= 2 ? 1 : 2)] }));
  const r = run(n, lines), count = r.read.samples.get(1)!.n;
  for (const pitch of [8.8, 21.4, 36]) {
    const offsets = (live: boolean) => lines.map(({ id }) =>
      knotsOf(r.out.get(id)!, 0, live ? pitch : undefined).map((k) => ({ ...k, v: k.m + k.v * pitch / BAND_SHARE })));
    const live = offsets(true), fixed = offsets(false);
    let narrowed = false;
    for (let i = 0; i < count; i++) {
      const f = (i + 0.5) / count, place = r.read.place(1, i);
      assert(place.edges.length === 2, `Secaucus lost a track at ${f}`);
      const gap = Math.max(...Array.from(place.off)) - Math.min(...Array.from(place.off));
      const span = (rows: typeof live) => {
        const y = rows.map((ks, j) => shiftAt(ks, f) + (j < 2 ? 0 : gap));
        return Math.max(...y) - Math.min(...y) + pitch;
      };
      const min = Math.min(4 * pitch, gap + 2 * pitch);
      assert(span(live) >= min - 0.1, `Secaucus at ${f}, pitch ${pitch}: width below ${min}`);
      // The lesser bound alone also admits two overlapping pairs on their own tracks.
      if (gap < 2 * pitch) {
        assert(span(live) >= 4 * pitch - 0.1, `Secaucus at ${f}, pitch ${pitch}: four bands must fit`);
        narrowed ||= span(fixed) < 4 * pitch - 0.1;
      }
      checked++;
    }
    if (pitch > FIT_UNITS) assert(narrowed, `Secaucus must reproduce the fixed-fit narrowing at ${pitch}`);
  }
}

// ---- 22. A stop click on a trunk line (T-6273): trunk pieces 1, 2, 3 (W, A, B, Z), lines 1 and 2 side by side on all
// three; line 2 comes in on branch piece 4, where line 3 runs beside it. A pass that only renumbers line 1's stretches (a
// stop added before them) keeps every line's slots, and the Traffic table reads line 1's new numbers; a pass that gives
// one of line 1's strokes a new stretch (a stop added on piece 3) works out again the lines on piece 3 alone.
{
  const n = net([[4, 5, 1, [[-1500, 400], [-1000, 0]]], [1, 1, 2, [[-1000, 0], [0, 0]]], [2, 2, 3, [[0, 0], [600, 0]]], [3, 3, 4, [[600, 0], [1200, 0]]]]);
  const lines: BandLine[] = [{ id: 1, ok: true, path: [fwd(1), fwd(2), fwd(3)] }, { id: 2, ok: true, path: [fwd(4), fwd(1), fwd(2), fwd(3)] }, { id: 3, ok: true, path: [fwd(4)] }];
  const r = run(n, lines);
  checkAll(r, "stop click");
  const pass = (strokes: Map<number, SlotStroke[]>) => {
    const res = ribbonSlots(strokes, { ...r.read, changed: new Set() }, n.pts, (e) => n.len.get(e)!, r.st, true);
    const p: Run = { ...r, strokes, out: res.lines };
    return { p, table: res.table };
  };
  const renumbered = new Map([...r.strokes].map(([id, ss]) => [id, id === 1 ? ss.map((s) => ({ ...s, stretch: s.stretch + 1 })) : ss]));
  const two = pass(renumbered);
  checkAll(two.p, "stop click, renumbered");
  for (const id of [1, 2, 3]) {
    assert(two.p.out.get(id) === r.out.get(id), `stop click: line ${id} keeps its slots when line 1's stretches are only renumbered`);
    checked++;
  }
  // (the table's members, key for key as the ribbons hold them, line 1's one more)
  const { ribAt } = readSlotTable(two.table);
  r.st.ribs.forEach((R, rib) => {
    let o = ribAt[rib] + 1;
    for (let i = 0; i < R.length; i += 2 + R[i + 1]) {
      for (let j = 0; j < R[i + 1]; j++) {
        const want = R[i + 2 + j] + (R[i] === 1 ? 1 : 0), got = two.table[o + 2 + j];
        assert(got === want, `stop click: ribbon ${rib}'s line ${R[i]} reads stretch ${got} in the Traffic table, not ${want}`);
        checked++;
      }
      o += 2 + R[i + 1];
    }
  });
  const split = new Map([...renumbered].map(([id, ss]) => [id, id === 1 ? ss.map((s) => (s.e === 3 ? { ...s, stretch: s.stretch + 1, key: 100 } : s)) : ss]));
  const three = pass(split);
  checkAll(three.p, "stop click, a stop on piece 3");
  assert(three.p.out.get(3) === r.out.get(3) && three.p.out.get(2) !== r.out.get(2), `stop click: a stop on piece 3 works out line 2 again and keeps line 3`);
  checked++;
}

// A walk already held out to 37 m each side. Either pair fits under the cap,
// but the first pair in network order takes precedence over the closer pair.
{
  const ys = [37, 0, -35];
  const n = net(ys.map((y, i) => [i + 1, 2 * i + 1, 2 * i + 2, [[0, y], [900, y]]]));
  const lines = Array.from({ length: 9 }, (_, i) => ({ id: i + 1, ok: true, path: [fwd(1 + Math.floor(i / 3))] }));
  const r = run(n, lines, undefined, 40);
  checkAll(r, "span cap");
  for (const { id } of lines) {
    const want = id <= 6 ? 18.5 : -35;
    const rows = middles(r, id, () => want);
    assert(rows.length, `span cap: line ${id} has no knots`);
    for (const k of rows) {
      assert(Math.abs(k.mid - want) < TOL, `span cap: line ${id} expected centre ${want} m, got ${k.mid} m`);
      checked++;
    }
  }
}

// Parallel rails on one piece let the ground order disagree with the line order.
{
  const parallel = (ys: number[], routes: number[][], cut = 1, sway: number | number[] = 0, kind = LINE_K) => {
    const n = net([[1, 1, 2, [[0, 0], [900, 0]]]]);
    const tracks = ys.map(y => Float32Array.of(0, -y, 0, 900, -y, 0));
    if (sway) {
      const gaps = typeof sway === "number" ? [0, 0, 1, 0, 1, 1].map(t => ys[0] + t * sway) : sway;
      tracks[0] = Float32Array.from(gaps.flatMap((gap, i) => [900 * i / (gaps.length - 1), -gap, 0]));
    }
    const rails = new Map([[1, { pts: n.pts.get(1)!, rails: tracks }]]);
    const lines = routes.map((route, id) => ({ id, ok: true, path: route.map(() => fwd(1)) }));
    const strokes = new Map(lines.map(l => [l.id, strokesOf(l).map((x, i) => ({ ...x, tracks: [routes[l.id][i]], w1: l.id ? cut : 1 }))]));
    const { ribbon } = lineBands(lines, n.edges, n.pts, { state: newBandState(), rails, pack: true });
    const out = ribbonSlots(strokes, ribbon, n.pts, () => 900, newSlotState(), true, new Map(lines.map(l => [l.id, kind]))).lines;
    return (id: number, i: number, pitch?: number) => knotsOf(out.get(id)!, i, pitch).map(k =>
      ({ ...k, y: ys[routes[id][i]] + k.m + k.v * (pitch ?? FIT_UNITS) / BAND_SHARE }));
  };
  const east = parallel([0, 30], [[0, 1], [0, 1]]);
  const zig = parallel([0, 12], [[0], [1]]);
  const onsu = parallel([12, 0, -12], [[0, 2], [1]]);
  const nested = parallel([11.96, 4, -4, -12], [[0, 3], [1, 2]], 1, 0.08);
  const paired = parallel([2.96, 1, -1, -3], [[0, 3], [1, 2]], 1, 0.08);
  const gap = FIT_UNITS * 0.9;
  const parting = parallel([gap, 2, -2], [[0], [1, 2]], 1, gap / 2);
  const touching = parallel([0, 0], [[0], [1]], 1, -2 * FIT_UNITS);
  const shared = parallel([30, 0], [[1], [1], [0]], 1, -20);
  const tied = parallel([15, 0], [[1], [1], [0]], 1, -6);
  const loss = 1 - BAND_SHARE;
  const gradual = (ks: ReturnType<typeof knotsOf>) => {
    for (let i = 1; i < ks.length; i++) assert(Math.abs(ks[i].q - ks[i - 1].q) <=
      loss * (ks[i].f - ks[i - 1].f) * 900 / SMOOTH_M + TOL, "at most a tenth of the loss per 25 m");
  };
  for (const pitch of [undefined, 8, 12, 24]) {
    for (const id of [0, 1]) {
      const ks = touching(id, 0, pitch);
      assert(ks.length > 2 && Math.abs(ks[0].q - loss) < TOL && ks[ks.length - 1].q < loss,
        "touching rails recover width as they part");
      gradual(ks);
    }
    for (const id of [0, 1, 2]) {
      const ks = shared(id, 0, pitch);
      assert(ks.length && (id === 2 || ks.every(k => Math.abs(k.q - loss) < TOL)), "two lines sharing a rail stay thin");
      if (pitch && id < 2) for (let i = 1; i < ks.length; i++)
        assert(Math.abs(ks[i].n - ks[i - 1].n) <= (ks[i].f - ks[i - 1].f) * 900 / SMOOTH_M + TOL, "a pair's outer edge fades gradually as the third line joins");
      if (pitch) assert(Math.max(...ks.map(k => k.n)) > 3 - TOL && (pitch >= 20 || ks[0].n < 3), "the third line joins only nearby");
    }
  }
  for (const id of [0, 1, 2]) {
    const ks = tied(id, 0, 6);
    assert(ks.length && ks[0].n === (id === 2 ? 1 : 2) && Math.max(...ks.map(k => k.n)) > 3 - TOL, "a third line changes the count locally");
  }
  const gaps = Array.from({ length: 37 }, (_, i) => i === 17 ? 14.2 : i === 18 ? 9.8 : 19.3);
  const budki = parallel([0, 0], [[0], [1]], 1, gaps)(0, 0, 12);
  gradual(budki);
  const dip = budki.findIndex(k => k.q >= loss - TOL);
  assert(dip > 0 && budki[0].q === 0 && budki[budki.length - 1].q === 0 && budki.every((k, i) =>
    !i || (i <= dip ? k.q >= budki[i - 1].q - TOL : k.q <= budki[i - 1].q + TOL)), "Budki has one dip through the wobbling gap");
  const traffic = parting(0, 0), uniform = zig(0, 0);
  assert(traffic.length && traffic.some(k => k.q < loss - TOL) && traffic.every((k, i) =>
    Math.abs(k.q - parting(0, 0, FIT_UNITS)[i].q) < TOL), "Traffic keeps the actual fit loss");
  assert(uniform.length && uniform.every(k => k.moves === 1 && k.thinnings === 1), "one move and one thinning on a uniform gap");
  for (const z of [14, 15, 16]) {
    const pitch = pitchUnits(z), touch = 12 * BAND_SHARE / LINE_K;
    const want = loss * Math.min(1, Math.max(0, (pitch - touch) / (12 - touch)));
    assert(zig(0, 0, pitch).every(k => Math.abs(k.y + Math.max(0, pitch - 12) / 2) < TOL &&
      Math.abs(k.q - want) < TOL), "a uniform gap keeps the combined bend's position and width");
  }
  for (const kind of [LINE_K, LINE_K * TRAM_WIDTH]) {
    const rail = parallel([0, 12], [[0], [1]], 1, 0, kind);
    const start = 12 * BAND_SHARE / kind;
    for (const [pitch, share] of [[start - 0.01, 0], [(start + 12) / 2, 0.5], [12, 1]])
      assert(rail(0, 0, pitch).every(k => Math.abs(k.q - loss * share) < TOL), "only thin inside the kind's actual width");
  }
  for (const pitch of [8.8, 12, 18, 24, 36, 60]) {
    for (const id of [0, 1]) {
      const a = east(id, 0, pitch), b = east(id, 1, pitch);
      assert(a.length && b.length, "east throat profiles");
      if (pitch === 8.8) assert(a.every(k => Math.abs(Math.abs(k.y) - 4.4) < TOL) &&
        b.every(k => Math.abs(Math.abs(k.y - 30) - 4.4) < TOL), "east throat stays beside each rail");
      if (pitch >= 36) assert(a.every(k => k.n === 2 && Math.abs(k.y - b[0].y) < TOL), "east throat folds to two bands");
    }
    const north = zig(1, 0, pitch), south = zig(0, 0, pitch);
    assert(north.length && south.length && north.every(k => k.y > south[0].y), "zigzag keeps ground order");
    for (const id of [0, 1]) for (const i of [0, 1]) {
      const ks = nested(id, i, pitch);
      assert(ks.length && ks.every(k => k.rec === ks[0].rec && k.rec >= 0), "nested rails keep one ribbon and slot");
      if (pitch >= 24) assert(ks.every(k => Math.abs(k.v - slotShift(2, id)) < TOL), "nested rails fold in network order");
      const pair = paired(id, i, pitch);
      assert(pair.length && pair.every(k => Math.abs(k.v - slotShift(2, id)) < TOL), "nested pairs break rail rank ties in network order");
      checked++;
    }
    const single = parting(0, 0, pitch);
    gradual(single);
    const expected = (gap: number) => loss * Math.max(0, Math.min(1, (pitch - gap * BAND_SHARE / LINE_K) / (gap - gap * BAND_SHARE / LINE_K)));
    assert(single.length > 2 && Math.abs(single[0].q - expected(gap)) < TOL &&
      Math.abs(single[single.length - 1].q - expected(1.5 * gap)) < TOL, "a parting recovers width as the gap grows");
    const a = onsu(0, 0, pitch)[0], b = onsu(1, 0, pitch)[0], c = onsu(0, 1, pitch)[0];
    if (pitch === 8.8) assert(a.y > b.y && b.y > c.y, "Onsu has three places");
    if (pitch >= 24) assert(a.n === 2 && Math.abs(a.y - c.y) < TOL && Math.abs(Math.abs(a.y - b.y) - pitch) < TOL, "Onsu folds into two");
    for (const i of [0, 1]) assert(Math.abs(onsu(0, i, pitch + 0.001)[0].y - onsu(0, i, pitch - 0.001)[0].y) < 0.005, "Onsu stays continuous");
    checked++;
  }
  const ks = parallel([0], [[0], [0]], 0.5)(0, 0, 12);
  assert(ks.length && Math.abs(ks[0].y - ks[ks.length - 1].y) > 5.9, "neighbour ends mid-track");
  for (let i = 1; i < ks.length; i++) {
    assert(Math.abs(ks[i].y - ks[i - 1].y) <= 1.5 * 6 / 30 * 900 * (ks[i].f - ks[i - 1].f) + TOL, "neighbour departure eases");
    checked++;
  }
}

// Guro, piece 167. Each line runs out and back around an island.
{
  const n = net([[167, 1, 2, [[0, 0], [900, 0]]]]);
  const offsets = [2, -12, -2, -16, -30, -44];
  const lines = [-5, -9, -37].map((mean, id) => ({ id, ok: true, path: [fwd(167), rev(167)], tracks: [mean, mean] }));
  const strokes = new Map(lines.map((l) => [l.id, strokesOf(l).map((x, i) => ({ ...x, tracks: [2 * l.id + i] }))]));
  const state = newBandState(), slots = newSlotState();
  const pass = (ys: number[], pack = true) => {
    const rails = new Map([[167, { pts: n.pts.get(167)!, rails: ys.map((y) => Float32Array.of(0, -y, 0, 900, -y, 0)) }]]);
    const { ribbon } = lineBands(lines, n.edges, n.pts, { state, rails, pack });
    return ribbonSlots(strokes, ribbon, n.pts, () => 900, slots, true).lines;
  };
  const out = pass(offsets);
  for (const l of lines) for (const i of [0, 1]) {
    const ks = knotsOf(out.get(l.id)!, i, 3);
    assert(ks.length && ks.every((k) => Math.abs(k.m) < TOL && Math.abs(k.v) < TOL), "Guro on own rail");
    checked++;
  }
  const moved = pass([...offsets.slice(0, 5), -48]);
  assert(moved.get(2) !== out.get(2) && Math.abs(knotsOf(moved.get(2)!, 0, 3)[0].m) < TOL, "platform move with unchanged centre line");
  checked++;
}

// Guro's northeast approach carries the same two rails as piece 167 on separate pieces.
{
  const n = net([[379, 1, 2, [[0, 0], [900, 0]]], [383, 3, 4, [[0, 0], [900, 0]]]]);
  const rails = new Map(n.edges.map(({ id }, i) => {
    const y = [30, 44][i];
    return [id, { pts: n.pts.get(id)!, rails: [Float32Array.of(0, y, 0, 900, y, 0)] }];
  }));
  const l = { id: 2, ok: true, path: [fwd(379)], back: [rev(383)] };
  const state = newBandState();
  const { ribbon } = lineBands([l], n.edges, n.pts, { state, rails, pack: true });
  const rows = strokesOf(l).map((s) => ({ ...s, tracks: [0] }));
  const out = ribbonSlots(new Map([[2, rows]]), ribbon, n.pts, () => 900, newSlotState(), true).lines.get(2)!;
  for (const i of [0, 1]) {
    const ks = knotsOf(out, i);
    assert(ks.length && ks.every((k) => Math.abs(k.m + 7) < TOL), "both directions share the -37 m middle across pieces");
    const p = out.prof[i]!, [first, count] = bandKnots(p, 0);
    for (const pitch of [8.8, 14, 21, 28, 36]) for (let j = 0; j < count; j++) {
      const b = knotBand(p, first + j * KNOT, pitch);
      assert(b.widthLoss === 0 && b.n === 1, "a lone fold keeps full width");
      const shift = b.metres + b.slot * pitch / BAND_SHARE;
      assert(Math.abs(shift + Math.min(7, Math.max(0, (pitch - 14) / 2))) < TOL, "Guro slides to its middle");
    }
    checked++;
  }
  const fresh = new Map(rails);
  const next = lineBands([l], n.edges, n.pts, { state, rails: fresh, pack: true }).ribbon;
  assert(next.changed?.size === 0 && next.rails === fresh, "a kept order reads the current rail map");
  checked++;
}

// Even a lone line hands its whole pull to its place where the approaches meet the pair.
{
  const n = net([[1, 0, 1, [[0, 0], [400, 0]]], [2, 1, 2, [[400, 0], [900, 0]]]]);
  const rails = new Map(n.edges.map(({ id }) => {
    const pts = n.pts.get(id)!;
    return [id, { pts, rails: [8, 4].map((m) => Float32Array.of(pts[0], -m, 0, pts[3], -m, 0)) }];
  }));
  const l = { id: 1, ok: true, path: [fwd(1), fwd(2)] };
  const [a, b] = strokesOf(l);
  const read = (rows: SlotStroke[], pack: boolean) => {
    const { ribbon } = lineBands([l], n.edges, n.pts, { state: newBandState(), rails, pack });
    return ribbonSlots(new Map([[1, rows]]), ribbon, n.pts, (e) => n.len.get(e)!, newSlotState(), true).lines.get(1)!;
  };
  const first = { ...a, tracks: [0] };
  const approach = (track: number) => ({
    ...a, tracks: [track], drawn: rails.get(1)!.rails[track], mid: new Float32Array(2).fill(track ? 2 : -2),
  });
  for (const rows of [[approach(0)], [approach(0), approach(1)]]) {
    const slots = read(rows, true);
    rows.forEach((row, i) => {
      const knots = knotsOf(slots, i);
      assert(knots.length && knots.every((k) => k.n === 1 && Math.abs(k.m - row.mid[0]) < TOL),
        `one line on ${rows.length} of two rails folds to the double's middle`);
      checked++;
    });
  }
  for (const rows of [[first, { ...a, tracks: [1] }], [approach(0)], [approach(0), approach(1)]]) {
    const pair = read([...rows, { ...b, tracks: [0, 1] }], true);
    rows.forEach((row, i) => {
      const ks = knotsOf(pair, i);
      const pull = row.tracks[0] ? 2 : -2;
      assert(ks.length && Math.abs(ks[ks.length - 1].m - pull) < TOL, "approach reaches the pair's middle at the joint");
      checked++;
    });
    assert(Math.abs(knotsOf(pair, rows.length)[0]?.m ?? 0) < TOL, "pair stays at its middle");
    checked++;
  }
  assert(!read([first], true).prof[0], "lone stroke stays on its rail");
  // On line 29 the rail coincides with the centre line, so dropping its zero shift restores a 2 m pull.
  const centred = knotsOf(read([{ ...approach(0), drawn: n.pts.get(1)! }], false), 0);
  assert(centred.length && centred.every((k) => k.n === 1 && Math.abs(k.m) < TOL), "a zero-shift fold keeps the member count");
  checked++;
  const fixed = knotsOf(read([{ ...first, drawn: rails.get(1)!.rails[0] }], false), 0);
  assert(fixed.length && fixed.every((k) => Math.abs(k.m + 8) < TOL), "packing off keeps a lone stroke centred");
  const cross = { ...first, w0: 0.25, w1: 0.75, rev: true, drawn: Float32Array.of(100, -8, 0, 200, -8, 0, 300, -4, 0) };
  const folded = knotsOf(read([cross], false), 0);
  assert(folded.length === 3 && folded.every((k, i) => Math.abs(k.m - [4, 8, 8][i]) < TOL), "fixed groups follow the crossover window in reverse");
  checked += 3;
}

// T-7021: toggling a host+crossover pair (drawnOff) on one line repacks neighbouring lines on the host piece even when read.changed is empty.
{
  const n = net([[1, 0, 1, [[0, 0], [900, 0]]]]);
  const rails = new Map([[1, { pts: n.pts.get(1)!, rails: [Float32Array.of(0, -2, 0, 900, -2, 0), Float32Array.of(0, 2, 0, 900, 2, 0)] }]]);
  const l1: BandLine = { id: 1, ok: true, path: [fwd(1)] }, l2: BandLine = { id: 2, ok: true, path: [fwd(1)] };
  const state = newBandState(), slots = newSlotState();
  const s1Base: SlotStroke = { ...strokesOf(l1)[0], tracks: [0] };
  const s1Pair: SlotStroke = { ...s1Base, drawnOff: true, drawn: Float32Array.of(0, 0, 0, 900, 0, 0) };
  const s2: SlotStroke = { ...strokesOf(l2)[0], tracks: [1] };
  const step = (s1: SlotStroke) => {
    const { ribbon } = lineBands([l1, l2], n.edges, n.pts, { state, rails, pack: true });
    return { ribbon, lines: ribbonSlots(new Map([[1, [s1]], [2, [s2]]]), ribbon, n.pts, () => 900, slots, true).lines };
  };
  const base = step(s1Base);
  const baseM2 = knotsOf(base.lines.get(2)!, 0)[0].m;
  const paired = step(s1Pair);
  assert(paired.ribbon.changed?.size === 0, "adding drawnOff keeps ribbon.changed empty");
  const pairedM2 = knotsOf(paired.lines.get(2)!, 0)[0].m;
  assert(paired.lines.get(2) !== base.lines.get(2) && Math.abs(pairedM2 - baseM2) > 0.5, `neighbour line 2 repacks on drawnOff add (${baseM2} -> ${pairedM2})`);
  const dropped = step(s1Base);
  assert(dropped.ribbon.changed?.size === 0, "dropping drawnOff keeps ribbon.changed empty");
  const droppedM2 = knotsOf(dropped.lines.get(2)!, 0)[0].m;
  assert(dropped.lines.get(2) !== paired.lines.get(2) && Math.abs(droppedM2 - baseM2) < TOL, `neighbour line 2 repacks on drawnOff drop (${pairedM2} -> ${droppedM2} vs ${baseM2})`);
  checked += 4;
  const drawn = rails.get(1)!.rails[0];
  const withPull = (m: number) => step({ ...s1Base, drawn, mid: Float32Array.of(m, m) });
  const straight = withPull(0), pulled = withPull(-2);
  const pulledM2 = knotsOf(pulled.lines.get(2)!, 0)[0].m;
  assert(pulled.ribbon.changed?.size === 0 && pulled.lines.get(2) !== straight.lines.get(2) && Math.abs(pulledM2 - baseM2) > 0.5,
    "changing only the middle pull repacks the neighbouring line");
  checked++;
}

// T-7090: a 2-track pair meets a drawnOff station-split pair at their shared drawn origin, so the slot eases across the joint.
{
  const n = net([[1, 0, 1, [[0, 0], [400, 0]]], [2, 1, 2, [[400, 0], [900, 0]]]]);
  const rails = new Map(n.edges.map(({ id }) => {
    const pts = n.pts.get(id)!;
    return [id, { pts, rails: [-5, 5].map((y) => Float32Array.of(pts[0], y, 0, pts[3], y, 0)) }];
  }));
  const l1: BandLine = { id: 1, ok: true, path: [fwd(1), fwd(2)] }, l2: BandLine = { id: 2, ok: true, path: [fwd(2)] };
  const { ribbon } = lineBands([l1, l2], n.edges, n.pts, { state: newBandState(), rails, pack: true });
  const [s1a, s1b] = strokesOf(l1);
  const rows1: SlotStroke[] = [
    { ...s1a, tracks: [0, 1] },
    { ...s1b, tracks: [0], drawnOff: true, drawn: Float32Array.of(400, 0, 0, 900, 0, 0) },
  ];
  const rows2: SlotStroke[] = [{ ...strokesOf(l2)[0], tracks: [0, 1] }];
  const out = ribbonSlots(new Map([[1, rows1], [2, rows2]]), ribbon, n.pts, (e) => n.len.get(e)!, newSlotState(), true).lines.get(1)!;
  const a = knotsOf(out, 0), b = knotsOf(out, 1);
  assert(a.length > 0 && b.length > 0, "both strokes at the split joint have eased slots");
  const endA = a[a.length - 1], startB = b[0];
  assert(Math.abs(endA.v - startB.v) < TOL, `slot meets across 2-track to drawnOff joint (${endA.v} vs ${startB.v})`);
  assert(Math.abs(endA.v) > 0.1, `slot eases into the 2-line ribbon at the joint (${endA.v})`);
  assert(Math.abs(endA.m - startB.m) < TOL, `metres meet across 2-track to drawnOff joint (${endA.m} vs ${startB.m})`);
  checked += 4;
}

// T-7090: a cross-piece drawnOff pair offering its constituent row ends joins two single-track strokes meeting it at a split node.
{
  const n = net([[1, 0, 1, [[0, 0], [400, 0]]], [2, 1, 2, [[400, 0], [900, 0]]]]);
  const rails = new Map(n.edges.map(({ id }) => {
    const pts = n.pts.get(id)!;
    return [id, { pts, rails: [-5, 5].map((y) => Float32Array.of(pts[0], y, 0, pts[3], y, 0)) }];
  }));
  const l1: BandLine = { id: 1, ok: true, path: [fwd(1), fwd(2)] }, l2: BandLine = { id: 2, ok: true, path: [fwd(1), fwd(2)] };
  const { ribbon } = lineBands([l1, l2], n.edges, n.pts, { state: newBandState(), rails, pack: true });
  const [s1a, s1b] = strokesOf(l1);
  const rows1: SlotStroke[] = [
    { ...s1a, tracks: [0], drawn: Float32Array.of(0, -5, 0, 400, -5, 0) },
    { ...s1a, rev: true, tracks: [1], drawn: Float32Array.of(0, 5, 0, 400, 5, 0) },
    { ...s1b, tracks: [0], drawnOff: true, drawn: Float32Array.of(400, 0, 0, 900, 0, 0), rowEnds: [[[400, 5]], [[900, 0]]] },
  ];
  const rows2: SlotStroke[] = strokesOf(l2).map((s) => ({ ...s, tracks: [0, 1] }));
  const out = ribbonSlots(new Map([[1, rows1], [2, rows2]]), ribbon, n.pts, (e) => n.len.get(e)!, newSlotState(), true).lines.get(1)!;
  const r0 = knotsOf(out, 0), r1 = knotsOf(out, 1), pair = knotsOf(out, 2);
  assert(r0.length > 0 && r1.length > 0 && pair.length > 0, "all three strokes at the cross-piece split joint have slots");
  const end0 = r0[r0.length - 1], end1 = r1[0], startP = pair[0];
  // Piece 1's single-track strokes sit at y=-5 (+5 left of east) and y=+5 (-5 left of east) while the pair starts at y=0.
  assert(Math.abs(end0.v - startP.v) < TOL && Math.abs(-end1.v - startP.v) < TOL, `slots meet at the cross-piece split pin (${end0.v}, ${-end1.v} vs ${startP.v})`);
  assert(Math.abs((end0.m + 5) - startP.m) < TOL && Math.abs((-end1.m - 5) - startP.m) < TOL, `metres meet at the cross-piece split pin (${end0.m + 5}, ${-end1.m - 5} vs ${startP.m})`);
  checked += 3;
}

// T-7295: a crossover pair on piece 2 (node end) carrying rowEnds from a folded row on piece 1 joins a single-track stroke starting partway along piece 1.
{
  const n = net([[1, 0, 1, [[0, 0], [400, 0]]], [2, 0, 2, [[0, 0], [5, 0.01]]]]);
  const rails = new Map(n.edges.map(({ id }) => {
    const pts = n.pts.get(id)!;
    return [id, { pts, rails: [-5, 5].map((y) => Float32Array.of(pts[0], pts[1] + y, 0, pts[3], pts[4] + y, 0)) }];
  }));
  const l1: BandLine = { id: 1, ok: true, path: [fwd(2), fwd(1)] }, l2: BandLine = { id: 2, ok: true, path: [fwd(2)] };
  const { ribbon } = lineBands([l1, l2], n.edges, n.pts, { state: newBandState(), rails, pack: true });
  const rows1: SlotStroke[] = [
    { e: 2, w0: 0, w1: 1, rev: false, stretch: 0, key: 0, tracks: [0, 1], rowEnds: [[[0, -5]], [[5, -5]]] },
    { e: 1, w0: 5 / 400, w1: 1, rev: false, stretch: 0, key: 0, tracks: [0] },
  ];
  const rows2: SlotStroke[] = [{ ...strokesOf(l2)[0], tracks: [0, 1] }];
  const out = ribbonSlots(new Map([[1, rows1], [2, rows2]]), ribbon, n.pts, (e) => n.len.get(e)!, newSlotState(), true).lines.get(1)!;
  const pair = knotsOf(out, 0), single = knotsOf(out, 1);
  assert(pair.length > 0 && single.length > 0, "both crossover pair and interior single-track stroke have slots");
  const endP = pair[pair.length - 1], startS = single[0];
  assert(Math.abs(endP.v - startS.v) < TOL && Math.abs(endP.v) > 0.1, `slots meet across node-to-interior rowEnds joint (${endP.v} vs ${startS.v})`);
  // Piece 2's pair origin ends at y=-0.01 while piece 1's track 0 starts at y=-5 (+4.99 m left of east).
  assert(Math.abs((startS.m + 4.99) - endP.m) < TOL, `metres meet across node-to-interior rowEnds joint (${startS.m + 4.99} vs ${endP.m})`);
  checked += 3;
}

// At a three-way joint the closest shared rail starts 100 m up one arm.
{
  const n = net([[1, 1, 2, [[0, 0], [500, 0]]], [2, 1, 3, [[0, 0], [-500, 0]]], [3, 1, 4, [[0, 0], [0, 500]]]]);
  for (const direction of [fwd, rev]) {
    const lines = [{ id: 1, ok: true, path: [1, 2, 3].map(direction) }, { id: 2, ok: true, path: [fwd(1)] }];
    const strokes = new Map(lines.map(l => [l.id, strokesOf(l)]));
    strokes.get(2)![0].w0 = 0.2;
    const out = run(n, lines, strokes).out.get(1)!;
    for (const pitch of [3, 10, 20, 40]) for (const arm of [0, 1, 2]) {
      const ks = knotsOf(out, arm, pitch);
      assert(ks.length >= 2, "each arm carries the nearby overlap");
      for (const k of ks) {
        const d = 500 * (direction === fwd ? k.f : 1 - k.f);
        const away = arm ? 100 + d : Math.max(0, 100 - d);
        assert(Math.abs(k.q - (1 - BAND_SHARE) * Math.max(0, 1 - away / SMOOTH_M)) < TOL, "the same linear fade reaches every arm in either direction");
      }
      checked++;
    }
  }
}

console.error = was;
assert(!reference.size, `missing zoom-15 stroke ${reference.keys().next().value}`);
assert(!errors.length, `the kept passes differ from whole ones: ${errors.join(" | ")}`);
assert(clearChecked > 0, `clear-of-eases check ran 0 times`);
console.log(`ribbonSlots: ${checked} checks passed (${clearChecked} clear-of-eases)`);
