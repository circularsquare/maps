// Line slots from drawn strokes (T-6077, notes/draw-redesign-design.md L3). At every place along a track the slots side
// by side are the lines whose strokes are drawn there, one slot per line, in the network's order (the bands' ribbon at
// that place, `RibbonRead`). A line's strokes joined end to end make chains, along which its place eases from one
// ribbon's slot to the next over T-2058's S-curve, on the narrower side, cut short only where the track turns or where it
// would cross the next ease; where
// three or more of a line's stroke ends meet (an anchor), each starts from its slot in the widest ribbon there. Every
// reader takes a line's place from its stroke's knots (`LineSlots.prof`), the Traffic view from their ribbons too.

import { BAND_RAMP_M, BAND_SHARE, KNOT, RECIPE, SMOOTH_KNOTS, SMOOTH_M, SMOOTH_MAX_M, SMOOTH_PER_LINE_M, readSlotTable, sectionKnots, slotShift, type BandEdge, type BandProfile } from "./bandConstants";
import type { EdgeSamples } from "./corridors";

/** stroke ends of one line this close along one piece (m) are one joint (the sim places them exactly) */
const JOINT_M = 0.5;
/** an ease ends where the track has turned this far from its heading at the change, taken over HEAD_M (T-2058's
 * visible kink) */
const TURN = (15 * Math.PI) / 180;
const HEAD_M = 20;
/** a ribbon's middle wandering less than this (m) along one slot is one value */
const MID_TOL = 1;
/** a loop is unrolled as if at least this long (m), against a laps count without bound; its seam is exact either way */
const LOOP_MIN_M = 25;
/** a place's ribbons cached per call by edge and sample */
const SAMPLE_KEY = 65536;

/** One of a line's drawn strokes: its piece, the window of it it covers (shares from a), whether it runs b to a, and its
 * stretch (`Strokes.stretch`) */
export interface SlotStroke { e: number; w0: number; w1: number; rev: boolean; stretch: number }

/** The bands' ribbon at each place (lineBands.ts `bands`): the tracks side by side and their lines in the network's order */
export interface RibbonRead {
  samples: ReadonlyMap<number, EdgeSamples>;
  pair: ReadonlyMap<number, ReadonlyMap<number, readonly number[]>>;
  /** sample i of edge e: its shape, `(shape << 1) | 1` where e's a to b runs against the shape's left to right; -1 where
   * no line's run is on e */
  at(e: number, i: number): number;
  /** a shape's lines left to right, and the track each is on */
  ids(sh: number): ArrayLike<number>;
  edges(sh: number): ArrayLike<number>;
  /** the edges whose ribbons may differ from the last call's; null: any may */
  changed: ReadonlySet<number> | null;
}

export interface LineSlots {
  /** per stroke: its knots, a band profile of one entry (places along its piece in its travel, 0-1), null where it is
   * alone all along */
  prof: (BandProfile | null)[];
  /** per stroke: its first knot in the line's Traffic section (`Strokes.knot` counts from it), -1 for none */
  base: Int32Array;
  /** its Traffic section (`SlotTable`) */
  traffic: Float32Array;
}

interface Kept { strokes: readonly SlotStroke[]; out: LineSlots }
/** What `ribbonSlots` keeps between calls, one per network cache, like `BandState` */
export interface SlotState {
  lines: Map<number, Kept>;
  /** per edge, per line: its strokes' windows there, (w0, w1, stretch) triples */
  cov: Map<number, Map<number, number[]>>;
  /** the Traffic ribbons by what they are, and each one's member numbers (`SlotTable`) */
  ribId: Map<string, number>;
  ribs: number[][];
  /** how many of them the lines read, at the last table */
  live: number;
  table: Float32Array;
}
export const newSlotState = (): SlotState => ({ lines: new Map(), cov: new Map(), ribId: new Map(), ribs: [], live: 0, table: new Float32Array(2) });

/** a ribbon at a place as the lines there read it: its members left to right of its shape, flip as `RibbonRead.at` */
interface Place { mem: number[]; flip: boolean; mid: number; rib: number }
/** a line's value at a place, left of the frame it is read in: shift (line widths), metres to the ribbon's middle,
 * `1 - width share`, and its ribbon, slot and sign (+1: the ribbon's left to right is the frame's) */
interface Val { K: number; v: number; m: number; q: number; rib: number; slot: number; s: number }

const sameStrokes = (a: readonly SlotStroke[], b: readonly SlotStroke[]) =>
  a === b || (a.length === b.length && a.every((x, k) => x.e === b[k].e && x.w0 === b[k].w0 && x.w1 === b[k].w1 && x.rev === b[k].rev && x.stretch === b[k].stretch));

/**
 * Every line's slots (`lines`: per line id, its drawn strokes in the order they are drawn). `lenOf`: a piece's length,
 * m. With `check` (`?patch=check`) every line is also worked out from scratch and compared.
 */
export function ribbonSlots(lines: ReadonlyMap<number, readonly SlotStroke[]>, read: RibbonRead, pts: ReadonlyMap<number, Float32Array>, ends: ReadonlyMap<number, BandEdge>, lenOf: (e: number) => number, st: SlotState, check = false): { lines: Map<number, LineSlots>; table: Float32Array } {
  // (the ribbons no line uses any more pile up: past twice those in use they are numbered again from scratch)
  const bloated = st.ribs.length > 2 * st.live + 4096;
  if (bloated) (st.ribId = new Map()), (st.ribs = []);
  const whole = read.changed === null || bloated;
  const moved = new Set<number>();
  for (const [id, s] of lines) { const k = st.lines.get(id); if (!k || !sameStrokes(k.strokes, s)) moved.add(id); }
  for (const id of st.lines.keys()) if (!lines.has(id)) moved.add(id);
  // the windows each line's strokes cover, by edge; what moved is what changed of them
  const dirty = new Set<number>(read.changed ?? []);
  const cover = (id: number, s: readonly SlotStroke[], add: boolean) => {
    for (const x of s) {
      if (x.e < 0) continue;
      dirty.add(x.e);
      if (add) { coverOne(st, id, x); continue; }
      const m = st.cov.get(x.e);
      if (m) { m.delete(id); if (!m.size) st.cov.delete(x.e); }
    }
  };
  for (const id of moved) { const k = st.lines.get(id); if (k) cover(id, k.strokes, false); }
  for (const id of moved) { const s = lines.get(id); if (s) cover(id, s, true); }
  // a place's ribbon reads every track linked to it there, track to track, however many tracks away: the lines on those
  // are worked out again too. (Walked place by place on the samples; `read.at` is not asked, since asking it keeps
  // ribbons in the bands' memo.)
  const redo = new Set<number>(moved);
  if (!whole) {
    const near = new Set(dirty), seen = new Set<number>(), queue: number[] = [];
    for (const e of dirty) for (let i = 0; i < (read.samples.get(e)?.n ?? 0); i++) {
      queue.length = 0;
      queue.push(e, i);
      seen.add(e * SAMPLE_KEY + i);
      for (let q = 0; q < queue.length; q += 2) {
        const S = read.samples.get(queue[q])!, k = queue[q + 1];
        for (let j = S.first[k]; j < S.first[k + 1]; j++) {
          const g = S.edge[j], key = g * SAMPLE_KEY + S.at[j];
          near.add(g);
          if (!seen.has(key) && read.samples.has(g)) seen.add(key), queue.push(g, S.at[j]);
        }
      }
    }
    for (const e of near) for (const id of st.cov.get(e)?.keys() ?? []) redo.add(id);
  }
  const ctx = context(read, pts, ends, lenOf, st);
  const out = new Map<number, LineSlots>();
  let any = moved.size > 0;
  for (const [id, s] of lines) {
    const k = st.lines.get(id);
    if (!whole && k && !redo.has(id)) { out.set(id, k.out); continue; }
    const o = lineSlots(id, s, ctx);
    if (!k || !sameSlots(k.out, o)) any = true;
    const keep = k && sameSlots(k.out, o) ? k.out : o;
    st.lines.set(id, { strokes: s, out: keep });
    out.set(id, keep);
  }
  for (const id of moved) if (!lines.has(id)) st.lines.delete(id);
  if (any || whole) st.table = tableOf(out, st);
  if (check) {
    const fresh = newSlotState(), ctx2 = context(read, pts, ends, lenOf, fresh), bad: number[] = [];
    for (const id of lines.keys()) for (const x of lines.get(id)!) coverOne(fresh, id, x);
    for (const [id, s] of lines) if (lineText(out.get(id)!, st.ribs) !== lineText(lineSlots(id, s, ctx2), fresh.ribs)) bad.push(id);
    if (bad.length) console.error(`T-6077 check: line slots kept for an edit differ from a whole pass: lines ${bad.slice(0, 8).join(", ")}`);
  }
  return { lines: out, table: st.table };
}

/** stroke x of line `id` into `st.cov`; a stroke that draws nothing (e -1) covers no place */
function coverOne(st: SlotState, id: number, x: SlotStroke) {
  if (x.e < 0) return;
  let m = st.cov.get(x.e);
  if (!m) st.cov.set(x.e, (m = new Map()));
  let w = m.get(id);
  if (!w) m.set(id, (w = []));
  w.push(x.w0, x.w1, x.stretch);
}

const sameF32 = (a: Float32Array | null, b: Float32Array | null) => a === b || (!!a && !!b && a.length === b.length && a.every((x, i) => Object.is(x, b[i])));
const sameSlots = (a: LineSlots, b: LineSlots) =>
  a.prof.length === b.prof.length && a.prof.every((p, k) => sameF32(p, b.prof[k])) && sameF32(a.traffic, b.traffic) && a.base.every((x, k) => x === b.base[k]);

/** a line's slots as text, its ribbons as what they are (`?patch=check`) */
function lineText(o: LineSlots, ribs: number[][]): string {
  const t = o.traffic, recs: string[] = [];
  for (let r = 0; r < t[0]; r++) recs.push(`${ribs[t[1 + r * RECIPE]]?.join(",")}/${t[2 + r * RECIPE]}/${t[3 + r * RECIPE]}`);
  return `${o.prof.map((p) => (p ? Array.from(p).join(",") : "-")).join(";")}|${recs.join(";")}|${Array.from(t.subarray(1 + t[0] * RECIPE)).join(",")}`;
}

/** The table posted for the Traffic view (`SlotTable`), lines in the order given */
function tableOf(out: ReadonlyMap<number, LineSlots>, st: SlotState): Float32Array {
  let n = 1;
  for (const r of st.ribs) n += 1 + r.length;
  n++;
  for (const o of out.values()) n += 2 + o.traffic.length;
  const t = new Float32Array(n);
  let at = 0;
  t[at++] = st.ribs.length;
  for (const r of st.ribs) {
    let K = 0;
    for (let i = 0; i < r.length; i += 2 + r[i + 1]) K++;
    t[at++] = K;
    t.set(r, at);
    at += r.length;
  }
  t[at++] = out.size;
  const live = new Set<number>();
  for (const [id, o] of out) {
    t[at++] = id;
    t[at++] = o.traffic.length;
    t.set(o.traffic, at);
    at += o.traffic.length;
    for (let r = 0; r < o.traffic[0]; r++) live.add(o.traffic[1 + r * RECIPE]);
  }
  st.live = live.size;
  return t;
}

/** T-6077 (`?patch=check`): two Traffic tables alike but for how they number their ribbons */
export function sameSlotTable(a: Float32Array, b: Float32Array): boolean {
  const text = (t: Float32Array) => {
    const { ribAt, lines } = readSlotTable(t), out = new Map<number, string>();
    const rib = (r: number) => { let o = ribAt[r]; const K = t[o++], v: number[] = []; for (let m = 0; m < K; m++) { v.push(t[o], ...t.subarray(o + 2, o + 2 + t[o + 1])); o += 2 + t[o + 1]; } return v.join(","); };
    for (const [id, s] of lines) {
      const recs: string[] = [];
      for (let r = 0; r < t[s]; r++) recs.push(`${rib(t[s + 1 + r * RECIPE])}/${t[s + 2 + r * RECIPE]}/${t[s + 3 + r * RECIPE]}`);
      const ks = sectionKnots(t, s), end = ks.length ? ks[ks.length - 1] + 1 + 2 * t[ks[ks.length - 1]] : s + 2 + t[s] * RECIPE;
      out.set(id, `${recs.join(";")}|${Array.from(t.subarray(s + 1 + t[s] * RECIPE, end)).join(",")}`);
    }
    return out;
  };
  const x = text(a), y = text(b);
  return x.size === y.size && [...x].every(([id, s]) => y.get(id) === s);
}

type Ctx = ReturnType<typeof context>;
function context(read: RibbonRead, pts: ReadonlyMap<number, Float32Array>, ends: ReadonlyMap<number, BandEdge>, lenOf: (e: number) => number, st: SlotState) {
  const places = new Map<number, Place>();
  const ribOf = (mem: number[], ss: number[][]) => {
    const key = mem.map((id, j) => `${id}:${ss[j].join(",")}`).join("|");
    let r = st.ribId.get(key);
    if (r === undefined) {
      const v: number[] = [];
      mem.forEach((id, j) => v.push(id, ss[j].length, ...ss[j]));
      st.ribId.set(key, (r = st.ribs.length));
      st.ribs.push(v);
    }
    return r;
  };
  /** line `id`'s strokes on edge g cover share f of it (f < 0: anywhere on it), their stretches there into `ss` */
  const covers = (id: number, g: number, f: number, ss: number[]) => {
    const w = st.cov.get(g)?.get(id);
    let yes = false;
    if (w) for (let i = 0; i < w.length; i += 3) if (f < 0 || (f >= w[i] - 1e-6 && f <= w[i + 1] + 1e-6)) { yes = true; if (!ss.includes(w[i + 2])) ss.push(w[i + 2]); }
    return yes;
  };
  const trE: number[] = [], trOff: number[] = [], trF: number[] = [];
  /** the ribbon at share f of edge e, in its sample i: the lines of its shape whose strokes are drawn there */
  const placeAt = (e: number, i: number, f: number, cache: boolean): Place => {
    const key = e * SAMPLE_KEY + i;
    if (cache) { const p = places.get(key); if (p) return p; }
    const code = read.at(e, i);
    if (code < 0) return { mem: [], flip: false, mid: 0, rib: -1 };
    const sh = code >> 1, ids = read.ids(sh), eds = read.edges(sh), S = read.samples.get(e);
    trE.length = trOff.length = trF.length = 0;
    trE.push(e), trOff.push(0), trF.push(f);
    let own = true;
    for (let q = 0; q < eds.length && own; q++) own = eds[q] === e;
    if (!own) {
      if (S) for (let j = S.first[i]; j < S.first[i + 1]; j++) trE.push(S.edge[j]), trOff.push(S.off[j]), trF.push((S.at[j] + 0.5) / (read.samples.get(S.edge[j])?.n ?? 1));
      for (let q = 0; q < eds.length; q++) if (!trE.includes(eds[q])) trE.push(eds[q]), trOff.push(read.pair.get(e)?.get(eds[q])?.[0] ?? 0), trF.push(-1);
    }
    const mem: number[] = [], ss: number[][] = [];
    let lo = Infinity, hi = -Infinity;
    // (a line on two tracks of the ribbon, out on one and back on the other, is in its shape once per track: it takes one
    // slot, its first, with its stretches on all of them)
    for (let q = 0; q < ids.length; q++) {
      if (mem.includes(ids[q])) continue;
      const s: number[] = [];
      let yes = false;
      for (let t = 0; t < trE.length; t++) if (covers(ids[q], trE[t], trF[t], s)) (yes = true), (lo = Math.min(lo, trOff[t])), (hi = Math.max(hi, trOff[t]));
      if (yes) mem.push(ids[q]), ss.push(s.sort((a, b) => a - b));
    }
    const p: Place = { mem, flip: (code & 1) === 1, mid: mem.length > 1 ? (lo + hi) / 2 : 0, rib: mem.length ? ribOf(mem, ss) : -1 };
    if (cache) places.set(key, p);
    return p;
  };
  /** line `id`'s value at share f of edge e (in its sample i), left of e's a to b; alone (`stretch` its stroke's) where
   * its ribbon is it alone or it is in none */
  const valAt = (id: number, e: number, i: number, f: number, cache: boolean, stretch: number): Val => {
    const p = placeAt(e, i, f, cache), j = p.mem.indexOf(id), K = p.mem.length;
    if (j < 0 || K < 2) return { K: 1, v: 0, m: 0, q: 0, rib: j < 0 ? ribOf([id], [[stretch]]) : p.rib, slot: 0, s: 1 };
    const s = p.flip ? -1 : 1;
    return { K, v: s * slotShift(K, j), m: p.mid, q: 1 - BAND_SHARE, rib: p.rib, slot: j, s };
  };
  const cums = new Map<number, Float64Array>();
  const cumOf = (e: number) => {
    let c = cums.get(e);
    if (!c) {
      const p = pts.get(e) ?? new Float32Array(6);
      c = new Float64Array(p.length / 3);
      for (let k = 1; k < c.length; k++) c[k] = c[k - 1] + Math.hypot(p[k * 3] - p[k * 3 - 3], p[k * 3 + 1] - p[k * 3 - 2]);
      cums.set(e, c);
    }
    return c;
  };
  /** the point share f of the way along edge e's centre line from a, local units */
  const pointAt = (e: number, f: number): [number, number] => {
    const p = pts.get(e), c = cumOf(e), n = c.length;
    if (!p || n < 2) return [0, 0];
    const want = Math.max(0, Math.min(1, f)) * c[n - 1];
    let lo = 0, hi = n - 2;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (c[mid + 1] < want) lo = mid + 1; else hi = mid; }
    const sl = c[lo + 1] - c[lo], t = sl > 0 ? (want - c[lo]) / sl : 0;
    return [p[lo * 3] + (p[lo * 3 + 3] - p[lo * 3]) * t, p[lo * 3 + 1] + (p[lo * 3 + 4] - p[lo * 3 + 1]) * t];
  };
  return { read, ends, lenOf, valAt, pointAt, cumOf, cov: st.cov, ribOf };
}

interface Piece { a: number; b: number; K: number; v: number; m: number; q: number; rib: number; slot: number; s: number }
/** a stroke's places of one ribbon, a to b: from, to (shares of its piece) and the value there, left of a to b */
type Span = [number, number, Val];

/** One line's slots: its strokes' ribbons, joined into chains, eased along each. */
function lineSlots(id: number, strokes: readonly SlotStroke[], c: Ctx): LineSlots {
  const n = strokes.length, len = strokes.map((s) => c.lenOf(s.e)), live = strokes.map((s, k) => (s.w1 - s.w0) * len[k] > 1e-3);
  // ---- each stroke's ribbons, a to b: cut at its samples' bounds and wherever a line's stroke on its piece ends
  const spans: Span[][] = strokes.map((s, k) => {
    if (!live[k]) return [];
    const S = c.read.samples.get(s.e), ns = S?.n ?? 1, cuts = [s.w0, s.w1];
    for (let i = 1; i < ns; i++) if (i / ns > s.w0 + 1e-9 && i / ns < s.w1 - 1e-9) cuts.push(i / ns);
    for (const w of c.cov.get(s.e)?.values() ?? []) for (let i = 0; i < w.length; i += 3) for (const x of [w[i], w[i + 1]]) if (x > s.w0 + 1e-9 && x < s.w1 - 1e-9) cuts.push(x);
    cuts.sort((a, b) => a - b);
    const out: Span[] = [];
    for (let j = 0; j + 1 < cuts.length; j++) {
      const u = cuts[j], v = cuts[j + 1];
      if (v - u < 1e-9) continue;
      const i = Math.min(ns - 1, Math.floor(((u + v) / 2) * ns));
      const val = c.valAt(id, s.e, i, (u + v) / 2, Math.abs(u - i / ns) < 1e-9 && Math.abs(v - (i + 1) / ns) < 1e-9, s.stretch);
      const last = out[out.length - 1];
      if (last && sameVal(last[2], val)) last[1] = v;
      else out.push([u, v, val]);
    }
    return out;
  });
  // ---- joints: where its strokes' ends meet (a node, or one place on a piece)
  const fracAt = (k: number, end: number) => ((end === 0) === !strokes[k].rev ? strokes[k].w0 : strokes[k].w1);
  const keyAt = (k: number, end: number) => {
    const s = strokes[k], w = fracAt(k, end), ed = c.ends.get(s.e);
    return ed && w <= 1e-6 ? `n${ed.a}` : ed && w >= 1 - 1e-6 ? `n${ed.b}` : `p${s.e}:${Math.round((w * len[k]) / JOINT_M)}`;
  };
  const joints = new Map<string, number[]>();
  for (let k = 0; k < n; k++) if (live[k]) for (const end of [0, 1]) {
    const j = keyAt(k, end);
    (joints.get(j) ?? joints.set(j, []).get(j)!).push(k * 2 + end);
  }
  // ---- anchors: each end there reads the widest ribbon's slot, turned to its own way off the node
  const pins = new Map<string, { val: Val; u: [number, number] }>();
  /** the way stroke k leaves its end `end`'s joint along its piece (local units, unit), and its value there left of that way */
  const outOf = (k: number, end: number): { u: [number, number]; val: Val } => {
    const s = strokes[k], w = fracAt(k, end), atA = w === s.w0, sp = spans[k], val = atA ? sp[0][2] : sp[sp.length - 1][2];
    const d = Math.min(0.5, 10 / Math.max(1, len[k])), p0 = c.pointAt(s.e, w), p1 = c.pointAt(s.e, atA ? w + d : w - d);
    const l = Math.hypot(p1[0] - p0[0], p1[1] - p0[1]) || 1;
    return { u: [(p1[0] - p0[0]) / l, (p1[1] - p0[1]) / l], val: atA ? val : turned(val) };
  };
  for (const [j, v] of joints) if (v.length >= 3) {
    let best = -1;
    for (const x of v) {
      const k = x >> 1, b = best >> 1, kv = outOf(k, x & 1).val.K, bv = best < 0 ? -1 : outOf(b, best & 1).val.K;
      if (best < 0 || kv > bv || (kv === bv && (len[k] > len[b] || (len[k] === len[b] && strokes[k].e < strokes[b].e)))) best = x;
    }
    pins.set(j, outOf(best >> 1, best & 1));
  }
  /** the anchor's value at joint j for stroke k's end `end`, left of the way it leaves the joint */
  const pinFor = (j: string, k: number, end: number): Val | null => {
    const p = pins.get(j);
    if (!p) return null;
    const o = outOf(k, end);
    return o.u[0] * p.u[0] + o.u[1] * p.u[1] >= 0 ? p.val : turned(p.val);
  };
  // ---- chains: from each end and anchor through plain joints (two ends); what is left is loops
  const seen = new Uint8Array(n), prof: (BandProfile | null)[] = strokes.map(() => null);
  /** per stroke its knots in its travel: place, shift, out, metres, then (recipe, weight) pairs */
  const recs: number[] = [], recId = new Map<number, number>(), knots: number[][][] = strokes.map(() => []);
  const chain = (k0: number, end0: number) => {
    const links: [number, number][] = [];
    let k = k0, end = end0, tail = keyAt(k0, end0);
    const head = tail;
    for (;;) {
      seen[k] = 1;
      links.push([k, end === 0 ? 1 : -1]);
      tail = keyAt(k, 1 - end);
      const v = joints.get(tail)!;
      if (v.length !== 2) break;
      const o = v[0] === k * 2 + 1 - end ? v[1] : v[0];
      if (seen[o >> 1]) break;
      (k = o >> 1), (end = o & 1);
    }
    // (a loop, its last end back at its first: no ends, so it eases across that joint as across any other)
    if (tail === head && joints.get(head)!.length === 2) easeChain(links, null, null, true);
    else easeChain(links, pinFor(head, k0, end0), (() => { const [kl, cf] = links[links.length - 1], p = pinFor(tail, kl, cf === 1 ? 1 : 0); return p && turned(p); })(), false);
  };
  /** the chain's pieces of one value, left of its way, eased into each other, and cut into its strokes' knots. A loop is
   * swept as laps enough either side of the one kept that every ease reaching it is whole, its last node given its first's
   * values (the same place) */
  const easeChain = (loop: [number, number][], first: Val | null, last: Val | null, closed: boolean) => {
    const lap = loop.reduce((m, [k]) => m + (strokes[k].w1 - strokes[k].w0) * len[k], 0);
    const laps = closed ? Math.ceil(SMOOTH_MAX_M / Math.max(lap, LOOP_MIN_M)) : 0, t0 = laps * loop.length, t1 = t0 + loop.length;
    const links = closed ? Array.from({ length: (2 * laps + 1) * loop.length }, (_, i) => loop[i % loop.length]) : loop;
    const start = new Float64Array(links.length + 1), pcs: Piece[] = [];
    const put = (a: number, b: number, x: Val) => {
      const p = pcs[pcs.length - 1];
      if (p && p.rib === x.rib && p.slot === x.slot && p.s === x.s && Math.abs(p.m - x.m) < MID_TOL) p.b = b;
      else pcs.push({ a, b, ...x });
    };
    links.forEach(([k, cf], t) => {
      const s = strokes[k], ab = (cf === 1) === !s.rev, L = len[k], sp = ab ? spans[k] : [...spans[k]].reverse();
      start[t + 1] = start[t] + (s.w1 - s.w0) * L;
      for (const [u, v, x] of sp) put(start[t] + (ab ? u - s.w0 : s.w1 - v) * L, start[t] + (ab ? v - s.w0 : s.w1 - u) * L, ab ? x : turned(x));
    });
    const end = start[links.length];
    if (first) pcs.unshift({ a: 0, b: 0, ...first });
    if (last) pcs.push({ a: end, b: end, ...last });
    // the chain's centre line, for where an ease meets a turn
    let geo: { x: number[]; y: number[]; m: number[] } | null = null;
    const geoOf = () => {
      if (geo) return geo;
      const g = (geo = { x: [] as number[], y: [] as number[], m: [] as number[] });
      links.forEach(([k, cf], t) => {
        const s = strokes[k], ab = (cf === 1) === !s.rev, cm = c.cumOf(s.e), T = cm[cm.length - 1] || 1, f0 = ab ? s.w0 : s.w1, f1 = ab ? s.w1 : s.w0;
        const fs = [f0];
        for (let i = 0; i < cm.length; i++) { const f = cm[ab ? i : cm.length - 1 - i] / T; if ((f - f0) * (f1 - f) > 0) fs.push(f); }
        fs.push(f1);
        for (const f of fs) { const [x, y] = c.pointAt(s.e, f); g.x.push(x), g.y.push(y), g.m.push(start[t] + Math.abs(f - f0) * len[k]); }
      });
      return g;
    };
    const at = (m: number): [number, number] => {
      const g = geoOf(), M = g.m;
      let i = 0;
      while (i + 2 < M.length && M[i + 1] < m) i++;
      const t = M[i + 1] > M[i] ? Math.max(0, Math.min(1, (m - M[i]) / (M[i + 1] - M[i]))) : 0;
      return [g.x[i] + (g.x[i + 1] - g.x[i]) * t, g.y[i] + (g.y[i + 1] - g.y[i]) * t];
    };
    /** how far from metre g towards `side` the track runs within TURN of its heading there, up to L0 (BAND_RAMP_M at least) */
    const straight = (g0: number, side: number, L0: number) => {
      const G = geoOf();
      if (G.m.length < 2) return L0;
      const [x0, y0] = at(g0), [hx, hy] = at(Math.max(0, Math.min(end, g0 + side * HEAD_M)));
      const h = Math.atan2(hy - y0, hx - x0);
      let px = x0, py = y0, pm = g0;
      for (let i = side > 0 ? 0 : G.m.length - 1; i >= 0 && i < G.m.length; i += side) {
        if ((G.m[i] - g0) * side <= 1e-6) continue;
        const dx = G.x[i] - px, dy = G.y[i] - py;
        if (Math.hypot(dx, dy) > 1e-9) {
          const turn = Math.abs(((Math.atan2(dy, dx) - h + 3 * Math.PI) % (2 * Math.PI)) - Math.PI);
          if (turn > TURN) return Math.min(L0, Math.max(BAND_RAMP_M, Math.abs(pm - g0)));
        }
        if (Math.abs(G.m[i] - g0) >= L0) return L0;
        (px = G.x[i]), (py = G.y[i]), (pm = G.m[i]);
      }
      return L0;
    };
    const P = pcs.length, sc = new Float64Array(Math.max(0, P - 1)), sL = new Float64Array(Math.max(0, P - 1));
    for (let i = 0; i + 1 < P; i++) {
      const A = pcs[i], B = pcs[i + 1], g = (A.b + B.a) / 2;
      sc[i] = g;
      if (A.rib === B.rib && A.slot === B.slot && A.s === B.s && Math.abs(A.m - B.m) < 1e-9) continue;
      const L0 = Math.min(SMOOTH_MAX_M, SMOOTH_M + SMOOTH_PER_LINE_M * Math.max(0, Math.max(A.K, B.K) - 2));
      // on the side with fewer lines (an anchor's pin: into the chain), else both ways
      const side = i === 0 && first ? 1 : i === P - 2 && last ? -1 : A.K > B.K ? 1 : A.K < B.K ? -1 : 0;
      let L = side ? Math.min(straight(g, side, L0), side > 0 ? end - g : g) : Math.min(straight(g, -1, L0), straight(g, 1, L0), 2 * g, 2 * (end - g));
      L = Math.max(0, L);
      sc[i] = g + (side * L) / 2;
      sL[i] = L;
    }
    const pv = Float64Array.from(pcs, (p) => p.v), pw = Float64Array.from(pcs, (p) => p.m), pq = Float64Array.from(pcs, (p) => p.q);
    const prc = Int32Array.from(pcs, (p) => recOf(p.rib, p.slot, p.s));
    const N = links.length;
    const o: SweepOut = { km: [], kv: [], kw: [], kq: [], ko: [], kn: [], kf: [], ke: [], nv: new Float64Array(N + 1), nq: new Float64Array(N + 1), nw: new Float64Array(N + 1), no: new Int32Array(N + 1), nn: new Int32Array(N + 1), ne: new Uint8Array(N + 1) };
    sweepKnots({ start, pv, pw, pq, prc, sc, sL }, o);
    if (closed) for (const a of [o.nv, o.nq, o.nw, o.no, o.nn, o.ne]) a[t1] = a[t0];
    // each stroke's knots, in its own travel: its two ends' values and the knots between
    let q = 0;
    links.forEach(([k, cf], t) => {
      if (t < t0 || t >= t1) return;
      const s = strokes[k], L = len[k], f0 = s.rev ? 1 - s.w1 : s.w0, ks: number[] = [];
      const knot = (m: number, v: number, w: number, qq: number, ro: number, rn: number, ea: number) => {
        ks.push(f0 + (cf === 1 ? m - start[t] : start[t + 1] - m) / L, cf * v, qq, cf * w, ro, rn, ea);
      };
      knot(start[t], o.nv[t], o.nw[t], o.nq[t], o.no[t], o.nn[t], o.ne[t]);
      while (q < o.km.length && o.km[q] <= start[t] + 1e-3) q++;
      for (; q < o.km.length && o.km[q] < start[t + 1] - 1e-3; q++) knot(o.km[q], o.kv[q], o.kw[q], o.kq[q], o.ko[q], o.kn[q], o.ke[q]);
      knot(start[t + 1], o.nv[t + 1], o.nw[t + 1], o.nq[t + 1], o.no[t + 1], o.nn[t + 1], o.ne[t + 1]);
      // (7 numbers a knot here: place, shift, out, metres, its recipes in `o.kf`, and whether inside an ease)
      const rows: number[][] = [];
      for (let i = 0; i < ks.length; i += 7) rows.push(ks.slice(i, i + 7));
      if (cf === -1) rows.reverse();
      // (its recipes as (ribbon, slot, sign, weight), numbered in the line's section only if the stroke is kept)
      knots[k] = rows.map((r) => {
        const row = [r[0], r[1], r[2], r[3], r[6]];
        for (let x = r[4]; x < r[4] + 2 * r[5]; x += 2) {
          const rc = o.kf[x] * 3;
          row.push(chainRecs[rc], chainRecs[rc + 1], cf * chainRecs[rc + 2], o.kf[x + 1]);
        }
        return row;
      });
    });
  };
  /** the chain's own recipes, by (ribbon, slot, sign) */
  const chainRecs: number[] = [], chainRec = new Map<number, number>();
  const recOf = (rib: number, slot: number, s: number) => {
    const key = (rib * 4096 + slot) * 2 + (s > 0 ? 1 : 0);
    let r = chainRec.get(key);
    if (r === undefined) chainRec.set(key, (r = chainRecs.length / 3)), chainRecs.push(rib, slot, s);
    return r;
  };
  const lineRec = (rib: number, slot: number, s: number) => {
    const key = (rib * 4096 + slot) * 2 + (s > 0 ? 1 : 0);
    let r = recId.get(key);
    if (r === undefined) recId.set(key, (r = recs.length / RECIPE)), recs.push(rib, slot, s);
    return r;
  };
  for (const [, v] of joints) if (v.length !== 2) for (const x of v) if (!seen[x >> 1]) chain(x >> 1, x & 1);
  for (let k = 0; k < n; k++) if (live[k] && !seen[k]) chain(k, 0);
  // ---- the line's profiles and Traffic section, strokes alone all along left out (their recipes too)
  const base = new Int32Array(n).fill(-1), sec: number[] = [];
  let nk = 0;
  for (let k = 0; k < n; k++) {
    const rows = knots[k];
    if (!rows.length || rows.every((r) => Math.abs(r[1]) < 1e-9 && Math.abs(r[2]) < 1e-9 && Math.abs(r[3]) < 1e-9)) continue;
    const p = new Float32Array(3 + rows.length * KNOT);
    p[0] = 1;
    p[2] = rows.length;
    rows.forEach((r, i) => {
      const x = 3 + i * KNOT, mix: number[] = [];
      for (let y = 5; y < r.length; y += 4) mix.push(lineRec(r[y], r[y + 1], r[y + 2]), r[y + 3]);
      p[x] = r[0];
      p[x + 1] = r[1];
      p[x + 2] = r[2];
      // (clear of eases and one recipe: it, for the segments' eases; inside an ease or a mix: -1)
      p[x + 3] = !r[4] && mix.length === 2 ? mix[0] : -1;
      p[x + 4] = r[3];
      sec.push(mix.length / 2, ...mix);
    });
    prof[k] = p;
    base[k] = nk;
    nk += rows.length;
  }
  const traffic = Float32Array.from([recs.length / RECIPE, ...recs, nk, ...sec]);
  return { prof, base, traffic };
}

/** a value seen the other way along its track */
const turned = (x: Val): Val => ({ ...x, v: -x.v, m: -x.m, s: -x.s });
const sameVal = (a: Val, b: Val) => a.rib === b.rib && a.slot === b.slot && a.s === b.s && Math.abs(a.m - b.m) < MID_TOL;

/** What a chain's knots are swept from: its links' starts (m along it), its pieces' values (shift, the ribbon's middle,
 * Traffic width) and recipes, and its steps' middles and lengths (one step between each two pieces) */
interface SweepIn { start: Float64Array; pv: Float64Array; pw: Float64Array; pq: Float64Array; prc: Int32Array; sc: Float64Array; sL: Float64Array }
/** a sweep's knots (place, shift, ribbon's middle, Traffic width, recipe pairs in kf from ko, kn of them, and whether inside
 * an ease `ke`) and its value at each link's start (nv, nw, nq, recipes from no, nn, eased `ne`) */
interface SweepOut { km: number[]; kv: number[]; kw: number[]; kq: number[]; ko: number[]; kn: number[]; kf: number[]; ke: number[]; nv: Float64Array; nq: Float64Array; nw: Float64Array; no: Int32Array; nn: Int32Array; ne: Uint8Array }

const S3 = (t: number) => (t <= 0 ? 0 : t >= 1 ? 1 : t * t * (3 - 2 * t));

/** T-2058 "smooth": the pieces' values as steps, each eased over an S-curve and added up, swept along the whole chain, with
 * knots at its two ends and its curves' knot places, and the value at each link's start. Each knot a mix of the pieces:
 * piece p weighs how far the step into it has gone minus how far the step out of it has (the first piece, plus per step k
 * its S times piece k + 1 minus piece k: the steps passed folded into `base`, only those under way worked out at each
 * place), so the Traffic view's widths mix exactly as the Line view's shifts. Before sweeping, steps that move the Line
 * view (shift, metres, or width share differ) have their starts and ends ordered against each other so two S-curves never
 * cross; a stretch-only step (same Line-view slot on both sides, as at a stop) takes no part in cutting a moving ease and
 * is fitted between the ordered moving steps so every piece's weight stays in 0..1. T-2059: in flat arrays, each list kept
 * in the order a Map or Set would keep it, so the sums are added in one order. */
function sweepKnots(s: SweepIn, o: SweepOut): void {
  const { start, pv, pw, pq, prc, sc, sL } = s, { km, kv, kw, kq, ko, kn, kf, ke, nv, nq, nw, no, nn, ne } = o;
  const N = start.length - 1, end = start[N], ns = sc.length, P = pv.length;
  const lo = new Float64Array(ns), hi = new Float64Array(ns), moves = new Uint8Array(ns);
  for (let k = 0; k < ns; k++) {
    lo[k] = sc[k] - sL[k] / 2;
    hi[k] = sc[k] + sL[k] / 2;
    if (Math.abs(pv[k] - pv[k + 1]) >= 1e-9 || Math.abs(pq[k] - pq[k + 1]) >= 1e-9 || Math.abs(pw[k] - pw[k + 1]) >= 1e-9) moves[k] = 1;
  }
  let rLo = -Infinity, rHi = Infinity;
  for (let k = 0; k < ns; k++) if (moves[k]) { if (lo[k] < rLo) lo[k] = rLo; rLo = lo[k]; }
  for (let k = ns - 1; k >= 0; k--) if (moves[k]) { if (hi[k] > rHi) hi[k] = rHi; rHi = hi[k]; }
  rLo = -Infinity; rHi = -Infinity;
  for (let k = 0; k < ns; k++) {
    if (moves[k]) { rLo = lo[k]; rHi = hi[k]; }
    else { if (lo[k] < rLo) lo[k] = rLo; if (hi[k] < rHi) hi[k] = rHi; }
  }
  rLo = Infinity; rHi = Infinity;
  for (let k = ns - 1; k >= 0; k--) {
    if (moves[k]) { rLo = lo[k]; rHi = hi[k]; }
    else { if (lo[k] > rLo) lo[k] = rLo; if (hi[k] > rHi) hi[k] = rHi; }
  }
  for (let k = 1; k < ns; k++) if (lo[k] < lo[k - 1]) lo[k] = lo[k - 1];
  for (let k = ns - 2; k >= 0; k--) if (hi[k] > hi[k + 1]) hi[k] = hi[k + 1];
  const at: number[] = [0, end];
  for (let k = 0; k < ns; k++) {
    const L = hi[k] - lo[k];
    if (L > 0) for (let i = 0; i < SMOOTH_KNOTS; i++) {
      const m = lo[k] + (L * i) / (SMOOTH_KNOTS - 1);
      if (m > 0 && m < end) at.push(m);
    }
  }
  const ms = Float64Array.from(at).sort();
  /** the steps passed, per piece, and the pieces whose sum is not zero */
  const base = new Float64Array(P), bk: number[] = [0];
  base[0] = 1;
  const bput = (p: number, w: number) => {
    const x = base[p] + w;
    if (Math.abs(x) < 1e-9) {
      if (base[p] !== 0) bk.splice(bk.indexOf(p), 1);
      base[p] = 0;
    } else {
      if (base[p] === 0) bk.push(p);
      base[p] = x;
    }
  };
  // (a step of no length whose place is one swept passes there before it can start: `gone` keeps it from starting after,
  // so whether a step is under way at a place does not depend on the places swept before it)
  const going: number[] = [], inGo = new Uint8Array(ns), gone = new Uint8Array(ns);
  const W = new Float64Array(P), mark = new Uint8Array(P), touched: number[] = [];
  const touch = (p: number, w: number) => {
    if (!mark[p]) {
      mark[p] = 1;
      touched.push(p);
    }
    W[p] += w;
  };
  let v = 0, vm = 0, q = 0;
  /** the mix at m into v, vm, q, its recipes' weights onto kf: where they start */
  const mix = (m: number) => {
    touched.length = 0;
    for (const p of bk) touch(p, base[p]);
    for (const k of going) {
      const t = S3((m - lo[k]) / (hi[k] - lo[k]));
      touch(k + 1, t);
      touch(k, -t);
    }
    v = vm = q = 0;
    const o = kf.length;
    for (const p of touched) {
      const w = W[p];
      W[p] = 0;
      mark[p] = 0;
      if (Math.abs(w) < 1e-9) continue;
      v += w * pv[p];
      vm += w * pw[p];
      q += w * pq[p];
      // its recipe's weight, summed over the pieces sharing it
      let i = o;
      while (i < kf.length && kf[i] !== prc[p]) i += 2;
      if (i < kf.length) kf[i + 1] += w;
      else kf.push(prc[p], w);
    }
    let e = o;
    for (let i = o; i < kf.length; i += 2) if (Math.abs(kf[i + 1]) > 1e-6) (kf[e] = kf[i]), (kf[e + 1] = kf[i + 1]), (e += 2);
    kf.length = e;
    if (e === o) kf.push(prc[0], 1);
    return o;
  };
  let iL = 0, iH = 0, x = 0, y = 0;
  for (;;) {
    const mk = x < ms.length ? ms[x] : Infinity, mn = y <= N ? start[y] : Infinity, m = mk < mn ? mk : mn;
    if (m === Infinity) break;
    while (iL < ns && lo[iL] < m) {
      const k = iL++;
      if (gone[k]) continue;
      inGo[k] = 1;
      going.push(k);
    }
    while (iH < ns && hi[iH] <= m) {
      const k = iH++;
      gone[k] = 1;
      if (inGo[k]) {
        inGo[k] = 0;
        going.splice(going.indexOf(k), 1);
      }
      bput(k + 1, 1);
      bput(k, -1);
    }
    // (a place twice is one knot, and a place within 1e-3 of the last knot none)
    let knot = false;
    if (mk === m) {
      knot = !(x > 0 && m === ms[x - 1]) && !(km.length && m <= km[km.length - 1] + 1e-3);
      x++;
    }
    const node = mn === m;
    if (!knot && !node) continue;
    const off = mix(m), eased = going.length > 0 ? 1 : 0;
    if (knot) {
      km.push(m);
      kv.push(v);
      kw.push(vm);
      kq.push(Math.max(0, q));
      ko.push(off);
      kn.push((kf.length - off) / 2);
      ke.push(eased);
    }
    if (node) {
      nv[y] = v;
      nq[y] = Math.max(0, q);
      nw[y] = vm;
      no[y] = off;
      nn[y] = (kf.length - off) / 2;
      ne[y] = eased;
      y++;
    }
  }
}
