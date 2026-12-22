// Packed strokes take slots in ground order and fold into one slot per line as they touch.
// Published builds use one slot per line in network order. A line's strokes joined end to end make chains, along which its place eases from one
// ribbon's slot to the next over T-2058's S-curve, on the narrower side, cut short only where the track turns or where it
// would cross the next ease (T-6163: where only its pack changes, `placeAt`, it moves with no ease of its own); where
// three or more of a line's stroke ends meet (an anchor), each starts from its slot in the widest ribbon there. Every
// reader takes a line's place from its stroke's knots (`LineSlots.prof`), the Traffic view from their ribbons too.

import { BAND_M_UNIT, BAND_RAMP_M, BAND_SHARE, FAR_PITCH, FIT_UNITS, MAX_PITCH, widthRamp, bendRun, pitchUnits, profileWithBends, KNOT, RECIPE, SMOOTH_KNOTS, SMOOTH_M, SMOOTH_MAX_M, SMOOTH_PER_LINE_M, readSlotTable, ribbonMember, sectionKnots, slotShift, type BandProfile, type Move, type Thinning, type BendSource } from "./bandConstants";
import { PAIR_COVER_M } from "./trackStrokes";
import { LINE_K, LINE_SCALE_MIN } from "./strokeWidth";
import { sampleCount, type EdgeSamples } from "./corridors";
import { railFractions, railOffAt, railProfile, type SlotRails } from "./networkEdges";
import { sameBytes, sameNumbers } from "../same";
import { kAtY, WORLD_ANCHOR, type PointsById, type Pts } from "./geo";
import { ShapeGrid } from "./shapeGrid";

/** stroke ends of one line this close anywhere (m) are one joint (the sim places them exactly) */
const JOINT_M = 0.5;
/** an ease ends where the track has turned this far from its heading at the change, taken over HEAD_M (T-2058's
 * visible kink) */
const TURN = (15 * Math.PI) / 180;
const HEAD_M = 20;
/** a loop is unrolled as if at least this long (m), against a laps count without bound; its seam is exact either way */
const LOOP_MIN_M = 25;
/** a place's ribbons cached per call by edge and sample */
const SAMPLE_KEY = 65536;

/** One of a line's drawn strokes: its piece, the window of it it covers (shares from a), whether it runs b to a, its
 * stretch (`Strokes.stretch`, -1 while no train runs it yet), and `key`, the stretch named by the stop it starts from
 * (-1 on a faded stroke of a line whose other strokes run).
 * The tracks are indices in the piece's rails. The drawn points cover the stroke window a to b.
 * Slots depend on stretch keys, so a stop added or dropped, which renumbers every later stretch, moves only the strokes of
 * the stretch it splits or joins (T-6273); the number is read from the lines' strokes when the Traffic table is built. */
export interface SlotStroke { e: number; w0: number; w1: number; rev: boolean; stretch: number; key: number; tracks?: readonly number[]; drawn?: Pts; mid?: Float32Array; drawnOff?: boolean; rowEnds?: readonly [readonly [number, number][], readonly [number, number][]] }

/** The tracks of a ribbon at one place, as the walk that set it there found them (T-6147: the one record its middle is
 * read from): each track, its sample there, and its metres left of the asking track's a to b from it */
export interface RibbonPlace { walk?: number; edges: ArrayLike<number>; at: ArrayLike<number>; off: ArrayLike<number> }

/** The bands' ribbon at each place (lineBands.ts `bands`): the tracks side by side and their lines in the network's order */
export interface RibbonRead {
  samples: ReadonlyMap<number, EdgeSamples>;
  /** With packing off, fitGroups already chose one pack for the whole ribbon. */
  pack: boolean;
  rails?: SlotRails;
  /** sample i of edge e's ribbon's tracks (e alone, at 0, where its ribbon is its own) */
  place(e: number, i: number): RibbonPlace;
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
   * unshifted all along */
  prof: (BandProfile | null)[];
  /** per stroke: its first knot in the line's Traffic section (`Strokes.knot` counts from it), -1 for none */
  base: Int32Array;
  /** its Traffic section (`SlotTable`) */
  traffic: Float32Array;
}

interface Kept { width: number; strokes: readonly SlotStroke[]; out: LineSlots }
/** What `ribbonSlots` keeps between calls, one per network cache, like `BandState` */
export interface SlotState {
  lines: Map<number, Kept>;
  cov: Map<number, Map<number, SlotStroke[]>>;
  /** the Traffic ribbons by what they are, and each one's members as `SlotTable` holds them, keys for stretch numbers */
  ribId: Map<string, number>;
  ribs: number[][];
  /** how many of them the lines read, at the last table */
  live: number;
  table: Float32Array;
}
export const newSlotState = (): SlotState => ({ lines: new Map(), cov: new Map(), ribId: new Map(), ribs: [], live: 0, table: new Float32Array(2) });

interface Place { unitOf(id: number, e: number, key: string): number; values: Val[] }
interface Tangent { n: number; q: number; scale: number; v: number; m: number }
interface Curve extends Tangent { fixedLoss: number; sources: BendSource[] }
interface Val extends Tangent { joins: Thinning[]; bends: Move[]; K: number; rib: number; slot: number; s: number; walk: number }
const closePitch = pitchUnits(18);
const minPitch = closePitch * LINE_SCALE_MIN;
const thinPitches = [MAX_PITCH, FAR_PITCH, pitchUnits(14), FIT_UNITS, closePitch, minPitch];

const sameRowEnds = (a?: SlotStroke["rowEnds"], b?: SlotStroke["rowEnds"]) =>
  a === b || (!!a && !!b && [0, 1].every((i) => a[i].length === b[i].length && a[i].every((p, j) => p[0] === b[i][j][0] && p[1] === b[i][j][1])));
const drawnKey = (x: SlotStroke) => {
  const re = x.rowEnds ? `:${x.rowEnds[0].join(",")};${x.rowEnds[1].join(",")}` : "";
  if (!x.drawnOff) return `0${re}`;
  const p = x.drawn;
  if (!p?.length) return `1${re}`;
  const m = ((p.length / 6) | 0) * 3, n = p.length - 3;
  return `1:${p[0]},${p[1]},${p[m]},${p[m + 1]},${p[n]},${p[n + 1]}${re}`;
};
/** a stroke as what its slots depend on: piece, window, way, key, tracks and drawn-offset pairing */
const shapeOf = (x: SlotStroke) => `${x.e}:${x.w0}:${x.w1}:${x.rev ? 1 : 0}:${x.key}:${x.tracks ?? ""}:${drawnKey(x)}:${x.mid ?? ""}`;
/** the same strokes in the same order, their stretch numbers too with `nums` */
const sameStrokes = (a: readonly SlotStroke[], b: readonly SlotStroke[], nums: boolean) =>
  a === b || (a.length === b.length && a.every((x, k) => x.e === b[k].e && x.w0 === b[k].w0 && x.w1 === b[k].w1 && x.rev === b[k].rev && x.key === b[k].key
    && sameNumbers(x.tracks ?? [], b[k].tracks ?? []) && !!x.drawnOff === !!b[k].drawnOff && sameRowEnds(x.rowEnds, b[k].rowEnds) && sameBytes(x.drawn, b[k].drawn) && sameBytes(x.mid, b[k].mid) && (!nums || x.stretch === b[k].stretch)));

/**
 * Every line's slots (`lines`: per line id, its drawn strokes in the order they are drawn). `lenOf`: a piece's length,
 * m. With `check` (`?patch=check`) every line is also worked out from scratch and compared.
 */
export function ribbonSlots(lines: ReadonlyMap<number, readonly SlotStroke[]>, read: RibbonRead, pts: PointsById, lenOf: (e: number) => number, st: SlotState, check = false, widths: ReadonlyMap<number, number> = new Map()): { lines: Map<number, LineSlots>; table: Float32Array } {
  // (the ribbons no line uses any more pile up: past twice those in use they are numbered again from scratch)
  const bloated = st.ribs.length > 2 * st.live + 4096;
  if (bloated) (st.ribId = new Map()), (st.ribs = []);
  const whole = read.changed === null || bloated;
  // `moved`: the lines whose strokes differ in what their slots depend on; `any`: whose strokes differ at all, stretch
  // numbers too (the table is built again)
  const width = (id: number) => widths.get(id) ?? LINE_K;
  const moved = new Set<number>(), dirty = new Set<number>(read.changed ?? []);
  let any = false;
  for (const [id, s] of lines) {
    const k = st.lines.get(id);
    const sameWidth = k && k.width === width(id);
    if (sameWidth && sameStrokes(k.strokes, s, true)) continue;
    if (k && !sameWidth) for (const x of s) if (x.e >= 0) dirty.add(x.e);
    any = true;
    if (!sameWidth || !sameStrokes(k.strokes, s, false)) moved.add(id);
  }
  for (const id of st.lines.keys()) if (!lines.has(id)) moved.add(id), (any = true);
  // the windows each line's strokes cover, by edge, set again whole for a moved line; what changed is the strokes in its
  // old list and not its new or the other way (by value, as many times as each is there: their order may shift)
  const count = new Map<string, number>();
  for (const id of moved) {
    const was = st.lines.get(id)?.strokes ?? [], now = lines.get(id) ?? [];
    count.clear();
    for (const x of was) {
      if (x.e < 0) continue;
      const m = st.cov.get(x.e);
      if (m) { m.delete(id); if (!m.size) st.cov.delete(x.e); }
      const h = shapeOf(x);
      count.set(h, (count.get(h) ?? 0) + 1);
    }
    for (const x of now) {
      if (x.e < 0) continue;
      coverOne(st, id, x);
      const h = shapeOf(x);
      count.set(h, (count.get(h) ?? 0) - 1);
    }
    for (const x of [...was, ...now]) if (x.e >= 0 && count.get(shapeOf(x))) dirty.add(x.e);
  }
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
  const ctx = context(read, pts, lenOf, st, width);
  const out = new Map<number, LineSlots>();
  for (const [id, s] of lines) {
    const k = st.lines.get(id);
    if (!whole && k && !redo.has(id)) { k.strokes = s; out.set(id, k.out); continue; }
    const o = lineSlots(id, s, ctx);
    if (!k || !sameSlots(k.out, o)) any = true;
    const keep = k && sameSlots(k.out, o) ? k.out : o;
    st.lines.set(id, { width: width(id), strokes: s, out: keep });
    out.set(id, keep);
  }
  for (const id of moved) if (!lines.has(id)) st.lines.delete(id);
  if (any || whole) st.table = tableOf(out, lines, st);
  if (check) {
    const fresh = newSlotState(), ctx2 = context(read, pts, lenOf, fresh, width), bad: number[] = [];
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
  w.push(x);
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

/** The table posted for the Traffic view (`SlotTable`), lines in the order given, each ribbon member's keys written as
 * the stretch numbers of `lines`' strokes (-1 for a key none of them has: a ribbon no line reads any more) */
function tableOf(out: ReadonlyMap<number, LineSlots>, lines: ReadonlyMap<number, readonly SlotStroke[]>, st: SlotState): Float32Array {
  let n = 1;
  for (const r of st.ribs) n += 1 + r.length;
  n++;
  for (const o of out.values()) n += 2 + o.traffic.length;
  const t = new Float32Array(n);
  const nums = new Map<number, Map<number, number>>();
  const numOf = (id: number, key: number) => {
    let m = nums.get(id);
    if (!m) {
      nums.set(id, (m = new Map()));
      for (const x of lines.get(id) ?? []) m.set(x.key, x.stretch);
    }
    return m.get(key) ?? -1;
  };
  let at = 0;
  t[at++] = st.ribs.length;
  for (const r of st.ribs) {
    let K = 0;
    for (let i = 0; i < r.length; i += 2 + r[i + 1]) K++;
    t[at++] = K;
    for (let i = 0; i < r.length; i += 2 + r[i + 1]) {
      t[at++] = r[i];
      t[at++] = r[i + 1];
      for (let j = 0; j < r[i + 1]; j++) t[at++] = numOf(r[i], r[i + 2 + j]);
    }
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
function segmentAt(metres: ArrayLike<number>, m: number): number {
  // A shared endpoint belongs to the first segment reaching it, even at repeated metres.
  let lo = 0, hi = metres.length - 2;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (metres[mid + 1] < m) lo = mid + 1; else hi = mid;
  }
  return lo;
}

function context(read: RibbonRead, pts: PointsById, lenOf: (e: number) => number, st: SlotState, width: (id: number) => number) {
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
  const railMean = (e: number, tracks: readonly number[] | undefined, f: number) => {
    const ec = read.rails?.get(e);
    if (!ec || !tracks?.length) return 0;
    let sum = 0;
    for (const t of tracks) sum += railOffAt(railProfile(ec.pts, ec.rails[t]), f);
    return sum / tracks.length;
  };
  const drawnOff = (e: number, x: SlotStroke, f: number) => {
    const ec = read.rails?.get(e);
    return ec && x.drawn ? railOffAt(railProfile(ec.pts, x.drawn, x.w0, x.w1), f) : 0;
  };
  const mids = new Map<SlotStroke, { at: Float64Array; off: Float32Array }>();
  const midAt = (x: SlotStroke, f: number) => {
    let p = mids.get(x);
    if (!p) {
      p = { at: railFractions(x.drawn!, x.w0, x.w1), off: x.mid! };
      mids.set(x, p);
    }
    return railOffAt(p, f);
  };
  const rawOff = (g: number, x: SlotStroke, f: number) =>
    x.drawnOff && x.drawn ? drawnOff(g, x, f) : railMean(g, x.tracks, f);
  const railsKey = (x: SlotStroke) => (x.drawnOff ? "o" : "") + (x.tracks ?? []).join(",");
  type Unit = { id: number; order: number; t: number; y: number; rank: number; weight: number; keys: number[]; on: [number, string][] };
  const groundOrder = (a: Unit, b: Unit) => b.rank - a.rank || a.order - b.order || a.t - b.t;
  // Gaps can change the mean position of nested pairs without any rails crossing.
  const railRanks = (section: { g: number; share: number; sign: number; base: number }[]) => {
    const rails = section.map(({ g, share, sign, base }) => {
      const ec = read.rails?.get(g);
      return ec?.rails.length ? ec.rails.map(r => ({ y: base + sign * railOffAt(railProfile(ec.pts, r), share), rank: 0 }))
        : [{ y: base, rank: 0 }];
    });
    const sorted = rails.flat().sort((a, b) => a.y - b.y);
    sorted.forEach((r, i) => r.rank = i);
    return (t: number, x: SlotStroke, y: number) => {
      // A host and crossover may name only the host rail but draw between the two.
      if (x.drawnOff || !x.tracks?.length) {
        let i = 0;
        while (i < sorted.length && sorted[i].y < y) i++;
        return sorted[i]?.y === y ? i : i - 0.5;
      }
      const row = rails[t];
      return x.tracks.reduce((sum, r) => sum + (row[r] ?? row[0]).rank, 0) / x.tracks.length;
    };
  };
  const walks = new Map<string, number>();
  const members = (ids: ArrayLike<number>, tr: RibbonPlace, e: number, f: number, s: number) => {
    const units: Unit[] = [];
    let root = tr.edges[0];
    for (let t = 1; t < tr.edges.length; t++) root = Math.min(root, tr.edges[t]);
    const scale = 1 / kAtY(pts.get(root)?.[1] ?? 0, WORLD_ANCHOR);
    // A cached walk is shared by all asking tracks. Measure from its first track.
    const section = Array.from(tr.edges, (g, t) => ({
      g, share: g === e ? f : (tr.at[t] + 0.5) / (read.samples.get(g)?.n ?? 1),
      sign: read.at(g, tr.at[t]) & 1 ? -1 : 1, base: s * (tr.off[t] - tr.off[0]),
    }));
    const rankAt = read.pack ? railRanks(section) : undefined;
    const order = new Map<number, number>();
    for (let q = 0; q < ids.length; q++) {
      const id = ids[q];
      if (order.has(id)) continue;
      order.set(id, q);
      const line: Unit[] = [];
      for (let t = 0; t < section.length; t++) {
        const { g, share, sign, base } = section[t];
        const seen = new Set<number>(), keys: number[] = [];
        let pull = 0;
        for (const x of st.cov.get(g)?.get(id) ?? []) {
          if (share < x.w0 - 1e-6 || share > x.w1 + 1e-6) continue;
          const mid = x.mid && x.drawn ? midAt(x, share) : 0;
          if (rankAt) {
            const weight = x.drawnOff ? 2 : x.tracks?.length || 1;
            const y = base + sign * (rawOff(g, x, share) + mid);
            line.push({ id, order: q, t, y, rank: rankAt(t, x, y), weight, keys: [x.key], on: [[g, railsKey(x)]] });
          } else {
            keys.push(x.key);
            // The published centre line already includes the pull on a double.
            if (read.rails?.get(g)?.rails.length === 1 && !x.drawnOff) for (const rail of x.tracks ?? [-1]) {
              if (!seen.has(rail)) pull += mid;
              seen.add(rail);
            }
          }
        }
        if (keys.length) line.push({ id, order: q, t, y: base + sign * pull, rank: 0, weight: 1, keys, on: [] });
      }
      if (read.pack) line.sort(groundOrder);
      for (const x of line) {
        const last = units[units.length - 1];
        if (last?.id === id && (!read.pack || Math.abs(last.y - x.y) < PAIR_COVER_M)) {
          last.rank = (last.rank * last.weight + x.rank * x.weight) / (last.weight + x.weight);
          last.y = (last.y * last.weight + x.y * x.weight) / (last.weight + x.weight);
          last.weight += x.weight;
          last.keys.push(...x.keys);
          last.on.push(...x.on);
        } else units.push(x);
      }
    }
    if (read.pack) units.sort(groundOrder);
    const mem = units.map(x => x.id), k = mem.join(",");
    const walk = walks.get(k) ?? walks.size;
    walks.set(k, walk);
    const unitOf = (id: number, e: number, key: string) =>
      units.findIndex(x => x.id === id && (!read.pack || x.on.some(([g, rails]) => g === e && rails === key)));
    return { units, mem, unitOf, scale, walk, recipes: [] as number[] };
  };
  const groups = new Map<number, ReturnType<typeof members>>();
  const placeAt = (e: number, i: number, f: number, cache: boolean): Place => {
    const key = e * SAMPLE_KEY + i;
    if (cache) { const p = places.get(key); if (p) return p; }
    const code = read.at(e, i);
    if (code < 0) return { unitOf: () => -1, values: [] };
    const tr = read.place(e, i), s = (code & 1) === 1 ? -1 : 1;
    const group = cache ? tr.walk : undefined;
    let data = group === undefined ? undefined : groups.get(group);
    if (!data) {
      data = members(read.ids(code >> 1), tr, e, f, s);
      if (group !== undefined) groups.set(group, data);
    }
    const { units, mem, unitOf, scale, walk, recipes } = data, pitch = FIT_UNITS * scale;
    type Pool = { a: number; b: number; mid: number; lines: number[]; slide?: { start: number; from: number[] } };
    const pools: Pool[] = units.map(({ id, y }, j) => ({ a: j, b: j + 1, mid: y + s * tr.off[0], lines: [id] }));
    const joins: Thinning[][] = mem.map(() => []);
    const values: Val[] = [], bends: Move[][] = mem.map(() => []);
    const snapshot = () => {
      for (const { a, b, mid, lines } of pools) {
        const K = lines.length, slice = a * mem.length + b;
        const rib = recipes[slice] ??= ribOf(lines, lines.map(id =>
          [...new Set(units.slice(a, b).filter(x => x.id === id).flatMap(x => x.keys))].sort((x, y) => x - y)));
        for (let j = a; j < b; j++) {
          const slot = lines.indexOf(mem[j]);
          values.push({
            n: K, K: read.pack ? mem.length : K, rib, slot, walk, scale, joins: joins[j], bends: bends[j], s: K > 1 ? s : 1,
            v: s * slotShift(K, slot), m: s * mid, q: K > 1 ? 1 - BAND_SHARE : 0,
          });
        }
      }
    };
    const bend = (j: number, at: number, delta: number, below: boolean) => {
      if (at > minPitch * scale && at < MAX_PITCH * scale)
        bends[j].push({ at: below ? -at : at, delta: s * delta });
    };
    // Both hinges face the same way so Traffic always reads a complete pool at the fit.
    const finish = ({ slide, a, b, lines }: Pool, next: number) => {
      if (!slide) return;
      const { start, from } = slide, end = Math.min(2 * start, next);
      for (let j = a; j < b; j++) {
        const target = slotShift(lines.length, lines.indexOf(mem[j])) / BAND_SHARE;
        const change = target - from[j - a];
        if (!change) continue;
        const extra = end > start ? change * start / (end - start) : 0;
        bend(j, start, change + extra, start < pitch);
        bend(j, end, -extra, start < pitch);
      }
    };
    const full = (pool: Pool) => pool.lines.length === 1 ? width(pool.lines[0]) / BAND_SHARE : pool.lines.length;
    while (pools.length > 1) {
      let next = Infinity, index = -1;
      for (let t = 1; t < pools.length; t++) {
        const l = pools[t - 1], r = pools[t];
        const at = 2 * (l.mid - r.mid) / (l.lines.length + r.lines.length);
        if (at < next) next = at, index = t;
      }
      const l = pools[index - 1], r = pools[index];
      if (read.pack && !values.length && next >= pitch) snapshot();
      finish(l, next);
      finish(r, next);
      const L = l.lines.length, R = r.lines.length, all = l.lines.concat(r.lines);
      const lines = [...new Set(all)], D = lines.length;
      const merged: Pool = { a: l.a, b: r.b, mid: (L * l.mid + R * r.mid) / (L + R), lines };
      if (D < L + R) {
        const ranks = lines.map(id => {
          let sum = 0, count = 0, order = 0;
          for (let j = l.a; j < r.b; j++) if (mem[j] === id) {
            sum += j;
            count++;
            order = units[j].order;
          }
          return { id, mean: sum / count, order };
        });
        merged.lines = ranks.sort((a, b) => a.mean - b.mean || a.order - b.order).map(x => x.id);
        merged.slide = { start: next, from: [] };
      }
      const low = read.pack ? Math.max(0, next) * (L + R) / (full(l) + full(r)) : 0;
      for (let j = l.a; j < r.b; j++) {
        const own = j < r.a ? l : r, size = own.lines.length;
        if (read.pack && size < 3 && D > size && low < MAX_PITCH * scale)
          joins[j].push({ low, high: Math.max(0, next), second: +(size === 1), third: +(D >= 3) });
        const delta = (j < r.a ? R : -L) / 2;
        if (read.pack) bend(j, next, delta, next < pitch);
        merged.slide?.from.push(slotShift(size, own.lines.indexOf(mem[j])) / BAND_SHARE + delta);
      }
      pools.splice(index - 1, 2, merged);
    }
    if (pools.length) finish(pools[0], Infinity);
    if (!values.length) snapshot();
    const p = { unitOf, values };
    if (cache) places.set(key, p);
    return p;
  };
  const valAt = (id: number, stroke: SlotStroke, i: number, f: number, cache: boolean): Val => {
    const { e, key, tracks } = stroke;
    const p = placeAt(e, i, f, cache);
    const val = p.values[p.unitOf(id, e, railsKey(stroke))];
    if (val) {
      if (!read.pack) return val;
      const off = rawOff(e, stroke, f);
      return stroke.drawnOff || tracks ? { ...val, m: val.m - off } : val;
    }
    return { n: 1, joins: [], K: 1, v: 0, m: 0, q: 0, rib: ribOf([id], [[key]]), slot: 0, s: 1, walk: -1, bends: [], scale: 1 / kAtY(pts.get(e)?.[1] ?? 0, WORLD_ANCHOR) };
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
    const lo = segmentAt(c, want);
    const sl = c[lo + 1] - c[lo], t = sl > 0 ? (want - c[lo]) / sl : 0;
    return [p[lo * 3] + (p[lo * 3 + 3] - p[lo * 3]) * t, p[lo * 3 + 1] + (p[lo * 3 + 4] - p[lo * 3 + 1]) * t];
  };
  /** whether ribbons r1 and r2 are the same lines in the same order, their stretches aside (a stop between them) */
  const sameLines = (r1: number, r2: number) => {
    const a = st.ribs[r1], b = st.ribs[r2];
    let i = 0, j = 0;
    while (i < a.length && j < b.length) {
      if (a[i] !== b[j]) return false;
      (i += 2 + a[i + 1]), (j += 2 + b[j + 1]);
    }
    return i >= a.length && j >= b.length;
  };
  return { read, lenOf, valAt, pointAt, cumOf, cov: st.cov, ribOf, sameLines };
}

interface Sample { at: number; value: Val }
interface Piece { a: number; b: number; K: number; v: number; rib: number; slot: number; s: number; ms: Sample[]; w0: number; w1: number }
const pieceOf = (a: number, b: number, x: Val): Piece => ({ a, b, K: x.K, v: x.v, rib: x.rib, slot: x.slot, s: x.s, ms: [{ at: (a + b) / 2, value: x }], w0: x.walk, w1: x.walk });
/** a stroke's places of one ribbon, a to b: from, to (shares of its piece) and the value there, left of a to b */
type Span = [number, number, Val];

const sameWalk = (a: Piece, b: Piece) => a.w1 >= 0 && a.w1 === b.w0;

interface Reach { a: number; b: number; join: Thinning }
interface Rise { low: number; slope: number; height: number }

// How far a drawn thinning may stray from the exact one, as a share of the whole: between zooms (`envelope`) and, at
// `widthPitches`, between knots.
const THIN_TOL = 1e-4;
// A thinning changes by at most 1 over SMOOTH_M, so knots this close draw it within 0.05 with no knot between them.
const THIN_GAP_M = 25;
const widthPitches = [12, 14, 15, 16, 17, 18].map(pitchUnits);

// Keep only what no other overlap outdoes at every pitch.
function addRise(rises: Rise[], low: number, slope: number, height: number) {
  for (const s of rises) if (s.low <= low && s.slope <= slope && s.height >= height) return;
  let w = 0;
  for (const s of rises) if (!(low <= s.low && slope <= s.slope && height >= s.height)) rises[w++] = s;
  rises.length = w;
  rises.push({ low, slope, height });
}

// Invert the ramps: the largest loss at a pitch is the first pitch reaching each
// loss. Between crossings that is one straight line, ending at most at its weight.
// Lines within THIN_TOL of one straight line are stored as one.
function envelope(rises: Rise[], bends: Thinning[], field: "second" | "third") {
  let fixed = 0;
  for (const r of rises) if (r.low <= 0 && r.height > fixed) fixed = r.height;
  let h = fixed, h0 = h, bend: Thinning | undefined;
  const corners: number[] = [];
  while (h < 1) {
    let best: Rise | undefined, at = Infinity;
    for (const r of rises) if (r.height > h) {
      const p = r.low + h * r.slope;
      if (!best || p < at - 1e-8 || (p <= at + 1e-8 && r.slope < best.slope)) best = r, at = p;
    }
    if (!best) break;
    let end = best.height;
    for (const r of rises) if (r.slope < best.slope) {
      const cross = (r.low - best.low) / (best.slope - r.slope);
      if (cross > h && cross < r.height && cross < end) end = cross;
    }
    const high = best.low + end * best.slope;
    if (bend) {
      const { low } = bend, from = h0, to = end;
      corners.push(bend.high, h, at, h);
      let fits = true;
      for (let i = 0; i < corners.length && fits; i += 2)
        fits = Math.abs(from + (to - from) * widthRamp(low, high, corners[i]) - corners[i + 1]) <= THIN_TOL;
      if (!fits) bend = undefined;
    }
    if (bend) bend.high = high, bend[field] = end - h0;
    else {
      bends.push(bend = { low: at, high, second: 0, third: 0, [field]: end - h });
      corners.length = 0;
      h0 = h;
    }
    h = end;
  }
  return fixed;
}

interface Row { f: number; curve: Curve; ease: number; mix: number[] }

// Width cuts must not resample an S-curve: interpolate the positions and Traffic
// weights already drawn between the two knots.
function betweenRows(a: Row, b: Row, f: number): Row {
  const t = (f - a.f) / (b.f - a.f), mix: number[] = [], sources: BendSource[] = [];
  const add = (row: Row, w: number) => {
    for (const part of row.curve.sources) {
      const had = sources.find(p => p.bends === part.bends);
      if (had) had.weight += w * part.weight;
      else sources.push({ bends: part.bends, weight: w * part.weight });
    }
    for (let i = 0; i < row.mix.length; i += 4) {
      const m = row.mix;
      let j = 0;
      while (j < mix.length && (mix[j] !== m[i] || mix[j + 1] !== m[i + 1] || mix[j + 2] !== m[i + 2])) j += 4;
      if (j === mix.length) mix.push(m[i], m[i + 1], m[i + 2], 0);
      mix[j + 3] += w * m[i + 3];
    }
  };
  add(a, 1 - t);
  add(b, t);
  const value = (k: "m" | "v" | "scale") => a.curve[k] + t * (b.curve[k] - a.curve[k]);
  return { f, mix, ease: a.ease || b.ease, curve: { m: value("m"), v: value("v"), scale: value("scale"), q: 0, fixedLoss: 0, n: 1, sources } };
}

const covers = (a: Thinning, b: Thinning) => a.low <= b.low && a.high <= b.high && a.second >= b.second && a.third >= b.third;

/** Which overlaps reach each place of `at`: for place i, `found[starts[i]]` up to `found[ends[i]]`, as numbers in
 * `reaches`. `dir` 1 finds those starting at or before the place, -1 (the other way along) those starting past it. A
 * later one at least as tight outdoes an earlier one everywhere further on, so few stay open however many the line meets. */
function reachesAt(reaches: readonly Reach[], at: readonly number[], dir: 1 | -1) {
  const near = Float64Array.from(reaches, (r) => (dir === 1 ? r.a : -r.b)), far = Float64Array.from(reaches, (r) => (dir === 1 ? r.b : -r.a));
  const order = Int32Array.from(reaches, (_, x) => x).sort((x, y) => near[x] - near[y]);
  const found: number[] = [], starts = new Int32Array(at.length), ends = new Int32Array(at.length), open: number[] = [];
  let next = 0;
  for (let n = 0; n < at.length; n++) {
    const i = dir === 1 ? n : at.length - 1 - n, m = dir * at[i];
    for (; next < order.length && near[order[next]] <= m; next++) {
      const { join } = reaches[order[next]], b = far[order[next]];
      let w = 0, outdone = false;
      for (let y = 0; y < open.length && !outdone; y++) outdone = far[open[y]] >= b && covers(reaches[open[y]].join, join);
      if (outdone) continue;
      for (let y = 0; y < open.length; y++) if (far[open[y]] > b || !covers(join, reaches[open[y]].join)) open[w++] = open[y];
      open.length = w;
      open.push(order[next]);
    }
    starts[i] = found.length;
    let w = 0;
    for (let y = 0; y < open.length; y++) {
      const b = far[open[y]];
      if (m - b >= SMOOTH_M) continue;
      if (dir === 1 || b < m) found.push(open[y]);
      open[w++] = open[y];
    }
    open.length = w;
    ends[i] = found.length;
  }
  return { found, starts, ends };
}

/** The one owner of a packed line's width: at any zoom its thinning at a place is the largest over the places within
 * SMOOTH_M along the line, each fading evenly with distance, of how far full-width strokes would overlap there. */
function lineThinning(strokes: readonly SlotStroke[], len: number[], spans: Span[][], joints: Map<number, number[]>, jointAt: number[]) {
  const lengths = strokes.map((s, k) => (s.w1 - s.w0) * len[k]);
  // Group consecutive samples at a tenth of a zoom to avoid tiny width changes on parallel rails.
  const bin = (p: number) => Math.round(10 * Math.log2(p));
  const local = spans.map((samples, k) => {
    const out: Reach[] = [], s = strokes[k];
    const last = new Map<number, Reach>();
    for (const [u, v, x] of samples) for (const join of x.joins) {
      if (x.joins.some((other) => other !== join && covers(other, join) && !covers(join, other))) continue;
      const a = (u - s.w0) * len[k], b = (v - s.w0) * len[k];
      const key = join.second + 2 * join.third, prev = last.get(key);
      if (prev && prev.b === a && bin(prev.join.low) === bin(join.low) && bin(prev.join.high) === bin(join.high)) {
        prev.b = b;
        if (join.high < prev.join.high) prev.join = join;
      } else {
        const reach = { a, b, join };
        out.push(reach);
        last.set(key, reach);
      }
    }
    if (s.rev) for (const r of out) [r.a, r.b] = [lengths[k] - r.b, lengths[k] - r.a];
    return out;
  });
  // Every incident end sees the same neighbours, including across short links
  // and the seam of a loop. Only the shortest path to a joint can contribute.
  interface Hit { m: number; join: Thinning; via: number }
  const nearby = new Map<number, Hit[]>();
  const from = (root: number) => {
    const cached = nearby.get(root);
    if (cached) return cached;
    const hits: Hit[] = [], dist = new Map([[root, 0]]), queue = [{ j: root, d: 0, back: -1 }];
    for (let i = 0; i < queue.length; i++) {
      const { j, d, back } = queue[i];
      if (d > dist.get(j)!) continue;
      for (const x of joints.get(j)!) {
        if (x === back) continue;
        const k = x >> 1, next = jointAt[x ^ 1], end = d + lengths[k];
        contact: for (const r of local[k]) {
          const m = x & 1 ? end - r.b : d + r.a;
          if (m >= SMOOTH_M) continue;
          // Beyond this joint all distances increase equally. A weaker, farther
          // contact cannot win at any pitch on any of the incident strokes.
          for (const h of hits) if (h.m <= m && covers(h.join, r.join)) continue contact;
          for (let t = hits.length - 1; t >= 0; t--)
            if (m <= hits[t].m && covers(r.join, hits[t].join)) hits.splice(t, 1);
          hits.push({ m, join: r.join, via: d === 0 ? x : -1 });
        }
        if (end < (dist.get(next) ?? SMOOTH_M)) dist.set(next, end), queue.push({ j: next, d: end, back: x ^ 1 });
      }
    }
    nearby.set(root, hits);
    return hits;
  };
  return (k: number, rows: Row[]) => {
    if (!rows.length) return rows;
    const L = lengths[k], f0 = rows[0].f, all = local[k].slice();
    // (an overlap the whole length leaves nothing for a neighbour to add)
    if (!all.some(r => r.a <= 0 && r.b >= L && r.join.low <= 0 && r.join.second && r.join.third))
      for (const x of [2 * k, 2 * k + 1]) for (const { m, join, via } of from(jointAt[x])) if (via !== x) {
        const at = x & 1 ? L + m : -m;
        all.push({ a: at, b: at, join });
      }
    // ---- the places looked at: every knot, and where a fade starts, ends or turns between two knots far enough apart
    const turn: number[] = [], cut = (m: number) => { if (m > 0 && m < L) turn.push(m); };
    all.sort((a, b) => a.a - b.a);
    let last = -Infinity;
    for (const { a, b } of all) {
      cut(a);
      cut(b);
      cut(a - SMOOTH_M);
      cut(b + SMOOTH_M);
      if (a > last && a - last < 2 * SMOOTH_M) cut((a + last) / 2);
      last = Math.max(last, b);
    }
    const cuts = Float64Array.from(turn).sort();
    const at: number[] = [], knotAt: number[] = [];
    let c = 0;
    for (const row of rows) {
      const m = (row.f - f0) * len[k], m0 = at.length ? at[at.length - 1] : m;
      for (; c < cuts.length && cuts[c] < m - 1e-3; c++)
        if (m - m0 > THIN_GAP_M && cuts[c] > at[at.length - 1] + 1e-3) at.push(cuts[c]);
      knotAt.push(at.length);
      at.push(m);
    }
    // ---- how thin each is at a few zooms, and which of them a straight line between the others would misstate
    const P = widthPitches.length, W = 2 * P, scale = rows[0].curve.scale, loss = new Float64Array(at.length * W);
    const share = new Float64Array(all.length * W);
    all.forEach(({ join }, x) => widthPitches.forEach((p, i) => {
      const v = widthRamp(join.low, join.high, p * scale);
      share[x * W + i] = join.second * v;
      share[x * W + P + i] = join.third * v;
    }));
    const height = (x: number, m: number) => 1 - Math.max(0, all[x].a - m, m - all[x].b) / SMOOTH_M;
    const sides = [reachesAt(all, at, 1), reachesAt(all, at, -1)];
    for (const { found, starts, ends } of sides) for (let i = 0; i < at.length; i++) for (let y = starts[i]; y < ends[i]; y++) {
      const o = found[y] * W, h = height(found[y], at[i]), x = i * W;
      const { second, third } = all[found[y]].join;
      for (let p = second ? 0 : P, end = third ? W : P; p < end; p++) {
        const v = h * share[o + p];
        if (v > loss[x + p]) loss[x + p] = v;
      }
    }
    const turns = [0], split = (lo: number, hi: number) => {
      let worst = THIN_TOL, mid = -1;
      for (let i = lo + 1; i < hi; i++) {
        const t = (at[i] - at[lo]) / (at[hi] - at[lo]);
        for (let p = 0; p < W; p++) {
          const a = loss[lo * W + p], off = Math.abs(a + t * (loss[hi * W + p] - a) - loss[i * W + p]);
          if (off > worst) worst = off, mid = i;
        }
      }
      if (mid >= 0) split(lo, mid), split(mid, hi);
      else turns.push(hi);
    };
    if (at.length > 1) split(0, at.length - 1);
    // ---- the thinning itself at those only; every knot between two of them mixes theirs
    let had: Thinning[] = [];
    const thins = turns.map((i) => {
      const second: Rise[] = [], third: Rise[] = [];
      for (const { found, starts, ends } of sides) for (let y = starts[i]; y < ends[i]; y++) {
        const { join } = all[found[y]], h = height(found[y], at[i]), slope = (join.high - join.low) / h;
        if (join.second) addRise(second, join.low, slope, h);
        if (join.third) addRise(third, join.low, slope, h);
      }
      let bends: Thinning[] = [];
      const fixed = envelope(second, bends, "second"), n = fixed + envelope(third, bends, "third");
      const same = bends.length === had.length && bends.every((b, i) =>
        b.low === had[i].low && b.high === had[i].high && b.second === had[i].second && b.third === had[i].third);
      if (same) bends = had;
      else had = bends;
      let q = fixed;
      for (const b of bends) q += b.second * widthRamp(b.low, b.high, FIT_UNITS * scale);
      return { bends, fixed, n, q };
    });
    const out: Row[] = [];
    let left = 0;
    const put = (row: Row, i: number) => {
      while (left + 2 < turns.length && turns[left + 1] <= i) left++;
      const a = thins[left], b = thins[left + 1] ?? a, i0 = turns[left], i1 = turns[left + 1] ?? i0;
      const t = at[i1] > at[i0] ? (at[i] - at[i0]) / (at[i1] - at[i0]) : 0, mix = (x: number, y: number) => x + t * (y - x);
      const sources = row.curve.sources.slice();
      const same = a.bends === b.bends;
      if ((t < 1 || same) && a.bends.length) sources.push({ bends: a.bends, weight: same ? 1 : 1 - t });
      if (t > 0 && !same && b.bends.length) sources.push({ bends: b.bends, weight: t });
      // (`row` itself stays as it was: `betweenRows` still reads it)
      out.push({ ...row, curve: { ...row.curve, n: 1 + mix(a.n, b.n), q: mix(a.q, b.q) * (1 - BAND_SHARE), fixedLoss: mix(a.fixed, b.fixed) * (1 - BAND_SHARE), sources } });
    };
    let next = 0;
    rows.forEach((row, r) => {
      for (; turns[next] < knotAt[r]; next++) if (turns[next] > knotAt[r - 1])
        put(betweenRows(rows[r - 1], row, f0 + at[turns[next]] / len[k]), turns[next]);
      put(row, knotAt[r]);
    });
    return out;
  };
}

/** One line's slots: its strokes' ribbons, joined into chains, eased along each. */
function lineSlots(id: number, strokes: readonly SlotStroke[], c: Ctx): LineSlots {
  const n = strokes.length, len = strokes.map((s) => c.lenOf(s.e)), live = strokes.map((s, k) => (s.w1 - s.w0) * len[k] > 1e-3);
  // ---- each stroke's ribbons, a to b: cut at its samples' bounds and wherever a line's stroke on its piece ends
  const spans: Span[][] = strokes.map((s, k) => {
    if (!live[k]) return [];
    const S = c.read.samples.get(s.e);
    const ns = S?.n ?? (c.read.pack && s.tracks ? sampleCount(len[k]) : 1);
    const cuts = [s.w0, s.w1];
    for (let i = 1; i < ns; i++) if (i / ns > s.w0 + 1e-9 && i / ns < s.w1 - 1e-9) cuts.push(i / ns);
    for (const w of c.cov.get(s.e)?.values() ?? []) for (const other of w) for (const x of [other.w0, other.w1]) if (x > s.w0 + 1e-9 && x < s.w1 - 1e-9) cuts.push(x);
    cuts.sort((a, b) => a - b);
    const out: Span[] = [];
    for (let j = 0; j + 1 < cuts.length; j++) {
      const u = cuts[j], v = cuts[j + 1];
      if (v - u < 1e-9) continue;
      const i = Math.min(ns - 1, Math.floor(((u + v) / 2) * ns));
      out.push([u, v, c.valAt(id, s, i, (u + v) / 2, Math.abs(u - i / ns) < 1e-9 && Math.abs(v - (i + 1) / ns) < 1e-9)]);
    }
    return out;
  });
  // ---- joints: where its strokes' ends meet (within JOINT_M anywhere)
  const fracAt = (k: number, end: number) => ((end === 0) === !strokes[k].rev ? strokes[k].w0 : strokes[k].w1);
  const fixed = c.read.pack ? [] : strokes.map((s) => {
    const ec = c.read.rails?.get(s.e);
    if (!ec) return;
    return s.drawn ? railProfile(ec.pts, s.drawn, s.w0, s.w1) : railProfile(ec.pts, ec.rails[s.tracks?.[0] ?? -1]);
  });
  const liveEnds: number[] = [];
  const points: [number, number][][] = [];
  const origins: [number, number][] = [];
  const boxes: [number, number, number, number][] = [];
  let maxK = 1;
  for (let k = 0; k < n; k++) if (live[k]) for (const end of [0, 1]) {
    const s = strokes[k], w = fracAt(k, end), x = k * 2 + end;
    liveEnds.push(x);
    const ec = c.read.rails?.get(s.e);
    const point = (p?: Pts): [number, number] => {
      if (!p) return c.pointAt(s.e, w);
      const i = w === s.w0 ? 0 : p.length - 3;
      return [p[i], p[i + 1]];
    };
    const railEnd = (t: number): [number, number] => {
      const r = ec!.rails[t];
      if (w === 0 || w === 1) return point(r);
      const p = railProfile(ec!.pts, r);
      if (!p) return point();
      const i = segmentAt(p.at, w), d = p.at[i + 1] - p.at[i], u = d ? (w - p.at[i]) / d : 0;
      return [r[3 * i] + u * (r[3 * i + 3] - r[3 * i]), r[3 * i + 1] + u * (r[3 * i + 4] - r[3 * i + 1])];
    };
    const rails = c.read.pack && ec && s.tracks?.length ? s.tracks.map(railEnd) : [point()];
    const origin = c.read.pack && s.drawn ? point(s.drawn) : rails.reduce<[number, number]>((a, p) =>
      [a[0] + p[0] / rails.length, a[1] + p[1] / rails.length], [0, 0]);
    origins[x] = origin;
    const extra = c.read.pack ? s.rowEnds?.[w === s.w0 ? 0 : 1] : undefined;
    const ptsX = rails.length > 1 || extra?.length ? [...rails, ...(extra ?? []), origin] : [origin];
    points[x] = ptsX;
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    for (const p of ptsX) {
      if (p[0] < x0) x0 = p[0];
      if (p[0] > x1) x1 = p[0];
      if (p[1] < y0) y0 = p[1];
      if (p[1] > y1) y1 = p[1];
      const ky = kAtY(p[1], WORLD_ANCHOR);
      if (ky > maxK) maxK = ky;
    }
    boxes[x] = [x0, y0, x1, y1];
  }
  const radius = JOINT_M * maxK;
  const grid = new ShapeGrid<number>(radius * 4);
  // A pair can connect two otherwise disjoint groups at the same place.
  const joints = new Map<number, number[]>(), jointAt: number[] = [];
  const near = (a: number[], b: number[]) => Math.hypot(a[0] - b[0], a[1] - b[1]) <= JOINT_M * kAtY(a[1], WORLD_ANCHOR);
  for (const x of liveEnds) {
    const [x0, y0, x1, y1] = boxes[x];
    const cand = grid.box(x0 - radius, y0 - radius, x1 + radius, y1 + radius);
    cand.sort((a, b) => a - b);
    const joined: number[] = [];
    for (const y of cand) {
      const j = jointAt[y];
      if (j === x || !points[x].some((a) => points[y].some((b) => near(a, b)))) continue;
      for (const z of joints.get(j)!) joined.push(z), jointAt[z] = x;
      joints.delete(j);
    }
    joined.push(x);
    joints.set(x, joined);
    jointAt[x] = x;
    grid.add(x, x0, y0, x1, y1);
  }
  const thin = c.read.pack ? lineThinning(strokes, len, spans, joints, jointAt) : null;
  const keyAt = (k: number, end: number) => jointAt[2 * k + end];
  // ---- anchors: each end there reads the widest ribbon's slot, turned to its own way off the node
  const pins = new Map<number, { val: Val; u: [number, number]; origin: [number, number] }>();
  /** the way stroke k leaves its end `end`'s joint along its piece (local units, unit), and its value there left of that way */
  const outOf = (k: number, end: number): { u: [number, number]; val: Val } => {
    const s = strokes[k], w = fracAt(k, end), atA = w === s.w0, sp = spans[k], val = atA ? sp[0][2] : sp[sp.length - 1][2];
    const d = Math.min(0.5, 10 / Math.max(1, len[k])), p0 = c.pointAt(s.e, w), p1 = c.pointAt(s.e, atA ? w + d : w - d);
    const l = Math.hypot(p1[0] - p0[0], p1[1] - p0[1]) || 1;
    return { u: [(p1[0] - p0[0]) / l, (p1[1] - p0[1]) / l], val: atA ? val : turned(val) };
  };
  for (const [j, v] of joints) if (v.length >= 3 || (v.length === 2 && !near(origins[v[0]], origins[v[1]]))) {
    let best = -1;
    for (const x of v) {
      const k = x >> 1, b = best >> 1, kv = outOf(k, x & 1).val.K, bv = best < 0 ? -1 : outOf(b, best & 1).val.K;
      if (best < 0 || kv > bv || (kv === bv && (len[k] > len[b] || (len[k] === len[b] && strokes[k].e < strokes[b].e)))) best = x;
    }
    pins.set(j, { ...outOf(best >> 1, best & 1), origin: origins[best] });
  }
  /** the anchor's value at joint j for stroke k's end `end`, left of the way it leaves the joint */
  const pinFor = (j: number, k: number, end: number): Val | null => {
    const p = pins.get(j);
    if (!p) return null;
    const o = outOf(k, end);
    const val = o.u[0] * p.u[0] + o.u[1] * p.u[1] >= 0 ? p.val : turned(p.val);
    const [x, y] = origins[2 * k + end];
    const shift = ((p.origin[0] - x) * o.u[1] - (p.origin[1] - y) * o.u[0]) / kAtY(y, WORLD_ANCHOR);
    return { ...val, m: val.m + shift };
  };
  // ---- chains: from each end and anchor through plain joints (two ends); what is left is loops
  const seen = new Uint8Array(n), prof: (BandProfile | null)[] = strokes.map(() => null);
  /** per stroke its knots in its travel: place, shift, out, metres, then (recipe, weight) pairs */
  const recs: number[] = [], recId = new Map<number, number>(), knots: Row[][] = strokes.map(() => []);
  const chain = (k0: number, end0: number) => {
    const links: [number, number][] = [];
    let k = k0, end = end0, tail = keyAt(k0, end0);
    const head = tail;
    for (;;) {
      seen[k] = 1;
      links.push([k, end === 0 ? 1 : -1]);
      tail = keyAt(k, 1 - end);
      const v = joints.get(tail)!;
      if (v.length !== 2 || pins.has(tail)) break;
      const o = v[0] === k * 2 + 1 - end ? v[1] : v[0];
      if (seen[o >> 1]) break;
      (k = o >> 1), (end = o & 1);
    }
    // (a loop, its last end back at its first: no ends, so it eases across that joint as across any other)
    if (tail === head && !pins.has(head) && joints.get(head)!.length === 2) easeChain(links, null, null, true);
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
    const same = (p: Piece | undefined, x: Val) => !!p && (!c.read.pack || p.w1 === x.walk) && p.rib === x.rib && p.slot === x.slot && p.s === x.s;
    const put = (a: number, b: number, x: Val) => {
      const p = pcs[pcs.length - 1];
      if (same(p, x)) (p.b = b), p.ms.push({ at: (a + b) / 2, value: x }), (p.w1 = x.walk);
      else pcs.push(pieceOf(a, b, x));
    };
    links.forEach(([k, cf], t) => {
      const s = strokes[k], ab = (cf === 1) === !s.rev, L = len[k], sp = ab ? spans[k] : [...spans[k]].reverse();
      start[t + 1] = start[t] + (s.w1 - s.w0) * L;
      for (const [u, v, x] of sp) put(start[t] + (ab ? u - s.w0 : s.w1 - v) * L, start[t] + (ab ? v - s.w0 : s.w1 - u) * L, ab ? x : turned(x));
    });
    const end = start[links.length];
    // (an anchor's pin of the chain's own first or last ribbon and slot is that piece's metres at the joint, as every end
    // there reads them)
    // (`pinA`, `pinB`: the pin is a piece of its own, so the chain's first or last step is the ease out of or into it)
    let pinA = false, pinB = false;
    if (first) { if (same(pcs[0], first)) (pcs[0].a = 0), pcs[0].ms.unshift({ at: 0, value: first }); else pcs.unshift(pieceOf(0, 0, first)), (pinA = true); }
    if (last) { const p = pcs[pcs.length - 1]; if (same(p, last)) (p.b = end), p.ms.push({ at: end, value: last }); else pcs.push(pieceOf(end, end, last)), (pinB = true); }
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
      const i = segmentAt(M, m);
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
      // Search in travel order so both directions skip the same tolerance at the joint.
      const from = side > 0 ? 0 : G.m.length - 1;
      let lo = 0, hi = G.m.length;
      while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if ((G.m[from + mid * side] - g0) * side <= 1e-6) lo = mid + 1; else hi = mid;
      }
      for (let i = from + lo * side; i >= 0 && i < G.m.length; i += side) {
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
    const P = pcs.length, sc = new Float64Array(Math.max(0, P - 1)), sL = new Float64Array(sc.length);
    // Stretch keys can split one walk into many Traffic pieces. Their windows
    // must all read the same samples at the current distance along the chain.
    const middle: Middle = c.read.pack
      ? { runs: [pcs[0].ms.slice()], weights: new Map() }
      : { mc: new Float64Array(sc.length), mL: new Float64Array(sc.length) };
    for (let i = 0; i + 1 < P; i++) {
      const A = pcs[i], B = pcs[i + 1], g = (A.b + B.a) / 2;
      sc[i] = g;
      const pin = i === 0 && pinA ? 1 : i === P - 2 && pinB ? -1 : 0, side = pin || (A.K > B.K ? 1 : A.K < B.K ? -1 : 0);
      const inside = !pin && sameWalk(A, B);
      const sameLines = !pin && (!c.read.pack || inside) && A.K === B.K && c.sameLines(A.rib, B.rib);
      const packMove = inside && !sameLines;
      // A pack move inside a longer ease needs its own ordered step weight.
      // Sharing a run there would ease that step a second time.
      if ("runs" in middle) {
        const { runs } = middle;
        if (sameLines && A.slot === B.slot && A.s === B.s) {
          const run = runs[i];
          for (const sample of B.ms) run.push(sample);
          runs.push(run);
        } else runs.push(B.ms.slice());
      }
      if (packMove) {
        const a = A.ms[A.ms.length - 1].at, b = B.ms[0].at;
        sc[i] = (a + b) / 2;
        sL[i] = Math.max(0, b - a);
        continue;
      }
      // Only fitGroups still moves the middle over a separate, fixed-length window.
      if ("mc" in middle) {
        const { mc, mL } = middle;
        if (sameLines) {
          // (the same lines both sides, only a stretch between them, as at a stop: one ribbon, so its middle runs straight on,
          // each piece's metres carried on to the other's first or last place; no window)
          const a = A.ms.slice(-1), b = B.ms.slice(0, 1);
          A.ms.push(...b);
          B.ms.unshift(...a);
          (mL[i] = 0), (mc[i] = g);
        } else {
          const room = side > 0 ? (last ? end - g : SMOOTH_M) : side < 0 ? (first ? g : SMOOTH_M) : Math.min(first ? 2 * g : SMOOTH_M, last ? 2 * (end - g) : SMOOTH_M);
          mL[i] = Math.max(0, Math.min(SMOOTH_M, room));
          mc[i] = g + (side * mL[i]) / 2;
        }
      }
      if ((!c.read.pack || inside) && A.rib === B.rib && A.slot === B.slot && A.s === B.s) continue;
      const L0 = Math.min(SMOOTH_MAX_M, SMOOTH_M + SMOOTH_PER_LINE_M * Math.max(0, Math.max(A.K, B.K) - 2));
      // on the side with fewer lines (an anchor's pin: into the chain), else both ways
      let L = side ? Math.min(straight(g, side, L0), side > 0 ? end - g : g) : Math.min(straight(g, -1, L0), straight(g, 1, L0), 2 * g, 2 * (end - g));
      L = Math.max(0, L);
      sc[i] = g + (side * L) / 2;
      sL[i] = L;
    }
    const pv = Float64Array.from(pcs, (p) => p.v), pw = pcs.map((p) => p.ms);
    const prc = Int32Array.from(pcs, (p) => recOf(p.rib, p.slot, p.s));
    const N = links.length;
    const o: SweepOut = { km: [], curves: [], ko: [], kn: [], kf: [], ke: [], nodes: [], no: new Int32Array(N + 1), nn: new Int32Array(N + 1), ne: new Uint8Array(N + 1) };
    // Fixed groups ease in the centre-line frame. Sample their shift at the rail's bends
    // too so the conversion back to each stroke does not straighten a crossover.
    const bends = new Set<number>();
    if (!c.read.pack) links.forEach(([k, cf], t) => {
      const s = strokes[k], p = fixed[k];
      if (!p) return;
      for (let i = 1; i < p.off.length - 1; i++) {
        const f = p.at[i];
        if (s.w0 < f && f < s.w1 && (p.off[i] !== p.off[i - 1] || p.off[i] !== p.off[i + 1]))
          bends.add(start[t] + ((cf === 1) !== s.rev ? f - s.w0 : s.w1 - f) * len[k]);
      }
    });
    sweepKnots({ start, pv, pw, middle, prc, sc, sL, bends }, o);
    if (closed) for (const a of [o.nodes, o.no, o.nn, o.ne]) a[t1] = a[t0];
    // each stroke's knots, in its own travel: its two ends' values and the knots between
    let q = 0;
    links.forEach(([k, cf], t) => {
      if (t < t0 || t >= t1) return;
      const s = strokes[k], L = len[k], f0 = s.rev ? 1 - s.w1 : s.w0;
      const rows = knots[k];
      const knot = (m: number, curve: Curve, ro: number, rn: number, ease: number) => {
        const f = f0 + (cf === 1 ? m - start[t] : start[t + 1] - m) / L;
        if (fixed[k]) {
          const sign = (cf === 1) !== s.rev ? 1 : -1;
          curve = { ...curve, m: curve.m - sign * railOffAt(fixed[k], s.rev ? 1 - f : f) };
        }
        const mix: number[] = [];
        for (let x = ro; x < ro + 2 * rn; x += 2) {
          const rc = o.kf[x] * RECIPE;
          mix.push(chainRecs[rc], chainRecs[rc + 1], cf * chainRecs[rc + 2], o.kf[x + 1]);
        }
        rows.push({ f, curve: cf === 1 ? curve : {
          ...curve, v: -curve.v, m: -curve.m, sources: curve.sources.map(({ bends, weight }) => ({ bends, weight: -weight })),
        }, ease, mix });
      };
      knot(start[t], o.nodes[t], o.no[t], o.nn[t], o.ne[t]);
      while (q < o.km.length && o.km[q] <= start[t] + 1e-3) q++;
      for (; q < o.km.length && o.km[q] < start[t + 1] - 1e-3; q++) knot(o.km[q], o.curves[q], o.ko[q], o.kn[q], o.ke[q]);
      knot(start[t + 1], o.nodes[t + 1], o.no[t + 1], o.nn[t + 1], o.ne[t + 1]);
      if (cf === -1) rows.reverse();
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
  for (const [j, v] of joints) if (v.length !== 2 || pins.has(j)) for (const x of v) if (!seen[x >> 1]) chain(x >> 1, x & 1);
  for (let k = 0; k < n; k++) if (live[k] && !seen[k]) chain(k, 0);
  // ---- the line's profiles and Traffic section, strokes alone all along left out (their recipes too)
  const base = new Int32Array(n).fill(-1), sec: number[] = [];
  let nk = 0;
  for (let k = 0; k < n; k++) {
    const rows = thin ? thin(k, knots[k]) : knots[k];
    // A zero shift still hands the pull to the ribbon when the rail is already at its place.
    if (rows.every(({ curve: c }) => !(strokes[k].mid && ribbonMember(c.n)) &&
      !c.sources.length && Math.abs(c.v) < 1e-9 && Math.abs(c.q) < 1e-9 && Math.abs(c.m) < 1e-9)) continue;
    const p = new Float32Array(3 + rows.length * KNOT);
    p[0] = 1;
    p[2] = rows.length;
    rows.forEach((r, i) => {
      const x = 3 + i * KNOT, mix: number[] = [];
      const { curve, mix: recipes } = r;
      for (let y = 0; y < recipes.length; y += 4) mix.push(lineRec(recipes[y], recipes[y + 1], recipes[y + 2]), recipes[y + 3]);
      p[x] = r.f;
      p[x + 1] = curve.v;
      p[x + 2] = curve.q;
      p[x + 3] = !r.ease && mix.length === 2 ? mix[0] : -1;
      p[x + 4] = curve.m;
      p[x + 7] = c.read.pack ? curve.fixedLoss : curve.q;
      p[x + 8] = curve.n;
      sec.push(mix.length / 2, ...mix);
    });
    prof[k] = profileWithBends(p, rows.map(({ curve }) => curve.sources));
    base[k] = nk;
    nk += rows.length;
  }
  const traffic = Float32Array.from([recs.length / RECIPE, ...recs, nk, ...sec]);
  return { prof, base, traffic };
}

/** a value seen the other way along its track */
const turned = (x: Val): Val => ({ ...x, v: -x.v, m: -x.m, s: -x.s, bends: x.bends.map(({ at, delta }) => ({ at, delta: -delta })) });

/** What a chain's knots are swept from: its links' starts (m along it), its pieces' values (shift, the ribbon's middle as
 * `Piece.ms`, Traffic width) and recipes, its steps' middles and lengths (one step between each two pieces), and the
 * middles and lengths of the windows its ribbon's middle moves over at each step */
type Middle = { runs: Sample[][]; weights: Map<Sample[], number> } | { mc: Float64Array; mL: Float64Array };
interface SweepIn { bends: Set<number>; start: Float64Array; pv: Float64Array; pw: Sample[][]; middle: Middle; prc: Int32Array; sc: Float64Array; sL: Float64Array }
/** a sweep's knots (place, shift, ribbon's middle, Traffic width, recipe pairs in kf from ko, kn of them, and whether inside
 * an ease `ke`) and its value at each link's start (nodes, recipes from no, nn, eased `ne`) */
interface SweepOut { km: number[]; curves: Curve[]; ko: number[]; kn: number[]; kf: number[]; ke: number[]; nodes: Curve[]; no: Int32Array; nn: Int32Array; ne: Uint8Array }

const S3 = (t: number) => (t <= 0 ? 0 : t >= 1 ? 1 : t * t * (3 - 2 * t));
/** half a step of the metres as `Strokes.band` stores them: knots closer than this to the line between their neighbours
 * draw the same */
const M_STEP = BAND_M_UNIT / 2;
/** Read the whole curve at this distance before applying the walk step's weight. */
function sampleAt(w: Sample[], m: number, into?: Curve, weight = 1): number {
  let lo = 0, hi = w.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (w[mid].at <= m) lo = mid; else hi = mid;
  }
  const a = w[lo], b = w[hi];
  const t = b.at > a.at ? Math.max(0, Math.min(1, (m - a.at) / (b.at - a.at))) : 0;
  if (into) {
    into.scale += weight * (a.value.scale + t * (b.value.scale - a.value.scale));
    if (t < 1 && a.value.bends.length) into.sources.push({ bends: a.value.bends, weight: weight * (1 - t) });
    if (t > 0 && b.value.bends.length) into.sources.push({ bends: b.value.bends, weight: weight * t });
  }
  return a.value.m + t * (b.value.m - a.value.m);
}

function offset(c: Curve, pitch: number) {
  let m = c.m + c.v * pitch / BAND_SHARE;
  for (const { bends, weight } of c.sources) for (const b of bends) if ("at" in b) m += bendRun(pitch, b.at) * b.delta * weight;
  return m;
}

/** T-2058 "smooth": the pieces' values as steps, each eased over an S-curve and added up, swept along the whole chain, with
 * knots at its two ends and its curves' knot places, and the value at each link's start. Each knot a mix of the pieces:
 * piece p weighs how far the step into it has gone minus how far the step out of it has (the first piece, plus per step k
 * its S times piece k + 1 minus piece k: the steps passed folded into `base`, only those under way worked out at each
 * place), so the Traffic view's widths mix exactly as the Line view's shifts, and the metres to the ribbon's middle are each
 * piece's own at that place, mixed by the same weights (T-6147). Before sweeping, steps that move the Line
 * view (shift or width share differ) have their starts and ends ordered against each other so two S-curves never
 * cross; a stretch-only step (same Line-view slot on both sides, as at a stop) takes no part in cutting a moving ease and
 * is fitted between the ordered moving steps so every piece's weight stays in 0..1. T-2059: in flat arrays, each list kept
 * in the order a Map or Set would keep it, so the sums are added in one order. */
function sweepKnots(s: SweepIn, o: SweepOut): void {
  const { start, pv, pw, middle, prc, sc, sL } = s, { km, curves, ko, kn, kf, ke, nodes, no, nn, ne } = o;
  const packed = "runs" in middle;
  const N = start.length - 1, end = start[N], ns = sc.length, P = pv.length;
  const lo = new Float64Array(ns), hi = new Float64Array(ns), moves = new Uint8Array(ns);
  for (let k = 0; k < ns; k++) {
    lo[k] = sc[k] - sL[k] / 2;
    hi[k] = sc[k] + sL[k] / 2;
    if (packed ? middle.runs[k] !== middle.runs[k + 1] : pw[k][0].value.n !== pw[k + 1][0].value.n || Math.abs(pv[k] - pv[k + 1]) >= 1e-9 || Math.abs(pw[k][0].value.q - pw[k + 1][0].value.q) >= 1e-9) moves[k] = 1;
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
  const at: number[] = [0, end, ...s.bends];
  for (let k = 0; k < ns; k++) {
    const L = hi[k] - lo[k];
    if (L > 0) for (let i = 0; i < SMOOTH_KNOTS; i++) {
      const m = lo[k] + (L * i) / (SMOOTH_KNOTS - 1);
      if (m > 0 && m < end) at.push(m);
    }
  }
  const mLo = new Float64Array(packed ? 0 : ns), mHi = new Float64Array(mLo.length);
  if (!packed) {
    const { mc, mL } = middle;
    // (and along each window the middle moves over, and where a piece's metres bend: its spans' centres; each a knot that
    // may go again once the sweep is done)
    // (a step that does not move it switches at its window's middle, where both pieces' metres agree; then every window's
    // start and end are ordered against the others', so each piece's weight stays in 0..1, the middle between the pieces'
    // own, and the windows under way at a place are those from the first not yet ended to the first not yet started)
    const mMoves = new Uint8Array(ns);
    for (let k = 0; k < ns; k++) {
      mMoves[k] = Math.abs(sampleAt(pw[k + 1], mc[k]) - sampleAt(pw[k], mc[k])) > M_STEP ? 1 : 0;
      mLo[k] = mc[k] - (mMoves[k] * mL[k]) / 2;
      mHi[k] = mc[k] + (mMoves[k] * mL[k]) / 2;
    }
    for (let k = 1; k < ns; k++) mLo[k] = Math.max(mLo[k], mLo[k - 1]);
    for (let k = ns - 2; k >= 0; k--) mHi[k] = Math.min(mHi[k], mHi[k + 1]);
    for (let k = 0; k < ns; k++) mHi[k] = Math.max(mHi[k], mLo[k], k ? mHi[k - 1] : -Infinity);
    for (let k = 0; k < ns; k++) {
      const L = mHi[k] - mLo[k];
      if (mMoves[k] && L > 0) for (let i = 0; i < SMOOTH_KNOTS; i++) {
        const m = mLo[k] + (L * i) / (SMOOTH_KNOTS - 1);
        if (m > 0 && m < end) at.push(m);
      }
    }
  }
  const differs = (first: Val, v: Val) => v.n !== first.n || v.q !== first.q || Math.abs(v.m - first.m) > M_STEP ||
    v.bends.length !== first.bends.length || v.bends.some((b, i) => b.at !== first.bends[i].at || b.delta !== first.bends[i].delta);
  for (let i = 0; i < pw.length; i++) {
    const w = pw[i];
    const first = w[0].value;
    if (w.some(({ value }) => differs(first, value))) {
      for (const p of w) if (p.at > 0 && p.at < end) at.push(p.at);
    }
    // A flat piece can end a bend in the adjoining piece of the same run.
    if (packed && i && !moves[i - 1]) {
      const prev = pw[i - 1][pw[i - 1].length - 1];
      if (differs(prev.value, first)) at.push(prev.at, w[0].at);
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
  let curve: Curve, done = 0;
  /** the mix at m into curve, its recipes' weights onto kf: where they start */
  const mix = (m: number) => {
    touched.length = 0;
    for (const p of bk) touch(p, base[p]);
    for (const k of going) {
      const t = S3((m - lo[k]) / (hi[k] - lo[k]));
      touch(k + 1, t);
      touch(k, -t);
    }
    curve = { n: 0, q: 0, fixedLoss: 0, v: 0, m: 0, scale: 0, sources: [] };
    if (packed) middle.weights.clear();
    const o = kf.length;
    for (const p of touched) {
      const w = W[p];
      W[p] = 0;
      mark[p] = 0;
      if (Math.abs(w) < 1e-9) continue;
      if (packed) {
        const run = middle.runs[p];
        middle.weights.set(run, (middle.weights.get(run) ?? 0) + w);
      } else {
        curve.n += w * pw[p][0].value.n;
        curve.q += w * pw[p][0].value.q;
      }
      curve.v += w * pv[p];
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
    if (packed) {
      for (const [run, weight] of middle.weights) curve.m += weight * sampleAt(run, m, curve, weight);
    } else {
      while (done < ns && m >= mHi[done]) done++;
      curve.m = sampleAt(pw[done], m);
      for (let k = done; k < ns && m >= mLo[k]; k++) {
        const L = mHi[k] - mLo[k];
        const t = L > 0 ? S3((m - mLo[k]) / L) : 1;
        if (t > 0) curve.m += t * (sampleAt(pw[k + 1], m) - sampleAt(pw[k], m));
      }
    }
    curve.q = Math.max(0, curve.q);
    return o;
  };
  let iL = 0, iH = 0, x = 0, y = 0;
  /** the knots and link starts in place order: a knot's index, or -1 - a link's */
  const sq: number[] = [];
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
      sq.push(km.length);
      km.push(m);
      curves.push(curve!);
      ko.push(off);
      kn.push((kf.length - off) / 2);
      ke.push(eased);
    }
    if (node) {
      nodes[y] = curve!;
      no[y] = off;
      nn[y] = (kf.length - off) / 2;
      ne[y] = eased;
      sq.push(-1 - y);
      y++;
    }
  }
  // a knot clear of eases with its neighbours' mix and its metres on the line between them draws the same without it
  const mOf = (p: number) => (p >= 0 ? km[p] : start[-1 - p]), wOf = (p: number) => (p >= 0 ? curves[p] : nodes[-1 - p]);
  const sameMix = (a: number, b: number) => {
    const oa = a >= 0 ? ko[a] : no[-1 - a], na = a >= 0 ? kn[a] : nn[-1 - a], ob = b >= 0 ? ko[b] : no[-1 - b], nb = b >= 0 ? kn[b] : nn[-1 - b];
    if (na !== nb) return false;
    for (let i = 0; i < 2 * na; i++) if (kf[oa + i] !== kf[ob + i]) return false;
    return true;
  };
  const drop = new Uint8Array(km.length);
  let anchor = sq[0], dropped: number[] = [];
  for (let i = 1; i + 1 < sq.length; i++) {
    const p = sq[i], nx = sq[i + 1], m0 = mOf(anchor), dm = mOf(nx) - m0;
    const a = wOf(anchor), b = wOf(nx);
    const line = (x: number) => {
      const c = curves[x], t = (km[x] - m0) / dm;
      if (Math.abs(a.q + t * (b.q - a.q) - c.q) > 1e-6) return false;
      if (Math.abs(a.n + t * (b.n - a.n) - c.n) > 1e-6) return false;
      if (Math.abs(a.m + t * (b.m - a.m) - c.m) > M_STEP) return false;
      // With matching slots and no bends, pitch cancels and the metres test is tighter.
      if (!a.sources.length && !b.sources.length && !c.sources.length) return true;
      return thinPitches.every((units) => {
        const pitch = units * c.scale, left = offset(a, pitch);
        return Math.abs(left + t * (offset(b, pitch) - left) - offset(c, pitch)) <= 0.1;
      });
    };
    if (p >= 0 && !s.bends.has(km[p]) && !ke[p] && dm > 1e-9 && sameMix(p, anchor) && sameMix(p, nx) && line(p) && dropped.every(line)) {
      drop[p] = 1;
      dropped.push(p);
    } else (anchor = p), (dropped = []);
  }
  let w = 0;
  for (let k = 0; k < km.length; k++) if (!drop[k]) (km[w] = km[k]), (curves[w] = curves[k]), (ko[w] = ko[k]), (kn[w] = kn[k]), (ke[w] = ke[k]), w++;
  for (const a of [km, curves, ko, kn, ke]) a.length = w;
}
