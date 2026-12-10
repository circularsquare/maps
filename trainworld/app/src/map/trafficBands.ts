// Traffic-view rider-width bands (T-1799 stage 2, main-thread). Split from `lineBands.ts` so the
// main thread can compute traffic bands without importing the worker-only corridor/band builder.

import { BAND_RANGE, BAND_STRIDE, RECIPE, TRAFFIC_PICK_DIV, readSlotTable, sampleOnStroke, sectionKnots, strokeWalk, type SlotTable } from "./bandConstants";
import type { Anchor } from "./geo";

export { TRAFFIC_PICK_DIV };

export interface TrafficBands {
  /** per line stroke segment, 2: its band's shift at its start and end, line widths left of its direction */
  seg: Float32Array;
  /** per train sample, 2: its line's band's shift there, line widths left of its run's travel, and its metres (as `sampleBand`) */
  sample: Float32Array;
  /** per segment, `Strokes.band`'s layout for picking: the shifts over TRAFFIC_PICK_DIV, full width */
  pick: Int16Array;
}

interface TrafficStrokes { seg: Float32Array; colour: Uint32Array; edge: Uint32Array; stretch?: Float32Array; band?: Int16Array; knot?: Float32Array; count: number }

/** a table read once: its ribbons and line sections (`SlotTable`), each line's knots, and which lines read each ribbon */
interface Parsed extends SlotTable { table: Float32Array; knots: Map<number, Int32Array>; ribLines: Map<number, number[]> | null }

export interface TrafficBandsCache {
  table: Float32Array;
  seg: Float32Array;
  pick: Int16Array;
  sample: Float32Array;
  /** per (line, stretch) key (`wkey`), its riders' width */
  widthOf: Map<number, number>;
  sampleSlots: Map<number, [number, number]>;
  parsed: Parsed;
  placed: Map<number, Float64Array>;
}

export interface TrafficBandsPatch {
  was?: TrafficBandsCache | null;
  /** `net.patch.lines` triples (start, count, oldStart), or null when `net === was.net` */
  runs: Int32Array | null;
  /** `net.patch.lanes` / `stretches`, or null when `net === was.net` */
  lanesMoved: ReadonlySet<number> | null;
  stretchesMoved: ReadonlySet<number> | null;
  /** `net.lineTable`, `backBase`, `sampleStrokeBase` for matching train sample slots */
  lineTable: Float32Array;
  backBase: number;
  strokeBase?: Int32Array;
  /** per line colour: (start, end) segment index pairs in `L` */
  lineSpans: ReadonlyMap<number, readonly number[]>;
  /** receives the new cache for the next patched call */
  out?: { cache: TrafficBandsCache | null };
}

/** T-6060: a line's width is its riders' on each stretch, so a ribbon's slot is as wide as its line's stretch there */
const wkey = (line: number, stretch: number) => line * 65536 + stretch + 1;

let lastParsed: Parsed | null = null;
function parse(table: Float32Array): Parsed {
  if (lastParsed?.table === table) return lastParsed;
  return (lastParsed = { table, ...readSlotTable(table), knots: new Map(), ribLines: null });
}
const knotsOf = (p: Parsed, col: number) => {
  let k = p.knots.get(col);
  if (!k) p.knots.set(col, (k = sectionKnots(p.table, p.lines.get(col)!)));
  return k;
};
/** per ribbon, the lines whose sections read it */
const ribLinesOf = (p: Parsed) => {
  if (p.ribLines) return p.ribLines;
  const m = new Map<number, number[]>(), t = p.table;
  for (const [col, s] of p.lines) for (let r = 0; r < t[s]; r++) {
    const rib = t[s + 1 + r * RECIPE], v = m.get(rib);
    if (!v) m.set(rib, [col]);
    else if (v[v.length - 1] !== col) v.push(col);
  }
  return (p.ribLines = m);
};
/** ribbon `r`'s members as numbers, for comparing two tables */
const ribNums = (p: Parsed, r: number) => {
  const t = p.table, o = p.ribAt[r];
  let e = o + 1;
  for (let m = 0; m < t[o]; m++) e += 2 + t[e + 1];
  return t.subarray(o, e);
};
const sameNums = (a: Float32Array, b: Float32Array) => a.length === b.length && a.every((x, i) => Object.is(x, b[i]));

/**
 * The Traffic view's bands (T-1799 stage 2, T-6077): each segment's ends at their places among their line's knots
 * (`Strokes.knot`), each knot a mix of the ribbons it is in (`table`, ribbonSlots.ts), each ribbon's slots as wide as their
 * lines' riders on their stretch there (`width`, per segment, line widths), so a ribbon is their sum. `samples`,
 * `sampleStroke` and `anchor` as `NetworkBuffers`', `spans` its slots' bases (networkEval.ts `strokeSpans`). Null when no
 * line has a band.
 * T-4153: with `patch.was`, copies unchanged segments and train samples from the last build and recomputes only the lines
 * whose segments, widths, knots or ribbons changed.
 */
export function trafficBands(L: TrafficStrokes, width: Float32Array, samples: Float32Array, sampleStroke: Int32Array | undefined, spans: Int32Array, table?: Float32Array, anchor?: Anchor, patch?: TrafficBandsPatch): TrafficBands | null {
  const n = L.count, LB = L.band, knot = L.knot, stretch = L.stretch;
  const none = () => { if (patch?.out) patch.out.cache = null; return null; };
  if (!table || table.length < 2 || !LB || LB.length < n * BAND_STRIDE || !knot || knot.length < n * 2) return none();
  const P = parse(table);
  if (!P.lines.size) return none();
  const was = patch?.was ?? null, sameTable = was?.table === table;
  // each (line, stretch)'s width (one per stretch, `fillTrafficRange`), read from the segments every time: what changed of
  // it is what differs from the last build's, a (line, stretch) gone included
  const widthOf = new Map<number, number>();
  for (let i = 0, last = NaN; i < n; i++) {
    const key = wkey(L.colour[i], stretch?.[i] ?? 0);
    if (key !== last && !widthOf.has(key)) widthOf.set(key, width[i]);
    last = key;
  }
  const dirtyW = new Set<number>();
  if (was) {
    for (const [key, w] of widthOf) if (was.widthOf.get(key) !== w) dirtyW.add(key);
    for (const key of was.widthOf.keys()) if (!widthOf.has(key)) dirtyW.add(key);
  }

  // a ribbon's slots' places with these widths: per ribbon, the left edge of each slot from its left edge, and its width
  const placed = sameTable ? new Map(was!.placed) : new Map<number, Float64Array>();
  const placesOf = (r: number) => {
    let v = placed.get(r);
    if (v) return v;
    let o = P.ribAt[r];
    const K = table[o++];
    v = new Float64Array(K + 1);
    for (let m = 0; m < K; m++) {
      let w = 0;
      for (let s = 0; s < table[o + 1]; s++) w = Math.max(w, widthOf.get(wkey(table[o], table[o + 2 + s])) ?? 0);
      v[m + 1] = v[m] + w;
      o += 2 + table[o + 1];
    }
    placed.set(r, v);
    return v;
  };
  /** knot k of line `col`: its shift left of its stroke's travel, line widths */
  const knotValue = (col: number, k: number) => {
    const s = P.lines.get(col)!, x = knotsOf(P, col)[k];
    let v = 0;
    for (let i = 0; i < table[x]; i++) {
      const rc = s + 1 + table[x + 1 + 2 * i] * RECIPE, pl = placesOf(table[rc]), slot = table[rc + 1], W = pl[pl.length - 1];
      v += table[x + 2 + 2 * i] * table[rc + 2] * (W / 2 - (pl[slot] + pl[slot + 1]) / 2);
    }
    return v;
  };

  const out = new Float32Array(n * 2), pick = new Int16Array(n * BAND_STRIDE);
  const PK = 32767 / (BAND_RANGE * TRAFFIC_PICK_DIV);
  let any = false;
  /** line `col`'s shift at place `kc` among its knots (`Strokes.knot`): between knot ⌊kc⌋ and the next, as the Line view */
  const valueAt = (col: number, kc: number) => {
    if (!(kc >= 0) || !P.lines.has(col)) return 0;
    const kn = knotsOf(P, col).length, k = Math.floor(kc), t = kc - k;
    if (k >= kn) return 0;
    const v = knotValue(col, k);
    return t > 0 && k + 1 < kn ? v + (knotValue(col, k + 1) - v) * t : v;
  };
  /** segments [a, b) worked out */
  const compute = (a: number, b: number) => {
    for (let i = a; i < b; i++) {
      const col = L.colour[i], s0 = valueAt(col, knot[i * 2]), s1 = valueAt(col, knot[i * 2 + 1]);
      out[i * 2] = s0;
      out[i * 2 + 1] = s1;
      const o = i * BAND_STRIDE;
      pick[o] = Math.round(s0 * PK);
      pick[o + 1] = Math.round(s1 * PK);
      pick[o + 2] = pick[o + 3] = 0;
      pick[o + 4] = LB[o + 4];
      pick[o + 5] = LB[o + 5];
      if (s0 || s1) any = true;
    }
  };

  const outChangedLines = new Set<number>();
  if (was && patch) {
    // the lines on kept segments whose shifts may differ: those reading a ribbon whose widths changed (its places worked out
    // again before any segment reads them), and with another table, those whose knots or ribbons it holds differently
    const dirty = new Set<number>();
    if (!sameTable) {
      const wp = was.parsed, wt = wp.table, ribSame = new Map<number, boolean>();
      const sameRib = (r: number) => {
        let v = ribSame.get(r);
        if (v === undefined) ribSame.set(r, (v = r < wp.ribAt.length && sameNums(ribNums(P, r), ribNums(wp, r))));
        return v;
      };
      for (const [col, s] of P.lines) {
        const ws = wp.lines.get(col), len = table[s - 1];
        if (ws === undefined || wt[ws - 1] !== len || !sameNums(table.subarray(s, s + len), wt.subarray(ws, ws + len))) { dirty.add(col); continue; }
        for (let r = 0; r < table[s]; r++) if (!sameRib(table[s + 1 + r * RECIPE])) { dirty.add(col); break; }
      }
      for (const col of wp.lines.keys()) if (!P.lines.has(col)) dirty.add(col);
    }
    if (dirtyW.size) for (const [r, cols] of ribLinesOf(P)) {
      let o = P.ribAt[r] + 1, hit = false;
      for (let m = 0, K = table[o - 1]; m < K && !hit; m++) {
        for (let s = 0; s < table[o + 1] && !hit; s++) hit = dirtyW.has(wkey(table[o], table[o + 2 + s]));
        o += 2 + table[o + 1];
      }
      if (hit) {
        placed.delete(r);
        for (const col of cols) dirty.add(col);
      }
    }
    const R = patch.runs;
    if (R === null) (out.set(was.seg), pick.set(was.pick));
    else for (let k = 0; k < R.length; k += 3) {
      const st = R[k], cnt = R[k + 1], old = R[k + 2];
      if (old >= 0) {
        out.set(was.seg.subarray(old * 2, (old + cnt) * 2), st * 2);
        pick.set(was.pick.subarray(old * BAND_STRIDE, (old + cnt) * BAND_STRIDE), st * BAND_STRIDE);
      } else {
        compute(st, st + cnt);
        for (let i = st; i < st + cnt; i++) outChangedLines.add(L.colour[i]);
      }
    }
    for (const col of dirty) {
      const sp = patch.lineSpans.get(col);
      if (sp) for (let s = 0; s < sp.length; s += 2) compute(sp[s], sp[s + 1]);
      outChangedLines.add(col);
    }
    if (!any) for (let i = 0; i < out.length; i++) if (out[i]) { any = true; break; }
  } else compute(0, n);
  if (!any) return none();
  // T-6076: each train sample on its stroke, as the Line view's are (`sampleOnStroke`), with the Traffic view's shifts
  const ns = samples.length / 2, sample = new Float32Array(ns * 2);
  const projectSlot = (first: number, count: number, strokeBase: number) => {
    const w = strokeWalk(), qe = Math.min(ns, first + count);
    for (let q = first; q < qe; q++) {
      const rel = sampleStroke![q], f = rel + strokeBase;
      if (rel >= 0 && f < n) sampleOnStroke(L, w, f, samples, q, first, qe, out, sample, q * 2, anchor);
    }
  };
  const sampleSlots = new Map<number, [number, number]>();
  if (patch && sampleStroke) {
    const T = patch.lineTable, base = patch.backBase, sb = patch.strokeBase;
    for (let r = 0; r * 4 + 1 < T.length; r++) {
      const first = T[r * 4], c = T[r * 4 + 1];
      if (!(c > 0)) continue;
      const key = base > 0 && r >= base ? (r - base) * 2 + 1 : r * 2, line = key >> 1;
      sampleSlots.set(key, [first, c]);
      const ws = was?.sampleSlots.get(key);
      if (ws && ws[1] === c && !outChangedLines.has(line) && (!patch.lanesMoved || !patch.lanesMoved.has(line)) && (!patch.stretchesMoved || !patch.stretchesMoved.has(line))) {
        sample.set(was!.sample.subarray(ws[0] * 2, (ws[0] + c) * 2), first * 2);
      } else {
        projectSlot(first, c, sb ? sb[r] ?? 0 : 0);
      }
    }
  } else if (sampleStroke) {
    for (let u = 0; u < spans.length; u += 3) projectSlot(spans[u], spans[u + 1], spans[u + 2]);
  }
  if (patch?.out) patch.out.cache = { table, seg: out, pick, sample, widthOf, sampleSlots, parsed: P, placed };
  return { seg: out, sample, pick };
}
