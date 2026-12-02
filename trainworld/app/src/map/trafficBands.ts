// Traffic-view rider-width bands (T-1799 stage 2, main-thread). Split from `lineBands.ts` so the
// main thread can compute traffic bands without importing the worker-only corridor/band builder.

import { BAND_M_RANGE, BAND_RANGE, BAND_STRIDE, RECIPE, TRAFFIC_PICK_DIV } from "./bandConstants";

export { TRAFFIC_PICK_DIV };

export interface TrafficBands {
  /** per line stroke segment, 2: its band's shift at its start and end, line widths left of its direction */
  seg: Float32Array;
  /** per train sample, 2: its line's band's shift there, line widths left of run 0, and its metres (as `sampleBand`) */
  sample: Float32Array;
  /** per segment, `Strokes.band`'s layout for picking: the shifts over TRAFFIC_PICK_DIV, full width */
  pick: Int16Array;
}

interface TrafficStrokes { seg: Float32Array; colour: Uint32Array; edge: Uint32Array; band?: Int16Array; count: number }

interface ParsedCorridor {
  table: Float32Array;
  nRib: number;
  ribAt: Int32Array;
  recAt: number;
  nLin: number;
  recs: Map<number, number | number[]>;
  keyToRibs: Map<number, number | number[]>;
  ribToKeys: (number[] | undefined)[];
}

export interface TrafficBandsCache {
  table: Float32Array;
  seg: Float32Array;
  pick: Int16Array;
  sample: Float32Array;
  widthOf: Map<number, number>;
  sampleSlots: Map<number, [number, number]>;
  parsed: ParsedCorridor;
  placed: Map<number, Float64Array>;
}

export interface TrafficBandsPatch {
  was?: TrafficBandsCache | null;
  /** `net.patch.lines` triples (start, count, oldStart), or null when `net === was.net` */
  runs: Int32Array | null;
  /** lines whose `lineWidth` may have changed */
  widthMoved: ReadonlySet<number>;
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

const addOne = (m: Map<number, number | number[]>, k: number, v: number) => {
  const cur = m.get(k);
  if (cur === undefined) m.set(k, v);
  else if (typeof cur === "number") m.set(k, [cur, v]);
  else cur.push(v);
};

let lastParsedCorridor: ParsedCorridor | null = null;
function parseCorridor(table: Float32Array): ParsedCorridor {
  if (lastParsedCorridor && lastParsedCorridor.table === table) return lastParsedCorridor;
  let o = 0;
  const nRib = table[o++], ribAt = new Int32Array(nRib);
  const keyToRibs = new Map<number, number | number[]>();
  for (let r = 0; r < nRib; r++) {
    ribAt[r] = o;
    const K = table[o];
    for (let s = 0; s < K; s++) addOne(keyToRibs, table[o + 1 + 2 * s] * 67108864 + table[o + 2 + 2 * s], r);
    o += 1 + 2 * K;
  }
  const nRec = table[o++], recAt = o;
  o += nRec * RECIPE;
  const nLin = table[o++];
  const recs = new Map<number, number | number[]>();
  const ribToKeys: (number[] | undefined)[] = new Array(nRib);
  for (let r = 0; r < nLin; r++) {
    const recOff = o, line = table[o], edge = table[o + 1], key = line * 67108864 + edge;
    addOne(recs, key, recOff);
    const c = table[o + 5];
    o += 6;
    for (let k = 0; k < c; k++) {
      const nr = table[o + 1];
      for (let i = 0; i < nr; i++) {
        const rid = table[recAt + table[o + 2 + 2 * i] * RECIPE];
        let rk = ribToKeys[rid];
        if (!rk) ribToKeys[rid] = rk = [key];
        else if (rk[rk.length - 1] !== key) rk.push(key);
      }
      o += 2 + 2 * nr;
    }
  }
  return (lastParsedCorridor = { table, nRib, ribAt, recAt, nLin, recs, keyToRibs, ribToKeys });
}

let segLenScratch = new Float64Array(256);

/**
 * The Traffic view's bands (T-1799 stage 2): the Line view's ribbons and eases (`lineBands`, whose
 * recipes `table` holds), each band as wide as its line's riders (`width`, per segment, line widths),
 * so a ribbon is their sum. `samples`, `sampleStroke`, `sampleBand` and `sampleTrack` as `NetworkBuffers`', `spans` its slots'
 * bases (networkEval.ts `strokeSpans`). Null when no line has a band.
 * T-4153: with `patch.was`, copies unchanged segments and train samples from the last build and
 * recomputes only runs whose segments, widths or corridor recipes changed.
 */
export function trafficBands(L: TrafficStrokes, width: Float32Array, samples: Float32Array, sampleStroke: Int32Array | undefined, spans: Int32Array, table?: Float32Array, sampleBand?: Float32Array, sampleTrack?: Float32Array, patch?: TrafficBandsPatch): TrafficBands | null {
  const n = L.count, seg = L.seg;
  if (!table || table.length < 3 || !L.band || L.band.length < n * BAND_STRIDE) {
    if (patch?.out) patch.out.cache = null;
    return null;
  }
  const parsed = parseCorridor(table);
  if (!parsed.nLin) {
    if (patch?.out) patch.out.cache = null;
    return null;
  }
  const { ribAt, recAt, recs } = parsed;
  const was = patch?.was ?? null;
  const sameTable = !!was && was.table === table;
  const widthOf = was ? new Map(was.widthOf) : new Map<number, number>();
  const dirtyWidths = new Set<number>();

  if (was && patch) {
    // update widths only for lines whose riders moved or that have new segments
    const wLines = new Set<number>(patch.widthMoved);
    if (patch.runs) {
      for (let k = 0; k < patch.runs.length; k += 3) {
        if (patch.runs[k + 2] >= 0) continue;
        const a = patch.runs[k], b = a + patch.runs[k + 1];
        for (let i = a; i < b; ) {
          const col = L.colour[i];
          wLines.add(col);
          let j = i + 1;
          while (j < b && L.colour[j] === col) j++;
          i = j;
        }
      }
    }
    for (const col of wLines) {
      const sp = patch.lineSpans.get(col);
      if (!sp) continue;
      const seen = new Set<number>();
      for (let s = 0; s < sp.length; s += 2) {
        const a = sp[s], b = sp[s + 1];
        for (let i = a; i < b; ) {
          const e = L.edge[i], key = col * 67108864 + e;
          if (!seen.has(e)) {
            seen.add(e);
            const nw = width[i];
            if (widthOf.get(key) !== nw) {
              widthOf.set(key, nw);
              dirtyWidths.add(key);
            }
          }
          let j = i + 1;
          while (j < b && L.edge[j] === e && L.colour[j] === col) j++;
          i = j;
        }
      }
    }
  } else {
    for (let i = 0; i < n; ) {
      const col = L.colour[i], e = L.edge[i], key = col * 67108864 + e;
      if (!widthOf.has(key)) widthOf.set(key, width[i]);
      let j = i + 1;
      while (j < n && L.edge[j] === e && L.colour[j] === col) j++;
      i = j;
    }
  }

  // a ribbon's slots' places with these widths: per ribbon, its slots' middles from its middle and
  // the left edge of each slot (cumulative), lazily
  const placed = sameTable ? new Map(was!.placed) : new Map<number, Float64Array>();
  const dirtyRibs = new Set<number>();
  if (sameTable) {
    for (const key of dirtyWidths) {
      const ribs = parsed.keyToRibs.get(key);
      if (ribs === undefined) continue;
      if (typeof ribs === "number") { dirtyRibs.add(ribs); placed.delete(ribs); }
      else for (const r of ribs) { dirtyRibs.add(r); placed.delete(r); }
    }
  }
  const placesOf = (rid: number) => {
    let v = placed.get(rid);
    if (v) return v;
    const b = ribAt[rid], K = table[b];
    // v[s]: slot s's left side from the ribbon's left edge; v[K]: the ribbon's width
    v = new Float64Array(K + 1);
    for (let s = 0; s < K; s++) v[s + 1] = v[s] + (widthOf.get(table[b + 1 + 2 * s] * 67108864 + table[b + 2 + 2 * s]) ?? 0);
    placed.set(rid, v);
    return v;
  };
  const valueOf = (rc: number) => {
    const x = recAt + rc * RECIPE;
    const v = placesOf(table[x]), slot = table[x + 1], W = v[v.length - 1];
    return table[x + 2] * (W / 2 - (v[slot] + v[slot + 1]) / 2);
  };

  const out = new Float32Array(n * 2), pick = new Int16Array(n * BAND_STRIDE), LB = L.band;
  const P = 32767 / (BAND_RANGE * TRAFFIC_PICK_DIV);
  let any = false;
  const fs: number[] = [], vs: number[] = [];
  const computeRun = (i0: number, i1: number, list: number | number[] | undefined, clearMissing: boolean) => {
    if (list === undefined) {
      if (clearMissing) {
        out.fill(0, i0 * 2, i1 * 2);
        pick.fill(0, i0 * BAND_STRIDE, i1 * BAND_STRIDE);
      }
      return;
    }
    let rec: number;
    if (typeof list === "number") {
      rec = list;
    } else {
      // which way the run goes: its first point nearer the edge's a end than its last
      const ax0 = seg[i0 * 4], ay0 = seg[i0 * 4 + 1], ax1 = seg[(i1 - 1) * 4 + 2], ay1 = seg[(i1 - 1) * 4 + 3];
      rec = list[0];
      for (const x of list) {
        const dir = table[x + 2], ax = table[x + 3], ay = table[x + 4];
        const fromA = Math.hypot(ax0 - ax, ay0 - ay) <= Math.hypot(ax1 - ax, ay1 - ay);
        if ((dir === 0) === fromA) rec = x;
      }
    }
    const c = table[rec + 5];
    fs.length = vs.length = 0;
    for (let k = 0, y = rec + 6; k < c; k++) {
      const nr = table[y + 1];
      let v = 0;
      for (let i = 0; i < nr; i++) v += valueOf(table[y + 2 + 2 * i]) * table[y + 3 + 2 * i];
      fs.push(table[y]);
      vs.push(v);
      y += 2 + 2 * nr;
    }
    const segCount = i1 - i0;
    if (segLenScratch.length < segCount) segLenScratch = new Float64Array(Math.max(256, segCount * 2));
    let len = 0;
    for (let i = i0; i < i1; i++) {
      const l = Math.hypot(seg[i * 4 + 2] - seg[i * 4], seg[i * 4 + 3] - seg[i * 4 + 1]);
      segLenScratch[i - i0] = l;
      len += l;
    }
    let fk = 1;
    const flen = fs.length;
    const value = (f: number) => {
      if (f <= fs[0]) return vs[0];
      while (fk < flen && f > fs[fk]) fk++;
      if (fk < flen) {
        const d = fs[fk] - fs[fk - 1];
        return d > 0 ? vs[fk - 1] + (vs[fk] - vs[fk - 1]) * ((f - fs[fk - 1]) / d) : vs[fk];
      }
      return vs[flen - 1];
    };
    let at = 0;
    for (let i = i0; i < i1; i++) {
      const l = segLenScratch[i - i0];
      const s0 = value(len > 0 ? at / len : 0), s1 = value(len > 0 ? (at + l) / len : 1);
      at += l;
      out[i * 2] = s0;
      out[i * 2 + 1] = s1;
      pick[i * BAND_STRIDE] = Math.round(s0 * P);
      pick[i * BAND_STRIDE + 1] = Math.round(s1 * P);
      pick[i * BAND_STRIDE + 4] = LB[i * BAND_STRIDE + 4];
      pick[i * BAND_STRIDE + 5] = LB[i * BAND_STRIDE + 5];
      if (s0 || s1) any = true;
    }
  };

  const outChangedLines = new Set<number>();
  if (was && patch) {
    // bulk-copy kept segments from the last build
    if (patch.runs === null) {
      out.set(was.seg);
      pick.set(was.pick);
    } else {
      for (let k = 0; k < patch.runs.length; k += 3) {
        const st = patch.runs[k], cnt = patch.runs[k + 1], old = patch.runs[k + 2];
        if (old >= 0) {
          out.set(was.seg.subarray(old * 2, (old + cnt) * 2), st * 2);
          pick.set(was.pick.subarray(old * BAND_STRIDE, (old + cnt) * BAND_STRIDE), st * BAND_STRIDE);
        } else {
          for (let i = st, end = st + cnt; i < end; ) {
            const col = L.colour[i], e = L.edge[i];
            let i0 = i, i1 = i + 1;
            while (i0 > 0 && L.edge[i0 - 1] === e && L.colour[i0 - 1] === col) i0--;
            while (i1 < n && L.edge[i1] === e && L.colour[i1] === col) i1++;
            computeRun(i0, i1, recs.get(col * 67108864 + e), false);
            outChangedLines.add(col);
            i = i1;
          }
        }
      }
    }
    // find (line, edge) runs whose band shift changed on kept segments
    const dirtyRunKeys = new Set<number>();
    if (sameTable) {
      for (const rid of dirtyRibs) {
        const rk = parsed.ribToKeys[rid];
        if (rk) for (const key of rk) dirtyRunKeys.add(key);
      }
    } else {
      const wt = was.table, wp = was.parsed, wRecAt = wp.recAt, wRibAt = wp.ribAt, wPlaced = was.placed, wWidth = was.widthOf;
      const wasValueOf = (rc: number) => {
        const x = wRecAt + rc * RECIPE, rid = wt[x];
        let v = wPlaced.get(rid);
        if (!v) {
          const b = wRibAt[rid], K = wt[b];
          v = new Float64Array(K + 1);
          for (let s = 0; s < K; s++) v[s + 1] = v[s] + (wWidth.get(wt[b + 1 + 2 * s] * 67108864 + wt[b + 2 + 2 * s]) ?? 0);
          wPlaced.set(rid, v);
        }
        const slot = wt[x + 1], W = v[v.length - 1];
        return wt[x + 2] * (W / 2 - (v[slot] + v[slot + 1]) / 2);
      };
      const sameRec = (a: number | number[], b: number | number[] | undefined): boolean => {
        if (typeof a !== "number" || typeof b !== "number") return false;
        const c = table[a + 5];
        if (c !== wt[b + 5]) return false;
        for (let k = 0, ya = a + 6, yb = b + 6; k < c; k++) {
          if (table[ya] !== wt[yb]) return false;
          const nra = table[ya + 1], nrb = wt[yb + 1];
          let va = 0, vb = 0;
          for (let i = 0; i < nra; i++) va += valueOf(table[ya + 2 + 2 * i]) * table[ya + 3 + 2 * i];
          for (let i = 0; i < nrb; i++) vb += wasValueOf(wt[yb + 2 + 2 * i]) * wt[yb + 3 + 2 * i];
          if (va !== vb) return false;
          ya += 2 + 2 * nra;
          yb += 2 + 2 * nrb;
        }
        return true;
      };
      for (const [key, r] of recs) if (!sameRec(r, wp.recs.get(key))) dirtyRunKeys.add(key);
      for (const key of wp.recs.keys()) if (!recs.has(key)) dirtyRunKeys.add(key);
    }
    if (dirtyRunKeys.size) {
      const dirtyLines = new Set<number>();
      for (const key of dirtyRunKeys) dirtyLines.add(Math.floor(key / 67108864));
      for (const col of dirtyLines) {
        const sp = patch.lineSpans.get(col);
        if (!sp) continue;
        for (let s = 0; s < sp.length; s += 2) {
          const a = sp[s], b = sp[s + 1];
          for (let i = a; i < b; ) {
            const e = L.edge[i];
            let j = i + 1;
            while (j < b && L.edge[j] === e && L.colour[j] === col) j++;
            const key = col * 67108864 + e;
            if (dirtyRunKeys.has(key)) {
              computeRun(i, j, recs.get(key), true);
              outChangedLines.add(col);
            }
            i = j;
          }
        }
      }
    }
    if (!any) for (let i = 0; i < out.length; i++) if (out[i]) { any = true; break; }
  } else {
    for (let i = 0; i < n; ) {
      const col = L.colour[i], e = L.edge[i];
      let j = i + 1;
      while (j < n && L.edge[j] === e && L.colour[j] === col) j++;
      computeRun(i, j, recs.get(col * 67108864 + e), false);
      i = j;
    }
  }
  if (!any) {
    if (patch?.out) patch.out.cache = null;
    return null;
  }
  // a train sample's run is its stroke's (the first segment of its path entry); where it is along
  // the run, by walking the run's segments forwards with the line's samples
  const ns = samples.length / 2, sample = new Float32Array(ns * 2), MU = BAND_M_RANGE / 32767;
  const projectSlot = (first: number, count: number, strokeBase: number) => {
    let curI0 = 0, curI1 = 0, s = 0;
    for (let q = first, qe = Math.min(ns, first + count); q < qe; q++) {
      const rel = sampleStroke![q], f = rel + strokeBase;
      if (rel < 0 || f >= n) continue;
      if (f < curI0 || f >= curI1) {
        const e = L.edge[f], c = L.colour[f];
        curI0 = f;
        while (curI0 > 0 && L.edge[curI0 - 1] === e && L.colour[curI0 - 1] === c) curI0--;
        curI1 = f + 1;
        while (curI1 < n && L.edge[curI1] === e && L.colour[curI1] === c) curI1++;
        s = curI0;
      }
      const x = samples[q * 2], y = samples[q * 2 + 1];
      for (;;) {
        const ax = seg[s * 4], ay = seg[s * 4 + 1], dx = seg[s * 4 + 2] - ax, dy = seg[s * 4 + 3] - ay, l2 = dx * dx + dy * dy;
        const t = l2 > 0 ? ((x - ax) * dx + (y - ay) * dy) / l2 : 0;
        if (t > 1 && s < curI1 - 1) {
          s++;
          continue;
        }
        const u = Math.max(0, Math.min(1, t));
        sample[q * 2] = out[s * 2] + (out[s * 2 + 1] - out[s * 2]) * u;
        // (a train on its own track of a piece drawn track by track is placed from the centre line, its stroke from its track:
        // its metres are the Line view's, which the ribbons share)
        sample[q * 2 + 1] = sampleTrack && sampleBand && sampleTrack[q * 4 + 2] > 0 ? sampleBand[q * 2 + 1] : (LB[s * BAND_STRIDE + 4] + (LB[s * BAND_STRIDE + 5] - LB[s * BAND_STRIDE + 4]) * u) * MU;
        break;
      }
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
  if (patch?.out) patch.out.cache = { table, seg: out, pick, sample, widthOf, sampleSlots, parsed, placed };
  return { seg: out, sample, pick };
}
