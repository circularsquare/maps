// Main-thread CPU evaluators over `NetworkBuffers` (train positions, speed profiles, station
// lookups, platform shapes, line sampling, stroke spans) plus client-side `mergeNet`/`netIn`.
// Kept free of worker-only network builder and `lineBands.ts` imports.

import { FIXED_PITCH, bandAt as strokeBand, bandShiftAt, sameBands } from "./bandConstants";
import { anchor, kAtY } from "./geo";
import { TAIL_N, tailAt, tailBase } from "./lineTails";
import { DrawMap, SPEED_LEVEL, type DrawnEdge, type NetworkBuffers, type Strokes } from "./networkTypes";
import { META_PER_LINE, PHASE_EPS_S, profileLine, profileRun, tripDrawn } from "./profiles";
import { PLATFORM_POINTS, type PlatformShape } from "./stationGeometry";
import { planStrokes } from "./strokePost";
import { acrossAt, endClear } from "./terminalBays";
import { putShownNet } from "./trackStrokes";

export { SPEED_LEVEL };

/** A run profile's speed at `x` m along its path, km/h: the moving phase holding `x` (phases are
 * t, s, v, a, notes/T-040.md "Keyframes"; a stop's standing phase spans no distance). */
export function speedAt(ph: Float32Array, first: number, count: number, x: number): number {
  let lo = first, hi = first + count - 1;
  if (count <= 0) return 0;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (ph[mid * 4 + 1] <= x) lo = mid;
    else hi = mid - 1;
  }
  const s = ph[lo * 4 + 1], v = ph[lo * 4 + 2], a = ph[lo * 4 + 3];
  return Math.sqrt(Math.max(0, v * v + 2 * a * Math.max(0, x - s))) * 3.6;
}

/**
 * Rebuild a build sent as changes (`NetPatch`, T-1029) from `prev`: puts back its unchanged fields and
 * its edges' points from both; its new segments are written into the arrays it shares with `prev` when it
 * is drawn (`netIn`). False, changing nothing that matters, when `prev` is not the build the changes are to.
 */
export function mergeNet(prev: NetworkBuffers | null, n: NetworkBuffers, service?: { phases: Float32Array; meta: Float32Array } | null): boolean {
  const p = n.patch;
  if (!p) {
    if (n.checkStrokes) checkMergedStrokes(n, "whole");
    return true;
  }
  if (!prev || prev.serial !== p.base || prev.track.count !== p.oldTrack || prev.lines.count !== p.oldLines) return false;
  const from: Record<string, unknown> = { ...prev, ...(service ?? {}) };
  for (const k of p.same) if (from[k] === undefined) return false;
  const pts = new Map<number, Float32Array>();
  // T-4284: the edges taken out, read off the last build's ids beside these (both ascend, the model's order)
  const was = prev.edgePts.keys(), gone: number[] = [];
  let w = was.next(), last = -Infinity, ordered = true;
  for (const id of p.edgeIds) {
    const v = n.edgePts.get(id) ?? prev.edgePts.get(id);
    if (!v) return false;
    pts.set(id, v);
    if (!(id > last)) ordered = false;
    last = id;
    while (!w.done && w.value < id) { gone.push(w.value); w = was.next(); }
    if (!w.done && w.value === id) w = was.next();
  }
  for (; !w.done; w = was.next()) gone.push(w.value);
  const set = [...n.edgePts.keys()];
  const track = planStrokes("track", prev.track, n.track, p.modes.track, p.ranges.track, p.moves?.track, p.bendRanges?.track), lines = planStrokes("lines", prev.lines, n.lines, p.modes.lines, p.ranges.lines, p.moves?.lines, p.bendRanges?.lines);
  if (!track || !lines) return false;
  // T-4401: written only once `n` is drawn: until then the page still draws `prev` and reads its arrays (a state is
  // held for its trips, T-648, or staged until a train count takes effect, T-1071), and what the renderer makes of
  // them meanwhile (a zoom band's simplified copy) is carried into later networks. `prev`'s own write goes first.
  const deltaDraw = n.edgeDraw, goneDraw = p.edgeDrawGone;
  const drawChanged = !!(deltaDraw || goneDraw?.length);
  const before = prev.unwritten, check = n.checkStrokes ? `${p.modes.track}/${p.modes.lines}` : null;
  let done = false;
  n.unwritten = () => {
    if (done) return;
    done = true;
    n.unwritten = undefined;
    before?.();
    track.write();
    lines.write();
    if (drawChanged) {
      const base = prev.edgeDraw instanceof Map ? prev.edgeDraw : new Map(prev.edgeDraw);
      if (goneDraw) for (const id of goneDraw) base.delete(id);
      if (deltaDraw) for (const [id, d] of deltaDraw) base.set(id, d);
      n.edgeDraw = base.size ? base : undefined;
    }
    if (check) checkMergedStrokes(n, check);
  };
  for (const k of p.same) (n as unknown as Record<string, unknown>)[k] = from[k];
  n.edgePts = pts;
  if (drawChanged) {
    // T-5837: O(|dirty|) overlay while `prev` is still drawn; `n.unwritten` folds it into `prev.edgeDraw` in place at `netIn`
    const overlay = new Map<number, DrawnEdge | undefined>();
    if (goneDraw) for (const id of goneDraw) overlay.set(id, undefined);
    if (deltaDraw) for (const [id, d] of deltaDraw) overlay.set(id, d);
    n.edgeDraw = new DrawMap(prev.edgeDraw, overlay);
  } else {
    n.edgeDraw = prev.edgeDraw;
  }
  // (the last build's ids out of order: not known, and `gone` cannot be trusted)
  if (ordered && prev.serial !== undefined && gone.length + pts.size === prev.edgePts.size + set.filter((id) => !prev.edgePts.has(id)).length) n.edgeStep = { base: prev.serial, set, gone };
  n.track = track.strokes;
  n.lines = lines.strokes;
  return true;
}

/** T-4401: network `n` is drawn from now on, its strokes written into the arrays it shares with the last (`mergeNet`) */
export function netIn(n: NetworkBuffers) {
  n.unwritten?.();
  putShownNet(n);
}

/** `?patch=check`: the strokes as merged against those the worker made whole beside them (T-1381). */
function checkMergedStrokes(n: NetworkBuffers, modes: string) {
  const bad: string[] = [];
  for (const kind of ["track", "lines"] as const) {
    const a = n[kind], b = n.checkStrokes![kind];
    for (const f of Object.keys(b) as (keyof Strokes)[]) {
      if (f === "bends") continue;
      if (f === "band" && kind === "lines") {
        if (!a.band || !b.band || a.band.length !== b.band.length || !sameBands(a.band, 0, b.band, 0, b.count, a.bends, b.bends)) bad.push("lines.band");
        continue;
      }
      const x = a[f], y = b[f];
      if (!ArrayBuffer.isView(x) || !ArrayBuffer.isView(y)) { if (x !== y) bad.push(`${kind}.${f}`); continue; }
      let same = x.byteLength === y.byteLength;
      if (same) {
        const u = new Uint8Array(x.buffer, x.byteOffset, x.byteLength), v = new Uint8Array(y.buffer, y.byteOffset, y.byteLength);
        for (let i = 0; i < u.length && same; i++) same = u[i] === v[i];
      }
      if (!same) bad.push(`${kind}.${f}`);
    }
  }
  delete n.checkStrokes;
  if (bad.length) console.error(`T-1381 check: strokes posted as ${modes} differ from the whole ones in ${bad.join(", ")}`);
}

/** the same objects at every index */
export const sameRefs = (a: readonly unknown[] | undefined, b: readonly unknown[] | undefined) => {
  if (a === b) return true;
  if (!a || !b || a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
};

/** Runs (start, count, old start or -1) making `parts` (in order, `count` of each) from `old`. */
export function strokeRuns<P extends object>(parts: P[], count: (p: P) => number, old: P[] | undefined): Int32Array {
  // (T-4153: the same pieces in the same order are one run from the start)
  if (old && (parts === old || sameRefs(parts, old))) {
    let n = 0;
    for (const p of parts) n += count(p);
    return new Int32Array(n ? [0, n, 0] : []);
  }
  const at = new Map<P, number>();
  let o = 0;
  for (const p of old ?? []) at.set(p, o), (o += count(p));
  const runs: number[] = [];
  let n = 0;
  for (const p of parts) {
    const c = count(p);
    if (!c) continue;
    const from = at.get(p) ?? -1;
    const k = runs.length - 3;
    if (k >= 0 && (from < 0 ? runs[k + 2] < 0 : runs[k + 2] >= 0 && runs[k + 2] + runs[k + 1] === from)) runs[k + 1] += c;
    else runs.push(n, c, from);
    n += c;
  }
  return new Int32Array(runs);
}

// ---------------------------------------------------------------- trains on the CPU

/** The phase of a profile's `count` phases from `first` that trip time `tau` is in: the last one starting by then, else the first. */
export function phaseAt(n: NetworkBuffers, first: number, count: number, tau: number): number {
  let lo = first, hi = first + count - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (n.phases[mid * 4] <= tau + PHASE_EPS_S) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

/** Offset along a profile's run at trip time `tau`: the shader's arithmetic in float64. */
export function profileS(n: NetworkBuffers, profile: number, tau: number): number {
  const first = n.meta[profile * 4], count = n.meta[profile * 4 + 1];
  if (!count) return 0;
  const lo = phaseAt(n, first, count, tau);
  const t = n.phases[lo * 4], s = n.phases[lo * 4 + 1], v = n.phases[lo * 4 + 2], a = n.phases[lo * 4 + 3];
  let tt = Math.max(0, tau - t);
  if (a < 0) tt = Math.min(tt, v / -a);
  return s + v * tt + 0.5 * a * tt * tt;
}

/** T-4243: a profile's speed at trip time `tau`, m/s, as `profileS` moves it: none before it leaves or once at its last stop. */
export function profileV(n: NetworkBuffers, profile: number, tau: number): number {
  const first = n.meta[profile * 4], count = n.meta[profile * 4 + 1];
  if (!count || tau < 0 || tau >= arriveS(n, profile)) return 0;
  const k = phaseAt(n, first, count, tau);
  const v = n.phases[k * 4 + 2], a = n.phases[k * 4 + 3];
  return Math.max(0, v + a * Math.max(0, tau - n.phases[k * 4]));
}

/** T-4243: the fastest a profile's train runs, m/s: the top of each phase, at its start or where the next one starts. */
export function profileTop(n: NetworkBuffers, profile: number): number {
  const first = n.meta[profile * 4], count = n.meta[profile * 4 + 1], ph = n.phases;
  let top = 0;
  for (let k = first; k < first + count; k++) {
    const v = ph[k * 4 + 2], a = ph[k * 4 + 3];
    top = Math.max(top, v, k + 1 < first + count ? v + a * (ph[k * 4 + 4] - ph[k * 4]) : v);
  }
  return top;
}

/** T-2980: seconds into a profile's trip when it reaches its last stop (its turnaround is stood after
 * it, inside the trip's seconds): its last phase's stop, as the train shader's `arriveAt`. */
export function arriveS(n: NetworkBuffers, profile: number): number {
  const first = n.meta[profile * 4], count = n.meta[profile * 4 + 1];
  if (!count) return n.meta[profile * 4 + 2];
  const k = (first + count - 1) * 4, t = n.phases[k], v = n.phases[k + 2], a = n.phases[k + 3];
  return a < 0 ? t + v / -a : t;
}

const stationIndexes = new WeakMap<NetworkBuffers, Map<string, number>>();
/** A station id's place in the network's station buffers (`stationIds`), -1 for none. */
export function stationIndexOf(n: NetworkBuffers, id: string): number {
  let m = stationIndexes.get(n);
  if (!m) stationIndexes.set(n, (m = new Map(n.stationIds.map((s, i) => [s, i]))));
  return m.get(id) ?? -1;
}

/** Station `i`'s platform from the buffers: its middle, axis and bend, with its track's own line
 * (`line`) where the buffers have one. */
export function platformShapeAt(n: Pick<NetworkBuffers, "stationShape" | "stationAxis" | "stationLine">, i: number, line = true): PlatformShape {
  const s = n.stationShape, P2 = 2 * PLATFORM_POINTS, L = n.stationLine;
  return { mx: s?.[i * 4] ?? 0, my: s?.[i * 4 + 1] ?? 0, ax: n.stationAxis?.[i * 2] ?? 0, ay: n.stationAxis?.[i * 2 + 1] ?? 0, phi: s?.[i * 4 + 2] ?? 0, pts: line && L && L.length >= (i + 1) * P2 ? L.subarray(i * P2, (i + 1) * P2) : undefined };
}

/** The sample segment of a line (two or more samples) that offset `d` along run 0 is on: its first
 * sample's index, and how far along the segment `d` is, 0-1. */
function sampleSegment(n: NetworkBuffers, line: number, d: number): [number, number] {
  const first = n.lineTable[line * 4], count = n.lineTable[line * 4 + 1], len = n.lineTable[line * 4 + 2], step = n.lineTable[line * 4 + 3];
  const dd = Math.max(0, Math.min(len, d));
  const i0 = Math.min(Math.floor(dd / step), count - 2);
  const segLen = Math.max(1e-3, Math.min(step, len - i0 * step));
  return [first + i0, Math.max(0, Math.min(1, (dd - i0 * step) / segLen))];
}

/** Position (local units) at offset `d` along run 0 of a line. */
export function lineAt(n: NetworkBuffers, line: number, d: number): [number, number] {
  const first = n.lineTable[line * 4];
  if (n.lineTable[line * 4 + 1] < 2) return [n.samples[first * 2], n.samples[first * 2 + 1]];
  const [si, f] = sampleSegment(n, line, d);
  const [bx, by] = bendAt(n, si, f);
  return [n.samples[si * 2] + (n.samples[si * 2 + 2] - n.samples[si * 2]) * f + bx, n.samples[si * 2 + 1] + (n.samples[si * 2 + 3] - n.samples[si * 2 + 1]) * f + by];
}

/** T-4075: how far the track at `f` (0-1) between sample `si` and the next lies off the straight between them, local
 * units: between its bend points, the interval cut in equal parts (the train shader's `bendAt`). */
export function bendAt(n: Pick<NetworkBuffers, "sampleBend" | "bends">, si: number, f: number): [number, number] {
  const code = n.sampleBend?.[si] ?? 0, b = n.bends;
  if (!code || !b) return [0, 0];
  const m = code % 32, start = (code - m) / 32;
  const u = f * (m + 1), j = Math.min(Math.floor(u), m), g = u - j;
  const ax = j > 0 ? b[(start + j - 1) * 2] : 0, ay = j > 0 ? b[(start + j - 1) * 2 + 1] : 0;
  const cx = j < m ? b[(start + j) * 2] : 0, cy = j < m ? b[(start + j) * 2 + 1] : 0;
  return [ax + (cx - ax) * g, ay + (cy - ay) * g];
}

/** `lineAt` of row `line`, carried on past either end along the track beyond it (T-5459, `lineTail`), else straight on
 * (the train shader's `lineAtX`, T-2980). */
export function lineAtX(n: NetworkBuffers, line: number, d: number): [number, number] {
  const len = n.lineTable[line * 4 + 2], k = Math.min(20, len);
  if (k > 1e-3 && (d > len || d < 0)) {
    const past = d > len, [ax, ay] = lineAt(n, line, past ? len : 0), e = past ? d - len : -d;
    const t = n.lineTail, o = tailBase(line, past ? 1 : 0);
    if (t && (o + TAIL_N + 1) * 2 <= t.length && t[o * 2] > 0.5) {
      const [tx, ty] = tailAt(t, o, e);
      return [ax + tx, ay + ty];
    }
    const [bx, by] = lineAt(n, line, past ? len - k : k), f = e / k;
    return [ax + (ax - bx) * f, ay + (ay - by) * f];
  }
  return lineAt(n, line, d);
}

/** T-4153: the line table's slots that have samples, in the order of their first sample: (first, count, base) triples, `base`
 * what that slot's `sampleStroke` values other than -1 add up with to their segment in `lines` (0 with no `sampleStrokeBase`) */
export function strokeSpans(n: Pick<NetworkBuffers, "lineTable" | "sampleStrokeBase">): Int32Array {
  const T = n.lineTable, B = n.sampleStrokeBase, slots: number[] = [];
  for (let r = 0; r * 4 + 1 < T.length; r++) if (T[r * 4 + 1] > 0) slots.push(r);
  slots.sort((a, b) => T[a * 4] - T[b * 4]);
  const out = new Int32Array(slots.length * 3);
  slots.forEach((r, k) => {
    out[k * 3] = T[r * 4];
    out[k * 3 + 1] = T[r * 4 + 1];
    out[k * 3 + 2] = B ? B[r] ?? 0 : 0;
  });
  return out;
}

/** How far apart the two tracks are at offset `d` along run 0 of a line, 0-1 (`sampleLane`). */
function laneAt(n: NetworkBuffers, line: number, d: number): number {
  if (!n.sampleLane) return 1;
  const first = n.lineTable[line * 4];
  if (n.lineTable[line * 4 + 1] < 2) return n.sampleLane[first] ?? 1;
  const [si, f] = sampleSegment(n, line, d);
  return n.sampleLane[si] + (n.sampleLane[si + 1] - n.sampleLane[si]) * f;
}

/** A trip's state at game time `t` (`dep` absolute): null if it is not on the track. `dx, dy`:
 * run 0's direction there. `shiftM`: metres to the side of its direction of travel it keeps to (`keep`) on double
 * track, where the renderer draws it on its own track (T-658, `NetworkRenderer.laneShiftM`); `bandM`:
 * metres a line width is drawn, where its line's band shifts it (T-1799, `NetworkRenderer.bandShiftM`),
 * by `band` per sample (the Traffic view's own, `NetworkRenderer.sampleBand`), and `bandOn` how far its
 * metres to the ribbon's middle are taken (`NetworkRenderer.bandOn`, T-2132). `passM`: metres out to a
 * passing station's outer track, where its trains stop (T-2233, `NetworkRenderer.passShiftM`). */
export function tripAt(n: NetworkBuffers, profile: number, dep: number, t: number, end = -Infinity, shiftM = 0, bandM = 0, band = n.sampleBand, bandOn = 0, pitch = FIXED_PITCH, passM = 0, bay?: ArrayLike<number>, bayAt = 0): { x: number; y: number; s: number; run: number; line: number; geo: number; gr: number; dx: number; dy: number; shiftM: number; bandM: number; band?: Float32Array; bandOn: number; pitch: number; passM: number; ex: number; lo: number; hi: number; across: (x: number) => number } | null {
  const tau = t - dep;
  const tripS = n.meta[profile * 4 + 2];
  // `end`: drawn until then, standing at the terminal for its next departure (T-206)
  if (!tripDrawn(tau, tripS, t, end) || !n.meta[profile * 4 + 1]) return null;
  const line = profileLine(profile), run = profileRun(profile);
  const s = profileS(n, profile, tau);
  const len = n.meta[profile * 4 + 3];
  const trainM = trainLengthM(n, line);
  // T-3250: a return run on its own way back is drawn along it, as a run 0 of its own (`geo`, `gr`)
  const { geo, gr, d } = trainFrame(n, profile, s);
  const across = (x: number) => (bay ? acrossAt(bay, bayAt, gr, len, x, trainM) : 1);
  const [pa, pb] = bay ? [bay[bayAt + 1], bay[bayAt + 3]] : [-1, -1];
  // the nearest its middle may come to either end of run 0 (T-3053), as the train shader clamps it
  const lo = endClear(gr === 0 ? pa : pb, trainM), hi = len - endClear(gr === 0 ? pb : pa, trainM);
  return { ...pointAt(n, geo, d, gr, shiftM * across(d), bandM, band, bandOn, pitch), s, run, line, geo, gr, shiftM, bandM, band, bandOn, pitch, passM, ex: 0, lo, hi, across };
}

/** T-3250: the line table's slot of a line's return run where it takes its own way back (the clock
 * worker's second half of the table, after the `meta` lines), else -1. */
export function backSlotOf(table: ArrayLike<number>, meta: ArrayLike<number>, line: number): number {
  const lines = backBaseOf(table, meta);
  if (!lines || line >= lines) return -1;
  return table[(lines + line) * 4 + 1] >= 2 ? lines + line : -1;
}

/** T-3250: the lines in the line table when it has a second half of return runs' own slots, else 0
 * (the train shader's `u_back_base`). */
export function backBaseOf(table: ArrayLike<number>, meta: ArrayLike<number>): number {
  const lines = meta.length / META_PER_LINE;
  return lines > 0 && table.length >= lines * 8 ? lines : 0;
}

/** Where profile `p`'s train `s` m along its run is drawn: the line table's row (`geo`, its line or
 * its return run's own slot), the run it is drawn as (`gr`) and the offset along that row. */
export function trainFrame(n: Pick<NetworkBuffers, "lineTable" | "meta">, p: number, s: number): { geo: number; gr: number; d: number } {
  return trainFrameInto(n, p, s, { geo: 0, gr: 0, d: 0 });
}
/** `trainFrame` written into `out` (T-4370: the train guard asks it of every train in view each frame) */
export function trainFrameInto<T extends { geo: number; gr: number; d: number }>(n: Pick<NetworkBuffers, "lineTable" | "meta">, p: number, s: number, out: T): T {
  const line = profileLine(p), run = profileRun(p);
  const slot = run === 1 ? backSlotOf(n.lineTable, n.meta, line) : -1;
  if (slot >= 0) { out.geo = slot; out.gr = 0; out.d = s; } else { out.geo = line; out.gr = run; out.d = run === 0 ? s : n.meta[p * 4 + 3] - s; }
  return out;
}

/** A line's train as drawn, m: its cars at 20 m, a bus or boat as the train shader has it. */
function trainLengthM(n: NetworkBuffers, line: number): number {
  const raw = n.lineCars?.[line] ?? 8, cars = Math.max(1, raw);
  return Math.min(cars * (raw < 0 ? -raw * 20 : raw < 1 ? raw * 20 : 20), n.lineTable[line * 4 + 2]);
}

/** Position and direction used by both train and car picking, `shiftM` to the side trains keep to (`keep`). */
function pointAt(n: NetworkBuffers, line: number, d: number, run = 0, shiftM = 0, bandM = 0, band = n.sampleBand, bandOn = 0, pitch = FIXED_PITCH) {
  const [x, y] = lineAtX(n, line, d);
  const [bx, by] = lineAtX(n, line, d - 5), [fx, fy] = lineAtX(n, line, d + 5);
  const dx = fx - bx, dy = fy - by;
  let [ox, oy] = rightOf(n, line, d, y, dx, dy, run, shiftM);
  const len = Math.hypot(dx, dy);
  if (len > 1e-9) {
    // left of run 0's direction (local y points south, so left of (dx, dy) is (dy, -dx)), as the train shader's `shiftAt`
    const [lw, m] = bandM && band ? bandAt(n, band, line, d, pitch) : [0, 0];
    const t = n.sampleTrack ? sampleTrackAt(n, n.sampleTrack, line, d) : null, off = t ? (run === 0 ? t[0] : t[1]) : 0;
    const k = bandShiftAt(lw, m, off, t ? t[2] : 0, bandM, bandOn, 1) * kAtY(y, n.anchor ?? anchor()) / len;
    ox += dy * k;
    oy -= dx * k;
  }
  return { x: x + ox, y: y + oy, dx, dy };
}

/** A per-sample value of a line at offset `d` along run 0, between its samples. */
export function sampleValue(n: NetworkBuffers, v: Float32Array, line: number, d: number): number {
  const first = n.lineTable[line * 4];
  if (n.lineTable[line * 4 + 1] < 2) return v[first] ?? 1e9;
  const [si, f] = sampleSegment(n, line, d);
  return v[si] + (v[si + 1] - v[si]) * f;
}

/** A line's band at offset `d` along run 0 (`b`, 2 per sample): [shift, line widths left of it; metres to its ribbon's middle]. */
function bandAt(n: NetworkBuffers, b: Float32Array, line: number, d: number, pitch: number): [number, number] {
  const sample = (i: number): [number, number] => {
    const code = n.sampleCurve?.[2 * i], slot = b[2 * i] ?? 0, metres = b[2 * i + 1] ?? 0;
    if (!pitch || !code || !n.lines.bends?.length) return [slot, metres];
    const seg = (n.sampleStrokeBase?.[line] ?? 0) + Math.abs(code) - 1, t = n.sampleCurve![2 * i + 1];
    const fixed = strokeBand(n.lines.band!, seg, t);
    const live = strokeBand(n.lines.band!, seg, t, n.lines.bends, pitch);
    return [slot + Math.sign(code) * (live.slot - fixed.slot), metres + Math.sign(code) * (live.metres - fixed.metres)];
  };
  if (n.lineTable[line * 4 + 1] < 2) return sample(n.lineTable[line * 4]);
  const [si, f] = sampleSegment(n, line, d), a = sample(si), z = sample(si + 1);
  return [a[0] + (z[0] - a[0]) * f, a[1] + (z[1] - a[1]) * f];
}

/** T-4034: `sampleTrack` at offset `d` along run 0, between its samples: run 0's, run 1's and the band's share. */
function sampleTrackAt(n: NetworkBuffers, v: Float32Array, line: number, d: number): [number, number, number] {
  const first = n.lineTable[line * 4];
  if (n.lineTable[line * 4 + 1] < 2) return [v[first * 4] ?? 0, v[first * 4 + 1] ?? 0, v[first * 4 + 2] ?? 0];
  const [si, f] = sampleSegment(n, line, d);
  const at = (j: number) => v[si * 4 + j] + (v[si * 4 + 4 + j] - v[si * 4 + j]) * f;
  return [at(0), at(1), at(2)];
}

/** The shift to the side trains keep to, `keep` (local y points south, so right of (dx, dy) is (-dy, dx)). */
function rightOf(n: NetworkBuffers, line: number, d: number, y: number, dx: number, dy: number, run: number, shiftM: number): [number, number] {
  const len = Math.hypot(dx, dy);
  if (!shiftM || len < 1e-9) return [0, 0];
  const k = shiftM * laneAt(n, line, d) * kAtY(y, n.anchor ?? anchor()) * (run === 0 ? 1 : -1) * (n.keep ?? 1) / len;
  return [-dy * k, dx * k];
}

/** A close-up car's centre and bogies, matching the GPU's terminal clamp and 20 m pitch. */
export function trainCarAt(n: NetworkBuffers, at: NonNullable<ReturnType<typeof tripAt>>, car: number) {
  const raw = n.lineCars?.[at.line] ?? 8, cars = Math.max(1, raw);
  const len = n.lineTable[at.geo * 4 + 2], total = Math.min(cars * (raw < 0 ? -raw * 20 : raw < 1 ? raw * 20 : 20), len);
  const d = at.gr === 0 ? at.s : len - at.s;
  const centre = Math.max(at.lo, Math.min(Math.max(at.lo, at.hi), d)) + at.ex;
  const carD = centre + (car + 0.5) * total / cars - total / 2;
  const half = Math.max(total / cars / 2 - 0.5, 1);
  const p = pointAt(n, at.geo, carD, at.gr, at.shiftM * at.across(carD), at.bandM, at.band, at.bandOn, at.pitch);
  const [cx, cy] = lineAtX(n, at.geo, carD), ox = p.x - cx, oy = p.y - cy;
  const [bx, by] = lineAtX(n, at.geo, carD - half), [fx, fy] = lineAtX(n, at.geo, carD + half);
  return { ...p, back: [bx + ox, by + oy] as [number, number], front: [fx + ox, fy + oy] as [number, number] };
}
