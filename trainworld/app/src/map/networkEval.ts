// Main-thread CPU evaluators over `NetworkBuffers` (train positions, speed profiles, station
// lookups, platform shapes, line sampling, stroke spans) plus client-side `mergeNet`/`netIn`.
// Kept free of worker-only network builder and `lineBands.ts` imports.

import { FIXED_PITCH, bandAt as strokeBand, lineShiftPx, placeAlong, sameBands } from "./bandConstants";
import { anchor, kAtY } from "./geo";
import { carsOf, vehicleLengthM, DrawMap, SPEED_LEVEL, type DrawnEdge, type NetworkBuffers, type Strokes } from "./networkTypes";
import { metaAt, pathLength, phaseArriveS, phaseCount, phaseFirst, profileLine, profileRun, tripDrawn, tripSeconds, type ProfileMeta } from "./profiles";
import { PLATFORM_POINTS, type PlatformShape } from "./stationGeometry";
import { planStrokes } from "./strokePost";
import { otherRow, trainBounds, trainCentre, trainRowAt } from "./terminalBays";
import { putShownNet } from "./trackStrokes";
import { backBaseOf, backSlotOf, bendAt, lineAt, phaseAt, profileS, sampleSegment, TRAIN_EVAL_GLSL, trainFrame, trainFrameInto } from "./trainEval";

export { SPEED_LEVEL, backBaseOf, backSlotOf, bendAt, lineAt, phaseAt, profileS, TRAIN_EVAL_GLSL, trainFrame, trainFrameInto };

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
export function mergeNet(prev: NetworkBuffers | null, n: NetworkBuffers, service?: { phases: Float32Array; meta: ProfileMeta } | null): boolean {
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
  // (The walk finding removed edges requires both id sequences to ascend.)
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
      if (f === "bends" || f === "places") continue;
      if (f === "band" && kind === "lines") {
        if (!a.band || !b.band || a.band.length !== b.band.length || !sameBands(a.band, 0, b.band, 0, b.count, a.places ?? a.bends, b.places ?? b.bends)) bad.push("lines.band");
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

/** T-4243: a profile's speed at trip time `tau`, m/s, as `profileS` moves it: none before it leaves or once at its last stop. */
export function profileV(n: NetworkBuffers, profile: number, tau: number): number {
  const row = metaAt(n.meta, profile), first = phaseFirst(n.meta, row), count = phaseCount(n.meta, row);
  if (!count || tau < 0 || tau >= arriveS(n, profile)) return 0;
  const k = phaseAt(n, first, count, tau);
  const v = n.phases[k * 4 + 2], a = n.phases[k * 4 + 3];
  return Math.max(0, v + a * Math.max(0, tau - n.phases[k * 4]));
}

/** T-4243: the fastest a profile's train runs, m/s: the top of each phase, at its start or where the next one starts. */
export function profileTop(n: NetworkBuffers, profile: number): number {
  const row = metaAt(n.meta, profile), first = phaseFirst(n.meta, row), count = phaseCount(n.meta, row), ph = n.phases;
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
  const row = metaAt(n.meta, profile), count = phaseCount(n.meta, row);
  return count ? phaseArriveS(n.phases, phaseFirst(n.meta, row), count) : tripSeconds(n.meta, row);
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

/** The stored places as drawn (linePlace.ts): the network's table, the scale they are read at (`placeScale`), how closed bundles are, and the
 * local units a stored line width is drawn at (`closed` in it). `look`: whose of a point's rows (`placeAt`), Line view's when absent. */
export interface PlaceLook { table: Int16Array; scale: number; closed: number; width: number; look?: 0 | 1 }

/** How trains are drawn off their rails (`NetworkRenderer.trainLook`): with `place`, by their lines' stored places.
 * Else `bandM`: metres a line width is drawn, where its line's band shifts it (T-1799), by `band` per sample (the
 * Traffic view's own there), and `bandOn` how far its metres to the ribbon's middle are taken (T-2132). */
export interface TrainLook { bandM: number; band: Float32Array | undefined; bandOn: number; pitch: number; place: PlaceLook | null }

/** A trip's state at game time `t` (`dep` absolute): null if it is not on the track. `dx, dy`:
 * row direction there. No `look`: on its own rail. */
export function tripAt(n: NetworkBuffers, profile: number, dep: number, t: number, end = -Infinity, look?: TrainLook, bay?: ArrayLike<number>, bayAt = 0) {
  const tau = t - dep;
  const at = metaAt(n.meta, profile), tripS = tripSeconds(n.meta, at);
  // `end`: drawn until then, standing at the terminal for its next departure (T-206)
  if (!tripDrawn(tau, tripS, t, end) || !phaseCount(n.meta, at)) return null;
  const line = profileLine(profile), run = profileRun(profile);
  const s = profileS(n, profile, tau);
  const len = pathLength(n.meta, at);
  const raw = n.lineCars?.[line] ?? 8, count = Math.max(1, carsOf(raw));
  // T-3250: a return run on its own way back is drawn along it, as a run 0 of its own (`geo`, `gr`)
  const { geo, gr, d } = trainFrame(n, profile, s);
  const rowLen = n.lineTable[geo * 4 + 2];
  const trainM = Math.min(vehicleLengthM(raw), rowLen);
  const [pa, pb] = bay ? [bay[bayAt + 1], bay[bayAt + 3]] : [-1, -1];
  // the nearest its middle may come to either end of run 0 (T-3053), as the train shader clamps it
  const [lo, hi] = trainBounds(rowLen, gr, pa, pb, trainM);
  const other = otherRow(n.lineTable, backBaseOf(n.lineTable, n.meta), line, geo, gr, bay, bayAt);
  const point = (x: number) => pointAt(n, line, run, geo, gr, len, other, bay, bayAt, x, look);
  return { ...point(d), s, run, line, geo, gr, ex: 0, lo, hi, point, trainM, count };
}

function pointAt(n: NetworkBuffers, line: number, run: number, rowL: number, gr: number, runLen: number, other: number, bay: ArrayLike<number> | undefined, bayAt: number, d: number, look: TrainLook | undefined) {
  const evalRow = (r: number, x: number) => lineAt(n, r, x);
  const atAt = (x: number) => trainRowAt(n.lineTable, n.lineTail, line, run, rowL, gr, runLen, other, bay, bayAt, x, evalRow);
  const at = atAt(d), atB = atAt(d - 5), atF = atAt(d + 5);
  const row = at.pos, [x, y] = row;
  let dx = atF.pos[0] - atB.pos[0], dy = atF.pos[1] - atB.pos[1];
  let ox = 0, oy = 0;
  let len = Math.hypot(dx, dy);
  if (len > 1e-9) {
    const place = look?.place;
    // how far it moves, local units, and metres left of its row
    const shiftOf = (p: ReturnType<typeof atAt>) => {
      const own = gr === 0 ? p.pos[2] : -p.pos[2];
      if (!look) return { mx: 0, my: 0, left: own };
      if (place) {
        const [mx, my, share] = placeOf(n, place, p.row, p.d), stroke = look.band ? bandAt(n, look.band, p.row, p.d, FIXED_PITCH)[1] : own;
        return { mx: mx * place.width, my: my * place.width, left: own + (stroke - own) * share * place.closed };
      }
      const { bandM, band, bandOn, pitch } = look, [lw, m] = bandM && band ? bandAt(n, band, p.row, p.d, pitch) : [0, 0];
      return { mx: 0, my: 0, left: own + lineShiftPx(bandOn > 0 ? 1 : 0, lw * bandM, m * bandOn, bandM, 0, 1, 0, 1, bandM, 0) };
    };
    const kM = kAtY(y, n.anchor ?? anchor());
    const { mx, my, left: shift } = shiftOf(at), B = shiftOf(atB), F = shiftOf(atF), shB = B.left, shF = F.left;
    ox = mx;
    oy = my;
    // left of run 0's direction (local y points south, so left of (dx, dy) is (dy, -dx)), as the train shader's `shiftAt`
    if (shB !== shift || shF !== shift || place) {
      const nx = dy / len, ny = -dx / len;
      const sx = (atF.pos[0] + F.mx + nx * shF * kM) - (atB.pos[0] + B.mx + nx * shB * kM);
      const sy = (atF.pos[1] + F.my + ny * shF * kM) - (atB.pos[1] + B.my + ny * shB * kM);
      const sl = Math.hypot(sx, sy);
      if (sl > 1e-9) { dx = sx; dy = sy; len = sl; }
    }
    const k = shift * kM / len;
    ox += dy * k;
    oy -= dx * k;
  }
  return { x: x + ox, y: y + oy, dx, dy, row, way: at.way };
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
  return betweenSamples(n, line, d, (i) => {
    const on = strokeOf(n, line, i), slot = b[2 * i] ?? 0, metres = b[2 * i + 1] ?? 0;
    if (!pitch || !on || !n.lines.bends?.length) return [slot, metres];
    const fixed = strokeBand(n.lines.band!, on.seg, on.t);
    const live = strokeBand(n.lines.band!, on.seg, on.t, n.lines.bends, pitch);
    return [slot + on.sign * (live.slot - fixed.slot), metres + on.sign * (live.metres - fixed.metres)];
  });
}

/** A line's stored place at offset `d` along run 0 (`placeAt`'s numbers), as the train shader's `placeSample`. */
function placeOf(n: NetworkBuffers, place: PlaceLook, line: number, d: number): [number, number, number] {
  return betweenSamples(n, line, d, (i) => {
    const on = strokeOf(n, line, i);
    return on ? placeAlong(n.lines.band!, place.table, on.seg, on.t, place.scale, place.look) : [0, 0, 0];
  });
}

/** Where on its line's strokes sample `i` is (`sampleCurve`): the segment, how far along it, and -1 going against it. */
function strokeOf(n: NetworkBuffers, line: number, i: number) {
  const code = n.sampleCurve?.[2 * i];
  return code ? { seg: (n.sampleStrokeBase?.[line] ?? 0) + Math.abs(code) - 1, t: n.sampleCurve![2 * i + 1], sign: Math.sign(code) } : null;
}

function betweenSamples<T extends number[]>(n: NetworkBuffers, line: number, d: number, sample: (i: number) => T): T {
  if (n.lineTable[line * 4 + 1] < 2) return sample(n.lineTable[line * 4]);
  const [si, f] = sampleSegment(n, line, d), a = sample(si), z = sample(si + 1);
  return a.map((v, k) => v + (z[k] - v) * f) as T;
}

/** A close-up car's centre and bogies, matching the GPU's terminal clamp and 20 m pitch. */
export function trainCarAt(n: NetworkBuffers, at: NonNullable<ReturnType<typeof tripAt>>, car: number) {
  const { trainM: total, count: cars } = at, len = n.lineTable[at.geo * 4 + 2];
  const d = at.gr === 0 ? at.s : len - at.s;
  const centre = trainCentre(d, at.lo, at.hi) + at.ex;
  const carD = centre + (car + 0.5) * total / cars - total / 2;
  const half = Math.max(total / cars / 2, 1);
  const p = at.point(carD), b = at.point(carD - half), f = at.point(carD + half);
  return { ...p, carD, half, back: [b.x, b.y] as [number, number], front: [f.x, f.y] as [number, number], backWay: b.way, frontWay: f.way };
}
