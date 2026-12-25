// Fewer stroke instances per draw (T-1639, notes/T-1618.md): zoomed out, each network stroke set is
// drawn as a simplified copy whose runs of segments are merged where the merged segment strays from
// them by less than a fraction of a pixel; closer in, only the chunks whose box touches the view are
// drawn. Both keep the segments' order, which decides which line is drawn over which (T-190).

import { BAND_END, BAND_SHARE, BAND_STRIDE, bandDiffers, copyBands, joinBand, looksAt, newBand, placeRow, sameEnd } from "./bandConstants";
import { pxPerUnitAt } from "./geo";
import type { ViewPlanes } from "./gl";
import { placeLodError } from "./linePlace";
import { lineRampPx } from "./strokeWidth";
import { F_EASE, type Strokes } from "./networkTypes";

/** instances per culled chunk, and boxes per box of the next level up */
export const CHUNK = 16;
export const FAN = 8;
/** a merged run's speeds (the Speed view's colour) stay within this many km/h of its first's */
const SPEED_STEP = 10;
/** longest run simplified as one, which bounds Douglas-Peucker's worst case */
const MAX_RUN = 512;
// Local units a line width spans at the slot's part of a place and at its first three zooms. The slot's counts from zoom 13
// out, further the wider that is, so it is taken at 7: copies further out may stray more.
const LOD_KEY_SCALE = [7, 13, 14, 15].map(z => lineRampPx(z, 1, 1) / pxPerUnitAt(z));

/** Boxes (min x, min y, max x, max y, local units) in levels: level 0 one per chunk of CHUNK instances,
 * each level above one per FAN boxes of the one below, up to a level of at most FAN boxes. */
export type ChunkBoxes = Float32Array[];

/** `from` (T-4262): an earlier set's boxes, whose chunks wholly before segment `upTo` are these segments' too. */
export function chunkBoxes(seg: Float32Array, count: number, from?: { boxes: ChunkBoxes; upTo: number }): ChunkBoxes {
  const job = chunkBoxesLater(seg, count, from);
  while (!job.step(Infinity));
  return job.boxes;
}

/** `chunkBoxes` built in slices until `deadline` (performance.now ms), so a large set is not built in a draw frame (T-6946). */
export function chunkBoxesLater(seg: Float32Array, count: number, from?: { boxes: ChunkBoxes; upTo: number }): { boxes: ChunkBoxes; step: (deadline: number) => boolean } {
  const chunks = Math.max(1, Math.ceil(count / CHUNK));
  const l0 = new Float32Array(chunks * 4);
  const levels: ChunkBoxes = [l0];
  const kept = from ? Math.max(0, Math.min(Math.floor(Math.min(from.upTo, count) / CHUNK), from.boxes[0].length / 4, chunks)) : 0;
  if (kept) l0.set(from!.boxes[0].subarray(0, kept * 4));
  let c = kept;
  let below: Float32Array | null = null, up: Float32Array | null = null, g = 0;
  const step = (deadline: number): boolean => {
    if (!below) {
      for (; c < chunks; c++) {
        if (((c - kept) & 255) === 255 && performance.now() > deadline) return false;
        let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
        for (let i = c * CHUNK, e = Math.min(count, i + CHUNK) * 4; i * 4 < e; i++) {
          const o = i * 4;
          x0 = Math.min(x0, seg[o], seg[o + 2]);
          x1 = Math.max(x1, seg[o], seg[o + 2]);
          y0 = Math.min(y0, seg[o + 1], seg[o + 3]);
          y1 = Math.max(y1, seg[o + 1], seg[o + 3]);
        }
        l0[c * 4] = x0;
        l0[c * 4 + 1] = y0;
        l0[c * 4 + 2] = x1;
        l0[c * 4 + 3] = y1;
      }
      below = l0;
    }
    while (below.length / 4 > FAN) {
      const n = Math.ceil(below.length / 4 / FAN);
      if (!up) { up = new Float32Array(n * 4); g = 0; }
      for (; g < n; g++) {
        if ((g & 255) === 255 && performance.now() > deadline) return false;
        let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
        for (let k = g * FAN; k < Math.min(below.length / 4, (g + 1) * FAN); k++) {
          x0 = Math.min(x0, below[k * 4]);
          y0 = Math.min(y0, below[k * 4 + 1]);
          x1 = Math.max(x1, below[k * 4 + 2]);
          y1 = Math.max(y1, below[k * 4 + 3]);
        }
        up[g * 4] = x0;
        up[g * 4 + 1] = y0;
        up[g * 4 + 2] = x1;
        up[g * 4 + 3] = y1;
      }
      levels.push(up);
      below = up;
      up = null;
    }
    return true;
  };
  return { boxes: levels, step };
}

/** Ranges (start, count, ...) with each gap of `gap` instances or fewer drawn through, as one range */
export function mergeRanges(r: number[], gap: number): number[] {
  const out: number[] = [];
  for (let i = 0; i < r.length; i += 2) {
    const k = out.length;
    if (k && out[k - 2] + out[k - 1] >= r[i] - gap) out[k - 1] = r[i] + r[i + 1] - out[k - 2];
    else out.push(r[i], r[i + 1]);
  }
  return out;
}

export function boxVisibility(b: ArrayLike<number>, k: number, view: ViewPlanes, pad = 0) {
  const i = k * 4, x = (b[i] + b[i + 2]) / 2, y = (b[i + 1] + b[i + 3]) / 2;
  const dx = x - b[i] + pad, dy = y - b[i + 1] + pad;
  const { at, edges } = view;
  let sx = 0, sy = 0, sz = 0, radius = 0;
  if (at[3] > 0) {
    const tau = 2 * Math.PI, lon = (at[0] + x * at[2]) * tau + Math.PI;
    const psi = (0.5 - at[1] - y * at[2]) * tau;
    const e = Math.exp(psi), d = e * e + 1, cosLat = 2 * e / d;
    sx = Math.sin(lon) * cosLat;
    sy = (e * e - 1) / d;
    sz = Math.cos(lon) * cosLat;
    // Sphere distance per Mercator unit peaks nearest the equator, possibly inside the box.
    const scale = tau * at[2];
    const cosMax = 1 / Math.cosh(Math.max(0, Math.abs(psi) - dy * scale));
    // PROJECT_GLSL snaps beyond the polar caps. Keep a box reaching either discontinuity.
    const polar = Math.abs(psi) + dy * scale >= 1.5 * tau;
    radius = polar ? 2 : Math.min(2, Math.hypot(dx, dy) * scale * cosMax);
  }
  let inside = true;
  for (const p of edges) {
    const middle = p.x * x + p.y * y + p.sx * sx + p.sy * sy + p.sz * sz + p.offset;
    const reach = Math.abs(p.x) * dx + Math.abs(p.y) * dy + p.norm * radius;
    if (middle < -reach) return "outside";
    if (middle < reach) inside = false;
  }
  return inside ? "inside" : "partial";
}

/** A box wholly inside the view or at minLevel needs no finer tests. Null means all instances. */
export function visibleRanges(levels: ChunkBoxes, count: number, view: ViewPlanes, minLevel = 0): number[] | null {
  const out: number[] = [];
  let all = true;
  const emit = (start: number, end: number) => {
    const k = out.length;
    if (k && out[k - 2] + out[k - 1] >= start) out[k - 1] = end - out[k - 2];
    else out.push(start, end - start);
  };
  const visit = (level: number, k: number) => {
    const b = levels[level], span = CHUNK * FAN ** level, start = k * span, end = Math.min(count, start + span);
    if (start >= end) return;
    const visibility = boxVisibility(b, k, view);
    if (visibility === "outside") { all = false; return; }
    if (level <= minLevel || visibility === "inside") emit(start, end);
    else for (let c = k * FAN; c < Math.min(levels[level - 1].length / 4, (k + 1) * FAN); c++) visit(level - 1, c);
  };
  const top = levels.length - 1;
  for (let k = 0; k < levels[top].length / 4; k++) visit(top, k);
  return all ? null : out;
}

/** Per segment, the tolerance (local units) below which its start point may be dropped: Douglas-
 * Peucker's distance where the point splits its run, no more than the point that split before it,
 * so every tolerance's kept points are DP's at that tolerance. Infinity where a run starts: runs are
 * joined segments of one line or track, edge, level, flags, stretch and (within SPEED_STEP) speed.
 * Worked out from run start `a` until `deadline` (performance.now ms) has passed or the run start `end`
 * (`runBreak`) is reached: returns where it stopped, `end` once done. */
export function significance(s: Strokes, speed: Float32Array | null, sig: Float32Array, a = 0, deadline = Infinity, end = s.count): number {
  const n = s.count, seg = s.seg;
  const { band, places } = s, stack: number[] = [];
  for (let k = 0; a < end; k++) {
    if ((k & 255) === 255 && performance.now() > deadline) return a;
    let b = a + 1;
    for (; b < n && b - a < MAX_RUN; b++) {
      if (runBreak(s, b, a)) break;
      if (speed && Math.abs(speed[b] - speed[a]) > SPEED_STEP) break;
    }
    sig[a] = Infinity;
    // vertex v of the run: segment v's start, or for v = b the last segment's end
    const vx = (v: number) => (v < b ? seg[v * 4] : seg[v * 4 - 2]);
    const vy = (v: number) => (v < b ? seg[v * 4 + 1] : seg[v * 4 - 1]);
    stack.push(a, b, Infinity);
    while (stack.length) {
      const cap = stack.pop()!, hi = stack.pop()!, lo = stack.pop()!;
      if (hi - lo < 2) continue;
      const ax = vx(lo), ay = vy(lo), dx = vx(hi) - ax, dy = vy(hi) - ay, len2 = dx * dx + dy * dy;
      const rLo = places && band ? placeRow(band, lo, 0) : -1;
      const rHi = places && band ? placeRow(band, hi - 1, 1) : -1;
      let m = lo + 1, best = -1;
      for (let v = lo + 1; v < hi; v++) {
        const px = seg[v * 4] - ax, py = seg[v * 4 + 1] - ay;
        const t = len2 > 0 ? Math.max(0, Math.min(1, (px * dx + py * dy) / len2)) : 0;
        const ex = px - t * dx, ey = py - t * dy;
        let d = ex * ex + ey * ey;
        if (places && band) {
          const stray = placeLodError(places, rLo, placeRow(band, v, 0), rHi, t, LOD_KEY_SCALE, 1 - BAND_SHARE, looksAt(band, v, 0));
          if (stray) d = (Math.sqrt(d) + stray) ** 2;
        }
        if (d > best) { best = d; m = v; }
      }
      const sm = Math.min(Math.sqrt(best), cap);
      sig[m] = sm;
      stack.push(lo, m, sm, m, hi, sm);
    }
    a = b;
  }
  return end;
}

/** T-4274: whether a run of `significance` starts at segment `b` (0 < b < count) wherever the run before it began:
 * its own break from segment `b - 1` (those of speed and `MAX_RUN` depend on where the run began) */
export function runBreak(s: Strokes, b: number, a = b - 1): boolean {
  const { seg, band, places } = s, o = b * 4;
  if (Math.abs(seg[o] - seg[o - 2]) + Math.abs(seg[o + 1] - seg[o - 1]) > 1e-3) return true;
  if (s.colour[b] !== s.colour[a] || s.edge[b] !== s.edge[a] || s.level[b] !== s.level[a] || s.flags[b] !== s.flags[a]) return true;
  if (s.stretch && s.stretch[b] !== s.stretch[a]) return true;
  if (!band) return false;
  if (places) return !sameEnd(band, (b - 1) * BAND_STRIDE + BAND_END, band, b * BAND_STRIDE, places, places);
  // Even an easing confined to Traffic would become a chord if merged.
  return !!s.stretch && (bandDiffers(band, a, b, s.bends) || (s.flags[a] & F_EASE) !== 0);
}

/**
 * T-4274: an edit's set's `significance` from the last set's `old` (complete), `runs` the patch's (start, count, old start
 * or -1, `NetPatch`): copied over each kept run from a run start of both sets to the last run start inside it (a run's
 * tolerances depend only on its own segments, and the runs from a run start only on the segments from there), worked
 * out between. `copied`: those ranges (start, end, old start).
 */
export function patchSignificance(s: Strokes, speed: Float32Array | null, runs: Int32Array, old: Float32Array): { sig: Float32Array; copied: number[]; worked: number } {
  const n = s.count, sig = new Float32Array(n), copied: number[] = [], oldN = old.length;
  for (let k = 0; k < runs.length; k += 3) {
    const st = runs[k], c = runs[k + 1], o = runs[k + 2];
    if (o < 0 || c < 1) continue;
    let p = st;
    if (!((p === 0 || runBreak(s, p)) && old[o] === Infinity)) for (p++; p < st + c && !runBreak(s, p); p++);
    let q = st + c;
    if (!((q === n || runBreak(s, q)) && (o + c === oldN || old[o + c] === Infinity))) for (q--; q > p && !runBreak(s, q); q--);
    if (q <= p) continue;
    sig.set(old.subarray(o + p - st, o + q - st), p);
    copied.push(p, q, o + p - st);
  }
  let worked = 0, x = 0;
  for (let j = 0; j <= copied.length; j += 3) {
    const y = j < copied.length ? copied[j] : n;
    if (y > x) worked += significance(s, speed, sig, x, Infinity, y) - x;
    if (j < copied.length) x = copied[j + 1];
  }
  return { sig, copied, worked };
}

/** The strokes with every start point under `tol` dropped, each merged segment carrying its first
 * segment's values; `first` is that segment's index in `s`, for the per-segment arrays rewritten
 * later (the demand widths, the traffic marks). */
export function simplified(s: Strokes, sig: Float32Array, tol: number, speed: Float32Array | null): { strokes: Strokes; first: Uint32Array } {
  const out = simplifiedLater(s, sig, tol, speed);
  out.fill(0, out.strokes.count);
  return out;
}

/** `simplified`, its arrays filled by `fill(from, to)` (merged segments `from` to `to`), so the work
 * can be spread over several tasks (T-2403). */
export function simplifiedLater(s: Strokes, sig: Float32Array, tol: number, speed: Float32Array | null): { strokes: Strokes; first: Uint32Array; fill: (from: number, to: number) => void } {
  const n = s.count;
  let m = 0;
  for (let i = 0; i < n; i++) if (sig[i] > tol) m++;
  const first = new Uint32Array(m);
  for (let i = 0, k = 0; i < n; i++) if (sig[i] > tol) first[k++] = i;
  const out = mergedArrays(s, m, speed);
  return { strokes: out, first, fill: (from, to) => fillMerged(out, s, first, speed, from, to) };
}

/** a simplified copy's arrays for `m` merged segments of `s` */
function mergedArrays(s: Strokes, m: number, speed: Float32Array | null): Strokes {
  return { seg: new Float32Array(m * 4), colour: new Uint32Array(m), edge: new Uint32Array(m), level: new Float32Array(m), flags: new Float32Array(m), speed: speed ? new Float32Array(m) : undefined, dist: new Float32Array(s.dist.length ? m : 0), stretch: s.stretch ? new Float32Array(m) : undefined, lane: s.lane ? new Uint8Array(m * 2) : undefined, bends: s.bends, places: s.places, band: s.band ? newBand(m) : undefined, count: m };
}

/** merged segments `from` to `to` of a simplified copy `out` of `s` (`first`: each one's first segment) */
function fillMerged(out: Strokes, s: Strokes, first: Uint32Array, speed: Float32Array | null, from: number, to: number) {
  const m = out.count, n = s.count, { seg, colour, edge, level, flags } = out, sp = out.speed, lane = out.lane, stretch = out.stretch, band = out.band, dist = out.dist.length ? out.dist : null;
  for (let k = from; k < Math.min(to, m); k++) {
      const i = first[k], last = (k + 1 < m ? first[k + 1] : n) - 1;
      if (dist) dist[k] = s.dist[i];
      seg[k * 4] = s.seg[i * 4];
      seg[k * 4 + 1] = s.seg[i * 4 + 1];
      seg[k * 4 + 2] = s.seg[last * 4 + 2];
      seg[k * 4 + 3] = s.seg[last * 4 + 3];
      colour[k] = s.colour[i];
      edge[k] = s.edge[i];
      level[k] = s.level[i];
      flags[k] = s.flags[i];
      if (sp) sp[k] = speed![i];
      if (stretch) stretch[k] = s.stretch![i];
      if (lane) {
        lane[k * 2] = s.lane![i * 2];
        lane[k * 2 + 1] = s.lane![last * 2 + 1];
      }
      if (band) joinBand(band, k, s.band!, i, last);
  }
}

/**
 * T-4274: an edit's set's simplified copy at tolerance `tol` from the last set's (`old`, made from the significance
 * `patchSignificance` copied over `copied`): its merged segments over those ranges copied from the old copy's, the rest
 * made; `runs` (start, count, old start or -1) as a patch's, for the copy's buffers. Null when the old copy was made with
 * another kind of speed.
 */
export function patchSimplified(s: Strokes, sig: Float32Array, tol: number, speed: Float32Array | null, old: { strokes: Strokes; first: Uint32Array }, copied: readonly number[]): { strokes: Strokes; first: Uint32Array; runs: Int32Array } | null {
  const ob = old.strokes, of = old.first;
  if (!ob.speed !== !speed || !ob.lane !== !s.lane || !ob.stretch !== !s.stretch || !ob.band !== !s.band || !ob.places !== !s.places || !ob.dist.length !== !s.dist.length) return null;
  const n = s.count, firsts: number[] = [], runs: number[] = [];
  /** the old copy's first merged segment starting at or after old segment `v` */
  const lower = (v: number) => {
    let lo = 0, hi = of.length;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (of[mid] < v) lo = mid + 1; else hi = mid; }
    return lo;
  };
  let x = 0;
  for (let j = 0; j <= copied.length; j += 3) {
    const y = j < copied.length ? copied[j] : n, k0 = firsts.length;
    for (let i = x; i < y; i++) if (sig[i] > tol) firsts.push(i);
    if (firsts.length > k0) runs.push(k0, firsts.length - k0, -1);
    if (j === copied.length) break;
    const p = copied[j], q = copied[j + 1], op = copied[j + 2], a = lower(op), b = lower(op + q - p), k1 = firsts.length;
    for (let i = a; i < b; i++) firsts.push(of[i] - op + p);
    if (b > a) runs.push(k1, b - a, a);
    x = q;
  }
  const first = Uint32Array.from(firsts), out = mergedArrays(s, first.length, speed);
  for (let r = 0; r < runs.length; r += 3) {
    const k = runs[r], c = runs[r + 1], a = runs[r + 2];
    if (a < 0) { fillMerged(out, s, first, speed, k, k + c); continue; }
    out.seg.set(ob.seg.subarray(a * 4, (a + c) * 4), k * 4);
    out.colour.set(ob.colour.subarray(a, a + c), k);
    out.edge.set(ob.edge.subarray(a, a + c), k);
    out.level.set(ob.level.subarray(a, a + c), k);
    out.flags.set(ob.flags.subarray(a, a + c), k);
    if (out.dist.length) out.dist.set(ob.dist.subarray(a, a + c), k);
    if (out.speed) out.speed.set(ob.speed!.subarray(a, a + c), k);
    if (out.stretch) out.stretch.set(ob.stretch!.subarray(a, a + c), k);
    if (out.lane) out.lane.set(ob.lane!.subarray(a * 2, (a + c) * 2), k * 2);
    if (out.band) copyBands(out.band, k, ob.band!, a, c);
  }
  return { strokes: out, first, runs: Int32Array.from(runs) };
}
