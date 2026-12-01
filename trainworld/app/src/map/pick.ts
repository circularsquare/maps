// What is under the pointer. The network is on our own canvas, so MapLibre's queryRenderedFeatures
// cannot see it; this projects the network with the overlay's camera. Within each layer the
// last drawn object containing the pointer wins, matching the visible stacking.
// Trains beat stations (a train is drawn over the station it stands at; Anita, T-085) beat
// lines beat junctions beat track (SPEC 8), blueprint track and its lines above built track and
// its lines (T-695). Clicking the line already
// selected selects the track under it instead. Strokes, trains and stations are first narrowed to
// those near the pointer in local units (T-180, T-724), so a pick costs well under a millisecond.

import { clock } from "../game/clock";
import { world } from "../game/world";
import type { Selection } from "../game/types";
import { carsOf, F_BLUEPRINT, profileS, trainCarAt, trainFrame, tripAt, type NetworkBuffers } from "./network";
import { BAY_STRIDE } from "./terminalBays";
import type { Overlay } from "./overlay";
import { CellLevels } from "./cellIndex";
import { LOT_STRIDE } from "./facilityPlace";
import { BAND_M_RANGE, BAND_RANGE, BAND_STRIDE } from "./lineBands";
import { floorAt } from "./buildingFloors";
import { buildingMembersById } from "../game/buildingView";
import { hidden, nodeOff, pickSkip } from "./visibility";
import { profileLine } from "./profiles";
import { movePlanStationAt } from "./movePlan";
import { timed } from "../game/stepTimes";

export const SLOP_PX = 7;
/** projected points, reused (topSeg runs over every segment on each pointer move) */
const SCRATCH = new Float64Array(6);

/**
 * The pointer in local units, and local units per CSS px with a quarter to spare (T-180), when the
 * camera has no perspective: local units are mercator, so screen position is then an affine
 * function of them, the same scale every way. Null with perspective (the map cannot be pitched
 * now) or no camera; `topSeg` then projects every segment.
 */
export function pointerLocal(ov: Overlay, px: number, py: number): [number, number, number] | null {
  const m = ov.camMatrix;
  if (!m) return null;
  // on the globe (T-033) the camera is affine only near a point: taken round the pointer's own
  // place, close enough for the narrowing within a few slops
  let x0 = 0, y0 = 0;
  if (ov.globe) {
    const at = ov.screenToLocal(px, py);
    if (!at) return null;
    [x0, y0] = at;
  } else if (m[3] !== 0 || m[7] !== 0) return null;
  const L = 1000, p = SCRATCH;
  ov.toScreenInto(x0, y0, p, 0);
  ov.toScreenInto(x0 + L, y0, p, 2);
  ov.toScreenInto(x0, y0 + L, p, 4);
  const a = (p[2] - p[0]) / L, d = (p[3] - p[1]) / L, b = (p[4] - p[0]) / L, e = (p[5] - p[1]) / L;
  const det = a * e - b * d;
  const pxPerUnit = Math.min(Math.hypot(a, d), Math.hypot(b, e));
  if (!det || !Number.isFinite(det) || !(pxPerUnit > 0)) return null;
  const sx = px - p[0], sy = py - p[1];
  return [x0 + (e * sx - b * sy) / det, y0 + (a * sy - d * sx) / det, 1.25 / pxPerUnit];
}


/** A stroke set's grid (T-724); until it is built in idle time, queries scan every segment. */
const grids = new WeakMap<Float32Array, { count: number; levels: CellLevels }>();
/** the candidate indices of the last `segsNear`, highest first */
let NEAR = new Int32Array(1024);
/** per stroke set, its last query and answer: a pointer move asks the same set at the same point
 * several times (the cursor's pick, the tag's pick, the tag's own segment; T-630) */
const lastNear = new WeakMap<Float32Array, { count: number; lx: number; ly: number; reach: number; m: number; idx: Int32Array }>();
/** scratch marks for ordering many candidates without a sort */
let MARK = new Uint8Array(0);
/** the widest drawn line of a width array (topSeg's reach), worked out once per array */
const widest = new WeakMap<Float32Array, number>();

/** T-1030: the grids built for the network drawn before an edit, carried over to the one after it
 * (posted as changes to it, `NetPatch`) instead of built again. */
export function carryGrids(was: NetworkBuffers | null, n: NetworkBuffers, check = false) {
  const p = n.patch;
  if (!was || !p || was.serial !== p.base) return;
  for (const [name, a, b, runs] of [["track", was.track, n.track, p.track], ["lines", was.lines, n.lines, p.lines]] as const) timed("net.grids." + name, () => {
    const g = grids.get(a.seg);
    if (!g || g.count !== a.count || grids.has(b.seg)) return;
    const seg = b.seg;
    const levels = CellLevels.carried(g.levels, runs, () => seg, b.count);
    grids.set(seg, { count: b.count, levels });
    const bad = check ? levels.verify() : [];
    if (bad.length) console.error(`T-1030 check: the ${name} pick grid carried over differs from one built anew at ${bad.join(", ")}`);
  });
}

/** Every segment whose box comes within `reach` (local units) of (lx, ly), into NEAR highest index
 * first, perhaps with others; their number, or -1 when the caller is to scan them all. */
function segsNear(seg: Float32Array, count: number, lx: number, ly: number, reach: number): number {
  const was = lastNear.get(seg);
  if (was && was.count === count && was.lx === lx && was.ly === ly && was.reach === reach) {
    if (NEAR.length < was.m) NEAR = new Int32Array(was.idx.length);
    NEAR.set(was.idx.subarray(0, was.m));
    return was.m;
  }
  let g = grids.get(seg);
  if (!g || g.count !== count) grids.set(seg, (g = { count, levels: new CellLevels(() => seg, count) }));
  const lv = g.levels;
  const grid = timed("pick.level", () => lv.for(reach));
  if (!grid) return -1;
  let n = 0;
  grid.near(lx, ly, reach, (i) => {
    if (n === NEAR.length) {
      const more = new Int32Array(NEAR.length * 2);
      more.set(NEAR);
      NEAR = more;
    }
    NEAR[n++] = i;
  });
  let m = 0;
  if (n * 32 > count) {
    // zoomed far out a query holds a whole city (T-630): marking them and reading the marks back
    // from the top is one pass over the set, where a sort of that many costs milliseconds
    if (MARK.length < count) MARK = new Uint8Array(count);
    for (let k = 0; k < n; k++) MARK[NEAR[k]] = 1;
    for (let i = count - 1; i >= 0; i--) if (MARK[i]) (MARK[i] = 0), (NEAR[m++] = i);
  } else {
    const v = NEAR.subarray(0, n).sort().reverse();
    // a segment in two cells comes twice
    for (let k = 0; k < n; k++) if (!m || v[k] !== v[m - 1]) v[m++] = v[k];
  }
  lastNear.set(seg, { count, lx, ly, reach, m, idx: NEAR.slice(0, m) });
  return m;
}

/** a band's shift, line widths, and its metres to its ribbon's middle, from `Strokes.band`'s Int16 */
const BAND_UNIT = BAND_RANGE / 32767, BAND_M_UNIT = BAND_M_RANGE / 32767;
/** the largest band shift of a band array, line widths, and the largest metres, worked out once per array */
const widestShift = new WeakMap<Int16Array, [number, number]>();

/** Topmost segment of a stroke set within the slop: [index, squared px distance]. `band` and
 * `slot`: line segments shifted sideways as the renderer draws lines sharing track side by side
 * (`Strokes.band`, `slot` CSS px a shift of one line width; T-1799): then the band under the pointer
 * wins, else the nearest within the slop. Also used by the track tooltip (trackHover.ts, T-157) to
 * find the segment `pick` hit. `wide` and `widePx`: per segment, the drawn width as a multiple of
 * `widePx` (line widths by riders, T-227); a segment drawn wider than the slop is hit anywhere across it. */
export function topSeg(ov: Overlay, seg: Float32Array, count: number, px: number, py: number, best: number, band?: Int16Array | null, slot = 0, accept?: (index: number) => boolean, wide?: Float32Array | null, widePx = 0, only?: Int32Array): [number, number, boolean?] {
  // T-180: a segment whose box, grown by the slop and its sideways shift (and a pixel to spare),
  // misses the pointer cannot be within the slop, so it is skipped before the exact sum: first in
  // local units without projecting it (the pointer taken into local units once), then on screen.
  // T-724: and only the segments a grid cell near the pointer holds are looked at. Same answers.
  const slop = Math.sqrt(best);
  const p = SCRATCH;
  const at = pointerLocal(ov, px, py);
  // off the globe nothing is under the pointer
  if (!at && ov.globe) return [-1, best];
  const lx = at ? at[0] : 0, ly = at ? at[1] : 0, perPx = at ? at[2] : 0;
  const S = BAND_STRIDE, bands = band && slot > 0 && band.length >= count * S ? band : null;
  // CSS px a band's metre to its ribbon's middle is drawn (T-2132)
  const mPx = bands ? ov.renderer.bandMPx : 0;
  let maxShift = 0;
  if (bands) {
    let had = widestShift.get(bands);
    if (!had) {
      let a = 0, b = 0;
      for (let i = 0; i < bands.length; i += S) (a = Math.max(a, Math.abs(bands[i]), Math.abs(bands[i + 1]))), (b = Math.max(b, Math.abs(bands[i + 4]), Math.abs(bands[i + 5])));
      widestShift.set(bands, (had = [a * BAND_UNIT, b * BAND_M_UNIT]));
    }
    maxShift = had[0] + (had[1] * mPx) / slot;
  }
  let near: Int32Array | null = null, nearCount = 0;
  // T-3420: what the player hid is passed over
  const skip = pickSkip.get(seg);
  // the nearest banded segment within the slop, when none is under the pointer
  let bestI = -1, bestD = Infinity;
  // `only`: the caller's own candidates, highest first (the blueprint's few segments, T-630)
  if (only) (near = only), (nearCount = only.length);
  else if (at) {
    let maxWide = 0;
    if (wide && widePx) {
      const had = widest.get(wide);
      if (had !== undefined) maxWide = had;
      else {
        for (let i = 0; i < wide.length; i++) if (wide[i] > maxWide) maxWide = wide[i];
        widest.set(wide, maxWide);
      }
    }
    const reachMax = (Math.max(slop, 0.5 * maxWide * widePx) + maxShift * slot + 1) * perPx;
    nearCount = segsNear(seg, count, lx, ly, reachMax);
    if (nearCount >= 0) near = NEAR;
  }
  for (let k = near ? 0 : count - 1, end = near ? nearCount : -1; k !== end; k += near ? 1 : -1) {
    const i = near ? near[k] : k;
    if (accept && !accept(i)) continue;
    if (skip?.(i)) continue;
    // a line drawn wider than the slop is hit anywhere on it (T-227)
    const half = wide && widePx ? Math.max(slop, 0.5 * wide[i] * widePx) : slop;
    const reach = half + 1;
    const o0 = bands ? bands[i * S] * BAND_UNIT * slot + bands[i * S + 4] * BAND_M_UNIT * mPx : 0, o1 = bands ? bands[i * S + 1] * BAND_UNIT * slot + bands[i * S + 5] * BAND_M_UNIT * mPx : 0;
    const om = Math.max(Math.abs(o0), Math.abs(o1));
    if (at) {
      const rl = (reach + om) * perPx;
      const ax = seg[i * 4], ay = seg[i * 4 + 1], bx = seg[i * 4 + 2], by = seg[i * 4 + 3];
      if ((ax > lx + rl && bx > lx + rl) || (ax < lx - rl && bx < lx - rl) || (ay > ly + rl && by > ly + rl) || (ay < ly - rl && by < ly - rl)) continue;
    }
    ov.toScreenInto(seg[i * 4], seg[i * 4 + 1], p, 0);
    ov.toScreenInto(seg[i * 4 + 2], seg[i * 4 + 3], p, 2);
    let x0 = p[0], y0 = p[1], x1 = p[2], y1 = p[3];
    const r = reach + om;
    if ((x0 > px + r && x1 > px + r) || (x0 < px - r && x1 < px - r) || (y0 > py + r && y1 > py + r) || (y0 < py - r && y1 < py - r)) continue;
    let dx = x1 - x0, dy = y1 - y0;
    if (om) {
      // the renderer's normal, left of the segment, in screen px with y down: (dy, -dx) for a unit direction
      const l = Math.hypot(dx, dy) || 1;
      x0 += (dy / l) * o0, y0 += (-dx / l) * o0, x1 += (dy / l) * o1, y1 += (-dx / l) * o1;
      dx = x1 - x0, dy = y1 - y0;
    }
    const l2 = dx * dx + dy * dy;
    const t = l2 ? Math.max(0, Math.min(1, ((px - x0) * dx + (py - y0) * dy) / l2)) : 0;
    const d = (x0 + t * dx - px) ** 2 + (y0 + t * dy - py) ** 2;
    if (!bands) {
      if (d < Math.max(best, half * half)) return [i, d];
      continue;
    }
    // the band under the pointer, topmost first; else the nearest (the third value: under it)
    const bw = 0.5 * widePx * (wide ? wide[i] : 1) * (1 - Math.min(1, slot / Math.max(widePx, 1e-9)) * (bands[i * S + 2] + bands[i * S + 3]) / 65534);
    if (d <= bw * bw) return [i, d, true];
    if (d < Math.max(best, half * half) && d < bestD) (bestI = i), (bestD = d);
  }
  return bestI >= 0 ? [bestI, bestD] : [-1, best];
}

/** Up to `max` different lines with a stroke under the pointer, in `pick`'s order: the selected
 * line, blueprint lines, then the rest, each top first (the resting hover's list, T-732). */
export function linesAt(ov: Overlay, px: number, py: number, current: Selection, max: number): string[] {
  const n = ov.renderer.net;
  if (!n || !ov.camMatrix || !ov.renderer.slotPx) return [];
  const reach = Math.max(SLOP_PX, ov.renderer.laneReachPx);
  const slop = reach * reach + 1;
  const L = n.lines, wide = ov.renderer.lineWidths, widePx = ov.renderer.slotPx;
  const tiers: ((i: number) => boolean)[] = [];
  if (current?.kind === "line") tiers.push((i) => String(L.colour[i]) === current.line);
  if (ov.renderer.hasBlueprint) tiers.push((i) => (L.flags[i] & F_BLUEPRINT) !== 0);
  tiers.push(() => true);
  const out: string[] = [];
  // lines side by side (T-1799): past the first, only those whose band is under the pointer
  const bandPx = ov.renderer.pickBandPx;
  for (const tier of tiers) {
    while (out.length < max) {
      const [i, , under] = topSeg(ov, L.seg, L.count, px, py, slop, ov.renderer.pickBand, bandPx, (j) => tier(j) && !out.includes(String(L.colour[j])), wide, widePx);
      if (i < 0 || (bandPx > 0 && out.length > 0 && !under)) break;
      out.push(String(L.colour[i]));
    }
  }
  if (ov.renderer.buses.any && out.length < max) for (const id of ov.renderer.buses.linesAt(ov, px, py, max - out.length, (id) => out.includes(String(id)))) out.push(String(id));
  return out;
}

/** Each line's samples in blocks of BLOCK stretches (T-724): every block's box, local units, and
 * the first block of each line; `mark` is the scratch of `markNearBlocks`. */
interface LineBlocks {
  first: Int32Array;
  box: Float32Array;
  mark: Uint8Array;
}
const BLOCK = 16;
const blocksOf = new WeakMap<NetworkBuffers, LineBlocks>();

/** A network's line blocks, built when first asked for (T-1020: a scan of every trip until an idle
 * build was the slower path on a big network). */
function lineBlocks(n: NetworkBuffers): LineBlocks {
  let lb = blocksOf.get(n);
  if (!lb) blocksOf.set(n, (lb = buildBlocks(n)));
  return lb;
}

function buildBlocks(n: NetworkBuffers): LineBlocks {
  const T = n.lineTable, S = n.samples, lines = T.length / 4;
  const blocks = (count: number) => Math.max(1, Math.ceil((count - 1) / BLOCK));
  let total = 0;
  for (let l = 0; l < lines; l++) total += blocks(Math.max(1, T[l * 4 + 1]));
  const first = new Int32Array(lines + 1), box = new Float32Array(total * 4);
  let at = 0;
  for (let l = 0; l < lines; l++) {
    first[l] = at;
    const s0 = T[l * 4], count = Math.max(1, T[l * 4 + 1]);
    for (let b = 0; b === 0 || b * BLOCK < count - 1; b++) {
      let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
      for (let j = b * BLOCK; j <= Math.min(count - 1, (b + 1) * BLOCK); j++) {
        const x = S[(s0 + j) * 2], y = S[(s0 + j) * 2 + 1];
        if (x < x0) x0 = x;
        if (x > x1) x1 = x;
        if (y < y0) y0 = y;
        if (y > y1) y1 = y;
        // (T-4075: and the points where the track bends before the next sample)
        const code = j < count - 1 ? n.sampleBend?.[s0 + j] ?? 0 : 0, m = code % 32, start = (code - m) / 32;
        for (let q = 1; q <= m && n.bends; q++) {
          const f = q / (m + 1), bx = x + (S[(s0 + j + 1) * 2] - x) * f + n.bends[(start + q - 1) * 2], by = y + (S[(s0 + j + 1) * 2 + 1] - y) * f + n.bends[(start + q - 1) * 2 + 1];
          if (bx < x0) x0 = bx;
          if (bx > x1) x1 = bx;
          if (by < y0) y0 = by;
          if (by > y1) y1 = by;
        }
      }
      box[at * 4] = x0, box[at * 4 + 1] = y0, box[at * 4 + 2] = x1, box[at * 4 + 3] = y1;
      at++;
    }
  }
  first[lines] = at;
  return { first, box, mark: new Uint8Array(at) };
}

/** Marks the blocks whose box comes within `reach` (local units) of (lx, ly). */
function markNearBlocks(n: NetworkBuffers, lx: number, ly: number, reach: number): LineBlocks {
  const lb = lineBlocks(n);
  const b = lb.box, m = lb.mark;
  for (let k = 0; k < m.length; k++)
    m[k] = b[k * 4] - reach <= lx && b[k * 4 + 2] + reach >= lx && b[k * 4 + 1] - reach <= ly && b[k * 4 + 3] + reach >= ly ? 1 : 0;
  return lb;
}

/** Whether any point `tripAt` and `trainCarAt` could give for the trip at time `t` lies in a marked
 * block: its offset along the line, give or take a train's length (cars at 20 m) and the 5 m and
 * half-car look-ups beside it. False only when neither can hit. */
function tripMayBeNear(n: NetworkBuffers, lb: LineBlocks, profile: number, dep: number, t: number): boolean {
  const tau = t - dep;
  if (tau < 0 || !n.meta[profile * 4 + 1]) return false;
  const line = profileLine(profile);
  if (line * 4 + 3 >= n.lineTable.length) return true;
  // (a return run on its own way back is placed along its own slot, T-3250)
  const { geo, d } = trainFrame(n, profile, profileS(n, profile, tau));
  const count = n.lineTable[geo * 4 + 1], len = n.lineTable[geo * 4 + 2], step = n.lineTable[geo * 4 + 3];
  const f = lb.first[geo], nb = lb.first[geo + 1] - f;
  if (!(step > 0) || count < 2) return lb.mark[f] === 1;
  const margin = Math.max(1, carsOf(n.lineCars?.[line] ?? 8)) * 20 + 30;
  const blockAt = (dd: number) => Math.min(nb - 1, Math.floor(Math.min(Math.floor(Math.max(0, Math.min(len, dd)) / step), count - 2) / BLOCK));
  for (let b = blockAt(d - margin), hi = blockAt(d + margin); b <= hi; b++) if (lb.mark[f + b]) return true;
  return false;
}

const blueprints = new WeakMap<Float32Array, Int32Array>();
/** A stroke set's blueprint segments, highest first: a handful beside the built network's tens of
 * thousands, which a pick far out would otherwise all look at (T-630). */
function blueprintOf(s: { flags: Float32Array; count: number }): Int32Array {
  let had = blueprints.get(s.flags);
  if (had) return had;
  const out: number[] = [];
  for (let i = s.count - 1; i >= 0; i--) if ((s.flags[i] & F_BLUEPRINT) !== 0) out.push(i);
  blueprints.set(s.flags, (had = Int32Array.from(out)));
  return had;
}

/** The piece of track under a screen point, blueprint first as it is drawn on top, or -1 (T-2951). */
export function trackAt(ov: Overlay, px: number, py: number): number {
  const n = ov.renderer.net;
  if (!n || !ov.camMatrix) return -1;
  const reach = Math.max(SLOP_PX, ov.renderer.laneReachPx), slop = reach * reach + 1;
  const mp = !hidden.blueprints ? ov.renderer.movePlanSrc : null;
  if (mp) {
    const [mi] = topSeg(ov, mp.seg, mp.count, px, py, slop);
    if (mi >= 0) return mp.edge[mi];
  }
  let [ti] = ov.renderer.hasBlueprint ? topSeg(ov, n.track.seg, n.track.count, px, py, slop, undefined, 0, undefined, null, 0, blueprintOf(n.track)) : [-1];
  if (ti < 0) [ti] = topSeg(ov, n.track.seg, n.track.count, px, py, slop);
  return ti >= 0 ? n.track.edge[ti] : -1;
}

/** T-1907: the different lines with a stroke within the slop, each with the segment found and its
 * squared px distance. */
function linesNear(ov: Overlay, n: NetworkBuffers, px: number, py: number, slop: number): { num: number; i: number; d: number }[] {
  const L = n.lines, out: { num: number; i: number; d: number }[] = [];
  for (let k = 0; k < 16; k++) {
    const [i, d] = topSeg(ov, L.seg, L.count, px, py, slop, ov.renderer.pickBand, ov.renderer.pickBandPx, (j) => !out.some((x) => x.num === L.colour[j]), ov.renderer.lineWidths, ov.renderer.slotPx);
    if (i < 0) break;
    out.push({ num: L.colour[i], i, d });
  }
  return out;
}

/** T-1907: nearest first; lines within 2 px of the nearest left in a run are taken as tied and go
 * larger first by `size`. */
function rankLines(near: { num: number; i: number; d: number }[], size?: (num: number, seg: number) => number): { num: number; i: number; d: number }[] {
  const byD = near.map((x) => ({ ...x, r: Math.sqrt(x.d), s: size ? size(x.num, x.i) : 0 })).sort((a, b) => a.r - b.r || a.num - b.num);
  const out: typeof byD = [];
  for (let k = 0; k < byD.length; ) {
    let e = k + 1;
    while (e < byD.length && byD[e].r - byD[k].r <= 2) e++;
    out.push(...byD.slice(k, e).sort((a, b) => b.s - a.s || a.num - b.num));
    k = e;
  }
  return out;
}

/** The order of the last click on lines drawn over each other (its place in local units), while
 * clicks stay within CYCLE_PX of it (T-1907). */
let cycle: { net: NetworkBuffers; x: number; y: number; order: { num: number; i: number }[]; edge: number } | null = null;
const CYCLE_PX = 6;

/** The click-again cycle over every route under the pointer: rail and tram lines (nearest first), then
 * bus and ferry routes, then the track under the rail ones. Undefined where one route or none is there. */
function cycleShared(ov: Overlay, n: NetworkBuffers, px: number, py: number, slop: number, current: Selection, size?: (num: number, seg: number) => number): Selection | undefined {
  // a click by the last one, with one of its lines or its track selected, goes on round its order
  const back = cycle && cycle.net === n ? ov.toScreen(cycle.x, cycle.y) : null;
  const was = back && Math.hypot(px - back[0], py - back[1]) <= CYCLE_PX ? cycle : null;
  const at = !was ? -1 : current?.kind === "line" ? was.order.findIndex((x) => String(x.num) === current.line)
    : current?.kind === "track" && current.edge === was.edge ? was.order.length : -1;
  if (was && at >= 0) {
    const next = (at + 1) % (was.order.length + (was.edge >= 0 ? 1 : 0));
    if (next === was.order.length) return { kind: "track", edge: was.edge };
    return { kind: "line", line: String(was.order[next].num) };
  }
  const rail = rankLines(linesNear(ov, n, px, py, slop), size);
  const order: { num: number; i: number }[] = rail.map(({ num, i }) => ({ num, i }));
  // a bus route has no stroke in the buffers (i is -1)
  if (ov.renderer.busesShown) for (const id of ov.renderer.buses.linesAt(ov, px, py, 16, (id) => order.some((x) => x.num === id))) order.push({ num: id, i: -1 });
  if (order.length > 1) {
    const here = ov.screenToLocal(px, py);
    cycle = here ? { net: n, x: here[0], y: here[1], order, edge: rail.length ? n.lines.edge[rail[0].i] : -1 } : null;
    const cur = current?.kind === "line" ? order.findIndex((x) => String(x.num) === current.line) : -1;
    return { kind: "line", line: String(order[cur === 0 ? 1 : 0].num) };
  }
  cycle = null;
  return undefined;
}

/** `chooseShared`: a click (not a hover). Where several lines are under the pointer it picks the
 * nearest, the larger by `size` (line number, segment) within 2 px, and a click with one of them
 * selected picks the next; after the last, the track, whose inspector lists them all (T-1907, which
 * replaced T-654's track first). `narrows`: whether a click on track under the pointer narrows the pick there (T-3950,
 * `map/trackPick.ts` `narrowsAt`), so a line on it is not picked yet. */
export function pick(ov: Overlay, px: number, py: number, trainsShown: boolean, current: Selection = null, chooseShared = false, size?: (num: number, seg: number) => number, narrows?: (edge: number) => boolean): Selection {
  const n = ov.renderer.net;
  if (!n || !ov.camMatrix) return null;
  const best = SLOP_PX * SLOP_PX + 1;
  // close in, either of double track's two tracks (T-658)
  const reach = Math.max(SLOP_PX, ov.renderer.laneReachPx);
  const slop = reach * reach + 1;

  // a station wins over a train at the same spot (T-1414)
  const station=ov.renderer.stationAt(px,py,(x,y)=>ov.toScreen(x,y),SLOP_PX);
  if (station>=0) {
    const id = n.stationIds[station];
    // T-3629: a click on the station already selected reaches track lying under its box that is not its own
    // platform stretch (a siding): the station would otherwise win every hit there
    if (chooseShared && current?.kind === "station" && current.station === id) {
      const [ti] = topSeg(ov, n.track.seg, n.track.count, px, py, slop);
      const edge = ti >= 0 ? n.track.edge[ti] : -1;
      if (edge >= 0 && !world.peek()?.edges.some((e) => e.id === edge && (String(e.a) === id || String(e.b) === id))) return { kind: "track", edge };
    }
    return {kind:"station",station:id};
  }
  if (!hidden.blueprints && ov.renderer.movePlanStCount > 0) {
    const mpSt = movePlanStationAt(ov.renderer.movePlanStSrc, ov.renderer.movePlanStIds, px, py, (x, y) => ov.toScreen(x, y), ov.renderer.stationStyle, SLOP_PX);
    if (mpSt >= 0) return { kind: "station", station: String(mpSt) };
  }

  // trains are not drawn zoomed far out (T-205)
  if (trainsShown && !ov.renderer.trainsHidden) {
    const t = clock.now();
    const r = ov.renderer;
    const trips = r.trips;
    // the selected train is drawn over the others (T-242), so it is tried first
    const first = current?.kind === "train" ? r.tripIndex(current.profile, current.dep - r.tripsEpoch) : -1;
    const at = pointerLocal(ov, px, py);
    // T-724: only trips on a stretch of line near the pointer are placed (same answers)
    const marked = at ? markNearBlocks(n, at[0], at[1], (Math.sqrt(best) + 1) * at[2] + 3 * r.laneShiftM + r.passShiftM + r.bandReach * r.bandShiftM + (BAND_M_RANGE / 2) * r.bandOn + 1) : null;
    for (let k = r.tripCount - (first >= 0 ? 0 : 1); k >= 0; k--) {
      const i = k === r.tripCount ? first : k;
      if (k < r.tripCount && i === first) continue;
      // drawn where the guard holds it (T-1965); the selection keeps the timetable's departure, which its readers find
      // the trip by and add the lag to
      const prof = trips[i * 2], sel = trips[i * 2 + 1] + r.tripsEpoch, dep = sel + r.tripLag(i);
      if (marked && !tripMayBeNear(n, marked, prof, dep, t)) continue;
      const slot = profileLine(prof), owner = n.shareParent?.[slot] ?? slot;
      if (hidden.lines.has(owner)) continue; // T-3420
      const at = tripAt(n, prof, dep, t, r.tripEnds ? r.tripEnds[i] + r.tripsEpoch : -Infinity, r.laneShiftM, r.bandShiftM, r.sampleBand, r.bandOn, r.passShiftM, r.tripBays ?? undefined, i * BAY_STRIDE);
      if (!at || r.tripOnOffLevel(at)) continue; // T-3560
      if (r.detailedTrains) {
        const cars = Math.max(1, carsOf(n.lineCars?.[at.line] ?? 8));
        for (let car = 0; car < cars; car++) {
          const p = trainCarAt(n, at, car);
          const [x0, y0] = ov.toScreen(...p.back), [x1, y1] = ov.toScreen(...p.front);
          const dx = x1 - x0, dy = y1 - y0, len = Math.hypot(dx, dy) || 1;
          const u = Math.max(0, Math.min(1, ((px - x0) * dx + (py - y0) * dy) / (len * len)));
          const d = (x0 + u * dx - px) ** 2 + (y0 + u * dy - py) ** 2;
          if (d < best) {
            return { kind: "train", line: String(owner), profile: prof, dep: sel };
          }
        }
        continue;
      }
      const [x, y] = ov.toScreen(at.x, at.y);
      const d = (x - px) ** 2 + (y - py) ** 2;
      if (d < best) {
        return { kind: "train", line: String(owner), profile: prof, dep: sel };
      }
    }
  }

  // Height/speed views do not draw line strokes; their hidden line buffers cannot win a hit.
  // A selected line has a final highlight pass above the other line strokes; the repeat click that
  // goes from the line to its track holds even where that pass crosses another line.
  // lines wider than the slop (traffic thickness, T-227) are hit across their drawn width
  const wide = ov.renderer.lineWidths, widePx = ov.renderer.slotPx;
  // lines sharing track side by side (T-1799): the band under the pointer, the selected line's only
  // when its own band is
  const bandPx = ov.renderer.pickBandPx, B = ov.renderer.pickBand;
  const [selectedLi, , selectedUnder] = ov.renderer.slotPx && current?.kind === "line"
    ? topSeg(ov, n.lines.seg, n.lines.count, px, py, slop, B, bandPx, (i) => String(n.lines.colour[i]) === current.line, wide, widePx)
    : [-1, 0];
  // blueprint track and the lines planned on it are drawn over built track and its lines (T-695)
  const bp = ov.renderer.hasBlueprint;
  let li = bandPx > 0 && !selectedUnder ? -1 : selectedLi;
  if (li < 0 && bp && ov.renderer.slotPx) [li] = topSeg(ov, n.lines.seg, n.lines.count, px, py, slop, B, bandPx, undefined, wide, widePx, blueprintOf(n.lines));
  if (li < 0 && bp) {
    const [ti] = topSeg(ov, n.track.seg, n.track.count, px, py, slop, undefined, 0, undefined, null, 0, blueprintOf(n.track));
    if (ti >= 0) return { kind: "track", edge: n.track.edge[ti] };
  }
  if (li < 0 && !hidden.blueprints && ov.renderer.movePlanSrc) {
    const mp = ov.renderer.movePlanSrc;
    const [ti] = topSeg(ov, mp.seg, mp.count, px, py, slop);
    if (ti >= 0) return { kind: "track", edge: mp.edge[ti] };
  }
  if (li < 0 && ov.renderer.slotPx) [li] = topSeg(ov, n.lines.seg, n.lines.count, px, py, slop, B, bandPx, undefined, wide, widePx);
  const lineHit = li >= 0 ? String(n.lines.colour[li]) : null;
  // T-3950: 4 tracks picked whole under a line: a click on them again is the second click on track, which narrows the
  // pick to the double under the pointer (main.ts), before the line is picked again
  if (lineHit && chooseShared && narrows && current?.kind === "track") {
    const [ti] = topSeg(ov, n.track.seg, n.track.count, px, py, slop);
    if (ti >= 0 && narrows(n.track.edge[ti])) return { kind: "track", edge: n.track.edge[ti] };
  }
  if (lineHit && chooseShared) {
    const shared = cycleShared(ov, n, px, py, slop, current, size);
    if (shared) return shared;
  }
  if (lineHit && !(current?.kind === "line" && current.line === lineHit)) return { kind: "line", line: lineHit };

  for (let i = n.junctionIds.length - 1; i >= 0; i--) {
    if (nodeOff(n.junctionIds[i])) continue;
    ov.toScreenInto(n.junctions[i * 2], n.junctions[i * 2 + 1], SCRATCH, 0);
    const d = (SCRATCH[0] - px) ** 2 + (SCRATCH[1] - py) ** 2;
    if (d < best) {
      return { kind: "junction", node: n.junctionIds[i] };
    }
  }

  const [ti] = topSeg(ov, n.track.seg, n.track.count, px, py, slop);
  if (ti >= 0) return { kind: "track", edge: n.track.edge[ti] };
  // a bus line has no strokes in the buffers (map/busLayer.ts); drawn under the track, so picked after it
  if (ov.renderer.busesShown) {
    // T-3890: a stop selects its own panel, a train station's stop the station (a street stop, which
    // demand does not see, its line)
    const stop = busStopHit(ov, px, py);
    if (stop) return stop;
    const bus = ov.renderer.buses.lineAt(ov, px, py);
    if (bus >= 0) return (chooseShared && cycleShared(ov, n, px, py, slop, current, size)) || { kind: "line", line: String(bus) };
  }
  if (lineHit) return { kind: "line", line: lineHit };
  // a car park, under everything (T-1528): the station its hover names, so its complex
  const lot = ov.renderer.lotAt(px, py, (x, y) => ov.toScreen(x, y));
  if (lot >= 0) return { kind: "station", station: n.stationIds[ov.renderer.lots.lots[lot * LOT_STRIDE + 8]] };
  // a station building's floor, under that (T-2218): its complex, through its first member
  const floor = floorAt(ov, px, py);
  const member = floor && buildingMembersById.peek().get(floor.id)?.[0];
  if (member) return { kind: "station", station: member };
  return null;
}

/** T-3890: the bus stop drawn under the pointer (CSS px) as a selection: its panel, or its train
 * station's for a station's stop; null on a street stop or where no stop is. */
export function busStopHit(ov: Overlay, px: number, py: number): Selection {
  const hit = ov.renderer.buses.stopAt(ov, px, py), w = world.peek();
  if (!hit || hit.id === undefined || hit.id < 0 || !w) return null;
  const l = w.save.lines.find((x) => x.num === hit.line);
  const s = l && w.lineStats[l.id]?.bus?.stops.find((x) => x.id === hit.id);
  if (!s) return null;
  if (s.station >= 0) return w.save.stations.some((x) => x.id === String(s.station)) ? { kind: "station", station: String(s.station) } : null;
  return { kind: "busStop", stop: String(s.id), at: [s.lng, s.lat] };
}
