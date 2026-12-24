// What is under the pointer. The network is on our own canvas, so MapLibre's queryRenderedFeatures
// cannot see it; this projects the network with the overlay's camera. Within each layer the
// last drawn object containing the pointer wins, matching the visible stacking, else the nearest within the slop
// (track, thinner than the slop, the nearest; a click again steps through what is there, `trackTake`).
// Stations beat badges (`badgeAt`: small, nearly always on other things, so first whatever is under them; her T-6167)
// beat trains beat lines beat junctions beat track (SPEC 8), blueprint track and its lines above built track and
// its lines (T-695). Clicking the line already
// selected selects the track under it instead. Strokes, trains and stations are first narrowed to
// those near the pointer in local units (T-180, T-724), so a pick costs well under a millisecond.

import { clock } from "../game/clock";
import { world } from "../game/world";
import { edgeOf } from "../game/worldDiff";
import type { Selection } from "../game/types";
import { profileS, trainCarAt, trainFrame, tripAt } from "./networkEval";
import { LANE_ONE, vehicleLengthM, LANE_HALF_M, F_BLUEPRINT, F_TRAM, type NetworkBuffers } from "./networkTypes";
import { BAY_STRIDE } from "./terminalBays";
import type { Overlay } from "./overlay";
import { CellLevels } from "./cellIndex";
import { unitPerPxAt } from "./geo";
import { LOT_STRIDE } from "./facilityPlace";
import { acrossAt, BAND_SHARE, bandBounds, bandAt, bandCount, lineShiftPx, placeRow, RAIL_OFF_RANGE_M, readRailOff } from "./bandConstants";
import { placeAt } from "./linePlace";
import { LINE_K, lineGrowth, lineWidthEased, trafficWidth, TRAM_WIDTH } from "./strokeWidth";
import { floorAt } from "./buildingFloors";
import { buildingMembersById } from "../game/buildingView";
import { hidden, nodeOff, pickSkip } from "./visibility";
import { metaAt, phaseCount, profileLine, tripDrawn } from "./profiles";
import { movePlanStationAt } from "./movePlan";
import { timed } from "../game/stepTimes";
import { LINE_BLOCK, lineBlocks, type LineBlocks } from "./trainCull";
import { markAt } from "./gradeMarks";
import { live } from "./live";

export const SLOP_PX = 7;

// topSeg already shifts the line to each rail, so only the rail's own half-width adds to the slop.
export function lineSlop2(ov: Overlay) {
  const reach = SLOP_PX + Math.max(0, ov.renderer.laneReachPx - ov.renderer.stationStyle.halfPitchPx);
  return reach * reach + 1;
}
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


const grids = new WeakMap<Float32Array, CellLevels>();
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
  const patch = was && was.serial === n.patch?.base ? n.patch : null;
  const zoom = live.map?.getZoom();
  const reach = zoom !== undefined ? (SLOP_PX + 1) * 1.25 * unitPerPxAt(zoom) : undefined;
  for (const name of ["track", "lines"] as const) timed("net.grids." + name, () => {
    const a = was?.[name], { seg, count } = n[name];
    if (grids.has(seg)) return;
    const old = a && grids.get(a.seg);
    const levels = patch && old && old.count === a?.count
      ? CellLevels.carried(old, patch[name], seg, count)
      : CellLevels.after(old, seg, count, reach);
    grids.set(seg, levels);
    const bad = check && patch ? levels.verify() : [];
    if (bad.length) console.error(`T-1030 check: the ${name} pick grid carried over differs from one built anew at ${bad.join(", ")}`);
  });
}

/** Every segment whose box comes within `reach` (local units) of (lx, ly), into NEAR highest index
 * first; their number, or -1 when the caller is to scan them all. */
function segsNear(seg: Float32Array, count: number, lx: number, ly: number, reach: number): number {
  const was = lastNear.get(seg);
  if (was && was.count === count && was.lx === lx && was.ly === ly && was.reach === reach) {
    if (NEAR.length < was.m) NEAR = new Int32Array(was.idx.length);
    NEAR.set(was.idx.subarray(0, was.m));
    return was.m;
  }
  let lv = grids.get(seg);
  if (!lv || lv.count !== count) grids.set(seg, (lv = new CellLevels(seg, count)));
  const grid = timed("pick.level", () => lv.for(reach));
  if (!grid) return -1;
  let n = 0;
  const x0 = lx - reach, x1 = lx + reach, y0 = ly - reach, y1 = ly + reach;
  grid.near(lx, ly, reach, (i) => {
    // one far-moved line makes the reach, and so the cells, many times wider than most searches need
    const ax = seg[i * 4], ay = seg[i * 4 + 1], bx = seg[i * 4 + 2], by = seg[i * 4 + 3];
    if ((ax > x1 && bx > x1) || (ax < x0 && bx < x0) || (ay > y1 && by > y1) || (ay < y0 && by < y0)) return;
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


/** The segment of a stroke set under the pointer, topmost first, else the nearest within the slop: [index, squared px
 * distance, whether it is drawn under the pointer]. `band` and
 * `slot`: line segments shifted sideways as the renderer draws lines sharing track side by side
 * (`Strokes.band`, `slot` CSS px a shift of one line width; T-1799), the network's lines at their stored places where
 * they are drawn at those (`NetworkRenderer.place`). Also used by the track tooltip (trackHover.ts, T-157) to
 * find the segment `pick` hit. `wide` and `widePx`: per segment, the drawn width as a multiple of
 * `widePx` (line widths by riders, T-227); a segment drawn wider than the slop is hit anywhere across it, a Traffic line at its
 * stored place across the wider of its solid line and the pale band behind it. The network's
 * track, once double track's two tracks are drawn apart (`laneOffPx`), is near by its nearer drawn track (T-5460). */
export function topSeg(ov: Overlay, seg: Float32Array, count: number, px: number, py: number, best: number, band?: { band?: Int16Array; bends?: Float32Array } | null, slot = 0, accept?: (index: number) => boolean, wide?: Float32Array | null, widePx = 0, only?: Int32Array): [number, number, boolean?] {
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
  const net = ov.renderer.net, line = net?.lines.seg === seg;
  const bands = band?.band && (slot > 0 || line) && bandCount(band.band) >= count ? band.band : null;
  const source = line ? net.lines : !bands && net?.track.seg === seg ? net.track : undefined;
  const rails = line ? ov.renderer.stationStyle.halfPitchPx : source ? ov.renderer.laneOffPx : 0;
  const lane = source?.lane;
  const bandOn = ov.renderer.bandOn ?? 0, closed = ov.renderer.placesClosed ?? -1;
  const G = line ? 2 * (ov.renderer.stationStyle?.halfPitchPx ?? 0) : 0;
  const rawMPx = G > 0 ? G / (2 * LANE_HALF_M) : (bandOn > 0 ? ov.renderer.bandMPx / bandOn : 0);
  const slotUnit = bandOn > 0 ? slot / bandOn : 0;
  const lineW = ov.renderer.slotPx, pe = ov.renderer.pickEase;
  const traffic = ov.renderer.trafficWidths, ridersAlone = traffic && closed < 0; // view: ridersWidth
  const thins = line && traffic && !ridersAlone;
  const place = line && bands ? ov.renderer.place : null;
  // the most any segment is moved, CSS px
  let maxShift = 0;
  if (place) maxShift = ov.renderer.placeReach * ov.renderer.bandPx + RAIL_OFF_RANGE_M * rawMPx;
  else if (bands) {
    const had = bandBounds(bands, band?.bends);
    maxShift = had[0] * slot + had[1] * (bandOn * rawMPx) + had[2] * rawMPx;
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
    if (line && lane) maxShift += rails * 255 / LANE_ONE;
    const solidMost = thins ? Math.max(LINE_K * lineW + (pe?.extra ?? 0), pe?.lt ?? 0) : 0;
    const reachMax = (Math.max(slop, 0.5 * maxWide * widePx, 0.5 * solidMost) + maxShift + 1) * perPx;
    nearCount = segsNear(seg, count, lx, ly, reachMax);
    if (nearCount >= 0) near = NEAR;
  }
  for (let k = near ? 0 : count - 1, end = near ? nearCount : -1; k !== end; k += near ? 1 : -1) {
    const i = near ? near[k] : k;
    if (accept && !accept(i)) continue;
    if (skip?.(i)) continue;
    const flags = line ? net.lines.flags[i] : 0;
    const tw = !ridersAlone && (flags & F_TRAM) !== 0 ? TRAM_WIDTH : 1;
    const kindK = ridersAlone ? 1 : LINE_K * tw, riders = wide ? wide[i] : 1;
    const col = line ? net.lines.colour[i] : -1;
    const isSel = !!pe && (col === pe.selLine || !!pe.selLines?.includes(col));
    const baseW = lineW * (traffic ? trafficWidth(kindK, riders, closed) : riders * kindK); // view: ridersWidth
    const loneW = pe ? lineWidthEased(baseW, pe.lt * tw, isSel ? 1 : pe.muteW, isSel ? pe.extra : 0, pe.t, 0) : baseW;
    const hitW = thins ? Math.max(riders * widePx, loneW) : riders * widePx;
    // a line drawn wider than the slop is hit anywhere on it (T-227)
    const half = wide && widePx ? Math.max(slop, 0.5 * hitW) : slop;
    const a = rails && lane ? rails * lane[2 * i] / LANE_ONE : rails;
    const b = rails && lane ? rails * lane[2 * i + 1] / LANE_ONE : rails;
    const reach = half + 1 + (line ? Math.max(a, b) : 0);
    const bent = place ? null : bands;
    const start = bent && bandAt(bent, i, 0, band?.bends, ov.renderer.bandPitch), finish = bent && bandAt(bent, i, 1, band?.bends, ov.renderer.bandPitch);
    const growth = !line || (!place && (flags & F_BLUEPRINT) !== 0) ? 1 : closed >= 0 ? 1 - closed : lineGrowth(G, loneW);
    const d0 = bands ? readRailOff(bands, i, 0) * rawMPx : 0, d1 = bands ? readRailOff(bands, i, 1) * rawMPx : 0;
    const o0 = start || d0 ? lineShiftPx(bandOn, (start?.slot ?? 0) * slotUnit, (start?.metres ?? 0) * rawMPx, lineW, 0, 1, d0, growth, loneW, start?.n) : 0;
    const o1 = finish || d1 ? lineShiftPx(bandOn, (finish?.slot ?? 0) * slotUnit, (finish?.metres ?? 0) * rawMPx, lineW, 0, 1, d1, growth, loneW, finish?.n) : 0;
    const om = Math.max(Math.abs(o0), Math.abs(o1));
    let ax = seg[i * 4], ay = seg[i * 4 + 1], bx = seg[i * 4 + 2], by = seg[i * 4 + 3];
    // how far each end is narrowed into a slot there, 0-1
    let share0 = 0, share1 = 0;
    if (place) {
      const m0 = placeAt(place.table, placeRow(bands!, i, 0), place.scale, place.look), m1 = placeAt(place.table, placeRow(bands!, i, 1), place.scale, place.look);
      ax += m0[0] * place.width, ay += m0[1] * place.width, bx += m1[0] * place.width, by += m1[1] * place.width;
      share0 = m0[2] * place.closed, share1 = m1[2] * place.closed;
    }
    if (at) {
      const rl = (reach + om) * perPx;
      if ((ax > lx + rl && bx > lx + rl) || (ax < lx - rl && bx < lx - rl) || (ay > ly + rl && by > ly + rl) || (ay < ly - rl && by < ly - rl)) continue;
    }
    ov.toScreenInto(ax, ay, p, 0);
    ov.toScreenInto(bx, by, p, 2);
    let x0 = p[0], y0 = p[1], x1 = p[2], y1 = p[3];
    const r = reach + om;
    if ((x0 > px + r && x1 > px + r) || (x0 < px - r && x1 < px - r) || (y0 > py + r && y1 > py + r) || (y0 < py - r && y1 < py - r)) continue;
    // square to the track itself, as the stroke shader parts its rails
    if (place) ov.toScreenInto(seg[i * 4], seg[i * 4 + 1], p, 0), ov.toScreenInto(seg[i * 4 + 2], seg[i * 4 + 3], p, 2);
    const dx = p[2] - p[0], dy = p[3] - p[1];
    if (om) {
      const u = acrossAt(bands!, i, 0, seg, dx, dy), v = acrossAt(bands!, i, 1, seg, dx, dy);
      x0 += u.x * o0, y0 += u.y * o0, x1 += v.x * o1, y1 += v.y * o1;
    }
    const d = segD2(px, py, x0, y0, x1, y1);
    if (!line && !(d < Math.max(best, half * half))) continue;
    // T-5460: parted double track is still hit anywhere across its pair, but ranks by its nearer drawn track, so a
    // crossover drawn between the two is picked where it is the nearer
    let near2 = d;
    if (line && bandOn === 1 && start && finish && (start.widthLoss > 0 || finish.widthLoss > 0)) share0 = share1 = 1;
    const a1 = a * (1 - share0), b1 = b * (1 - share1);
    if (a1 || b1) {
      const u = acrossAt(source!.band, i, 0, seg, dx, dy), v = acrossAt(source!.band, i, 1, seg, dx, dy);
      near2 = Math.min(segD2(px, py, x0 + u.x * a1, y0 + u.y * a1, x1 + v.x * b1, y1 + v.y * b1),
        segD2(px, py, x0 - u.x * a1, y0 - u.y * a1, x1 - v.x * b1, y1 - v.y * b1));
    }
    if (line && !(near2 < Math.max(best, half * half))) continue;
    // the stroke drawn under the pointer, topmost first; else the nearest (the third value: under it). Bare track's
    // drawn width is not known here, so it goes by its centre line: raised track clicked on is not lost to a tunnel
    // drawn after it a few px off (T-5823)
    const loss = place ? (ov.renderer.trafficWidths ? 0 : (share0 + share1) / 2 * (1 - BAND_SHARE)) // view: ridersRibbon
      : start && finish ? Math.min(1, slot / Math.max(widePx, 1e-9)) * (start.widthLoss + finish.widthLoss) / 2 : 0;
    const bw = 0.5 * hitW * (1 - loss);
    if (near2 <= bw * bw) return [i, near2, true];
    if (near2 < bestD) (bestI = i), (bestD = near2);
  }
  return bestI >= 0 ? [bestI, bestD] : [-1, best];
}

/** squared distance from (px, py) to the segment (x0, y0)-(x1, y1) */
function segD2(px: number, py: number, x0: number, y0: number, x1: number, y1: number): number {
  const dx = x1 - x0, dy = y1 - y0, l2 = dx * dx + dy * dy;
  const t = l2 ? Math.max(0, Math.min(1, ((px - x0) * dx + (py - y0) * dy) / l2)) : 0;
  return (x0 + t * dx - px) ** 2 + (y0 + t * dy - py) ** 2;
}

/** Up to `max` different lines with a stroke under the pointer, in `pick`'s order: the selected
 * line, blueprint lines, then the rest, each top first (the resting hover's list, T-732). */
export function linesAt(ov: Overlay, px: number, py: number, current: Selection, max: number): string[] {
  const n = ov.renderer.net;
  if (!n || !ov.camMatrix || !ov.renderer.slotPx) return [];
  const slop = lineSlop2(ov);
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
  if (!tripDrawn(tau) || !phaseCount(n.meta, metaAt(n.meta, profile))) return false;
  const line = profileLine(profile);
  if (line * 4 + 3 >= n.lineTable.length) return true;
  // (a return run on its own way back is placed along its own slot, T-3250)
  const { geo, d } = trainFrame(n, profile, profileS(n, profile, tau));
  const count = n.lineTable[geo * 4 + 1], len = n.lineTable[geo * 4 + 2], step = n.lineTable[geo * 4 + 3];
  const f = lb.first[geo], nb = lb.first[geo + 1] - f;
  if (!(step > 0) || count < 2) return lb.mark[f] === 1;
  const margin = vehicleLengthM(n.lineCars?.[line] ?? 8) + 30;
  const blockAt = (dd: number) => Math.min(nb - 1, Math.floor(Math.min(Math.floor(Math.max(0, Math.min(len, dd)) / step), count - 2) / LINE_BLOCK));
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

/** The track pieces within the slop of a screen point, in the order a click takes them: the move plan's, then
 * blueprint, then built (as they are drawn over each other), each `topSeg`'s order; at most `max`. `over`: how many lead
 * the list from the move plan and blueprint, drawn over built track and its lines. */
function tracksNear(ov: Overlay, px: number, py: number, max: number, preferred?: ReadonlySet<number>): { edges: number[]; over: number } {
  const n = ov.renderer.net, edges: number[] = [];
  if (!n || !ov.camMatrix) return { edges, over: 0 };
  const reach = Math.max(SLOP_PX, ov.renderer.laneReachPx), slop = reach * reach + 1;
  const take = (s: { seg: Float32Array; count: number; edge: Uint32Array | Int32Array | Float32Array | number[] }, only?: Int32Array) => {
    while (edges.length < max) {
      const [i] = topSeg(ov, s.seg, s.count, px, py, slop, undefined, 0, (j) => (!preferred || preferred.has(s.edge[j])) && !edges.includes(s.edge[j]), null, 0, only);
      if (i < 0) return;
      edges.push(s.edge[i]);
    }
  };
  const mp = !hidden.blueprints ? ov.renderer.movePlanSrc : null;
  if (mp) take(mp);
  if (ov.renderer.hasBlueprint) take(n.track, blueprintOf(n.track));
  const over = edges.length;
  take(n.track);
  return { edges, over };
}

export function preferredTrackAt(ov: Overlay, px: number, py: number, preferred: ReadonlySet<number>): number {
  const hit = preferred.size ? tracksNear(ov, px, py, 1, preferred).edges[0] : undefined;
  return hit ?? trackAt(ov, px, py);
}

/** The place (local) of the last click that took track, and the piece it took (T-5823). */
let lastTrack: { x: number; y: number; edge: number } | null = null;

/** The piece of track a click at a screen point takes, or -1, and whether it is drawn over built track (`over`).
 * T-5823 (her 12-08 call): a click again within CYCLE_PX of the last that took track, where that piece is `finished`
 * (the tool has nothing more to do with it there: picked and not narrowing, or a delete that left it), takes the
 * next piece of `tracksNear` after it, round to the first, so pieces drawn on top of each other are all reachable;
 * where it is not finished, that piece again. Without `finished`, the first. `click`: this is the click, noted for the
 * next. `stepped`: not the first. */
function trackTake(ov: Overlay, px: number, py: number, finished?: (edge: number) => boolean, click = false): { edge: number; over: boolean; stepped: boolean } {
  const back = finished && lastTrack ? ov.toScreen(lastTrack.x, lastTrack.y) : null;
  const again = !!back && Math.hypot(px - back[0], py - back[1]) <= CYCLE_PX;
  const { edges, over } = tracksNear(ov, px, py, again ? Infinity : 1);
  const k = again ? edges.indexOf(lastTrack!.edge) : -1;
  // the piece again while the tool still has something to do with it (a whole pick narrowing); past the last, the
  // first again (for `pick`, the lines under the pointer first, T-1907)
  const at = k < 0 ? 0 : !finished!(edges[k]) ? k : k + 1 < edges.length ? k + 1 : 0;
  const edge = edges.length ? edges[at] : -1;
  if (click) noteTrackClick(ov, px, py, edge);
  return { edge, over: at < over, stepped: at > 0 };
}

function noteTrackClick(ov: Overlay, px: number, py: number, edge: number) {
  const here = edge >= 0 ? ov.screenToLocal(px, py) : null;
  lastTrack = here ? { x: here[0], y: here[1], edge } : null;
}

/** The piece of track under a screen point, blueprint first as it is drawn on top, or -1 (T-2951); with `finished`,
 * a click again there steps on to the next piece under it (`trackTake`). */
export function trackAt(ov: Overlay, px: number, py: number, finished?: (edge: number) => boolean, click = false): number {
  return trackTake(ov, px, py, finished, click).edge;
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
 * clicks stay within CYCLE_PX of it (T-1907). Its network weakly: the next click may be many edits away. */
let cycle: { net: WeakRef<NetworkBuffers>; x: number; y: number; order: { num: number; i: number }[]; edge: number } | null = null;
const CYCLE_PX = 6;

/** The click-again cycle over every route under the pointer: rail and tram lines (nearest first), then
 * bus and ferry routes, then the track under the rail ones. Undefined where one route or none is there. */
function cycleShared(ov: Overlay, n: NetworkBuffers, px: number, py: number, slop: number, current: Selection, size?: (num: number, seg: number) => number): Selection | undefined {
  // a click by the last one, with one of its lines or its track selected, goes on round its order
  const back = cycle?.net.deref() === n ? ov.toScreen(cycle.x, cycle.y) : null;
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
    cycle = here ? { net: new WeakRef(n), x: here[0], y: here[1], order, edge: rail.length ? n.lines.edge[rail[0].i] : -1 } : null;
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
 * `map/trackPick.ts` `narrowsAt`), so a line on it is not picked yet. A click again on the track selected, where it
 * does not narrow, steps on to the next track under the pointer (`trackTake`). */
export function pick(ov: Overlay, px: number, py: number, trainsShown: boolean, current: Selection = null, chooseShared = false, size?: (num: number, seg: number) => number, narrows?: (edge: number) => boolean): Selection {
  // Only the live map can show track before its state has arrived.
  if (ov === live.overlay && ov.renderer.netVersion < 0) return null;
  const sel = pickHere(ov, px, py, trainsShown, current, chooseShared, size, narrows);
  if (chooseShared) noteTrackClick(ov, px, py, sel?.kind === "track" ? sel.edge : -1);
  return sel;
}

function pickHere(ov: Overlay, px: number, py: number, trainsShown: boolean, current: Selection, chooseShared: boolean, size?: (num: number, seg: number) => number, narrows?: (edge: number) => boolean): Selection {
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
  const badge = badgeAt(ov, px, py);
  if (badge) return badge;

  // trains are not drawn zoomed far out (T-205)
  if (trainsShown && !ov.renderer.trainsHidden) {
    const t = clock.now();
    const r = ov.renderer;
    const trips = r.trips, look = r.trainLook;
    // the selected train is drawn over the others (T-242), so it is tried first
    const first = current?.kind === "train" ? r.tripIndex(current.profile, current.dep - r.tripsEpoch) : -1;
    const at = pointerLocal(ov, px, py);
    // T-724: only trips on a stretch of line near the pointer are placed (same answers)
    const marked = at ? markNearBlocks(n, at[0], at[1], (Math.sqrt(best) + 1) * at[2] + 3 * LANE_HALF_M + r.bandReach + 1) : null;
    for (let k = r.tripCount - (first >= 0 ? 0 : 1); k >= 0; k--) {
      const i = k === r.tripCount ? first : k;
      if (k < r.tripCount && i === first) continue;
      // drawn where the guard holds it (T-1965); the selection keeps the timetable's departure, which its readers find
      // the trip by and add the lag to
      const prof = trips[i * 2], sel = trips[i * 2 + 1] + r.tripsEpoch, dep = sel + r.tripLag(i);
      if (marked && !tripMayBeNear(n, marked, prof, dep, t)) continue;
      const owner = profileLine(prof);
      if (hidden.lines.has(owner)) continue; // T-3420
      const at = tripAt(n, prof, dep, t, r.tripEnds ? r.tripEnds[i] + r.tripsEpoch : -Infinity, look, r.tripBays ?? undefined, i * BAY_STRIDE);
      if (!at || r.tripOnOffLevel(at)) continue; // T-3560
      if (r.detailedTrains) {
        for (let car = 0; car < at.count; car++) {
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

  // T-5823: a click again on the track selected, with nothing to narrow, steps on to the next track under the pointer
  const sel = current?.kind === "track" ? current.edge : -1;
  const finished = chooseShared && sel >= 0 ? (e: number) => e === sel && !narrows?.(e) : undefined;
  let took: ReturnType<typeof trackTake> | undefined;
  const track = () => (took ??= trackTake(ov, px, py, finished));
  if (finished && track().stepped) return { kind: "track", edge: track().edge };

  // Height/speed views do not draw line strokes; their hidden line buffers cannot win a hit.
  // A selected line has a final highlight pass above the other line strokes; the repeat click that
  // goes from the line to its track holds even where that pass crosses another line.
  // lines wider than the slop (traffic thickness, T-227) are hit across their drawn width
  const wide = ov.renderer.lineWidths, widePx = ov.renderer.slotPx;
  // lines sharing track side by side (T-1799): the band under the pointer, the selected line's only
  // when its own band is
  const bandPx = ov.renderer.pickBandPx, B = ov.renderer.pickBand;
  const lineBest = ov.renderer.slotPx ? lineSlop2(ov) : best;
  const [selectedLi, , selectedUnder] = ov.renderer.slotPx && current?.kind === "line"
    ? topSeg(ov, n.lines.seg, n.lines.count, px, py, lineBest, B, bandPx, (i) => String(n.lines.colour[i]) === current.line, wide, widePx)
    : [-1, 0];
  // blueprint track and the lines planned on it are drawn over built track and its lines (T-695)
  const bp = ov.renderer.hasBlueprint;
  let li = bandPx > 0 && !selectedUnder ? -1 : selectedLi;
  if (li < 0 && bp && ov.renderer.slotPx) [li] = topSeg(ov, n.lines.seg, n.lines.count, px, py, lineBest, B, bandPx, undefined, wide, widePx, blueprintOf(n.lines));
  if (li < 0 && (bp || (!hidden.blueprints && ov.renderer.movePlanSrc)) && track().over) return { kind: "track", edge: track().edge };
  if (li < 0 && ov.renderer.slotPx) [li] = topSeg(ov, n.lines.seg, n.lines.count, px, py, lineBest, B, bandPx, undefined, wide, widePx);
  const lineHit = li >= 0 ? String(n.lines.colour[li]) : null;
  // T-3950: 4 tracks picked whole under a line: a click on them again is the second click on track, which narrows the
  // pick to the double under the pointer (main.ts), before the line is picked again
  if (lineHit && chooseShared && narrows && current?.kind === "track") {
    const [ti] = topSeg(ov, n.track.seg, n.track.count, px, py, slop);
    if (ti >= 0 && narrows(n.track.edge[ti])) return { kind: "track", edge: n.track.edge[ti] };
  }
  if (lineHit && chooseShared) {
    const shared = cycleShared(ov, n, px, py, lineBest, current, size);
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

  if (track().edge >= 0) return { kind: "track", edge: track().edge };
  // a bus line has no strokes in the buffers (map/busLayer.ts); drawn under the track, so picked after it (its stops
  // are badges)
  if (ov.renderer.busesShown) {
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

/** Profit belongs to the bus route between stops. A click still opens the busway inspector. */
export function hoverPick(ov: Overlay, px: number, py: number, trainsShown: boolean): Selection {
  const hit = pick(ov, px, py, trainsShown);
  if (hit?.kind !== "track" || !ov.renderer.profit || !ov.renderer.busesShown) return hit;
  const w = world.peek(), e = w && edgeOf(w, hit.edge);
  if (e?.kind !== 4 || !e.built || !e.lines.length) return hit;
  const bus = ov.renderer.buses.lineAt(ov, px, py, e.lines);
  return bus < 0 ? hit : { kind: "line", line: String(bus) };
}

/** T-6167: what a click on the small badge under the pointer (CSS px) selects, or null. A mark on a junction's node (a
 * flat junction's fork, one-way track no train can use) its junction; a bus stop its own panel or its station (T-3890).
 * A mark that stands for nothing to open (a crossing, a ramp) and a street stop, which demand does not see, leave the
 * click to what is under them. The DOM badges (capacity dots, reversal signs) are above the map and take their own. */
export function badgeAt(ov: Overlay, px: number, py: number): Selection {
  const n = ov.renderer.net, zoom = live.map?.getZoom();
  const i = n?.marks && zoom !== undefined ? markAt(ov, n.marks, px, py, zoom) : -1;
  if (n && i >= 0) {
    const x = n.marks![i], y = n.marks![i + 1], level = n.marks![i + 5], J = n.junctionIds, P = n.junctions, nodes = world.peek()?.nodes;
    // (a mark is placed at its node's point and level, `networkMarks.ts`; junctions at two levels can share a point)
    for (let k = 0; k < J.length; k++) if (P[k * 2] === x && P[k * 2 + 1] === y && nodes?.get(J[k])?.level === level && !nodeOff(J[k])) return { kind: "junction", node: J[k] };
  }
  return ov.renderer.busesShown ? busStopHit(ov, px, py) : null;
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
