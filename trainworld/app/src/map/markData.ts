// The marks drawn on the map for grade changes and meeting tracks (T-629, T-655, T-1871), as
// numbers: a flat crossing, a junction at ground level, and a ramp mark for every change of level
// along track. Pure data, so the clock worker builds them with the rest of the network
// (network.ts) and map/gradeMarks.ts draws them.

/** Floats per mark: x, y (local units), shape, angle (rad, screen frame, ramps), tier
 * (0 built, 1 blueprint or being drawn), level (a ramp's far end, a junction or crossing's own),
 * and two more, 0 but for: `M_XO`, local-unit distance to the nearest station within 1.5 km, or -1 for none; `M_TOWER`, half
 * the turn of the bend it stands in (rad, + to the left along its angle) and that bend's radius (m). */
export const MARK_STRIDE = 8;

export const M_CROSSING = 0;
export const M_JUNCTION = 1;
/** a ramp whose far end is above ground (level +1 to +3) */
export const M_RAMP = 2;
/** a ramp whose far end is below ground (level -1 to -3) */
export const M_PORTAL = 3;
/** a crossing the track model refuses: heights differ by less than a level, or one is on a ramp */
export const M_BAD = 4;
/** T-3164: one-way track pointing into a node with no way on, or out of it with no way in */
export const M_CONVERGE = 5;
export const M_DIVERGE = 6;
/** T-3562: a line's run goes over this piece twice in the same direction */
export const M_REPEAT = 7;
/** T-3899: where a ramp starts or ends, a line across the track drawn only in the track level view. `angle` is
 * along the track, `level` the (fractional) level the track is at there, and tier is 0 built, 1 blueprint, plus 2
 * on double track (so it picks the track's drawn width). */
export const M_RAMPEND = 8;
/** T-2761: a built flat crossing where a line runs on one of its two tracks only; drawn as the crossing's X in amber */
export const M_LOOSE = 9;
/** A cable's tower, a bar from one cable to the other. `angle` is along the cable. No pointer finds it. */
export const M_TOWER = 10;
/** A planned crossover's zoomed-out blueprint bar, drawn over the line until the tracks part. No pointer finds it. */
export const M_XO = 11;
/** Marks that no pointer finds and nothing clears or deduplicates against. */
export const M_NO_PICK: ReadonlySet<number> = new Set([M_RAMPEND, M_TOWER, M_XO]);

import { fifths, LEVEL_M } from "../game/types";

/** T-3062: a flat crossing's modes ride in its level slot as 0.04 per tram track: level + 0.04 for a
 * tram over rail track (the tram yields), + 0.08 for two tram tracks. Under half a fifth (T-4754: levels are in
 * fifths), so the level still rounds to itself to a fifth and to its whole level, and every reader of the level
 * is unaffected. The shader (gradeMarks.ts) decodes the same. */
export const CROSS_TRAM = 0.04;
export const packCross = (level: number, trams: number) => level + CROSS_TRAM * trams;
/** The tram tracks (0 to 2) of a crossing's packed level. */
export const crossTrams = (packed: number) => Math.round((packed - fifths(packed)) / CROSS_TRAM);
/** GLSL twin of `crossTrams`, decoding tram tracks (0 to 2) from a crossing's packed level. */
export const CROSS_TRAMS_GLSL = `int crossTrams(float packed) { return int(round((packed - round(packed * 5.0) / 5.0) / ${CROSS_TRAM})); }`;

/** A step between two samples that changes the height by more than this is on a ramp, m. */
const SLOPE_M = 1e-3;
/** A sample this close to the ground is on it, m. */
const GROUND_M = 0.1;

/** Appends to `out` one mark for every ramp in `pts` (x, y, height triples, local units): a stretch
 * where the height keeps rising or keeps falling, up to the level it reaches. The mark sits at the
 * middle of the stretch and points along the track toward the end that is farther from the ground;
 * its level is that end's. A stretch that crosses the ground (-1 to +2) gets one mark for each side. */
export function rampMarks(pts: ArrayLike<number>, tier: number, out: number[], tracks = 0, variant = 0) {
  const n = pts.length / 3;
  const dz = (k: number) => pts[k * 3 + 5] - pts[k * 3 + 2];
  let k = 0;
  while (k + 1 < n) {
    if (Math.abs(dz(k)) <= SLOPE_M) { k++; continue; }
    const rising = dz(k) > 0;
    let end = k + 1;
    while (end + 1 < n && (rising ? dz(end) > SLOPE_M : dz(end) < -SLOPE_M)) end++;
    if (tracks) {
      const tr = tier + (tracks === 2 ? 2 : 0) + 4 * variant;
      rampEnd(pts, k, k + 1, tr, out);
      rampEnd(pts, end, end - 1, tr, out);
    }
    const run: number[] = [];
    for (let j = k; j <= end; j++) run.push(pts[j * 3], pts[j * 3 + 1], pts[j * 3 + 2]);
    // split at the ground, so each side is a ramp to its own level
    let cut = -1, onGround = -1;
    for (let j = 0; j + 1 < run.length / 3; j++) {
      if (j > 0 && Math.abs(run[j * 3 + 2]) < GROUND_M) { onGround = j; break; }
      if (run[j * 3 + 2] * run[j * 3 + 5] < 0) { cut = j; break; }
    }
    if (onGround > 0) {
      markRun(run.slice(0, onGround * 3 + 3), tier, out);
      markRun(run.slice(onGround * 3), tier, out);
    } else if (cut < 0) markRun(run, tier, out);
    else {
      const a = run[cut * 3 + 2], b = run[cut * 3 + 5], t = a / (a - b);
      const cx = run[cut * 3] + t * (run[cut * 3 + 3] - run[cut * 3]);
      const cy = run[cut * 3 + 1] + t * (run[cut * 3 + 4] - run[cut * 3 + 1]);
      markRun([...run.slice(0, cut * 3 + 3), cx, cy, 0], tier, out);
      markRun([cx, cy, 0, ...run.slice(cut * 3 + 3)], tier, out);
    }
    k = end;
  }
}

/** A ramp end at point `j`, along the track toward point `to`; left out where the height is not a fifth of a
 * level, which is an edge boundary partway up a ramp rather than the ramp's end. */
function rampEnd(pts: ArrayLike<number>, j: number, to: number, tier: number, out: number[]) {
  const lv = pts[j * 3 + 2] / LEVEL_M;
  if (Math.abs(lv - fifths(lv)) > 0.02) return;
  const dx = pts[to * 3] - pts[j * 3], dy = pts[to * 3 + 1] - pts[j * 3 + 1];
  if (dx === 0 && dy === 0) return;
  out.push(pts[j * 3], pts[j * 3 + 1], M_RAMPEND, Math.atan2(dy, dx), tier, Math.max(-3, Math.min(3, lv)), 0, 0);
}

/** The mark of one ramp stretch that stays on one side of the ground. */
function markRun(run: number[], tier: number, out: number[]) {
  const n = run.length / 3;
  const zFirst = run[2], zLast = run[(n - 1) * 3 + 2];
  const forward = Math.abs(zLast) >= Math.abs(zFirst);
  const zFar = forward ? zLast : zFirst;
  const steps = fifths(Math.abs(zFar) / LEVEL_M);
  if (steps < 0.2) return;
  const level = Math.sign(zFar) * Math.min(3, steps);
  let total = 0;
  for (let j = 0; j + 1 < n; j++) total += Math.hypot(run[j * 3 + 3] - run[j * 3], run[j * 3 + 4] - run[j * 3 + 1]);
  if (total < 1e-6) return;
  let left = total / 2;
  for (let j = 0; j + 1 < n; j++) {
    const dx = run[j * 3 + 3] - run[j * 3], dy = run[j * 3 + 4] - run[j * 3 + 1], len = Math.hypot(dx, dy);
    if (left > len && j + 2 < n) { left -= len; continue; }
    const t = len > 0 ? Math.min(1, left / len) : 0;
    out.push(run[j * 3] + t * dx, run[j * 3 + 1] + t * dy, zFar > 0 ? M_RAMP : M_PORTAL, Math.atan2(forward ? dy : -dy, forward ? dx : -dx), tier, level, 0, 0);
    return;
  }
}
