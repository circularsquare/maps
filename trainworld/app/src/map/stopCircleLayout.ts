// T-6442: Platform pairs alternate columns so a half-step across leaves a full step between pairs in the same column.

import { spreadApart } from "./trackButtonRow";
import { compass } from "../game/trackShare";
import type { Visit } from "../game/exactRows";

/** Fallback centre-to-centre track spacing in metres (`2 * HALF_GAP_M`) when an anchor piece's drawn slot lines are unavailable. */
const TRACK_PITCH_M = 4;
const GAP_PX = 4;
// Pick platforms matches the old threshold for a 200 m station; exact stops shows 2 zoom levels (4x) further out.
const PLAT_BUTTON_ZOOM = 14.5;
const EXACT_PLAT_BUTTON_ZOOM = 12.5;
const PASSES = 8;
export const ANY_PLACE = 254;

export interface CirclePlat {
  side: number;
  heading: number;
  on: boolean;
  place: number;
  across: number;
  against?: boolean;
  /** -1 off, 0 Auto, 1 Pinned, 2 used by Any (only the A button is on). */
  pin?: number;
  /** the stop here stands in for another station's, and a click makes it a stop of its own */
  standIn?: boolean;
  /** T-6207: 1-based stop number(s) from the sim's `line_platform_visits`, e.g. "1" or "3, 9". */
  num?: string;
  /** With several numbers: the stop a click takes off, the highest one shown (`lastRowAt`). */
  drop?: readonly [run: number, index: number];
}

export interface CircleItem {
  key: string;
  station: string;
  level: number;
  /** station centre on screen, CSS px */
  sx: number;
  sy: number;
  /** unit vector along the platform axis on screen */
  ax: number;
  ay: number;
  /** offset across the platform from station centre, CSS px */
  acrossPx: number;
  /** current slide along the platform axis, CSS px */
  along: number;
  /** Maximum slide allows for the outer buttons even on short platforms. */
  limit: number;
  /** circle diameter, CSS px */
  d: number;
  /** final screen position, CSS px */
  x: number;
  y: number;
  /** sort order within a station */
  across: number;
  side: number;
  place: number;
}

export function platsFit(plats: readonly CirclePlat[], exact: boolean, zoom: number): boolean {
  const count = plats.reduce((n, p) => n + Number(p.place !== ANY_PLACE), 0);
  return count <= (exact ? 1 : 2) || zoom >= (exact ? EXACT_PLAT_BUTTON_ZOOM : PLAT_BUTTON_ZOOM);
}

export function stationCircles(
  station: string,
  level: number,
  buttons: CirclePlat[],
  sx: number,
  sy: number,
  axisRad: number,
  lengthM: number,
  mPerPx: number,
  d: number,
  anchors?: ReadonlyMap<CirclePlat, readonly [number, number]>,
  totalTracks?: number,
): CircleItem[] {
  const plats = buttons.filter(p => p.place !== ANY_PLACE);
  const ax = Math.cos(axisRad), ay = Math.sin(axisRad);
  const nx = -ay, ny = ax;
  const lo = Math.min(...plats.map((p) => p.across));
  const hi = Math.max(...plats.map((p) => p.across));
  const mid = totalTracks && plats.every((p) => p.place !== 255) ? (totalTracks - 1) / 2 : (lo + hi) / 2;
  const halfLen = (lengthM / mPerPx) / 2;
  const step = d + GAP_PX;

  // T-5140: on the same track, place side 1 (-axis) before side 0 (+axis) so paired direction chevrons point outward (< >)
  const sorted = [...plats].sort((a, b) => a.across - b.across || b.side - a.side || a.place - b.place);
  const tracks: CirclePlat[][] = [];
  for (const p of sorted) {
    const last = tracks[tracks.length - 1];
    if (last && last[0].across === p.across) last.push(p);
    else tracks.push([p]);
  }
  // spreadApart expects decreasing projections, while across grows toward the right.
  const positions = tracks.map(([p]) => {
    const anc = anchors?.get(p);
    return anc ? (sx - anc[0]) * nx + (sy - anc[1]) * ny : (mid - p.across) * (TRACK_PITCH_M / mPerPx);
  });
  const spread = spreadApart(positions, step / 2);
  const limit = Math.max(halfLen, 1.5 * step);
  const items = tracks.flatMap((track, i) => {
    const acrossPx = -spread[i];
    const centre = tracks.length === 1 ? 0 : i % 2 ? step : -step;
    return track.map((p, j) => {
      const along = centre + (j - (track.length - 1) / 2) * step;
      return {
        key: `${station}/${p.side}/${p.place}`,
        station, level, sx, sy, ax, ay, acrossPx, along, limit, d,
        x: sx + nx * acrossPx + ax * along,
        y: sy + ny * acrossPx + ay * along,
        across: p.across, side: p.side, place: p.place,
      };
    });
  });
  // Keep the regular pairs fixed when an end starts or stops offering A.
  let acrossPx = -spread[spread.length - 1];
  for (const p of buttons) {
    if (p.place !== ANY_PLACE) continue;
    acrossPx += step;
    items.push({
      key: `${station}/${p.side}/${p.place}`,
      station, level, sx, sy, ax, ay, acrossPx, along: 0, limit, d,
      x: sx + nx * acrossPx, y: sy + ny * acrossPx,
      across: p.across, side: p.side, place: p.place,
    });
  }
  return items;
}

/** Push overlapping circles from different stations (complexes, stacked levels, crossing lines) apart along
 * their own platform axes, allowing for the width of the staggered columns. */
export function resolveOverlaps(items: CircleItem[]): void {
  const n = items.length;
  if (n < 2) return;
  // Deterministic order: lower level first, then key
  items.sort((a, b) => a.level - b.level || (a.key < b.key ? -1 : a.key > b.key ? 1 : 0));

  for (let pass = 0; pass < PASSES; pass++) {
    let moved = 0;
    for (let i = 0; i < n; i++) {
      const a = items[i];
      for (let j = i + 1; j < n; j++) {
        const b = items[j];
        if (a.station === b.station) continue;
        const minDist = (a.d + b.d) / 2 + GAP_PX;
        const dx = b.x - a.x, dy = b.y - a.y;
        if (Math.abs(dx) >= minDist || Math.abs(dy) >= minDist) continue;
        const dist = Math.hypot(dx, dy);
        if (dist >= minDist) continue;
        const ov = (minDist - dist) / 2;
        // Direction to push b away from a along each circle's own axis; tie-break when coincident
        let da = dist > 1e-3 ? -((dx * a.ax + dy * a.ay) / dist) : -1;
        let db = dist > 1e-3 ? (dx * b.ax + dy * b.ay) / dist : 1;
        if (Math.abs(da) < 0.05) da = -1;
        if (Math.abs(db) < 0.05) db = 1;
        const sa = Math.max(-a.limit, Math.min(a.limit, a.along + Math.sign(da) * ov));
        const sb = Math.max(-b.limit, Math.min(b.limit, b.along + Math.sign(db) * ov));
        const ma = sa - a.along, mb = sb - b.along;
        if (Math.abs(ma) > 1e-3) {
          a.along = sa;
          a.x += a.ax * ma;
          a.y += a.ay * ma;
          moved = Math.max(moved, Math.abs(ma));
        }
        if (Math.abs(mb) > 1e-3) {
          b.along = sb;
          b.x += b.ax * mb;
          b.y += b.ay * mb;
          moved = Math.max(moved, Math.abs(mb));
        }
      }
    }
    if (moved < 0.25) break;
  }
}

/** T-5122 / T-5054 / T-5189: canonical 1-based track number (1, 2, 3...) for a platform circle across its station,
 * ordered left-to-right looking along the canonical east/north heading (matching PlatformPicture and TrackPicture).
 * Uses the station's total track count (`totalTracks`) when known so partial platform lists (e.g. one direction at an
 * end stop, or stations with bare tracks) keep their true track numbers. */
export function trackNumber(p: CirclePlat, allPlats: readonly CirclePlat[], totalTracks?: number): number {
  const ref0 = allPlats.find((q) => q.side === 0);
  const ref1 = allPlats.find((q) => q.side === 1);
  const h0 = ref0 ? ref0.heading : ref1 ? ref1.heading + Math.PI : p.heading;
  const b = compass(h0);
  // `across` grows to the right of side 0's heading; flip when side 0 faces west/south so 1 is always north/west
  const canonical = b === "east" || b === "north";
  if (totalTracks && totalTracks >= 1 && p.place !== 255 && Number.isInteger(p.across) && p.across >= 0 && p.across < totalTracks) {
    return canonical ? p.across + 1 : totalTracks - p.across;
  }
  const uniq = [...new Set(allPlats.filter(q => q.place !== ANY_PLACE).map((q) => q.across))].sort((a, b) => (canonical ? a - b : b - a));
  const idx = uniq.indexOf(p.across);
  return idx >= 0 ? idx + 1 : 1;
}

/** Map exact-mode visits to per-station formatted number strings ("1", "3, 9") for zoomed-out merged station circles. */
export function buildVisitLabels(visits: Visit[], fallbackStops: string[]): Map<string, string> {
  const byStation = new Map<string, number[]>();
  if (visits.length) {
    visits.forEach((v, k) => {
      const id = String(v.node);
      (byStation.get(id) ?? byStation.set(id, []).get(id)!).push(k + 1);
    });
  } else if (fallbackStops.length) {
    fallbackStops.forEach((id, k) => {
      (byStation.get(id) ?? byStation.set(id, []).get(id)!).push(k + 1);
    });
  }
  const station = new Map<string, string>();
  for (const [id, nums] of byStation) station.set(id, nums.join(", "));
  return station;
}
