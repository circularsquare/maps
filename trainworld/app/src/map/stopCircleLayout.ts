// T-3981: per-track stop circle layout (pushed apart along each platform within its length, across
// stacked/crossing stations too) and mapping of exact-mode visit numbers onto each station's circles.

import { compass } from "../game/oneTrack";
import type { LineStats } from "../game/types";
import type { Visit } from "../ui/inspector/ExactStops";
import type { Overlay } from "./overlay";

/** Fallback centre-to-centre track spacing in metres (`2 * HALF_GAP_M`) when an anchor piece's drawn slot lines are unavailable. */
const TRACK_PITCH_M = 4;
const GAP_PX = 4;
const PASSES = 8;

type Net = NonNullable<Overlay["renderer"]["net"]>;

export interface CirclePlat {
  side: number;
  heading: number;
  on: boolean;
  place: number;
  across: number;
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
  /** maximum |along| so the circle's centre stays within its platform's length, CSS px */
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

/** Minimum screen separation across the station between adjacent distinct tracks, or Infinity when all share one track. */
function distinctTracksClear(
  plats: readonly CirclePlat[],
  mPerPx: number,
  step: number,
  axisRad?: number,
  sx?: number,
  sy?: number,
  anchors?: ReadonlyMap<CirclePlat, readonly [number, number]>,
): boolean {
  const byAcross = new Map<number, number>();
  const useAnc = anchors !== undefined && axisRad !== undefined && sx !== undefined && sy !== undefined;
  const nx = useAnc ? -Math.sin(axisRad) : 0;
  const ny = useAnc ? Math.cos(axisRad) : 0;
  for (const p of plats) {
    if (byAcross.has(p.across)) continue;
    const anc = useAnc ? anchors.get(p) : undefined;
    byAcross.set(p.across, anc && sx !== undefined && sy !== undefined ? (anc[0] - sx) * nx + (anc[1] - sy) * ny : p.across * (TRACK_PITCH_M / mPerPx));
  }
  const pos = [...byAcross.values()].sort((a, b) => a - b);
  for (let i = 1; i < pos.length; i++) {
    if (pos[i] - pos[i - 1] < step) return false;
  }
  return true;
}

/** Whether a station's platform circles fit along its platform on screen (notes/T-3444-design/04-stops.md):
 * a row of n fits when n * (d + GAP_PX) <= lengthM / mPerPx + d + GAP_PX. T-5140: when distinct tracks clear each
 * other across the platform (`plats`), only the max circles per track (at most 2) need to fit along its length. */
export function platsFit(
  count: number,
  lengthM: number,
  mPerPx: number,
  d: number,
  exact: boolean,
  plats?: readonly CirclePlat[],
  axisRad?: number,
  sx?: number,
  sy?: number,
  anchors?: ReadonlyMap<CirclePlat, readonly [number, number]>,
): boolean {
  if (count <= (exact ? 1 : 2)) return true;
  const step = d + GAP_PX;
  let alongCount = count;
  if (plats && plats.length === count) {
    const byAcross = new Map<number, number>();
    for (const p of plats) byAcross.set(p.across, (byAcross.get(p.across) ?? 0) + 1);
    if (byAcross.size > 1 && distinctTracksClear(plats, mPerPx, step, axisRad, sx, sy, anchors)) {
      alongCount = Math.max(...byAcross.values());
    }
  }
  return alongCount * step <= lengthM / mPerPx + step;
}

/** Anchor a station's circles on their drawn tracks and push overlapping ones apart along the platform axis. */
export function stationCircles(
  station: string,
  level: number,
  plats: CirclePlat[],
  sx: number,
  sy: number,
  axisRad: number,
  lengthM: number,
  mPerPx: number,
  d: number,
  anchors?: ReadonlyMap<CirclePlat, readonly [number, number]>,
  totalTracks?: number,
): CircleItem[] {
  const ax = Math.cos(axisRad), ay = Math.sin(axisRad);
  const nx = -ay, ny = ax;
  const lo = Math.min(...plats.map((p) => p.across));
  const hi = Math.max(...plats.map((p) => p.across));
  const mid = totalTracks && plats.every((p) => p.place !== 255) ? (totalTracks - 1) / 2 : (lo + hi) / 2;
  const halfLen = (lengthM / mPerPx) / 2;
  const step = d + GAP_PX;

  // T-5140: on the same track, place side 1 (-axis) before side 0 (+axis) so paired direction chevrons point outward (< >)
  const sorted = [...plats].sort((a, b) => a.across - b.across || b.side - a.side || a.place - b.place);
  const bases: [number, number][] = [];
  const items: CircleItem[] = sorted.map((p) => {
    const anc = anchors?.get(p);
    const acrossPx = anc ? (anc[0] - sx) * nx + (anc[1] - sy) * ny : (p.across - mid) * (TRACK_PITCH_M / mPerPx);
    const bx = anc ? anc[0] : sx + nx * acrossPx;
    const by = anc ? anc[1] : sy + ny * acrossPx;
    bases.push([bx, by]);
    return {
      key: `${station}/${p.side}/${p.place}`,
      station,
      level,
      sx,
      sy,
      ax,
      ay,
      acrossPx,
      along: 0,
      limit: halfLen,
      d,
      x: bx,
      y: by,
      across: p.across,
      side: p.side,
      place: p.place,
    };
  });

  if (items.length > 1) {
    // Check if distinct tracks clear each other across the station (high zoom): if so, each track lays its own 1-2 buttons along it
    const tracksClear = distinctTracksClear(sorted, mPerPx, step, axisRad, sx, sy, anchors);
    if (tracksClear) {
      let i = 0;
      while (i < items.length) {
        let j = i + 1;
        while (j < items.length && items[j].across === items[i].across) j++;
        const m = j - i;
        if (m > 1) {
          const effLimit = Math.max(halfLen, ((m - 1) / 2) * step);
          for (let k = 0; k < m; k++) {
            const raw = (k - (m - 1) / 2) * step;
            const along = Math.max(-effLimit, Math.min(effLimit, raw));
            const [bx, by] = bases[i + k];
            items[i + k].limit = effLimit;
            items[i + k].along = along;
            items[i + k].x = bx + ax * along;
            items[i + k].y = by + ay * along;
          }
        }
        i = j;
      }
    } else {
      const n = items.length;
      const effLimit = Math.max(halfLen, ((n - 1) / 2) * step);
      for (let i = 0; i < n; i++) {
        const raw = (i - (n - 1) / 2) * step;
        const along = Math.max(-effLimit, Math.min(effLimit, raw));
        const [bx, by] = bases[i];
        items[i].limit = effLimit;
        items[i].along = along;
        items[i].x = bx + ax * along;
        items[i].y = by + ay * along;
      }
    }
  }

  return items;
}

/** Push overlapping circles from different stations (complexes, stacked levels, crossing lines) apart along
 * their own platform axes, keeping each centre within its platform's length. */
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

/** World-frame travel heading (radians CCW from east) of `run` (0 out, 1 back) at station `nodeId`,
 * read from `st.path` / `st.back` and `net.edgePts`. Null when the path does not reach the station. */
export function runHeadingAt(
  n: Net,
  st: LineStats,
  run: number,
  nodeId: number,
  sx: number,
  sy: number,
  edgesById: ReadonlyMap<number, { a: number; b: number }>,
): number | null {
  const path = run === 0 ? st.path : st.back ?? st.path.slice().reverse().map((v) => v ^ 1);
  if (!path.length) return null;

  // 1. Endpoint match on an edge of the run's path
  for (const v of path) {
    const edgeId = v >> 1, dir = v & 1;
    const e = edgesById.get(edgeId);
    if (!e || (e.a !== nodeId && e.b !== nodeId)) continue;
    const pts = n.edgePts.get(edgeId);
    if (!pts || pts.length < 6) continue;
    const end = (dir === 0 && e.b === nodeId) || (dir === 1 && e.a === nodeId);
    const k = end === (dir === 0) ? pts.length - 6 : 0;
    const dx = (pts[k + 3] - pts[k]) * (dir === 0 ? 1 : -1);
    const dy = (pts[k + 4] - pts[k + 1]) * (dir === 0 ? 1 : -1);
    if (dx || dy) return Math.atan2(-dy, dx);
  }

  // 2. Anchored mid-edge: nearest segment of any path edge to the station's local coordinates
  let bestD2 = Infinity, bestDx = 0, bestDy = 0;
  for (const v of path) {
    const edgeId = v >> 1, dir = v & 1;
    const pts = n.edgePts.get(edgeId);
    if (!pts || pts.length < 6) continue;
    for (let k = 0; k + 5 < pts.length; k += 3) {
      const x0 = pts[k], y0 = pts[k + 1], x1 = pts[k + 3], y1 = pts[k + 4];
      const ux = x1 - x0, uy = y1 - y0;
      const len2 = ux * ux + uy * uy;
      if (len2 < 1e-6) continue;
      const t = Math.max(0, Math.min(1, ((sx - x0) * ux + (sy - y0) * uy) / len2));
      const d2 = (x0 + t * ux - sx) ** 2 + (y0 + t * uy - sy) ** 2;
      if (d2 < bestD2) {
        bestD2 = d2;
        bestDx = dir === 0 ? ux : -ux;
        bestDy = dir === 0 ? uy : -uy;
      }
    }
  }
  return bestD2 < Infinity && (bestDx || bestDy) ? Math.atan2(-bestDy, bestDx) : null;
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
  const uniq = [...new Set(allPlats.map((q) => q.across))].sort((a, b) => (canonical ? a - b : b - a));
  const idx = uniq.indexOf(p.across);
  return idx >= 0 ? idx + 1 : 1;
}

/** Map exact-mode visits to per-station and per-platform formatted number strings ("1", "3, 9"). */
export function buildVisitLabels(
  visits: Visit[],
  fallbackStops: string[],
  platsByStation: ReadonlyMap<string, CirclePlat[]>,
  isPlatOn: (id: string, p: CirclePlat) => boolean,
  headingAt: (run: number, nodeId: number) => number | null,
  allowRepeat?: (id: string) => boolean,
): { station: Map<string, string>; plat: Map<string, string> } {
  const byStation = new Map<string, { run: number; num: number }[]>();
  if (visits.length) {
    visits.forEach((v, k) => {
      const id = String(v.node);
      (byStation.get(id) ?? byStation.set(id, []).get(id)!).push({ run: v.run, num: k + 1 });
    });
  } else if (fallbackStops.length) {
    fallbackStops.forEach((id, k) => {
      (byStation.get(id) ?? byStation.set(id, []).get(id)!).push({ run: 0, num: k + 1 });
    });
  }

  const station = new Map<string, string>();
  const plat = new Map<string, string>();

  for (const [id, list] of byStation) {
    station.set(id, list.map((x) => x.num).join(", "));
    const plats = platsByStation.get(id);
    if (!plats?.length) continue;
    const onPlats = plats.filter((p) => isPlatOn(id, p));
    if (!onPlats.length) continue;

    if (onPlats.length === 1) {
      const p = onPlats[0];
      plat.set(`${id}/${p.side}/${p.place}`, list.map((x) => x.num).join(", "));
      continue;
    }

    const perPlat = new Map<string, number[]>();
    const nodeNum = Number(id);
    for (const item of list) {
      const h = headingAt(item.run, nodeNum);
      let chosen = onPlats[0];
      if (h !== null) {
        let best = -2;
        for (const p of onPlats) {
          const c = Math.cos(h - p.heading);
          if (c > best) {
            best = c;
            chosen = p;
          }
        }
      }
      const key = `${id}/${chosen.side}/${chosen.place}`;
      (perPlat.get(key) ?? perPlat.set(key, []).get(key)!).push(item.num);
    }
    // T-5122: each exact stop number appears once; repeat across multiple lit platforms only for
    // multi-track or wide-terminal platform choices, never arrive-and-teleport on a plain 2-track station.
    if (list.length === 1 && allowRepeat?.(id)) {
      for (const p of onPlats) {
        const key = `${id}/${p.side}/${p.place}`;
        if (!perPlat.has(key)) perPlat.set(key, [list[0].num]);
      }
    }
    for (const [key, nums] of perPlat) plat.set(key, nums.join(", "));
  }

  return { station, plat };
}
