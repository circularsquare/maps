// Platform shapes (T-144, T-189, T-204), shared by the GPU drawing (renderer.ts STATION_VS),
// picking, the placement ghost and the cut-out above the demand bubbles (demandOverlay.ts).
//
// A platform is drawn where it is on the ground: a band along its track, as long as the platform,
// following the track's own line (`PlatformShape.pts`), with flat ends.
// Through a station the platform is centred on the node; at a dead end it runs from the node along
// the track, as the trains stop at its middle there (sim service.rs). Its width is fixed on the
// ground too (T-204), so the box keeps one shape at every zoom. Zoomed out (below
// STATION_BOX_ZOOM) every station is its own dot instead, a complex's dots joined by connectors under
// one outline (T-313, renderer.ts), and below STATIONS_ZOOM ordinary dots are hidden (T-205, T-542).
// Selection never changes the size: a selected station gets an outline and a glow (T-189). The
// player's links are drawn as thin bridges between two platforms (T-217, `bridgeEnds`,
// `bridgeShape`).

import { isTram, specOf, TRACK_SPECS } from "../game/trackKinds";
import { unitPerPxAt } from "./geo";
import { interp } from "./gl";
import { LINE_PX } from "./strokeWidth";

export type Project = (x: number, y: number) => [number, number];

/** From this zoom stations are drawn as platforms along the track, further out as dots (T-189,
 * T-553). At 14 a pixel is about 3.6 m at New York's latitude, so a 150-200 m platform is 40-55 px
 * long. */
export const STATION_BOX_ZOOM = 14;
/** The zoom a box's width is set at: its width on screen there is its width on the ground, and from
 * there out to STATION_BOX_ZOOM it keeps that width on screen instead of thinning (T-553). */
export const BOX_WIDTH_ZOOM = 15;
/** Below this zoom no station dot is drawn or picked, only the lines (T-205, T-542). A selected
 * station is still drawn. */
export const STATIONS_ZOOM = 9;
/** Below this zoom no train is drawn or picked (T-205, T-542). */
export const TRAINS_ZOOM = 10;
/** Half a platform's true width, m: two tracks either side of an island platform, about 12 m in
 * all. The drawn box is wider (T-204): as wide on the ground as a plain line and its rim are at
 * BOX_WIDTH_ZOOM, less a quarter (T-239), about 16 m at New York's latitude. */
export const PLATFORM_HALF_M = 6;
/** Local units per CSS px at BOX_WIDTH_ZOOM: a box's fixed width, set on screen there, in units
 * on the ground (T-204). */
const BOX_UNIT = unitPerPxAt(BOX_WIDTH_ZOOM);

/** Where a platform lies, from the station node, in local units (renderer's buffers). */
export interface PlatformShape {
  /** the platform's middle, from the node */
  mx: number;
  my: number;
  /** half the platform along its track at its middle: direction of the track there, length half
   * the platform's length */
  ax: number;
  ay: number;
  /** half the angle the track turns along the platform, rad; positive bends towards the left of
   * (ax, ay), i.e. towards (-ay, ax) */
  phi: number;
  /** the track's centre line along the platform (T-254), PLATFORM_POINTS points (x, y pairs) from
   * the node, evenly spaced along the track from the platform's -axis end to its +axis end; absent:
   * the arc of `phi` */
  pts?: ArrayLike<number>;
}

/** Points a platform's centre line is sampled at (T-254): 12 stretches, 12-17 m on a 150-200 m
 * platform, each turning 7 degrees or less on a 150 m radius curve (9 points showed facets on the
 * outline at zoom 16.5, 34 St-Hudson Yards). The shaders' loops, varyings and the selection
 * texture are sized by it. */
export const PLATFORM_POINTS = 13;

/** The point `d` along a polyline of x, y, z triples; past its end, straight on along its last
 * stretch (`extend`) or clamped to the end. */
function along(p: ArrayLike<number>, d: number, extend = false): [number, number] {
  let left = d;
  const n = p.length / 3;
  let lx = 1, ly = 0;
  for (let k = 0; k + 1 < n; k++) {
    const dx = p[k * 3 + 3] - p[k * 3], dy = p[k * 3 + 4] - p[k * 3 + 1], l = Math.hypot(dx, dy);
    if (l < 1e-9) continue;
    if (left <= l) return [p[k * 3] + (dx * left) / l, p[k * 3 + 1] + (dy * left) / l];
    left -= l;
    lx = dx / l; ly = dy / l;
  }
  if (!n) return [0, 0];
  const ex = p[(n - 1) * 3], ey = p[(n - 1) * 3 + 1];
  return extend ? [ex + lx * left, ey + ly * left] : [ex, ey];
}

/** The first nonzero direction along a polyline, unit; null if it has none. */
function heading(p: ArrayLike<number>): [number, number] | null {
  for (let k = 0; k + 5 < p.length; k += 3) {
    const dx = p[k + 3] - p[k], dy = p[k + 4] - p[k + 1], l = Math.hypot(dx, dy);
    if (l > 1e-9) return [dx / l, dy / l];
  }
  return null;
}

/** T-5429: whether a box laid out from a node along way `first` (`platformShape`'s, starting at the node) runs against
 * piece `pts` (a to b) ending there (`atA`: at its a end): b to a, so the box's left is the piece's right. */
export function runsAgainst(first: ArrayLike<number>, pts: ArrayLike<number>, atA: boolean): boolean {
  const f = heading(first), e = heading(atA ? pts : reversed(pts));
  return !!f && !!e && (f[0] * e[0] + f[1] * e[1] > 0) !== atA;
}

/** A polyline of x, y, z triples turned round. */
export function reversed(p: Float64Array): Float64Array;
export function reversed(p: Float32Array): Float32Array;
export function reversed(p: ArrayLike<number>): Float32Array | Float64Array;
export function reversed(p: ArrayLike<number>): Float32Array | Float64Array {
  const n = p.length / 3, out = p instanceof Float64Array ? new Float64Array(p.length) : new Float32Array(p.length);
  for (let k = 0; k < n; k++) out.set([p[(n - 1 - k) * 3], p[(n - 1 - k) * 3 + 1], p[(n - 1 - k) * 3 + 2]], k * 3);
  return out;
}

/**
 * T-4037: a station inside a piece (an anchor, no track end at it) as a node would have it: the piece's polyline `p`
 * (x, y, z triples) cut at the point nearest (x, y), as the two ways out of that point, towards the piece's b end
 * and towards its a end, both starting at that nearest point with its interpolated z.
 */
export function waysThrough(p: ArrayLike<number>, x: number, y: number): [number[], number[]] {
  const n = Math.floor(p.length / 3);
  if (n < 2) return [[], []];
  let k = 0, best = Infinity, bt = 0;
  for (let i = 0; i + 1 < n; i++) {
    const dx = p[i * 3 + 3] - p[i * 3], dy = p[i * 3 + 4] - p[i * 3 + 1], l2 = dx * dx + dy * dy;
    const t = l2 > 1e-12 ? Math.max(0, Math.min(1, ((x - p[i * 3]) * dx + (y - p[i * 3 + 1]) * dy) / l2)) : 0;
    const d = (p[i * 3] + t * dx - x) ** 2 + (p[i * 3 + 1] + t * dy - y) ** 2;
    if (d < best) [best, k, bt] = [d, i, t];
  }
  const px = p[k * 3] + bt * (p[k * 3 + 3] - p[k * 3]);
  const py = p[k * 3 + 1] + bt * (p[k * 3 + 4] - p[k * 3 + 1]);
  const z = p[k * 3 + 2] + bt * (p[k * 3 + 5] - p[k * 3 + 2]);
  const toB: number[] = [px, py, z], toA: number[] = [px, py, z];
  for (let i = k + 1; i < n; i++) toB.push(p[i * 3], p[i * 3 + 1], p[i * 3 + 2]);
  for (let i = k; i >= 0; i--) toA.push(p[i * 3], p[i * 3 + 1], p[i * 3 + 2]);
  return [toB, toA];
}

/**
 * Where a platform lies on its track. `ways`: the track leaving the station node, one polyline
 * per edge end there (x, y, z triples starting at the node); `first`: the one the platform follows
 * (the edge with the most lines, map/network.ts). The platform carries on through the node along
 * the way most nearly opposite `first`; at a dead end (no other way) it runs from the node along
 * `first`. `half`: half the platform's length, local units.
 */
export function platformShape(ways: ArrayLike<number>[], first: number, half: number): PlatformShape {
  const a = ways[first];
  if (!a || a.length < 6) return { mx: 0, my: 0, ax: half, ay: 0, phi: 0 };
  const ha = heading(a);
  let b: ArrayLike<number> | null = null, best = Infinity;
  for (let i = 0; ha && i < ways.length; i++) {
    const h = i === first ? null : heading(ways[i]);
    if (!h) continue;
    const dot = h[0] * ha[0] + h[1] * ha[1];
    if (dot < best) [best, b] = [dot, ways[i]];
  }
  const node: [number, number] = [a[0], a[1]];
  // the track itself along the platform (T-254, Anita: "ideally we actually fit the track"): from
  // the -axis end to the +axis end, straight on past the end of the track if it stops short
  const pts: number[] = [];
  for (let i = 0; i < PLATFORM_POINTS; i++) {
    const t = -half + (2 * half * i) / (PLATFORM_POINTS - 1);
    const q = b ? (t < 0 ? along(b, -t, true) : along(a, t, true)) : along(a, t + half, true);
    pts.push(q[0] - node[0], q[1] - node[1]);
  }
  return shapeFromPoints(pts, half, ha);
}

/** Build a `PlatformShape` from `PLATFORM_POINTS` `(x, y)` offsets relative to the station node (local units),
 * ordered from the `-axis` end to the `+axis` end. */
export function shapeFromPoints(pts: ArrayLike<number>, half: number, fallbackDir?: [number, number] | null): PlatformShape {
  const last = (PLATFORM_POINTS - 1) * 2, midIdx = ((PLATFORM_POINTS - 1) >> 1) * 2;
  const e0x = pts[0], e0y = pts[1], e1x = pts[last], e1y = pts[last + 1];
  const mx = pts[midIdx], my = pts[midIdx + 1];
  const cx = e1x - e0x, cy = e1y - e0y, cl = Math.hypot(cx, cy);
  if (cl < 1e-9) return { mx, my, ax: (fallbackDir?.[0] ?? 1) * half, ay: (fallbackDir?.[1] ?? 0) * half, phi: 0, pts };
  const tx = cx / cl, ty = cy / cl, c = cl / 2;
  // the middle's offset to the left of the chord; the ends bend away from it, so the circle's
  // centre is to the right when the middle is to the left
  const s = (mx - (e0x + e1x) / 2) * -ty + (my - (e0y + e1y) / 2) * tx;
  const k = (-2 * s) / (c * c + s * s);
  // at most 140 degrees end to end: track doubling back through a node is no platform shape
  const phi = Math.max(-1.2, Math.min(1.2, k * half));
  return { mx, my, ax: tx * half, ay: ty * half, phi, pts };
}

/** A box's line: the sim's platform way (`way`, offsets from the box's spot) where it has one, else the track from the
 * spot each way (`ways`, a node spot). */
export function boxLineShape(way: ArrayLike<number> | undefined, ways: ArrayLike<number>[], half: number): PlatformShape {
  return way && way.length >= 2 * PLATFORM_POINTS ? shapeFromPoints(way, half) : platformShape(ways, 0, half);
}

/** Packed row stride of `TrackApi::platform_way`: `[key, off_at_s, first_pt, pt_count]`. */
export const PLATFORM_WAY_STRIDE = 4;

export interface PlatformLine {
  line: Float32Array;
  /** Sorted rows of middle offset followed by the sampled offsets, in ground metres left of the line. */
  lineOffs?: Float32Array;
}

// Stored push ends can drift by 6.4 mm when a track is fitted again.
export const LAYOUT_EPS_M = 0.01;
const ROW = PLATFORM_POINTS + 1;

export function offAlong(table: Float32Array, point: number, middle: number): number {
  let r = 0;
  while (r + ROW < table.length && table[r + ROW] <= middle) r += ROW;
  const i = r + 1 + point;
  if (middle <= table[r] || r + ROW === table.length) return table[i] + (middle - table[r]);
  const t = (middle - table[r]) / (table[r + ROW] - table[r]);
  return table[i] + t * (table[i + ROW] - table[i]);
}

function offRange(table: Float32Array, middle: number): [number, number] {
  let lo = Infinity, hi = -Infinity;
  for (let j = 0; j < PLATFORM_POINTS; j++) {
    const v = offAlong(table, j, middle);
    lo = Math.min(lo, v);
    hi = Math.max(hi, v);
  }
  return [lo, hi];
}

/** Sample `TrackApi::platform_way`'s per-track polylines (world frame, x,y,z triples) at `PLATFORM_POINTS`
 * evenly spaced points along each track, average across tracks, and shift back by `-meanOff` (ground m,
 * `k` world units per ground m) along the world-frame left normal so the line passes through `(cx, cy)` on the
 * piece's centre line. Returns `2 * PLATFORM_POINTS` `(dx, dy)` offsets from `(cx, cy)` in world units, or undefined. */
export function platformWayLine(way: ArrayLike<number>, cx: number, cy: number, k: number): PlatformLine | undefined {
  if (way.length < 1) return undefined;
  const nTracks = Math.round(way[0]);
  if (nTracks <= 0) return undefined;
  const ptBase = 1 + nTracks * PLATFORM_WAY_STRIDE;
  const P = PLATFORM_POINTS;
  const sumX = new Float64Array(P), sumY = new Float64Array(P);
  const tracks: { off: number; pts: Float64Array }[] = [];
  let offSum = 0;
  for (let t = 0; t < nTracks; t++) {
    const r = 1 + t * PLATFORM_WAY_STRIDE;
    const off = way[r + 1], first = Math.round(way[r + 2]), count = Math.round(way[r + 3]);
    if (count < 2) continue;
    const base = ptBase + first * 3;
    let len = 0;
    for (let j = 0; j + 1 < count; j++) {
      const o = base + j * 3;
      len += Math.hypot(way[o + 3] - way[o], way[o + 4] - way[o + 1]);
    }
    if (len < 1e-9) continue;
    const pts = new Float64Array(2 * P);
    tracks.push({ off, pts });
    for (let i = 0; i < P; i++) {
      let left = (len * i) / (P - 1);
      let qx = way[base + (count - 1) * 3], qy = way[base + (count - 1) * 3 + 1];
      for (let j = 0; j + 1 < count; j++) {
        const o = base + j * 3;
        const dx = way[o + 3] - way[o], dy = way[o + 4] - way[o + 1], l = Math.hypot(dx, dy);
        if (l < 1e-9) continue;
        if (left <= l) { qx = way[o] + (dx * left) / l; qy = way[o + 1] + (dy * left) / l; break; }
        left -= l;
      }
      pts[2 * i] = qx - cx;
      pts[2 * i + 1] = qy - cy;
      sumX[i] += qx;
      sumY[i] += qy;
    }
    offSum += off;
  }
  const used = tracks.length;
  if (!used) return undefined;
  const meanOff = (offSum / used) * k;
  for (let i = 0; i < P; i++) { sumX[i] /= used; sumY[i] /= used; }
  const out = new Float32Array(2 * P);
  for (let i = 0; i < P; i++) {
    let px = sumX[i], py = sumY[i];
    if (Math.abs(meanOff) > 1e-9) {
      const a = Math.max(0, i - 1), b = Math.min(P - 1, i + 1);
      const dx = sumX[b] - sumX[a], dy = sumY[b] - sumY[a], l = Math.hypot(dx, dy);
      if (l > 1e-9) {
        // world frame (y north): left normal is (-dy/l, dx/l); shift by -meanOff along left normal
        px += (dy / l) * meanOff;
        py -= (dx / l) * meanOff;
      }
    }
    out[i * 2] = px - cx;
    out[i * 2 + 1] = py - cy;
  }
  tracks.sort((a, b) => a.off - b.off);
  const table = new Float32Array(used * ROW);
  let varies = false;
  for (let i = 0; i < P; i++) {
    const a = 2 * Math.max(0, i - 1), b = 2 * Math.min(P - 1, i + 1);
    const dx = out[b] - out[a], dy = out[b + 1] - out[a + 1], len = Math.hypot(dx, dy);
    for (let t = 0; t < used; t++) {
      const { off, pts } = tracks[t], j = 2 * i;
      const v = len > 1e-9 ? ((pts[j + 1] - out[j + 1]) * dx - (pts[j] - out[j]) * dy) / (len * k) : off;
      table[t * ROW] = off;
      table[t * ROW + 1 + i] = v;
      if (Math.abs(v - off) > LAYOUT_EPS_M) varies = true;
    }
  }
  return varies ? { line: out, lineOffs: table } : { line: out };
}

/** Convert `2 * PLATFORM_POINTS` world-frame `(dx, dy)` offsets from `(nx, ny)` to local offsets from `(lx, ly)`. */
export function worldLineToLocal(line: ArrayLike<number>, nx: number, ny: number, lx: number, ly: number, toLocalPt: (x: number, y: number) => [number, number]): Float32Array {
  const out = new Float32Array(2 * PLATFORM_POINTS);
  for (let j = 0; j < PLATFORM_POINTS; j++) {
    const [qx, qy] = toLocalPt(nx + line[j * 2], ny + line[j * 2 + 1]);
    out[j * 2] = qx - lx;
    out[j * 2 + 1] = qy - ly;
  }
  return out;
}

/** A platform's centre line, PLATFORM_POINTS points from its node (local units): its own, or the arc
 * of `phi` through its middle and both ends (a platform built without one). */
export function platformPoints(sh: PlatformShape): ArrayLike<number> {
  if (sh.pts && sh.pts.length >= 2 * PLATFORM_POINTS) return sh.pts;
  const hl = Math.hypot(sh.ax, sh.ay), out: number[] = [];
  const ux = hl > 1e-9 ? sh.ax / hl : 1, uy = hl > 1e-9 ? sh.ay / hl : 0, k = hl > 1e-9 ? sh.phi / hl : 0;
  for (let i = 0; i < PLATFORM_POINTS; i++) {
    const s = -hl + (2 * hl * i) / (PLATFORM_POINTS - 1);
    const ca = Math.abs(k) < 1e-9 ? s : Math.sin(k * s) / k, cb = Math.abs(k) < 1e-9 ? 0 : (1 - Math.cos(k * s)) / k;
    out.push(sh.mx + ca * ux - cb * uy, sh.my + ca * uy + cb * ux);
  }
  return out;
}

/** Offset left of the piece and true half width in metres. Open sides (left 1, right 2)
 * have room for the full drawn platform, even where two platforms overlap. `mid`: the middle of its own tracks, off the
 * piece as `off` is; the box's own middle lies elsewhere where one side is held back. */
export interface PlatformSpan { off: number; half: number; open: number; mid: number }

export function mirrorSpan(s: PlatformSpan): PlatformSpan {
  return { off: -s.off, half: s.half, open: ((s.open & 1) << 1) | (s.open >> 1), mid: -s.mid };
}

/** How far a box reaches past the centre of its outermost track, m (T-4874). */
export const SPAN_RIM_M = 4;
/** A closed side needs a visible band inside its rim even when zoomed out. */
export const SPAN_MIN_EXTRA_PX = 1;

export function facesBySlot(count: number, pairs: readonly number[]): Uint8Array {
  const faces = new Uint8Array(count);
  for (let i = 0; i + 1 < pairs.length; i += 2) faces[pairs[i]] |= pairs[i + 1];
  return faces;
}

export function runFaces(faces: ArrayLike<number>, a: number, b: number): number {
  return (faces[a] & 1) | (faces[b] & 2);
}

/** From a track's centre to its edge, m: half the sim's `TRACK_PITCH_M`. A platform ends this short of the next track. */
const TRACK_EDGE_M = 2;

/** What a box needs to stop at the next track (`spanForRun`): its latitude, whether it is a tram's, and the next track on
 * another piece left and right (`ClockNode.beside`). */
export interface BoxRoom { lat: number; tram?: boolean; beside?: readonly (number | null)[] }

/** How far a platform at `lat` reaches past its track's centre with nothing beside it, m (`boxSidePx`'s open side). */
export function fullReachM(lat: number, tram?: boolean): number {
  const half = boxHalfPxAtBoxZoom({ boxLinePx: interp(BOX_WIDTH_ZOOM, LINE_PX), boxRingPx: stationRing(BOX_WIDTH_ZOOM) }) * BOX_UNIT * Math.cos(lat * Math.PI / 180);
  return Math.max(PLATFORM_HALF_M, (tram ? TRAM_BOX : 1) * half) - TRACK_EDGE_M;
}

/** The box over slots `a` to `b`. `faced`: the outer sides with a platform (1 left, 2 right), undefined where no track's
 * faces are known. A platform is drawn at its full width, or to the edge of the next track where that is nearer; a side
 * without one ends 4 m out, or halfway to the next track. Without `room` nothing beside it is looked at. */
export function spanForRun(bySlot: readonly number[], a: number, b: number, faced: number | undefined, table?: Float32Array, oneScale?: number, room?: BoxRoom): PlatformSpan {
  // A one-platform box keeps its back closed even on an outside track.
  let open = (faced ?? 0) | (oneScale === undefined ? (a === 0 ? 1 : 0) | (b === bySlot.length - 1 ? 2 : 0) : 0);
  const rim = (side: number, slot: number, next: number) => {
    const at = bySlot[next] ?? room?.beside?.[side - 1], gap = at === undefined || at === null ? Infinity : Math.abs(bySlot[slot] - at);
    const bare = Math.min((oneScale ?? 1) * SPAN_RIM_M, gap / 2);
    if (!(open & side)) return bare;
    if (!room || gap - TRACK_EDGE_M >= fullReachM(room.lat, room.tram)) return SPAN_RIM_M;
    open &= ~side;
    return faced === undefined || faced & side ? Math.max(Math.min(SPAN_RIM_M, gap / 2), gap - TRACK_EDGE_M) : bare;
  };
  let lo = Infinity, hi = -Infinity;
  for (let s = a; s <= b; s++) {
    const o = bySlot[s];
    const range = table && offRange(table, o);
    lo = Math.min(lo, range ? range[0] : o);
    hi = Math.max(hi, range ? range[1] : o);
  }
  const top = hi + rim(1, a, a - 1), bot = lo - rim(2, b, b + 1);
  return { off: (bot + top) / 2, half: (top - bot) / 2, open, mid: (bySlot[a] + bySlot[b]) / 2 };
}

/** T-4857, T-5063: boxes over the tracks `slots` (from the left looking a to b) of a piece whose tracks lie `bySlot` m
 * left of its centre line (`station_slot_offs`), one box per contiguous run of slots so uncovered middle tracks stay bare. */
export function platformSpans(bySlot: readonly number[], slots: readonly number[] | undefined, table?: Float32Array, faces?: readonly number[], room?: BoxRoom): PlatformSpan[] {
  if (!slots?.length) return [];
  const valid: number[] = [];
  for (const s of slots) if (bySlot[s] !== undefined) valid.push(s);
  if (!valid.length) return [];
  valid.sort((a, b) => a - b);
  const faceOf = faces && facesBySlot(bySlot.length, faces);
  const span = (a: number, b: number) => spanForRun(bySlot, a, b, faceOf && runFaces(faceOf, a, b), table, undefined, room);
  const out: PlatformSpan[] = [];
  let start = valid[0], prev = valid[0];
  for (let i = 1; i < valid.length; i++) {
    const s = valid[i];
    if (s === prev) continue;
    if (s !== prev + 1) {
      out.push(span(start, prev));
      start = s;
    }
    prev = s;
  }
  out.push(span(start, prev));
  return out;
}

/** T-4857: platform `sh` moved `by` local units to the left of its axis (local y runs south, so left of (ux, uy) is
 * (uy, -ux)), each centre-line point along the line's own normal there, as network.ts draws a track off its piece's line. */
export function shiftedPlatform(sh: PlatformShape, by: number): PlatformShape {
  if (!by) return sh;
  const hl = Math.hypot(sh.ax, sh.ay), ux = hl > 1e-9 ? sh.ax / hl : 1, uy = hl > 1e-9 ? sh.ay / hl : 0;
  const q = platformPoints(sh), n = PLATFORM_POINTS, pts: number[] = [];
  for (let i = 0; i < n; i++) {
    const a = Math.max(0, i - 1), b = Math.min(n - 1, i + 1);
    const dx = q[b * 2] - q[a * 2], dy = q[b * 2 + 1] - q[a * 2 + 1], l = Math.hypot(dx, dy);
    const tx = l > 1e-9 ? dx / l : ux, ty = l > 1e-9 ? dy / l : uy;
    pts.push(q[i * 2] + ty * by, q[i * 2 + 1] - tx * by);
  }
  return { mx: sh.mx + uy * by, my: sh.my - ux * by, ax: sh.ax, ay: sh.ay, phi: sh.phi, pts };
}

/** Platform `sh` straight, from one end towards the other through its middle. */
const straightPlatform = ({ mx, my, ax, ay }: PlatformShape): PlatformShape => ({ mx, my, ax, ay, phi: 0 });

/** T-4857: a station's platform `sh` and its box's true half width, local units (`perM` a metre): over the tracks of
 * `span` where it has one, else on the line `sh` follows. Every box drawn (network.ts, the ghost, a box drawn ahead)
 * comes from here. `look`: its `stationLook`; a cable station's box is straight where its cable turns in it. */
export function spanBox(sh: PlatformShape, perM: number, span: PlatformSpan | null, look: number): { sh: PlatformShape; half: number } {
  if (look & ST_CABLE) sh = straightPlatform(sh);
  return span ? { sh: shiftedPlatform(sh, span.off * perM), half: span.half * perM } : { sh, half: PLATFORM_HALF_M * perM };
}

/** `spanBox` with the box's line: what a platform box is drawn along, and what an island's sides run on (their
 * tracks' offsets count from it). */
export function spanLine(sh: PlatformShape, perM: number, span: PlatformSpan | null, look: number): { sh: PlatformShape; half: number; line: ArrayLike<number> } {
  const box = spanBox(sh, perM, span, look);
  return { ...box, line: platformPoints(box.sh) };
}

/** Dots are this much wider in radius than T-189's (T-313, T-322). */
const DOT_GROW = 1.65 * 0.8;
/** Dot radius in CSS px, ordinary and transfer stations, times the size setting `scale` (T-4850); a dot also covers the lines through it. */
export function stationRadii(zoom: number, scale = 1): [number, number] {
  const k = DOT_GROW * scale;
  return [k * interp(zoom, [[9, 1.3], [11, 3.2667], [12, 3.8], [15, 5.6]]), k * interp(zoom, [[9, 1.8], [11, 4.2667], [12, 5], [15, 7.2]])];
}
/** Zoomed out, a connector between two dots (T-313): its white is this share of an ordinary dot's
 * white radius, either side of its middle, with the dots' own rim along both sides (0.35 in T-313,
 * thinner in T-322). */
const CONNECTOR_WHITE = 0.3;
/** A connector's half width on screen, its white and its rim, CSS px (T-313). */
export function connectorHalfPx(st: Pick<StationStyle, "radius" | "ringPx">): number {
  return CONNECTOR_WHITE * Math.max(0, st.radius[0] - st.ringPx) + st.ringPx;
}
/** The ridership circles' radius for a station of STATION_FULL riders (T-1566): it follows the
 * zoom at the square root of the map's own scale, so two zoom levels out (a quarter the area) halve
 * it, and is held between a floor and a ceiling so it never vanishes or gets huge. */
export const HALO_REF_ZOOM = 12, HALO_REF_PX = 40, HALO_MIN_PX = 14, HALO_MAX_PX = 72;
export function stationHaloRadius(zoom: number) {
  return sqrtZoomPx(zoom, HALO_REF_ZOOM, HALO_REF_PX, HALO_MIN_PX, HALO_MAX_PX);
}
/** A size on screen that is `px` at `refZoom` and follows the square root of the map's scale (halved
 * two zoom levels out), held between `minPx` and `maxPx`: the ridership circles' rule, also the
 * built flat junction badges' and the reversal icons' (T-1772). */
export function sqrtZoomPx(zoom: number, refZoom: number, px: number, minPx: number, maxPx: number) {
  return Math.min(maxPx, Math.max(minPx, px * 2 ** (0.5 * (zoom - refZoom))));
}
/** The built flat junction and crossing badge's radius and the small reversal icon's, CSS px (T-1772). */
export const quietBadgeRadius = (zoom: number) => sqrtZoomPx(zoom, 14, 7.5, 4.5, 9.5);
/** The dark rim of a station, CSS px. */
export function stationRing(zoom: number) { return interp(zoom, [[9, 1.2], [13, 2]]); }
/** A dot's dark rim (and its connectors'), CSS px: a quarter thinner than a box's (T-322, Anita: "a
 * little thinner"). */
export function dotRing(zoom: number) { return 0.75 * stationRing(zoom); }
/** A selected station's outline outside its rim, and the glow beyond that, CSS px (T-189). */
export const SEL_OUTLINE_PX = 2;
export const SEL_GLOW_PX = 6;

/** What sizes a station on screen, CSS px (renderer.ts keeps the last draw's). */
export interface StationStyle {
  /** platforms (true) or dots (zoomed out) */
  boxes: boolean;
  /** dot radius: ordinary, transfer */
  radius: [number, number];
  /** what a dot's hide level is held against (`dotFade`) */
  dot: DotFade;
  /** a line's width (Height and Max speed show the track at it) */
  linePx: number;
  ringPx: number;
  /** a line's width and the rim at BOX_WIDTH_ZOOM: they fix every box's width on the ground (T-204) */
  boxLinePx: number;
  boxRingPx: number;
  halfPitchPx: number;
  /** zoomed out below STATIONS_ZOOM: only selected, kept and hovered stations are drawn and picked (T-205) */
  hidden?: boolean;
  /** T-5253: single-track drawn half width and unspread double-track outer edge (CSS px), matching PLATFORM_VS */
  trackHalfPx?: number;
  doubleOuterPx?: number;
}

/** T-3540 (Anita: "tram platform boxes shoudl be ... 30% less wide"): a tram stop's box, and so its
 * one-platform box (`oneBox`), is this share of a station's width. STATION_VS uses the same number. */
export const TRAM_BOX = 0.7;
/** T-2926: a tram stop's dot as a share of a station's. STATION_VS uses the same number via DOT_GLSL. */
export const TRAM_DOT = 0.7;

/** T-3332: a one-platform station's bulge is this share of the platform's half length each way (T-3615, Anita: "cover
 * the middle half of the length of the platform"), so it keeps its place against the box at every zoom.
 * STATION_VS and the CPU twin use the same number. */
export const ONE_BULGE_K = 0.5;
/** T-5891 (Anita: "the protrusion should be shallow, its width can be like 25% the width of the station box"): how far
 * a one-platform station's bulge sticks out past its box, as a share of the box's true width, so it is fixed on the
 * ground. STATION_VS and the CPU twin use the same number. */
export const ONE_BULGE_SHARE = 0.25;

/** A box is this share of the width that covers a plain line and its rim at BOX_WIDTH_ZOOM
 * (T-239, Anita: "a bit too fat still, maybe 25% narrower"; T-652, "about 50% wider", hard to see
 * zoomed out). Lines are not covered any more: in traffic thickness mode (T-227) a line can be
 * wider than the stations on it. */
export const BOX_NARROW = 0.75 * 1.5;
/** The line widths a dot covers, as a share of the line width: the same plain line a box is sized
 * from, whatever the traffic mode draws (T-239). */
const PLAIN_COVER = 0.6;

/** A box's half width at BOX_WIDTH_ZOOM, CSS px (T-239): one value for every station, in every
 * mode; the shader's `u_fixed` and the CPU twin read it. It is also the least a plain box is ever wide on
 * screen (T-553), so one stays legible from STATION_BOX_ZOOM to BOX_WIDTH_ZOOM. */
export function boxHalfPxAtBoxZoom(st: Pick<StationStyle, "boxLinePx" | "boxRingPx">) {
  return BOX_NARROW * (0.5 * PLAIN_COVER * st.boxLinePx + st.boxRingPx + 1);
}

/** A dot covers a plain line through it as drawn now, CSS px (not a wider traffic line, T-239). */
export function dotCoverPx(st: Pick<StationStyle, "linePx" | "ringPx">) {
  return 0.5 * PLAIN_COVER * st.linePx + st.ringPx + 1;
}

/** How wide a box is on the ground, local units: the fixed width above, or the platform's true
 * half width if wider (T-204). */
function boxHalfLoc(st: StationStyle, halfWidth: number) {
  return Math.max(halfWidth, boxHalfPxAtBoxZoom(st) * BOX_UNIT);
}

/** A plain station's box half width on screen at `zoom` on a flat map, CSS px; 0 for dots (where
 * station names go, stationLabels.ts). */
export function plainBoxHalfPx(st: StationStyle, zoom: number) {
  return st.boxes ? Math.max((boxHalfLoc(st, 0) / BOX_UNIT) * 2 ** (zoom - BOX_WIDTH_ZOOM), boxHalfPxAtBoxZoom(st)) : 0;
}

/** The drawn double's track pitch sets the reference, even where the tracks are drawn separately. */
function openReachPx(normal: number, mPx: number, st: StationStyle): number {
  return Math.max(SPAN_RIM_M * mPx, normal - st.halfPitchPx);
}

export function boxSidePx(truePx: number, perLoc: number, mPx: number, st: StationStyle, flags: number, side: number): number {
  const fixed = boxHalfPxAtBoxZoom(st);
  const floor = (flags & ST_TRAM ? TRAM_BOX : 1) * Math.max(fixed * BOX_UNIT * perLoc, st.boxes ? fixed : 0);
  const normal = Math.max(flags & ST_SPAN ? PLATFORM_HALF_M * mPx : truePx, floor);
  if (!(flags & ST_SPAN)) return normal;
  if (!(flags & side)) return Math.max(truePx, st.boxes ? st.ringPx + SPAN_MIN_EXTRA_PX : 0);
  const extent = truePx + openReachPx(normal, mPx, st) - SPAN_RIM_M * mPx;
  return Math.max(extent, (flags & ST_OPEN_BOTH) === ST_OPEN_BOTH ? normal : 0);
}

/** A station on screen, CSS px: the CPU twin of STATION_VS. */
export interface StationShape {
  /** the platform's middle */
  x: number;
  y: number;
  /** along the platform at its middle, and across it towards the side it bends to (unit) */
  ux: number;
  uy: number;
  nx: number;
  ny: number;
  halfLength: number;
  halfWidth: number;
  /** how far its corners are rounded, 0 square (`cornerOf`) */
  corner: number;
  /** Across offset baked into pts, so strips can still follow the tracks. */
  shift: number;
  /** > 0: drawn as a dot of this radius at (x, y) */
  dot: number;
  /** the centre line (T-254): PLATFORM_POINTS points in the shape's own frame (along u, across n,
   * from (x, y)), CSS px; the band is `halfWidth` either side of it, with flat ends. Absent: a
   * straight box (bridges) */
  pts?: Float32Array;
  /** T-3332: a one-platform station's bulge, a second box in the shape's frame: its middle across, half
   * length and half width (the box's `halfWidth` plus half its depth) */
  bulge?: { cy: number; hl: number; hw: number };
  room?: { hl: number; hw: number };
}

/** A shape's centre line in its own frame, PLATFORM_POINTS points: `pts`, or a straight line along it. */
export function shapePoints(s: StationShape): Float32Array {
  if (s.pts) return s.pts;
  const out = new Float32Array(2 * PLATFORM_POINTS), hl = s.halfLength;
  for (let i = 0; i < PLATFORM_POINTS; i++) out[i * 2] = -hl + (2 * hl * i) / (PLATFORM_POINTS - 1);
  return out;
}

/** A point `(a, b)` in a shape's frame to its place along and across the centre line `q`
 * (PLATFORM_POINTS points in the same frame): the arc length from the line's middle, and the
 * signed distance from the nearest point of it (+ to the left of the way it runs); past the ends
 * the end stretches run straight on, so the ends are flat. As SHAPE_GLSL's `polyFrame`. */
export function polyFrame(q: ArrayLike<number>, a: number, b: number): [number, number] {
  let total = 0;
  for (let i = 0; i + 1 < PLATFORM_POINTS; i++) total += Math.hypot(q[i * 2 + 2] - q[i * 2], q[i * 2 + 3] - q[i * 2 + 1]);
  let best = Infinity, along = 0, across = 0, acc = 0;
  for (let i = 0; i + 1 < PLATFORM_POINTS; i++) {
    const ax = q[i * 2], ay = q[i * 2 + 1], dx = q[i * 2 + 2] - ax, dy = q[i * 2 + 3] - ay, l = Math.hypot(dx, dy);
    if (l < 1e-6) continue;
    const ux = dx / l, uy = dy / l, px = a - ax, py = b - ay;
    let t = px * ux + py * uy;
    if (i > 0) t = Math.max(t, 0);
    if (i < PLATFORM_POINTS - 2) t = Math.min(t, l);
    const cx = px - ux * t, cy = py - uy * t, d = Math.hypot(cx, cy);
    if (d < best) {
      best = d;
      along = acc + t;
      across = (ux * py - uy * px) >= 0 ? d : -d;
    }
    acc += l;
  }
  return [along - total / 2, across];
}

/**
 * A station on screen. `x, y`: the node; `sh`: its platform (`PlatformShape`) and `halfWidth`, the
 * platform's true half width in local units; `transfer`: served by more than one line.
 */
export function stationShape(x: number, y: number, sh: PlatformShape, halfWidth: number, project: Project, st: StationStyle, transfer: boolean, one = 0, kind = boxKind(0, 1)): StationShape {
  const mx = x + sh.mx, my = y + sh.my;
  const [cx, cy] = project(mx, my), [ex, ey] = project(mx + sh.ax, my + sh.ay), [qx, qy] = project(mx - sh.ay, my + sh.ax);
  const len = Math.hypot(ex - cx, ey - cy), nl = Math.hypot(qx - cx, qy - cy);
  const ux = len > 1e-6 ? (ex - cx) / len : 1, uy = len > 1e-6 ? (ey - cy) / len : 0;
  const nx = nl > 1e-6 ? (qx - cx) / nl : -uy, ny = nl > 1e-6 ? (qy - cy) / nl : ux;
  // CSS px per local unit here: the box's length and width both scale with it (T-204)
  const axisLoc = Math.hypot(sh.ax, sh.ay);
  const [ox, oy] = axisLoc > 1e-9 ? [0, 0] : project(mx + 1, my);
  const perLoc = axisLoc > 1e-9 ? len / axisLoc : Math.hypot(ox - cx, oy - cy);
  const truePx = halfWidth * perLoc, mPx = kind.perM * perLoc;
  const neg = boxSidePx(truePx, perLoc, mPx, st, kind.flags, ST_OPEN_NEG);
  const pos = boxSidePx(truePx, perLoc, mPx, st, kind.flags, ST_OPEN_POS);
  const hw = (pos + neg) / 2, shift = (pos - neg) / 2;
  // T-5891: a one-platform station (`one` its platform's side, 1 or -1) has a bulge on that side, as STATION_VS draws it
  const depth = st.boxes && one ? 2 * ONE_BULGE_SHARE * halfWidth * perLoc : 0;
  // the track's own line along the platform (T-254), in the frame at its middle
  const line = platformPoints(sh), pts = new Float32Array(2 * PLATFORM_POINTS);
  let total = 2 * len;
  if (st.boxes) total = 0;
  for (let i = 0; st.boxes && i < PLATFORM_POINTS; i++) {
    const [px, py] = project(x + line[i * 2], y + line[i * 2 + 1]);
    pts[i * 2] = (px - cx) * ux + (py - cy) * uy;
    pts[i * 2 + 1] = (px - cx) * nx + (py - cy) * ny + shift;
    if (i) total += Math.hypot(pts[i * 2] - pts[i * 2 - 2], pts[i * 2 + 1] - pts[i * 2 - 1]);
  }
  const halfLength = Math.max(total / 2, hw);
  return {
    x: cx, y: cy, ux, uy, nx, ny,
    halfLength,
    halfWidth: hw, corner: cornerOf(kind.flags, hw), shift,
    dot: st.boxes ? 0 : Math.max(st.radius[transfer ? 1 : 0] * (kind.flags & ST_TRAM ? TRAM_DOT : 1), dotCoverPx(st)),
    ...(st.boxes ? { pts } : {}),
    ...(st.boxes && kind.flags & ST_ROOM ? { room: roomSize(perLoc, mPx, st) } : {}),
    ...(depth ? { bulge: { cy: one * 0.5 * depth, hl: ONE_BULGE_K * halfLength, hw: hw + 0.5 * depth } } : {}),
  };
}

/** Screen-space CSS px margin beyond a station's ground AABB (platform + 4x halfWidth) for view culling and picking. */
export function stationMarginPx(st: StationStyle, padding = 0): number {
  if (!st.boxes) {
    const dotMax = Math.max(st.radius[0], st.radius[1], dotCoverPx(st));
    return Math.ceil(dotMax + padding + 16);
  }
  const minHw = Math.max(boxHalfPxAtBoxZoom(st), st.ringPx + 4);
  return Math.ceil(4 * minHw + 3 * st.ringPx + padding + 16);
}

/** A point in a station's frame, CSS px: along its centre line from its middle, and across it
 * (towards +n). As SHAPE_GLSL's `polyFrame` (a platform, T-254); a bridge is straight. */
export function stationCoords(s: StationShape, px: number, py: number): [number, number] {
  const dx = px - s.x, dy = py - s.y;
  const a = dx * s.ux + dy * s.uy, b = dx * s.nx + dy * s.ny;
  return s.pts ? polyFrame(s.pts, a, b) : [a, b];
}

/** Signed distance from a station's edge, CSS px (negative inside). */
export function stationDistance(s: StationShape, px: number, py: number): number {
  if (s.dot > 0) return Math.hypot(px - s.x, py - s.y) - s.dot;
  const [a, b] = stationCoords(s, px, py);
  const box = (hl: number, hw: number, cy: number, r: number) => {
    const dx = Math.abs(a) - hl + r, dy = Math.abs(b - cy) - hw + r;
    return Math.hypot(Math.max(dx, 0), Math.max(dy, 0)) + Math.min(Math.max(dx, dy), 0) - r;
  };
  const d = box(s.halfLength, s.halfWidth, 0, s.corner);
  return s.bulge ? Math.min(d, box(s.bulge.hl, s.bulge.hw, s.bulge.cy, 0)) : d;
}

export function insideStation(s: StationShape, x: number, y: number, padding = 0) {
  return stationDistance(s, x, y) <= padding;
}

/** T-3979: whether screen point `(px, py)` lies inside or within `padding` CSS px of local polygon `poly` (x, y pairs). */
export function pointInPoly(poly: ArrayLike<number>, px: number, py: number, project: Project, padding = 0): boolean {
  const n = poly.length >> 1;
  if (n < 3) return false;
  let inside = false, minD2 = Infinity;
  let [ax, ay] = project(poly[(n - 1) * 2], poly[(n - 1) * 2 + 1]);
  for (let i = 0; i < n; i++) {
    const [bx, by] = project(poly[i * 2], poly[i * 2 + 1]);
    if ((ay > py) !== (by > py) && px < ax + ((bx - ax) * (py - ay)) / (by - ay)) inside = !inside;
    if (padding > 0) {
      const dx = bx - ax, dy = by - ay, l2 = dx * dx + dy * dy;
      const t = l2 > 1e-9 ? Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / l2)) : 0;
      const d2 = (px - (ax + dx * t)) ** 2 + (py - (ay + dy * t)) ** 2;
      if (d2 < minD2) minD2 = d2;
    }
    ax = bx; ay = by;
  }
  return inside || (padding > 0 && minD2 <= padding * padding);
}
/** ST_SHARED enlarges the dot where multiple lines stop. ST_DOUBLE draws both sides of double track. */
export const ST_SHARED = 1, ST_BLUEPRINT = 2, ST_OFF = 8, ST_DOUBLE = 16;

/** A station's upgrades as drawn, in its flags (network.ts, T-1416): its complex's waiting room on
 * this box, on the + side of the platform with ST_FLIP (facilityPlace.ts, T-1528), park and ride
 * (drawn as the complex's lot, parkingLots.ts), a terminal. ST_BUFFER (T-1527): a terminal where
 * the track ends, so its platform's -axis end has a buffer stop. */
export const ST_ROOM = 32, ST_FLIP = 64, ST_PARK = 128, ST_TERMINAL = 256, ST_BUFFER = 512;
/** In a station building (T-2219): its box's rim is not drawn on the building's floor. */
export const ST_BUILDING = 2048;
/** a tram stop (T-2926): its dot is smaller */
export const ST_TRAM = 4096;
/** a cable station (T-8213): its box is straight, with round corners and no gray platforms */
export const ST_CABLE = 32768;
/** The look a station gets from its own track, one of its flags; 0 for the plain one. */
export const ST_LOOK = ST_TRAM | ST_CABLE;
export const stationLook = (n: { kind?: number }, brt?: unknown): number =>
  brt || isTram(n) ? ST_TRAM : specOf(n) === TRACK_SPECS.cable ? ST_CABLE : 0;
/** A cable station's corners, as a share of its box's half width. */
const CABLE_CORNER = 0.42;
export const cornerOf = (flags: number, halfWidth: number): number => (flags & ST_CABLE ? CABLE_CORNER * halfWidth : 0);
export const CORNER_GLSL = `float cornerOf(int flags, float halfWidth) { return (flags & ${ST_CABLE}) != 0 ? ${CABLE_CORNER.toFixed(2)} * halfWidth : 0.0; }`;
/** T-3332, T-5891: a one-platform station (`oneBox`), its platform on the + side of its box's axis, or with ST_ONE_NEG
 * the other: its bulge on that side, its riders filling the whole box */
export const ST_ONE = 8192, ST_ONE_NEG = 16384;
/** T-4857: a box over its own tracks (`PlatformSpan`), laid over them rather than on the piece's centre line. */
export const ST_SPAN = 131072;
export const ST_OPEN_NEG = 262144, ST_OPEN_POS = 2 * ST_OPEN_NEG;
const ST_OPEN_BOTH = ST_OPEN_NEG | ST_OPEN_POS;

export const spanFlags = (span: PlatformSpan | null | undefined): number => span ? ST_SPAN | (span.open * ST_OPEN_NEG) : 0;
export const boxKind = (flags: number, perM: number) => ({ flags, perM });

export const BOX_HW_GLSL = `
float kAt(float y) {
  return cosh(6.28318530718 * (0.5 - u_globe_at.y - y * u_globe_at.z));
}
float boxSidePx(float truePx, float perLoc, float mPx, int flags, int side, bool boxes) {
  float fixedPx = max(u_fixed.x * u_fixed.y * perLoc, boxes ? u_fixed.x : 0.0);
  float floorPx = ((flags & ${ST_TRAM}) != 0 ? ${TRAM_BOX.toFixed(2)} : 1.0) * fixedPx;
  float normal = max((flags & ${ST_SPAN}) != 0 ? ${PLATFORM_HALF_M.toFixed(1)} * mPx : truePx, floorPx);
  if ((flags & ${ST_SPAN}) == 0) return normal;
  if ((flags & side) == 0) return max(truePx, boxes ? u_ring + ${SPAN_MIN_EXTRA_PX.toFixed(1)} * u_pixel : 0.0);
  float rim = ${SPAN_RIM_M.toFixed(1)} * mPx;
  float openReachPx = max(rim, normal - u_fixed.z);
  return max(truePx + openReachPx - rim, (flags & ${ST_OPEN_BOTH}) == ${ST_OPEN_BOTH} ? normal : 0.0);
}
`;
export const DOT_GLSL = `
float dotRadius(int flags, vec2 radius, float line, float ring, float pixel) {
  float r = ((flags & ${ST_SHARED}) != 0 ? radius.y : radius.x) * ((flags & ${ST_TRAM}) != 0 ? ${TRAM_DOT.toFixed(2)} : 1.0);
  return max(r, ${(0.5 * PLAIN_COVER).toFixed(2)} * line + ring + pixel);
}
`;

/** A dot's hide level says how far out it stays before its neighbors crowd it (dotCrowding.ts): 0 always, else to zoom
 * `STATIONS_ZOOM` + level / `DOT_LEVELS_PER_ZOOM`. */
export const DOT_LEVELS_PER_ZOOM = 16;
/** The highest level, zoom 12.8: from there in every dot fades in. */
export const DOT_LEVEL_MAX = 61;
/** How long dots take to fade from their old levels to new ones, ms. */
export const DOT_LEVELS_MS = 250;
/** zoom over which a dot fades, half way at its hide zoom */
const DOT_FADE_ZOOM = 0.15;
/** A dot's level now and the one it fades from, as one number (`a_sel`, `a_bflag`). */
export const dotCode = (now: number, was: number) => now + 64 * was;
/** `dotCode` of a dot that always shows */
export const DOT_KEPT = 4096;
/** `a_sel` of a dot that follows its levels: 0 to -0.4, clear of the flags for hidden (-1), kept (0.25) and selected (1). */
const SEL_PER_CODE = 10000;
export const selOfCode = (code: number) => -code / SEL_PER_CODE;

/** The same for every dot (`u_dot`): the fade by size, the zoom the levels are held against, the fade to all dots from 12.8
 * to 13, and how far from the old levels to the new ones. */
export type DotFade = readonly [size: number, zoom: number, all: number, mix: number];
export function dotFadeAt(zoom: number, scale: number, mix = 1): DotFade {
  if (zoom < STATIONS_ZOOM) return [0, zoom, 0, mix];
  // one test radius for all dots, a train station's with several lines, before it is widened to cover its lines: a line's
  // dots go together, and the slider counts at every zoom
  const size = (stationRadii(zoom, scale)[1] - dotRing(zoom) - 1) / 0.15;
  return [Math.max(0, Math.min(1, size)), zoom + Math.log2(scale), interp(zoom, [[12.8, 0], [13, 1]]), mix];
}
export const DOT_FADE_GLSL = `
uniform vec4 u_dot;
float crowdFade(float level) {
  return level < 0.5 ? 1.0 : clamp((u_dot.y - ${STATIONS_ZOOM.toFixed(1)} - level / ${DOT_LEVELS_PER_ZOOM.toFixed(1)}) / ${DOT_FADE_ZOOM.toFixed(2)} + 0.5, 0.0, 1.0);
}
float dotFade(int code) {
  float crowd = mix(crowdFade(float(code >> 6)), crowdFade(float(code & 63)), u_dot.w);
  return code == ${DOT_KEPT} ? 1.0 : max(u_dot.z, min(u_dot.x, crowd));
}
int codeOfSel(float sel) {
  return int(-sel * ${SEL_PER_CODE.toFixed(1)} + 0.5);
}
`;
/** How much of a dot shows: the twin of `DOT_FADE_GLSL`. */
export function dotFade([size, zoom, all, mix]: DotFade, code: number): number {
  if (code === DOT_KEPT) return 1;
  const crowd = (level: number) => (level ? Math.max(0, Math.min(1, (zoom - STATIONS_ZOOM - level / DOT_LEVELS_PER_ZOOM) / DOT_FADE_ZOOM + 0.5)) : 1);
  const was = crowd(code >> 6), now = crowd(code & 63);
  return Math.max(all, Math.min(size, was + (now - was) * mix));
}

/** Whether a dot of this level can be clicked: by where it is going, whatever fade is under way. */
export function dotPickable({ dot: [size, zoom, all] }: StationStyle, level: number) {
  return dotFade([size, zoom, all, 1], level) >= 0.5;
}

/** The annex joined to a box (T-1416): the waiting room. */
export const ANNEX_ROOM = 1;
/** A terminal's box end where the track ends is a dark bar this many rims thick (T-1416, T-1527), a
 * buffer stop, reaching this many rims past the box's sides so it shows beside a train standing in it. */
export const TERMINAL_CAP = 2.5, TERMINAL_EAR = 1.5;
/** An annex's inner edge lies this many rims inside the box's edge, so its white meets the box's
 * and the two read as one shape with one outline. */
const ANNEX_SINK = 2;
// Match the room on a plain 200 m platform even when the host box is wider or shorter.
const ANNEX_HALF_M = 35, ANNEX_LEN_MIN = 1.2, ANNEX_LEN_MAX = 2.5;

function roomSize(perLoc: number, mPx: number, st: StationStyle) {
  const hw = boxSidePx(PLATFORM_HALF_M * mPx, perLoc, mPx, st, 0, ST_OPEN_NEG);
  return { hw, hl: Math.min(Math.max(ANNEX_HALF_M * mPx, ANNEX_LEN_MIN * hw), ANNEX_LEN_MAX * hw) };
}

export const CENTRE_AT_GLSL = `
vec2 centreAt(vec2 q[${PLATFORM_POINTS}], float t) {
  float total = 0.0;
  for (int i = 0; i < ${PLATFORM_POINTS - 1}; i++) total += distance(q[i + 1], q[i]);
  float step = total / ${(PLATFORM_POINTS - 1).toFixed(1)};
  if (step < 1e-6) return q[${PLATFORM_POINTS >> 1}];
  float u = t / step + ${((PLATFORM_POINTS - 1) / 2).toFixed(1)};
  int f = int(clamp(floor(u), 0.0, ${(PLATFORM_POINTS - 2).toFixed(1)}));
  return mix(q[f], q[f + 1], u - float(f));
}
`;

export const ANNEX_GLSL = `
float annexHalfWidth(float perLoc, float mPx) {
  return boxSidePx(${PLATFORM_HALF_M.toFixed(1)} * mPx, perLoc, mPx, 0, ${ST_OPEN_NEG}, true);
}
float annexHalfLength(float mPx, float hw) {
  return clamp(${ANNEX_HALF_M.toFixed(1)} * mPx, ${ANNEX_LEN_MIN.toFixed(1)} * hw, ${ANNEX_LEN_MAX.toFixed(1)} * hw);
}
float annexOffset(float edge, float hw, float ring, float pixel) {
  return edge + hw - ${ANNEX_SINK.toFixed(1)} * ring - pixel;
}
`;

/** The point of a centre line (PLATFORM_POINTS points, evenly spaced along it) `t` along it from
 * its middle, straight on past its ends. As CENTRE_AT_GLSL's `centreAt`. */
export function centreAt(q: ArrayLike<number>, t: number): [number, number] {
  let total = 0;
  for (let i = 0; i + 1 < PLATFORM_POINTS; i++) total += Math.hypot(q[i * 2 + 2] - q[i * 2], q[i * 2 + 3] - q[i * 2 + 1]);
  const step = total / (PLATFORM_POINTS - 1);
  if (step < 1e-6) return [q[(PLATFORM_POINTS >> 1) * 2], q[(PLATFORM_POINTS >> 1) * 2 + 1]];
  const f = Math.max(0, Math.min(PLATFORM_POINTS - 2, Math.floor(t / step + (PLATFORM_POINTS - 1) / 2)));
  const r = t / step + (PLATFORM_POINTS - 1) / 2 - f;
  return [q[f * 2] + (q[f * 2 + 2] - q[f * 2]) * r, q[f * 2 + 1] + (q[f * 2 + 3] - q[f * 2 + 1]) * r];
}

/** A station's annex on screen (T-1416), the CPU twin of STATION_VS's `u_room` draw: the waiting
 * room, a straight box joined to the platform's side at its middle. `flags`: the station's (ST_*);
 * `ring`: the rim, CSS px. */
export function stationAnnexes(s: StationShape, flags: number, ring: number): { kind: number; shape: StationShape }[] {
  if (!s.room) return [];
  const q = shapePoints(s), m = PLATFORM_POINTS >> 1, qx = q[m * 2], qy = q[m * 2 + 1];
  let dx = q[m * 2 + 2] - q[m * 2 - 2], dy = q[m * 2 + 3] - q[m * 2 - 1];
  const dl = Math.hypot(dx, dy);
  [dx, dy] = dl > 1e-6 ? [dx / dl, dy / dl] : [1, 0];
  let nx = -dy, ny = dx;
  if (ny * ((flags & ST_FLIP) !== 0 ? 1 : -1) < 0) [nx, ny] = [-nx, -ny];
  const { hl, hw } = s.room;
  let edge = Infinity;
  for (const t of [-hl, 0, hl]) {
    const [px, py] = centreAt(q, t);
    edge = Math.min(edge, (px - qx) * nx + (py - qy) * ny);
  }
  const off = edge + s.halfWidth + hw - ANNEX_SINK * ring - 1;
  const fx = qx + nx * off, fy = qy + ny * off;
  return [{ kind: ANNEX_ROOM, shape: {
    x: s.x + fx * s.ux + fy * s.nx, y: s.y + fx * s.uy + fy * s.ny,
    ux: dx * s.ux + dy * s.nx, uy: dx * s.uy + dy * s.ny, nx: nx * s.ux + ny * s.nx, ny: nx * s.uy + ny * s.ny,
    halfLength: hl, halfWidth: hw, corner: 0, shift: 0, dot: 0,
  } }];
}

/** A link's bridge (T-217, Anita: "if we manually link, this white shape should include a thin
 * bridge"): the white of it is this half width at BOX_WIDTH_ZOOM, CSS px, fixed on the ground like
 * the boxes (a plain box's white is 2.5 px there), with the station rim along both sides. */
export const BRIDGE_HALF_PX = 1.5;
/** A bridge starts this far inside a platform's end, CSS px at BOX_WIDTH_ZOOM, so its white
 * crosses the box's rim there and the two shapes join without a seam. */
const BRIDGE_INSET_PX = 6;

/** Points along a platform's centre line, local units (`x, y` its node), `inset` short of each end. */
export function platformLine(x: number, y: number, sh: PlatformShape, inset = 0, count = 9): number[] {
  if (sh.pts && sh.pts.length >= 2 * PLATFORM_POINTS) {
    // the track's own line (T-254), resampled evenly between the insets
    const q = sh.pts, seg: number[] = [];
    let total = 0;
    for (let i = 0; i + 1 < PLATFORM_POINTS; i++) total += (seg[i] = Math.hypot(q[i * 2 + 2] - q[i * 2], q[i * 2 + 3] - q[i * 2 + 1]));
    const h0 = Math.min(inset, total / 2), out: number[] = [];
    for (let c = 0; c < count; c++) {
      let t = h0 + ((total - 2 * h0) * c) / Math.max(1, count - 1), i = 0;
      while (i < PLATFORM_POINTS - 2 && t > seg[i]) t -= seg[i++];
      const f = seg[i] > 1e-9 ? Math.min(1, t / seg[i]) : 0;
      out.push(x + q[i * 2] + (q[i * 2 + 2] - q[i * 2]) * f, y + q[i * 2 + 1] + (q[i * 2 + 3] - q[i * 2 + 1]) * f);
    }
    return out;
  }
  const hl = Math.hypot(sh.ax, sh.ay);
  const mx = x + sh.mx, my = y + sh.my;
  if (hl < 1e-9) return [mx, my];
  const ux = sh.ax / hl, uy = sh.ay / hl, k = sh.phi / hl, h = Math.max(0, hl - inset), out: number[] = [];
  for (let i = 0; i < count; i++) {
    const s = -h + (2 * h * i) / (count - 1);
    const ca = Math.abs(k) < 1e-9 ? s : Math.sin(k * s) / k, cb = Math.abs(k) < 1e-9 ? 0 : (1 - Math.cos(k * s)) / k;
    out.push(mx + ca * ux - cb * uy, my + ca * uy + cb * ux);
  }
  return out;
}

/** Where segments p0-p1 and q0-q1 come nearest: the fraction along each. */
function nearestOnSegments(p0x: number, p0y: number, p1x: number, p1y: number, q0x: number, q0y: number, q1x: number, q1y: number): [number, number] {
  const ux = p1x - p0x, uy = p1y - p0y, vx = q1x - q0x, vy = q1y - q0y, wx = p0x - q0x, wy = p0y - q0y;
  const a = ux * ux + uy * uy, b = ux * vx + uy * vy, c = vx * vx + vy * vy, d = ux * wx + uy * wy, e = vx * wx + vy * wy;
  if (a < 1e-12 && c < 1e-12) return [0, 0];
  if (a < 1e-12) return [0, Math.max(0, Math.min(1, e / c))];
  if (c < 1e-12) return [Math.max(0, Math.min(1, -d / a)), 0];
  const den = a * c - b * b;
  let s = den > 1e-9 * a * c ? Math.max(0, Math.min(1, (b * e - c * d) / den)) : 0;
  let t = (b * s + e) / c;
  if (t < 0) { t = 0; s = Math.max(0, Math.min(1, -d / a)); }
  else if (t > 1) { t = 1; s = Math.max(0, Math.min(1, (b - d) / a)); }
  return [s, t];
}

/** A bridge between two linked platforms (T-217), local units: from the nearest points of their
 * centre lines, each kept BRIDGE_INSET_PX inside its platform's ends, so the bridge leaves each box
 * on the side facing the other. Platforms that overlap get one too; it is inside both. */
export function bridgeEnds(ax: number, ay: number, sa: PlatformShape, bx: number, by: number, sb: PlatformShape): [number, number, number, number] {
  const inset = BRIDGE_INSET_PX * BOX_UNIT;
  const A = platformLine(ax, ay, sa, Math.min(inset, Math.hypot(sa.ax, sa.ay))), B = platformLine(bx, by, sb, Math.min(inset, Math.hypot(sb.ax, sb.ay)));
  return nearestPoints(A, B);
}

/** Where two polylines (x, y pairs) come nearest: a point on each. */
export function nearestPoints(A: readonly number[], B: readonly number[]): [number, number, number, number] {
  const seg = (p: readonly number[], i: number) => (p.length > 2 ? [p[i * 2], p[i * 2 + 1], p[i * 2 + 2], p[i * 2 + 3]] : [p[0], p[1], p[0], p[1]]);
  let best: [number, number, number, number] = [A[0], A[1], B[0], B[1]], bestD = Infinity;
  for (let i = 0; i < Math.max(1, A.length / 2 - 1); i++)
    for (let j = 0; j < Math.max(1, B.length / 2 - 1); j++) {
      const [p0x, p0y, p1x, p1y] = seg(A, i), [q0x, q0y, q1x, q1y] = seg(B, j);
      const [s, t] = nearestOnSegments(p0x, p0y, p1x, p1y, q0x, q0y, q1x, q1y);
      const px = p0x + s * (p1x - p0x), py = p0y + s * (p1y - p0y), qx = q0x + t * (q1x - q0x), qy = q0y + t * (q1y - q0y);
      const d = Math.hypot(px - qx, py - qy);
      if (d < bestD) [bestD, best] = [d, [px, py, qx, qy]];
    }
  return best;
}

/** The shortest set of straight joins linking every point (x, y pairs): a minimum spanning tree,
 * as index pairs (T-313: zoomed out, the connectors between a complex's dots). Prim's, O(n²); fine
 * for the tens of stations of a complex. `skip` (T-4260): pairs that may not be joined (the player separated them);
 * a point only they reach starts a tree of its own. */
export function spanningPairs(p: [number, number][], skip?: (a: number, b: number) => boolean): [number, number][] {
  const n = p.length, out: [number, number][] = [];
  if (n < 2) return out;
  const best = new Float64Array(n).fill(Infinity), from = new Int32Array(n), done = new Uint8Array(n);
  let cur = 0;
  done[0] = 1;
  for (let step = 1; step < n; step++) {
    let next = -1;
    for (let j = 0; j < n; j++) {
      if (done[j]) continue;
      const d = skip?.(cur, j) ? Infinity : Math.hypot(p[j][0] - p[cur][0], p[j][1] - p[cur][1]);
      if (d < best[j]) [best[j], from[j]] = [d, cur];
      if (next < 0 || best[j] < best[next]) next = j;
    }
    done[next] = 1;
    if (best[next] < Infinity) out.push([from[next], next]);
    cur = next;
  }
  return out;
}

/** One platform of a joined island: its centre line (PLATFORM_POINTS offsets from `(x, y)`), the stretch of it the
 * island lies along (fractions; `from > to` where the legs run opposite ways) and its track's offset from the box, m. */
export interface IslandSide { x: number; y: number; line: ArrayLike<number>; from: number; to: number; shiftM: number }

/** The island between two platforms (`station_islands`), local units: its outline, `a`'s line then `b`'s back, and the
 * grey platform inset from both tracks. */
export function islandOutline(a: IslandSide, b: IslandSide, perM: number): { outer: Float64Array; inner: Float64Array } {
  const P = PLATFORM_POINTS;
  const sample = ({ x, y, line, from, to }: IslandSide): Float64Array => {
    const out = new Float64Array(2 * P);
    for (let k = 0; k < P; k++) {
      const pos = Math.max(0, Math.min(1, from + (to - from) * (k / (P - 1)))) * (P - 1);
      const j = Math.min(P - 2, Math.floor(pos)), t = pos - j;
      out[k * 2] = x + line[j * 2] + (line[(j + 1) * 2] - line[j * 2]) * t;
      out[k * 2 + 1] = y + line[j * 2 + 1] + (line[(j + 1) * 2 + 1] - line[j * 2 + 1]) * t;
    }
    return out;
  };
  const pa = sample(a), pb = sample(b), outer = new Float64Array(4 * P), inner = new Float64Array(4 * P);
  const insetA = (Math.abs(a.shiftM) + 2.2) * perM, insetB = (Math.abs(b.shiftM) + 2.2) * perM;
  for (let i = 0; i < P; i++) {
    const ax = pa[i * 2], ay = pa[i * 2 + 1], bx = pb[i * 2], by = pb[i * 2 + 1];
    outer[i * 2] = ax; outer[i * 2 + 1] = ay;
    outer[(2 * P - 1 - i) * 2] = bx; outer[(2 * P - 1 - i) * 2 + 1] = by;
    const dx = bx - ax, dy = by - ay, d = Math.hypot(dx, dy) || 1;
    const tA = Math.min(0.4, insetA / d), tB = Math.min(0.4, insetB / d);
    inner[i * 2] = ax + dx * tA; inner[i * 2 + 1] = ay + dy * tA;
    inner[(2 * P - 1 - i) * 2] = bx - dx * tB; inner[(2 * P - 1 - i) * 2 + 1] = by - dy * tB;
  }
  return { outer, inner };
}

/** A bridge on screen as a straight box (CSS px), or null when its ends meet: the CPU twin of
 * BRIDGE_VS, for the selection's outline and the cut-out above the bubbles. */
export function bridgeShape(px: number, py: number, qx: number, qy: number, project: Project, st: StationStyle): StationShape | null {
  const [ax, ay] = project(px, py), [bx, by] = project(qx, qy), [ox, oy] = project(px + 1, py);
  const len = Math.hypot(bx - ax, by - ay);
  if (len < 1e-3) return null;
  const ux = (bx - ax) / len, uy = (by - ay) / len;
  const perLoc = Math.hypot(ox - ax, oy - ay);
  return { x: (ax + bx) / 2, y: (ay + by) / 2, ux, uy, nx: -uy, ny: ux, halfLength: len / 2, halfWidth: BRIDGE_HALF_PX * BOX_UNIT * perLoc + st.ringPx, corner: 0, shift: 0, dot: 0 };
}

/** An SVG path of a station's outline grown by `grow` px, relative to its middle (the placement
 * ghost). */
export function stationPath(s: StationShape, grow = 0): string {
  if (s.dot > 0) {
    const r = s.dot + grow;
    return `M${-r},0a${r},${r} 0 1,0 ${2 * r},0a${r},${r} 0 1,0 ${-2 * r},0Z`;
  }
  const hl = s.halfLength + grow, hw = s.halfWidth + grow;
  const xy = (a: number, b: number) => `${(a * s.ux + b * s.nx).toFixed(2)},${(a * s.uy + b * s.ny).toFixed(2)}`;
  if (s.pts) {
    // the track's own line (T-254): each point offset along the mitred normal, the end points
    // carried straight on to the box's flat ends
    const q = s.pts, P = PLATFORM_POINTS, side: [number, number][] = [], left: string[] = [], right: string[] = [];
    let total = 0;
    for (let i = 0; i + 1 < P; i++) total += Math.hypot(q[i * 2 + 2] - q[i * 2], q[i * 2 + 3] - q[i * 2 + 1]);
    const dir = (i: number): [number, number] => {
      const dx = q[i * 2 + 2] - q[i * 2], dy = q[i * 2 + 3] - q[i * 2 + 1], l = Math.hypot(dx, dy) || 1;
      return [dx / l, dy / l];
    };
    for (let i = 0; i < P; i++) {
      const a = dir(Math.max(0, i - 1)), b = dir(Math.min(P - 2, i));
      let nx = -(a[1] + b[1]), ny = a[0] + b[0];
      const nl = Math.hypot(nx, ny) || 1;
      nx /= nl; ny /= nl;
      const m = 1 / Math.max(0.5, nx * -b[1] + ny * b[0]);
      side.push([nx * m, ny * m]);
    }
    const ext = hl - total / 2, d0 = dir(0), d1 = dir(P - 2);
    // T-3332: a one-track station's bulge on its side: that side's offset steps out by `depth` over
    // the bulge's length, round the middle
    const bg = s.bulge, depth = bg ? 2 * (bg.hw - s.halfWidth) : 0, bl = bg ? bg.hl + grow : 0, bside = bg && bg.cy < 0 ? -1 : 1;
    const arc = (i: number) => (i * total) / (P - 1) - total / 2;
    const place = (i: number): [number, number] => {
      const e = i === 0 ? -ext : i === P - 1 ? ext : 0, d = i === 0 ? d0 : d1;
      return [q[i * 2] + (e ? d[0] * e : 0), q[i * 2 + 1] + (e ? d[1] * e : 0)];
    };
    const emit = (cx: number, cy: number, n: [number, number], extra: number) => {
      const hl2 = hw + (extra && bside > 0 ? extra : 0), hr2 = hw + (extra && bside < 0 ? extra : 0);
      left.push(xy(cx + n[0] * hl2, cy + n[1] * hl2));
      right.unshift(xy(cx - n[0] * hr2, cy - n[1] * hr2));
    };
    if (s.corner > 0) {
      // (a cable station: each side comes in to the flat ends round a quarter circle)
      const r = Math.max(0, s.corner + grow), step = total / (P - 1);
      const turn = Array.from({ length: 9 }, (_, j) => (j * Math.PI) / 16).map((a) => [hl - r + r * Math.sin(a), r - r * Math.cos(a)]);
      const inner = Array.from({ length: P }, (_, i) => [arc(i), 0]).filter(([a]) => Math.abs(a) < hl - r);
      for (const [a, less] of [...turn.map(([x, y]) => [-x, y]).reverse(), ...inner, ...turn]) {
        const i = Math.max(0, Math.min(P - 2, Math.floor((a + total / 2) / step))), t = (a - arc(i)) / step, tn = Math.max(0, Math.min(1, t));
        const n = [0, 1].map((k) => side[i][k] + (side[i + 1][k] - side[i][k]) * tn);
        const [cx, cy] = [0, 1].map((k) => q[i * 2 + k] + (q[i * 2 + 2 + k] - q[i * 2 + k]) * t);
        left.push(xy(cx + n[0] * (hw - less), cy + n[1] * (hw - less)));
        right.unshift(xy(cx - n[0] * (hw - less), cy - n[1] * (hw - less)));
      }
      return `M${left.concat(right).join("L")}Z`;
    }
    for (let i = 0; i < P; i++) {
      const [cx, cy] = place(i);
      if (bg) {
        // the bulge's two corners fall between points i - 1 and i (or i and i + 1): add them on the segment
        for (const edge of [-bl, bl]) {
          if (i > 0 && arc(i - 1) < edge && edge <= arc(i)) {
            const r = (edge - arc(i - 1)) / (arc(i) - arc(i - 1)), [px, py] = place(i - 1);
            const n: [number, number] = [side[i - 1][0] + (side[i][0] - side[i - 1][0]) * r, side[i - 1][1] + (side[i][1] - side[i - 1][1]) * r];
            const before = edge < 0 ? 0 : depth, after = edge < 0 ? depth : 0;
            emit(px + (cx - px) * r, py + (cy - py) * r, n, before);
            emit(px + (cx - px) * r, py + (cy - py) * r, n, after);
          }
        }
      }
      emit(cx, cy, side[i], bg && Math.abs(arc(i)) < bl ? depth : 0);
    }
    return `M${left.concat(right).join("L")}Z`;
  }
  return `M${[xy(-hl, hw), xy(hl, hw), xy(hl, -hw), xy(-hl, -hw)].join("L")}Z`;
}

/** T-5253: an SVG path for a faint platform strip inside `s`, between across-offsets `y0` and `y1` (CSS px, + along `n`),
 * inset `endInset` px at each end along the track centre line (matching PLATFORM_VS). */
export function platformStripPath(s: StationShape, y0: number, y1: number, endInset = 0): string {
  const xy = (a: number, b: number) => `${(a * s.ux + b * s.nx).toFixed(2)},${(a * s.uy + b * s.ny).toFixed(2)}`;
  if (!s.pts) {
    const hl = Math.max(0, s.halfLength - endInset);
    return hl > 0.5 ? `M${[xy(-hl, y0), xy(hl, y0), xy(hl, y1), xy(-hl, y1)].join("L")}Z` : "";
  }
  const q = s.pts, P = PLATFORM_POINTS, left: string[] = [], right: string[] = [];
  const dir = (i: number): [number, number] => {
    const dx = q[i * 2 + 2] - q[i * 2], dy = q[i * 2 + 3] - q[i * 2 + 1], l = Math.hypot(dx, dy) || 1;
    return [dx / l, dy / l];
  };
  for (let i = 0; i < P; i++) {
    const a = dir(Math.max(0, i - 1)), b = dir(Math.min(P - 2, i));
    let nx = -(a[1] + b[1]), ny = a[0] + b[0];
    const nl = Math.hypot(nx, ny) || 1;
    nx /= nl; ny /= nl;
    const m = 1 / Math.max(0.5, nx * -b[1] + ny * b[0]);
    const sx = nx * m, sy = ny * m;
    let cx = q[i * 2], cy = q[i * 2 + 1];
    if (i === 0 && endInset > 0) {
      const seg = Math.hypot(q[2] - q[0], q[3] - q[1]);
      const d = Math.min(endInset, 0.85 * seg);
      cx += b[0] * d; cy += b[1] * d;
    } else if (i === P - 1 && endInset > 0) {
      const seg = Math.hypot(q[(P - 1) * 2] - q[(P - 2) * 2], q[(P - 1) * 2 + 1] - q[(P - 2) * 2 + 1]);
      const d = Math.min(endInset, 0.85 * seg);
      cx -= a[0] * d; cy -= a[1] * d;
    }
    left.push(xy(cx + sx * y0, cy + sy * y0));
    right.unshift(xy(cx + sx * y1, cy + sy * y1));
  }
  return `M${left.concat(right).join("L")}Z`;
}

/** The station shape's distance in GLSL, shared by STATION_VS/FS and the demand cut-out. */
export const SHAPE_GLSL = `
// A point p in a station's frame (along its centre line's tangent at its middle, across towards
// the side it bends to), as arc length along the centre line and distance across it; k in 1/px.
vec2 arc(vec2 p, float k) {
  if (abs(k) < 1e-7) return p;
  float R = 1.0 / k, sg = sign(k);
  vec2 q = p - vec2(0.0, R);
  return vec2(atan(q.x, -sg * q.y) * abs(R), R - sg * length(q));
}
// Signed distance from a box of half size b centred on the origin, its corners rounded by r.
float boxSdf(vec2 p, vec2 b, float r) {
  vec2 d = abs(p) - b + r;
  return length(max(d, 0.0)) + min(max(d.x, d.y), 0.0) - r;
}
// A point p in a platform's frame as arc length along its centre line q (${PLATFORM_POINTS} points in
// the same frame) from the line's middle, and signed distance across it; the end stretches run
// straight on past the ends, so the ends are flat (T-254, as stationGeometry.ts polyFrame).
vec2 polyFrame(vec2 p, vec2 q[${PLATFORM_POINTS}]) {
  float total = 0.0;
  for (int i = 0; i < ${PLATFORM_POINTS - 1}; i++) total += length(q[i + 1] - q[i]);
  float best = 1e20, along = 0.0, across = 0.0, acc = 0.0;
  for (int i = 0; i < ${PLATFORM_POINTS - 1}; i++) {
    vec2 ab = q[i + 1] - q[i];
    float l = length(ab);
    if (l < 1e-4) continue;
    vec2 u = ab / l, w = p - q[i];
    float t = dot(w, u);
    if (i > 0) t = max(t, 0.0);
    if (i < ${PLATFORM_POINTS - 2}) t = min(t, l);
    float d = length(w - u * t);
    if (d < best) {
      best = d;
      along = acc + t;
      across = u.x * w.y - u.y * w.x >= 0.0 ? d : -d;
    }
    acc += l;
  }
  return vec2(along - 0.5 * total, across);
}`;
