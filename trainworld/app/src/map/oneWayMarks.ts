// One-way marks (T-2991): along a loop that runs one way, small marks point the way its vehicles go.
// A bus or ferry route gets arrowheads in its colour sticking out on both sides (drawn by busLayer.ts);
// a train line a tiny white chevron on the line itself, only on the edges it runs once (a balloon's
// tail is run both ways). Marks are placed once per network change, one every STEP_M along the route;
// the shaders keep every 2^n-th so they stay at least GAP_PX apart on screen, and drop any too near a
// stop or station. Both are drawn in the passes the stroke cache keeps (renderer.ts), so a frame
// that redraws nothing draws none of them.

import { LANE_HALF_M, type LineStrokes, type Strokes } from "./networkTypes";
import { type Pts, anchor, kAtY, WORLD_ANCHOR } from "./geo";
import { BAND_GLSL, BAND_SHARE, BAND_WIDTH_GLSL, bandAt, curveRefs, LINE_SHIFT_GLSL, placeRefs, readRailOff } from "./bandConstants";
import { PLACE_GLSL } from "./linePlace";
import { LINE_K, LINE_SPREAD_GLSL, LINE_WIDTH_GLSL } from "./strokeWidth";
import { compileOptional, PROJECT_GLSL, PROJECT_UNIFORMS, setCamera, uniforms, type LocalCamera } from "./gl";
import { LEVEL_M, LEVEL_MAX } from "../game/types";
import { setTrackPaint, STROKE_STATION_UNITS, TRACK_PAINT_GLSL, TRACK_PAINT_UNIFORMS, type TrackPaint } from "./rendererShaders";
import { LEVEL_HIDDEN_GLSL } from "./visibility";

/** A run of one-way track whose marks all sit nearer a stop than this, ground metres, gets one mark that ignores stop clearance. */
const LONE_CLEAR_M = 100;
/** Marks are placed every this many ground metres along a route; the shaders keep every 2^n-th. */
export const ONE_WAY_STEP_M = 100;
/** Bus and ferry arrows are this much further apart than train chevrons, step and gap alike (Anita, 2026-11-10: about 20% fewer). */
export const ARROW_SPREAD = 1.25;
/** The least gap between the marks drawn, CSS px. */
export const ONE_WAY_GAP_PX = 150;
/** A bus route's arrows show from this zoom, a train line's chevrons from `CHEVRON_ZOOM` while the
 * line is at least `CHEVRON_MIN_PX` wide there. */
export const ARROW_ZOOM = 12;
export const CHEVRON_ZOOM = 13;
const CHEVRON_MIN_PX = 4.5;
/** Track and train chevrons sit this many ground metres apart at every zoom (Anita, 2026-11-18: 300 m). */
export const CHEVRON_STEP_M = 300;

/** The share of marks kept at a zoom: every `oneWayEvery`-th, from device px per ground metre (`spread`: step and gap both that much longer). */
export function oneWayEvery(mPx: number, dpr: number, spread = 1, gapPx = ONE_WAY_GAP_PX): number {
  const n = Math.ceil(Math.log2((gapPx * spread * dpr) / Math.max(1e-9, ONE_WAY_STEP_M * spread * mPx)));
  return 2 ** Math.max(0, Math.min(20, n));
}

/** Per chevron: x, y, its direction (a unit vector in local units), its band's shift left (line
 * widths) and its ribbon's middle (m) as `Strokes.band` gives them, fraction along the segment, the line,
 * its place in the line's marks, the ground metres to the line's nearest stop, its width share
 * (a tram's line is narrower), and its band count or a track chevron's Direction-view look (low 2 bits: 1 one-way along its direction,
 * 3 two-way; bit 2: player-set); a track chevron's local units along its piece from its end a (T-6169: the Profit
 * view's part of the piece it is on), or a loop chevron's shared-middle offset in metres (`a_rail_off`). */
export const CHEVRON_SEP = 4, CHEVRON_PEER = 5, CHEVRON_LOOK = 11;
const SEGMENT = 13;
export const CHEVRON_STRIDE = SEGMENT + 1;

/** Direction-view look bitfield from track `way` (1/2 one-way along chevron direction, 3 two-way)
 * and whether the player set it (`set`, R55). */
export function chevronLook(way: 1 | 2 | 3, set: boolean): number {
  return (way === 3 ? 3 : 1) | (set ? 4 : 0);
}

/** Peer-clearance group of a chevron at offset `lo`: 0 one-way single, 1 one-way bundle,
 * 2 two-way single, 3 two-way bundle. Keeping two-way apart from one-way preserves other views'
 * clearance; keeping single apart from bundle prevents hidden bundle marks from suppressing visible singles. */
export function chevronGroup(data: ArrayLike<number>, lo: number): 0 | 1 | 2 | 3 {
  const both = (data[lo + CHEVRON_LOOK] & 3) === 3;
  const single = data[lo + CHEVRON_SEP] >= 1e6;
  return ((both ? 2 : 0) + (single ? 0 : 1)) as 0 | 1 | 2 | 3;
}

/** A one-way train line's chevrons, from its strokes (`edgeUses`: how often its path runs each
 * edge; `stops`: its stops' places, local units; strokes with a `skipFlags` flag get none),
 * appended to `out`. */
export function trainChevrons(s: LineStrokes, line: number, edgeUses: ReadonlyMap<number, number>, stops: readonly (readonly [number, number])[], width: number, skipFlags: number, out: number[], base: number) {
  if (!s.count) return;
  const k = kAtY(s.seg[1], WORLD_ANCHOR), step = CHEVRON_STEP_M * k;
  const firstDist = s.dist[0];
  for (let i = 0; i < s.count; i++) {
    if (edgeUses.get(s.edge[i]) !== 1 || (s.flags[i] & skipFlags) !== 0) continue;
    const x0 = s.seg[i * 4], y0 = s.seg[i * 4 + 1], dx = s.seg[i * 4 + 2] - x0, dy = s.seg[i * 4 + 3] - y0;
    const len = Math.hypot(dx, dy), d0 = s.dist[i] - firstDist;
    if (!(len > 0)) continue;
    // marks at the middle of each step, so none sits on the line's first stop
    for (let m = Math.ceil(d0 / step - 0.5); (m + 0.5) * step < d0 + len; m++) {
      const t = ((m + 0.5) * step - d0) / len;
      if (t < 0) continue;
      const x = x0 + t * dx, y = y0 + t * dy;
      let near = Infinity;
      for (const p of stops) near = Math.min(near, Math.hypot(p[0] - x, p[1] - y));
      const band = s.band && bandAt(s.band, i, t);
      const railOff = s.band ? readRailOff(s.band, i, 0) + (readRailOff(s.band, i, 1) - readRailOff(s.band, i, 0)) * t : 0;
      const ux = dx / len, uy = dy / len;
      out.push(x, y, ux, uy, band?.slot ?? 0, band?.metres ?? 0, t, line, m, near / k, width, band?.n ?? 0, railOff, base + i);
    }
  }
}

/** One individual track of a segment, for `sampleOneWayTracks` (T-5264, T-6069). */
export interface OneWayTrack {
  /** track polyline: x, y, z triples in local units */
  pts: Pts;
  /** 1: a to b (along pts), 2: b to a (against pts), 3: two-way (sampled along pts) */
  way: 1 | 2 | 3;
  /** whether the player set this track's way (R55) rather than automatic */
  set: boolean;
  /** ground metres to nearest parallel track in same bundle, or 1e9 for standalone single track */
  sepM: number;
  /** 0 built, 1 blueprint, 2 switched-off blueprint */
  bpCode: number;
  /** edge id for Profit view lookup, -1 for ghost */
  edgeId: number;
  /** speed limit km/h for Speed view */
  speed: number;
}

/** Sample position, level (z / `LEVEL_M`), unit tangent and `d` itself at distance `d` along polyline `pts` (`cum` cumulative lengths). */
function samplePolyline(pts: Pts, cum: Float64Array, n: number, d: number, sign: number): [number, number, number, number, number, number] | null {
  let lo = 0, hi = n - 2;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (cum[mid] <= d) lo = mid; else hi = mid - 1;
  }
  const i = lo * 3, x0 = pts[i], y0 = pts[i + 1], z0 = pts[i + 2];
  const dx = pts[i + 3] - x0, dy = pts[i + 4] - y0, dz = pts[i + 5] - z0;
  const len = Math.hypot(dx, dy);
  if (!(len > 0)) return null;
  const t = Math.min(1, Math.max(0, (d - cum[lo]) / len));
  return [x0 + t * dx, y0 + t * dy, (z0 + t * dz) / LEVEL_M, sign * dx / len, sign * dy / len, d];
}

export const SINGLES_SCALES = [160, 80, 40, 20, 10, 5] as const;
export const BUNDLES_SCALES = [40, 20, 10, 5, 2.5] as const;

/** Sample chevrons for `tracks` into `out` (with `peerM = 1e9`), without running peer clearance. */
export function sampleOneWayTracks(tracks: readonly OneWayTrack[], stops: StopGrid, out: number[], frame = anchor()) {
  for (const tr of tracks) {
    const pts = tr.pts, n = pts.length / 3;
    if (n < 2) continue;
    const cum = new Float64Array(n);
    for (let i = 1; i < n; i++) cum[i] = cum[i - 1] + Math.hypot(pts[i * 3] - pts[i * 3 - 3], pts[i * 3 + 1] - pts[i * 3 - 2]);
    const L = cum[n - 1];
    if (!(L > 0)) continue;
    const k = kAtY(pts[1], frame), Lm = L / k, sign = tr.way === 2 ? -1 : 1;
    const count = Math.max(1, Math.floor(Lm / CHEVRON_STEP_M));
    const bpVal = -(tr.bpCode + 1);
    if (count === 1) {
      let bestSample = samplePolyline(pts, cum, n, 0.5 * L, sign);
      if (!bestSample) continue;
      let bestNear = stops.nearest(bestSample[0], bestSample[1]) / k;
      if (bestNear < LONE_CLEAR_M) {
        for (const f of [0.35, 0.65]) {
          const s = samplePolyline(pts, cum, n, f * L, sign);
          if (!s) continue;
          const near = stops.nearest(s[0], s[1]) / k;
          if (near > bestNear) { bestNear = near; bestSample = s; }
        }
      }
      out.push(bestSample[0], bestSample[1], bestSample[3], bestSample[4], tr.sepM, 1e9, bestSample[2], bpVal, tr.edgeId, bestNear, tr.speed, chevronLook(tr.way, tr.set), bestSample[5], 0);
    } else {
      for (let i = 0; i < count; i++) {
        const s = samplePolyline(pts, cum, n, ((i + 0.5) / count) * L, sign);
        if (!s) continue;
        const near = stops.nearest(s[0], s[1]) / k;
        out.push(s[0], s[1], s[3], s[4], tr.sepM, 1e9, s[2], bpVal, tr.edgeId, near, tr.speed, chevronLook(tr.way, tr.set), s[5], 0);
      }
    }
  }
}

/** Assign `peerM` (`a_band.y`) to each one-way track chevron in `out[start..]` via a greedy spatial hierarchy
 * so no two visible chevrons overlap at any zoom. Standalone single-track chevrons are ranked first so hidden
 * bundle chevrons never suppress them zoomed out. */
export function assignPeerClearance(out: number[], start: number, k0 = kAtY(0) || 1) {
  const total = (out.length - start) / CHEVRON_STRIDE;
  if (total <= 1) return;
  const groups: [number[], number[], number[], number[]] = [[], [], [], []];
  for (let i = 0; i < total; i++) {
    const o = start + i * CHEVRON_STRIDE;
    groups[chevronGroup(out, o)].push(o);
  }
  rankGroup(out, groups[0], SINGLES_SCALES, k0);
  rankGroup(out, groups[1], BUNDLES_SCALES, k0);
  rankGroup(out, groups[2], SINGLES_SCALES, k0);
  rankGroup(out, groups[3], BUNDLES_SCALES, k0);
}

/** Cell key stride (2^26): collision-free across the whole planet for any cell >= 2.5 local units. */
export const CELL_KEY_STRIDE = 67108864;

/** Persistent spatial index of chevrons at cell size `R = scales[0] * k0`, for incremental local-component
 * peer clearance. Each cell stores flat `[edgeId, localOff]` pairs. */
export class PeerGrid {
  readonly cell: number;
  readonly cells = new Map<number, number[]>();

  constructor(cell: number) {
    this.cell = cell;
  }

  private key(x: number, y: number): number {
    return Math.floor(x / this.cell) * CELL_KEY_STRIDE + Math.floor(y / this.cell);
  }

  add(eid: number, lo: number, x: number, y: number): void {
    const k = this.key(x, y);
    let list = this.cells.get(k);
    if (!list) this.cells.set(k, (list = []));
    list.push(eid, lo);
  }

  remove(eid: number, lo: number, x: number, y: number): void {
    const k = this.key(x, y);
    const list = this.cells.get(k);
    if (!list) return;
    for (let i = 0; i < list.length; i += 2) {
      if (list[i] === eid && list[i + 1] === lo) {
        const last = list.length - 2;
        if (i !== last) { list[i] = list[last]; list[i + 1] = list[last + 1]; }
        list.length = last;
        if (!last) this.cells.delete(k);
        return;
      }
    }
  }

  /** Flood-fill connected components in the `<= cell` proximity graph seeded from `added` (`[eid, lo, ...]`)
   * and `removed` (`[x, y, ...]`), returning flat `[eid, lo, ...]` of every chevron in the affected components. */
  affectedComponent(
    added: readonly number[],
    removed: readonly number[],
    byEdge: ReadonlyMap<number, { data: Float64Array }>,
  ): number[] {
    if (added.length + removed.length === 0) return [];
    const r2 = this.cell * this.cell * (1 + 1e-9);
    const seen = new Map<number, Set<number>>();
    const comp: number[] = [];
    const visit = (eid: number, lo: number) => {
      let s = seen.get(eid);
      if (s?.has(lo)) return;
      if (!s) seen.set(eid, (s = new Set()));
      s.add(lo);
      comp.push(eid, lo);
    };
    const scanNear = (x: number, y: number) => {
      const cx = Math.floor(x / this.cell), cy = Math.floor(y / this.cell);
      for (let dx = -1; dx <= 1; dx++) {
        for (let dy = -1; dy <= 1; dy++) {
          const list = this.cells.get((cx + dx) * CELL_KEY_STRIDE + (cy + dy));
          if (!list) continue;
          for (let i = 0; i < list.length; i += 2) {
            const nid = list[i], nlo = list[i + 1];
            const nd = byEdge.get(nid)!.data;
            const vx = nd[nlo] - x, vy = nd[nlo + 1] - y;
            if (vx * vx + vy * vy <= r2) visit(nid, nlo);
          }
        }
      }
    };
    for (let i = 0; i < added.length; i += 2) visit(added[i], added[i + 1]);
    for (let i = 0; i < removed.length; i += 2) scanNear(removed[i], removed[i + 1]);
    for (let head = 0; head < comp.length; head += 2) {
      const d = byEdge.get(comp[head])!.data, lo = comp[head + 1];
      scanNear(d[lo], d[lo + 1]);
    }
    return comp;
  }
}

export function rankGroup(out: number[], offsets: readonly number[], scales: readonly number[], k0: number) {
  if (offsets.length <= 1) return;
  const accepted: number[] = [];
  const pending = new Set<number>(offsets);
  const key = (cx: number, cy: number) => cx * CELL_KEY_STRIDE + cy;
  const nearestIn = (cells: Map<number, number[]>, cell: number, x: number, y: number): number => {
    const cx = Math.floor(x / cell), cy = Math.floor(y / cell);
    let best2 = Infinity;
    for (let dx = -1; dx <= 1; dx++) {
      for (let dy = -1; dy <= 1; dy++) {
        const list = cells.get(key(cx + dx, cy + dy));
        if (!list) continue;
        for (let i = 0; i < list.length; i++) {
          const o = list[i];
          const vx = out[o] - x, vy = out[o + 1] - y;
          const d2 = vx * vx + vy * vy;
          if (d2 < best2) best2 = d2;
        }
      }
    }
    return best2 < Infinity ? Math.sqrt(best2) : Infinity;
  };
  const insert = (cells: Map<number, number[]>, cell: number, o: number) => {
    const k = key(Math.floor(out[o] / cell), Math.floor(out[o + 1] / cell));
    let list = cells.get(k);
    if (!list) cells.set(k, (list = []));
    list.push(o);
  };
  for (let si = 0; si < scales.length && pending.size > 0; si++) {
    const minD = scales[si] * k0;
    // Any pending chevron for si > 0 was rejected at si - 1, so its nearest accepted peer is
    // < scales[si - 1] * k0 away; using that as the cell size guarantees the 3x3 check finds it.
    const cell = (si === 0 ? scales[0] : scales[si - 1]) * k0;
    const cells = new Map<number, number[]>();
    for (const o of accepted) insert(cells, cell, o);
    for (const o of pending) {
      const d = nearestIn(cells, cell, out[o], out[o + 1]);
      if (d >= minD) {
        out[o + CHEVRON_PEER] = si === 0 ? 1e9 : Number.isFinite(d) ? d / k0 : scales[si];
        accepted.push(o);
        pending.delete(o);
        insert(cells, cell, o);
      }
    }
  }
  if (pending.size > 0) {
    const cell = scales[scales.length - 1] * k0;
    const cells = new Map<number, number[]>();
    for (const o of accepted) insert(cells, cell, o);
    for (const o of pending) {
      const d = nearestIn(cells, cell, out[o], out[o + 1]);
      out[o + CHEVRON_PEER] = Number.isFinite(d) ? d / k0 : 1e9;
      insert(cells, cell, o);
    }
  }
}

/** One-way single track's chevrons (T-3094, T-5264): one edge's strokes (e.g. placement ghost), which run a to b;
 * `way` 2 points them the other way. Always emits at least 1 chevron. */
export function oneWayTrackChevrons(s: Strokes, way: 1 | 2, stops: readonly (readonly [number, number])[], out: number[]) {
  if (!s.count) return;
  const before = out.length;
  const k = kAtY(s.seg[1]), step = CHEVRON_STEP_M * k, sign = way === 2 ? -1 : 1;
  for (let i = 0; i < s.count; i++) {
    const x0 = s.seg[i * 4], y0 = s.seg[i * 4 + 1], dx = s.seg[i * 4 + 2] - x0, dy = s.seg[i * 4 + 3] - y0;
    const len = Math.hypot(dx, dy), d0 = s.dist[i];
    if (!(len > 0)) continue;
    for (let m = Math.ceil(d0 / step - 0.5); (m + 0.5) * step < d0 + len; m++) {
      const t = ((m + 0.5) * step - d0) / len;
      if (t < 0) continue;
      const x = x0 + t * dx, y = y0 + t * dy;
      let near = Infinity;
      for (const p of stops) near = Math.min(near, Math.hypot(p[0] - x, p[1] - y));
      const ux = sign * dx / len, uy = sign * dy / len;
      out.push(x, y, ux, uy, 1e9, 1e9, 0, -2, -1, near < Infinity ? near / k : 1e9, 0, chevronLook(way, false), 0, 0);
    }
  }
  if (out.length === before) {
    const L = edgeLength({ a: 0, b: 0, way, strokes: s });
    if (L > 0) edgeMarkAt({ a: 0, b: 0, way, strokes: s }, 0.5 * L, 0, stopGrid(stops), out, false, -2, false);
  }
  assignPeerClearance(out, before);
}

/** One edge of the network, for `oneWayTrackRuns`: its end nodes, `way` 1 running a to b, 2 b to a, 3 two-way. */
export interface OneWayEdge { a: number; b: number; way: 1 | 2 | 3; strokes: Pick<Strokes, "seg" | "dist" | "count"> }

/** One-way track's chevrons (T-3607, T-5264) for `aheadChevrons`: at least 1 per edge, non-overlapping. */
export function oneWayTrackRuns(edges: readonly OneWayEdge[], stopList: readonly (readonly [number, number])[], out: number[]) {
  const stops = stopGrid(stopList);
  const before = out.length;
  for (const e of edges) {
    const L = edgeLength(e);
    if (!L) continue;
    const k = kAtY(e.strokes.seg[1]), Lm = L / k;
    const count = Math.max(1, Math.floor(Lm / CHEVRON_STEP_M));
    for (let i = 0; i < count; i++) {
      edgeMarkAt(e, ((i + 0.5) / count) * L, i, stops, out);
    }
  }
  assignPeerClearance(out, before);
}

function edgeLength(e: OneWayEdge): number {
  const s = e.strokes, n = s.count;
  if (!n) return 0;
  return s.dist[n - 1] + Math.hypot(s.seg[(n - 1) * 4 + 2] - s.seg[(n - 1) * 4], s.seg[(n - 1) * 4 + 3] - s.seg[(n - 1) * 4 + 1]);
}

/** One mark `travel` local units along an edge in its running direction; `keep` gives it no stop clearance. */
function edgeMarkAt(e: OneWayEdge, travel: number, _m: number, stops: StopGrid, out: number[], keep = false, bpVal = -1, set = true) {
  const s = e.strokes, n = s.count, k = kAtY(s.seg[1]), sign = e.way === 2 ? -1 : 1;
  const L = edgeLength(e), q = e.way === 2 ? L - travel : travel;
  let lo = 0, hi = n - 1;
  while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (s.dist[mid] <= q) lo = mid; else hi = mid - 1; }
  const x0 = s.seg[lo * 4], y0 = s.seg[lo * 4 + 1], dx = s.seg[lo * 4 + 2] - x0, dy = s.seg[lo * 4 + 3] - y0, len = Math.hypot(dx, dy);
  if (!(len > 0)) return;
  const t = Math.min(1, Math.max(0, (q - s.dist[lo]) / len));
  const x = x0 + t * dx, y = y0 + t * dy;
  const near = stops.nearest(x, y);
  const ux = sign * dx / len, uy = sign * dy / len;
  out.push(x, y, ux, uy, 1e9, 1e9, 0, bpVal, -1, keep ? 1e9 : near / k, 0, chevronLook(e.way, set), 0, 0);
}

const VS = `#version 300 es
precision highp float;
${PROJECT_GLSL}
uniform vec2 u_viewport;
uniform float u_line;        // a line's width, device px
uniform float u_band;        // how far lines sharing track are drawn side by side (0-1), the stroke shader's
uniform float u_band_m;      // device px a ground metre spans
uniform float u_every;       // every this many-th mark is drawn
uniform float u_clear;       // device px from a stop a mark keeps clear of
uniform float u_min;         // device px a line must be wide to carry one
uniform float u_dpr;
uniform int u_sel;           // the line kept at full strength while others are muted, -1 none
uniform int u_sel_line;      // selected line id for selection extra width, -1 none
uniform vec3 u_ease;         // (lt_rail, wSel, lanes.t) for lineWidthEased matching STROKE_VS
uniform vec3 u_rgb;          // loop chevrons' colour
uniform int u_paint;         // track colour mode: 0 bare/blueprint, 1 level, 2 speed, 3 profit, 4 direction
uniform vec3 u_level_colours[${2 * LEVEL_MAX + 1}];
uniform vec3 u_casing_rgb;
uniform highp sampler2D u_profit;
uniform int u_profit_n;
uniform vec3 u_track;
uniform vec3 u_bp_rgb;
uniform vec3 u_bp_off_rail;
uniform vec3 u_bp_off_fade;
uniform float u_darken;      // chevron contrast factor: >0 darkens toward black (light theme), <0 lightens toward white (dark theme)
uniform float u_apart;       // min device px between parallel bundle tracks before showing bundle chevrons
uniform int u_level_hide;
in vec4 a_mark;              // x, y, direction
in vec4 a_curve0, a_curve1;
in float a_loss;
in vec3 a_place;             // loop: its segment's places (bandConstants.ts placeRefs)
in vec4 a_band;              // loop: shift, mid, segment fraction, line; track: sepM, peerM, level, -(bpCode + 1)
in vec4 a_more;              // loop: index, nearStopM, widthShare, count; track: edgeId, nearStopM, speedKmh, look
in float a_along;            // loop: shared-middle offset m; track: local units along its piece from its end a
out vec2 v_p;
flat out float v_h;
flat out float v_t;
flat out vec3 v_rgb;
flat out float v_alpha;
flat out float v_both;
${LINE_WIDTH_GLSL}
${LINE_SPREAD_GLSL}
${LINE_SHIFT_GLSL}
${BAND_GLSL}
${BAND_WIDTH_GLSL}
${PLACE_GLSL}
${TRACK_PAINT_GLSL}
${LEVEL_HIDDEN_GLSL}
void main() {
  bool lone = a_band.w < -0.5;
  int look = int(a_more.w + 0.5);
  bool both = lone && (look & 3) == 3;
  float w, h, t;
  bool placed = u_places && !lone;
  vec3 place = placed && u_band > 0.0 ? placeBetween(a_place, u_place_scale) : vec3(0.0);
  vec3 shift = curveShift(a_curve0) + curveShift(a_curve1);
  if (lone) {
    if (both && u_paint != 4) { // view: trackOverlay
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return;
    }
    if (levelHidden(a_band.z)) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return;
    }
    float sepM = a_band.x, peerM = a_band.y;
    bool bundle = sepM < 1e6;
    float sepPx = sepM * u_band_m;
    if (bundle && sepPx < u_apart) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
    w = max(u_line, 1.5 * u_min);
    if (bundle) w = min(w, 0.78 * sepPx);
    h = 0.36 * w;
    t = max(1.4 * u_dpr, 0.19 * w);
    float diam = 2.0 * (both ? 1.4 * h : h) + t;
    if (peerM * u_band_m < 1.05 * diam || a_more.y * u_band_m < u_clear) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return;
    }
  } else {
    float loss = placed ? place.z * ${(1 - BAND_SHARE).toFixed(4)} : a_loss + shift.z;
    w = u_line * bandWidth(a_more.z, u_band * loss);
    bool muted = u_sel >= 0 && int(a_band.w + 0.5) != u_sel;
    if (mod(a_more.x, u_every) > 0.5 || a_more.y * u_band_m < u_clear || w < u_min || muted) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return;
    }
    h = 0.36 * w;
    t = max(1.4 * u_dpr, 0.19 * w);
  }
  vec4 c0 = project(a_mark.xy);
  vec4 c1 = project(a_mark.xy + a_mark.zw);
  vec2 half_vp = u_viewport * 0.5;
  vec2 dir = c1.xy / c1.w * half_vp - c0.xy / c0.w * half_vp;
  dir = length(dir) > 1e-6 ? normalize(dir) : vec2(1.0, 0.0);
  vec2 nrm = vec2(-dir.y, dir.x);
  vec2 corner = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1)) * 2.0 - 1.0;
  vec2 p = corner * vec2((both ? 1.4 * h : h) + t + 1.0, h + t + 1.0);
  vec2 band = a_band.xy + shift.xy;
  float extra = u_sel_line >= 0 && int(a_band.w + 0.5) == u_sel_line ? u_ease.y : 0.0;
  float loneW = lineWidthEased(u_line * a_more.z * ${LINE_K.toFixed(4)}, u_ease.x * a_more.z, 1.0, extra, u_ease.z, 0.0);
  float growth = u_place_closed >= 0.0 ? 1.0 - u_place_closed : lineGrowth(${(2 * LANE_HALF_M).toFixed(1)} * u_band_m, loneW);
  vec2 off = (lone ? vec2(0.0) : nrm * lineShiftPx(u_band, u_line * band.x, band.y * u_band_m, u_line, 0.0, 1.0, a_along * u_band_m, growth, loneW, a_more.w)) + dir * p.x + nrm * p.y;
  if (placed) off += placeOffset(place.xy, a_mark.zw, dir, nrm, u_band * u_line);
  c0.xy += off / half_vp * c0.w;
  gl_Position = c0;
  v_p = p;
  v_h = h;
  v_t = t;
  v_both = both ? 1.0 : 0.0;
  if (lone) {
    int bpCode = int(-a_band.w - 0.5);
    bool bp = bpCode >= 1;
    bool swOff = bpCode == 2;
    vec3 col;
    if (u_paint == 0) { // view: trackOverlay
      col = swOff ? u_bp_off_rail : bp ? u_bp_rgb : u_track;
    } else {
      if (u_paint == 4) col = directionRgb(look, a_mark.zw, u_casing_rgb); // view: trackOverlay
      else if (u_paint == 1) col = levelRgb(a_band.z); // view: trackOverlay
      else if (u_paint == 2) col = speedRgb(a_more.z); // view: trackOverlay
      else col = profitRgb(profitAt(int(floor(a_more.x + 0.5)), a_along));
      if (bp) col = bpFadeRgb(col, swOff);
    }
    v_rgb = u_darken >= 0.0 ? mix(col, vec3(0.0), u_darken) : mix(col, vec3(1.0), -u_darken);
    v_alpha = 1.0;
  } else {
    v_rgb = u_rgb;
    v_alpha = 1.0;
  }
}`;

const FS = `#version 300 es
precision highp float;
in vec2 v_p;
flat in float v_h;
flat in float v_t;
flat in vec3 v_rgb;
flat in float v_alpha;
flat in float v_both;
out vec4 o;
float seg(vec2 p, vec2 a, vec2 b) {
  vec2 pa = p - a, ba = b - a;
  return length(pa - ba * clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0));
}
void main() {
  // one-way: point ahead, arms back at 45 degrees; two-way: two outward heads < >
  float d;
  if (v_both > 0.5) {
    vec2 q = vec2(abs(v_p.x), abs(v_p.y));
    d = seg(q, vec2(1.4 * v_h, 0.0), vec2(0.4 * v_h, v_h)) - 0.5 * v_t;
  } else {
    vec2 q = vec2(v_p.x, abs(v_p.y));
    d = seg(q, vec2(0.5 * v_h, 0.0), vec2(-0.5 * v_h, v_h)) - 0.5 * v_t;
  }
  float a = clamp(0.5 - d, 0.0, 1.0) * v_alpha;
  if (a <= 0.0) discard;
  o = vec4(v_rgb * a, a);
}`;

export interface TrackChevronStyle {
  paint: TrackPaint;
  bpRgb: Float32List;
  /** chevron contrast factor: >0 darkens toward black (light theme), <0 lightens toward white (dark theme) */
  darken: number;
  /** min device px between parallel bundle tracks before showing bundle chevrons */
  apartPx: number;
}

export interface ChevronStyle {
  /** a line's width, device px, and how far lines sharing track are drawn apart (the stroke shader's `u_band`) */
  wLine: number;
  band: number;
  pitch?: number;
  bends?: WebGLTexture;
  /** the lines' place texture, bound for every mark: the shader's whole-number sampler refuses another kind even unread */
  places: WebGLTexture;
  /** the scale the lines' stored places are read at (`placeScale`), absent while they are not drawn at them */
  placeScale?: number;
  /** the stroke shader's `u_place_closed`, below 0 or absent with places off */
  closed?: number;
  /** device px per ground metre (`u_band_m`) */
  mPx: number;
  /** the line kept at full strength while the others are muted (stop editing), -1 none */
  sel: number;
  /** selected line id for selection extra width (-1 none) and (lt_rail, wSel, lanes.t) in device px */
  selLine?: number;
  ease?: readonly [number, number, number];
  /** the chevrons' colour, white where absent */
  rgb?: Float32List;
  /** T-5264: per-track colouring and bundle separation for one-way track chevrons */
  track?: TrackChevronStyle;
}

/** The train lines' chevrons, drawn by the renderer over the line strokes. */
export class OneWayChevrons {
  private gl: WebGL2RenderingContext | null = null;
  private prog: WebGLProgram | null = null;
  private u: Record<string, WebGLUniformLocation | null> = {};
  private vao: WebGLVertexArrayObject | null = null;
  private buf: WebGLBuffer | null = null;
  private count = 0;
  /** what the last network gave, kept for a new context */
  private data: Float32Array | null = null;
  private lines?: Pick<Strokes, "band" | "places">;

  init(gl: WebGL2RenderingContext) {
    this.gl = gl;
    this.prog = compileOptional(gl, VS, FS, "one-way chevrons"); // i18n-ignore: diagnostics, not shown to players
    if (!this.prog) return;
    this.u = uniforms(gl, this.prog, [
      ...PROJECT_UNIFORMS, "u_viewport", "u_line", "u_band", "u_band_pitch", "u_stroke_bends", "u_band_m", "u_every", "u_clear", "u_min", "u_dpr", "u_sel", "u_sel_line", "u_ease", "u_rgb",
      ...TRACK_PAINT_UNIFORMS, "u_bp_rgb", "u_darken", "u_apart", "u_line_places", "u_places", "u_place_scale", "u_place_closed",
    ]);
    gl.useProgram(this.prog);
    gl.uniform1i(this.u.u_line_places, STROKE_STATION_UNITS.places);
    this.vao = gl.createVertexArray();
    this.buf = null;
    this.count = 0;
    if (this.data) this.setNetwork(this.data, this.lines);
  }

  /** `lines`: the strokes the marks are on (none for track's). Resolves the worker's segment numbers only after stroke
   * patches rebase the bend and place starts. */
  setNetwork(data: Float32Array | undefined, lines?: Pick<Strokes, "band" | "places">) {
    const next = data ?? null, bands = lines?.band, places = lines?.places;
    if (!bands && next === this.data && (this.buf || !next)) return;
    this.data = next;
    this.lines = lines;
    const gl = this.gl;
    if (!gl || !this.prog) return;
    const n = data ? data.length / CHEVRON_STRIDE : 0;
    if (!n && !this.count) return;
    this.count = n;
    if (!n) return;
    if (!this.buf) this.buf = gl.createBuffer();
    gl.bindVertexArray(this.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buf);
    // Track marks need no curve attributes and dominate the shared buffer format.
    const refsAt = CHEVRON_STRIDE + (bands ? 9 : 0), stride = refsAt + (bands && places ? 3 : 0);
    const gpu = bands ? new Float32Array(n * stride) : data!;
    const attrs: [string, number, number][] = [["a_mark", 4, 0], ["a_band", 4, CHEVRON_SEP], ["a_more", 4, 8], ["a_along", 1, 12]];
    if (bands) {
      for (let i = 0; i < n; i++) {
        const o = i * CHEVRON_STRIDE, at = i * stride;
        gpu.set(data!.subarray(o, o + CHEVRON_STRIDE), at);
        curveRefs(gpu, at + CHEVRON_STRIDE, bands, data![o + SEGMENT], data![o + 6], 1, true);
        if (places) placeRefs(gpu, at + refsAt,bands, places, data![o + SEGMENT], data![o + 6]);
      }
      attrs.push(["a_curve0", 4, CHEVRON_STRIDE], ["a_curve1", 4, CHEVRON_STRIDE + 4], ["a_loss", 1, CHEVRON_STRIDE + 8]);
      if (places) attrs.push(["a_place", 3, refsAt]);
    }
    gl.bufferData(gl.ARRAY_BUFFER, gpu, gl.STATIC_DRAW);
    const F = Float32Array.BYTES_PER_ELEMENT;
    for (const [name, size, at] of attrs) {
      const loc = gl.getAttribLocation(this.prog, name);
      if (loc < 0) continue;
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, size, gl.FLOAT, false, stride * F, at * F);
      gl.vertexAttribDivisor(loc, 1);
    }
    gl.bindVertexArray(null);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
  }

  /** chevrons in the network (checks read it) */
  get size(): number {
    return this.count;
  }

  draw(lc: LocalCamera, vp: readonly [number, number], zoom: number, dpr: number, s: ChevronStyle) {
    if (!this.count || !this.gl || !this.prog || zoom < CHEVRON_ZOOM) return;
    const gl = this.gl, u = this.u;
    gl.useProgram(this.prog);
    setCamera(gl, u, lc);
    gl.uniform2f(u.u_viewport, vp[0], vp[1]);
    gl.uniform1f(u.u_line, s.wLine);
    gl.uniform1f(u.u_band, s.band);
    gl.uniform1f(u.u_band_pitch, s.pitch ?? 0);
    gl.activeTexture(gl.TEXTURE3);
    gl.bindTexture(gl.TEXTURE_2D, s.bends ?? null);
    gl.uniform1i(u.u_stroke_bends, 3);
    gl.activeTexture(gl.TEXTURE0 + STROKE_STATION_UNITS.places);
    gl.bindTexture(gl.TEXTURE_2D, s.places);
    gl.uniform1i(u.u_places, s.placeScale === undefined ? 0 : 1);
    gl.uniform1f(u.u_place_scale, s.placeScale ?? 0);
    gl.uniform1f(u.u_place_closed, s.closed ?? -1);
    gl.activeTexture(gl.TEXTURE0);
    gl.uniform1f(u.u_band_m, s.mPx);
    gl.uniform1f(u.u_every, 1);
    // clear of a station's box or dot and its rim
    gl.uniform1f(u.u_clear, 14 * dpr);
    gl.uniform1f(u.u_min, CHEVRON_MIN_PX * dpr);
    gl.uniform1f(u.u_dpr, dpr);
    gl.uniform1i(u.u_sel, s.sel);
    gl.uniform1i(u.u_sel_line, s.selLine ?? -1);
    gl.uniform3f(u.u_ease, s.ease?.[0] ?? 0, s.ease?.[1] ?? 0, s.ease?.[2] ?? 0);
    gl.uniform3fv(u.u_rgb, s.rgb ?? [1, 1, 1]);
    const tr = s.track;
    if (tr) {
      setTrackPaint(gl, u, tr.paint);
      gl.uniform3fv(u.u_bp_rgb, tr.bpRgb);
      gl.uniform1f(u.u_darken, tr.darken);
      gl.uniform1f(u.u_apart, tr.apartPx);
    } else {
      gl.uniform1i(u.u_paint, 0); // view: trackOverlay
      gl.uniform1i(u.u_profit_n, 0);
      gl.uniform1f(u.u_darken, 0);
      gl.uniform1f(u.u_apart, 0);
      gl.uniform1i(u.u_level_hide, 0);
    }
    gl.bindVertexArray(this.vao);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, this.count);
    gl.bindVertexArray(null);
  }
}

/** T-4153, T-5264: stops/junctions/marks in square cells, returning the exact distance within
 * `STOP_CELL` local units and `1e9` beyond. Both `LONE_CLEAR_M` (100 m ground) and the shader's
 * 14 px stop clearance at `CHEVRON_ZOOM` (~134 local units) lie well inside `STOP_CELL`, so a
 * fixed 3x3 cell check is exact where it matters and O(1) on long intercity lines. */
export interface StopGrid { nearest(x: number, y: number): number }
export const STOP_CELL = 1000;
export function stopGridFlat(xy: readonly number[]): StopGrid {
  const cells = new Map<number, number[]>();
  const key = (cx: number, cy: number) => cx * CELL_KEY_STRIDE + cy;
  for (let i = 0; i < xy.length; i += 2) {
    const x = xy[i], y = xy[i + 1];
    const k = key(Math.floor(x / STOP_CELL), Math.floor(y / STOP_CELL));
    let c = cells.get(k);
    if (!c) cells.set(k, (c = []));
    c.push(x, y);
  }
  const max2 = STOP_CELL * STOP_CELL;
  return {
    nearest(x: number, y: number) {
      if (!cells.size) return 1e9;
      const cx = Math.floor(x / STOP_CELL), cy = Math.floor(y / STOP_CELL);
      let near2 = max2, found = false;
      for (let dx = -1; dx <= 1; dx++) {
        for (let dy = -1; dy <= 1; dy++) {
          const c = cells.get(key(cx + dx, cy + dy));
          if (!c) continue;
          for (let q = 0; q < c.length; q += 2) {
            const vx = c[q] - x, vy = c[q + 1] - y;
            const d2 = vx * vx + vy * vy;
            if (d2 <= near2) { near2 = d2; found = true; }
          }
        }
      }
      return found ? Math.sqrt(near2) : 1e9;
    },
  };
}
function stopGrid(stops: readonly (readonly [number, number])[]): StopGrid {
  const xy: number[] = new Array(stops.length * 2);
  for (let i = 0; i < stops.length; i++) { xy[i * 2] = stops[i][0]; xy[i * 2 + 1] = stops[i][1]; }
  return stopGridFlat(xy);
}
