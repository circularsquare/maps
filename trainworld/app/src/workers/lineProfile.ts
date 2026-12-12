// T-2734: what the line inspector's cross-section draws, from the track model: the line's centre line
// with its height over the ground, its stops along it, and where other lines' track crosses it.

import type { TrackApi } from "../wasm/track/sim";
import { EARTH_R } from "../game/frame";
import { EDGE_COL, EDGE_INFO_STRIDE, LINE_INFO_STRIDE, NODE_COL, NODE_INFO_STRIDE } from "./infoRows";

/** grid cell for finding crossings, m */
const CELL = 250;
/** an intersection this close to an end of the other line's edge is a junction there, m */
const JUNCTION_M = 3;
/** track meeting at under about 12 degrees runs alongside rather than across: the real saves' parallel
 * lines weave over each other's centre lines along a shared corridor (sin 12°) */
const SHALLOW_SIN = 0.2;

/** work done before the worker turns to its other messages, ms (Anita, 2026-11-07: the cross section
 * is flavour and never holds up anything else) */
const SLICE_MS = 6;

/** how often along the line the water masks are read, m */
export const WATER_STEP_M = 20;
const RAD = Math.PI / 180;

/** a zone's water depth as its pack has it: metres under the water's surface on a coarse grid in the pack's frame,
 * row 0 south, 0 where not known (land, or water no source measured), 255 for 255 m or more */
export interface WaterDepth { cell: number; x0: number; y0: number; w: number; h: number; m: Uint8Array }

/** a zone's water mask as its pack has it (the clock worker's `WaterRaster`): row runs of water cells,
 * row 0 south, in the pack's own frame at (lon, lat); its depth when the pack has one */
export interface WaterMaskRows { cell: number; x0: number; y0: number; w: number; h: number; rows: Uint32Array; runs: Uint16Array; lon: number; lat: number; depth?: WaterDepth }

/** A place in a pack's own frame, m east and north of its origin. */
function packXY(m: WaterMaskRows, lng: number, lat: number): [number, number] {
  return [EARTH_R * RAD * Math.cos(m.lat * RAD) * (lng - m.lon), EARTH_R * (lat - m.lat) * RAD];
}

/** Metres under the water's surface at a place, from the first mask's depth grid that knows it (bilinear over
 * the known cells around it), else 0. */
function depthAt(masks: WaterMaskRows[], lng: number, lat: number): number {
  for (const m of masks) {
    const d = m.depth;
    if (!d) continue;
    const [x, y] = packXY(m, lng, lat);
    const fr = (y - d.y0) / d.cell - 0.5, fc = (x - d.x0) / d.cell - 0.5;
    const r0 = Math.floor(fr), c0 = Math.floor(fc), tr = fr - r0, tc = fc - c0;
    let sum = 0, wt = 0;
    for (let dr = 0; dr < 2; dr++) for (let dc = 0; dc < 2; dc++) {
      const r = r0 + dr, c = c0 + dc;
      if (r < 0 || r >= d.h || c < 0 || c >= d.w) continue;
      const v = d.m[r * d.w + c];
      if (!v) continue;
      const k = (dr ? tr : 1 - tr) * (dc ? tc : 1 - tc);
      sum += v * k, wt += k;
    }
    if (wt > 0) return sum / wt;
  }
  return 0;
}

/** A cell of a mask: 1 water, 0 land; a cell off the raster repeats the nearest one */
function cellWater(m: WaterMaskRows, r: number, c: number): number {
  r = Math.min(Math.max(r, 0), m.h - 1);
  c = Math.min(Math.max(c, 0), m.w - 1);
  for (let p = m.rows[r] / 2; p < m.rows[r + 1] / 2; p++) {
    if (m.runs[p * 2] > c) break;
    if (c < m.runs[p * 2 + 1]) return 1;
  }
  return 0;
}

/** water where the cells around a point, weighted by closeness, add to this or more: the sim's rule
 * (`WATER_READ` in params.rs, T-3553) */
const WATER_READ = 0.8;

/** 1 where some mask says water at a place, 0 where one covers it as land, -1 where none covers it */
function waterAt(masks: WaterMaskRows[], lng: number, lat: number): number {
  let covered = false;
  for (const m of masks) {
    const [x, y] = packXY(m, lng, lat);
    const fr = (y - m.y0) / m.cell, fc = (x - m.x0) / m.cell;
    if (fr < 0 || fr >= m.h || fc < 0 || fc >= m.w) continue;
    covered = true;
    const r0 = Math.floor(fr - 0.5), c0 = Math.floor(fc - 0.5);
    const tr = fr - 0.5 - r0, tc = fc - 0.5 - c0;
    const lo = cellWater(m, r0, c0) * (1 - tc) + cellWater(m, r0, c0 + 1) * tc;
    const hi = cellWater(m, r0 + 1, c0) * (1 - tc) + cellWater(m, r0 + 1, c0 + 1) * tc;
    if (lo * (1 - tr) + hi * tr >= WATER_READ) return 1;
  }
  return covered ? 0 : -1;
}

/**
 * One Float64Array: counts nP, nS, nC, nW, nD; then nP points (s m along the line, lng, lat, track height
 * over the ground m); nS stops (s, node); nC crossings (s, the other track's height m, n, n line ids);
 * nW stretches (s from, s to, 1 water or -1 no mask known); nD depths from the packs (s, m under the
 * water's surface), at the masks' water where a pack knows it. Empty for a line with no path, or when
 * `current` turns false (a new track model) part way. Worked in slices with the worker's other messages
 * between them, so it never delays an answer. `masksUnder` gives the water masks of the zones under
 * world x, y pairs.
 */
export async function lineProfile(api: TrackApi, line: number, lngLat: (x: number, y: number) => [number, number], current: () => boolean,
  masksUnder: (xy: number[]) => Promise<WaterMaskRows[]>): Promise<Float64Array> {
  let t0 = 0;
  /** false once the track model has been replaced */
  const pause = async () => {
    if (t0 && performance.now() - t0 < SLICE_MS) return true;
    await new Promise((r) => setTimeout(r, 0));
    t0 = performance.now();
    return current();
  };
  const none = new Float64Array(0);
  if (!(await pause())) return none;
  const path = api.line_path(line);
  if (!path.length) return new Float64Array(0);
  const own = new Set<number>();
  const xs: number[] = [], ys: number[] = [], hs: number[] = [];
  for (const p of path) {
    const e = p >> 1;
    own.add(e);
    const r = api.edge_render(e), n = r.length / 3;
    for (let j = 0; j < n; j++) {
      const k = (p & 1 ? n - 1 - j : j) * 3;
      if (xs.length && j === 0 && Math.hypot(r[k] - xs[xs.length - 1], r[k + 1] - ys[ys.length - 1]) < 0.5) continue;
      xs.push(r[k]), ys.push(r[k + 1]), hs.push(r[k + 2]);
    }
  }
  const nP = xs.length;
  const s = new Float64Array(nP);
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (let i = 0; i < nP; i++) {
    if (i) s[i] = s[i - 1] + Math.hypot(xs[i] - xs[i - 1], ys[i] - ys[i - 1]);
    x0 = Math.min(x0, xs[i]), y0 = Math.min(y0, ys[i]), x1 = Math.max(x1, xs[i]), y1 = Math.max(y1, ys[i]);
  }

  // stops: each placed at the nearest point of the line past the stop before
  const nodes = api.nodes_info();
  const nodeXY = new Map<number, [number, number]>();
  for (let i = 0; i < nodes.length; i += NODE_INFO_STRIDE) nodeXY.set(nodes[i], [nodes[i + NODE_COL.x], nodes[i + NODE_COL.y]]);
  const stops: number[] = [];
  let from = 0;
  for (const node of api.line_stops(line)) {
    if (!(await pause())) return none;
    const q = nodeXY.get(node);
    if (!q) continue;
    let best = Infinity, bestS = s[from], bestI = from;
    for (let i = from; i + 1 < nP; i++) {
      const dx = xs[i + 1] - xs[i], dy = ys[i + 1] - ys[i], L2 = dx * dx + dy * dy;
      const t = L2 > 0 ? Math.max(0, Math.min(1, ((q[0] - xs[i]) * dx + (q[1] - ys[i]) * dy) / L2)) : 0;
      const d = Math.hypot(xs[i] + t * dx - q[0], ys[i] + t * dy - q[1]);
      if (d < best - 1e-6) best = d, bestS = s[i] + t * (s[i + 1] - s[i]), bestI = i;
    }
    stops.push(bestS, node);
    from = bestI;
  }

  // crossings: other rail lines' edges off this line's path
  const linesOf = new Map<number, number[]>();
  const info = api.lines_info();
  for (let i = 0; i < info.length; i += LINE_INFO_STRIDE) {
    const id = info[i];
    if (!(await pause())) return none;
    if (api.is_bus(id) || id === line) continue;
    for (const p of api.line_path(id)) {
      const e = p >> 1;
      if (own.has(e)) continue;
      const l = linesOf.get(e);
      if (!l) linesOf.set(e, [id]);
      else if (!l.includes(id)) l.push(id);
    }
  }
  const crosses: number[] = [];
  let nC = 0;
  if (linesOf.size) {
    const grid = new Map<number, number[]>();
    const key = (cx: number, cy: number) => cx * 1048576 + cy;
    for (let i = 0; i + 1 < nP; i++) {
      const ax = Math.floor(Math.min(xs[i], xs[i + 1]) / CELL), bx = Math.floor(Math.max(xs[i], xs[i + 1]) / CELL);
      const ay = Math.floor(Math.min(ys[i], ys[i + 1]) / CELL), by = Math.floor(Math.max(ys[i], ys[i + 1]) / CELL);
      for (let cx = ax; cx <= bx; cx++) for (let cy = ay; cy <= by; cy++) {
        const k = key(cx, cy), c = grid.get(k);
        if (c) c.push(i);
        else grid.set(k, [i]);
      }
    }
    const edges = api.edges_info();
    for (let i = 0; i < edges.length; i += EDGE_INFO_STRIDE) {
      const e = edges[i], lines = linesOf.get(e);
      if (!lines) continue;
      const a = nodeXY.get(edges[i + EDGE_COL.a]), len = edges[i + EDGE_COL.length];
      if (!a || a[0] < x0 - len || a[0] > x1 + len || a[1] < y0 - len || a[1] > y1 + len) continue;
      if (!(await pause())) return none;
      const r = api.edge_render(e), n = r.length / 3;
      let along = 0, total = 0;
      for (let j = 0; j + 1 < n; j++) total += Math.hypot(r[j * 3 + 3] - r[j * 3], r[j * 3 + 4] - r[j * 3 + 1]);
      const hitS: number[] = [];
      for (let j = 0; j + 1 < n; j++) {
        const px = r[j * 3], py = r[j * 3 + 1], qx = r[j * 3 + 3], qy = r[j * 3 + 4];
        const segLen = Math.hypot(qx - px, qy - py);
        const ax = Math.floor(Math.min(px, qx) / CELL), bx = Math.floor(Math.max(px, qx) / CELL);
        const ay = Math.floor(Math.min(py, qy) / CELL), by = Math.floor(Math.max(py, qy) / CELL);
        const seen = new Set<number>();
        for (let cx = ax; cx <= bx; cx++) for (let cy = ay; cy <= by; cy++) {
          for (const si of grid.get(key(cx, cy)) ?? []) {
            if (seen.has(si)) continue;
            seen.add(si);
            const hit = intersect(xs[si], ys[si], xs[si + 1], ys[si + 1], px, py, qx, qy);
            if (!hit) continue;
            const ux = xs[si + 1] - xs[si], uy = ys[si + 1] - ys[si];
            if (Math.abs(ux * (qy - py) - uy * (qx - px)) < SHALLOW_SIN * Math.hypot(ux, uy) * segLen) continue;
            const [t, u] = hit, at = along + u * segLen;
            if (at < JUNCTION_M || at > total - JUNCTION_M) continue;
            const sAt = s[si] + t * (s[si + 1] - s[si]);
            // a crossing on a shared vertex is found by both segments either side
            if (hitS.some((v) => Math.abs(v - sAt) < 1)) continue;
            hitS.push(sAt);
            crosses.push(sAt, r[j * 3 + 2] + u * (r[j * 3 + 5] - r[j * 3 + 2]), lines.length, ...lines);
            nC++;
          }
        }
        along += segLen;
      }
    }
  }

  // water: the zones' masks read every WATER_STEP_M, as stretches of water and of no mask
  const xy: number[] = [];
  for (let i = 0; i < nP; i++) xy.push(xs[i], ys[i]);
  const masks = await masksUnder(xy).catch(() => []);
  if (!current()) return none;
  const wet: number[] = [], deep: number[] = [];
  let runKind = 0, runFrom = 0, i = 0;
  const len = nP ? s[nP - 1] : 0;
  for (let at = 0; nP >= 2 && at <= len + WATER_STEP_M / 2; at += WATER_STEP_M) {
    if (!(await pause())) return none;
    const a = Math.min(at, len);
    while (i + 2 < nP && s[i + 1] < a) i++;
    const t = s[i + 1] > s[i] ? (a - s[i]) / (s[i + 1] - s[i]) : 0;
    const [lng, lat] = lngLat(xs[i] + t * (xs[i + 1] - xs[i]), ys[i] + t * (ys[i + 1] - ys[i]));
    const kind = waterAt(masks, lng, lat);
    if (kind === 1) {
      const d = depthAt(masks, lng, lat);
      if (d > 0) deep.push(a, d);
    }
    if (kind !== runKind) {
      if (runKind) wet.push(runFrom, a, runKind);
      runKind = kind, runFrom = a;
    }
  }
  if (runKind) wet.push(runFrom, len, runKind);

  const out = new Float64Array(5 + nP * 4 + stops.length + crosses.length + wet.length + deep.length);
  out[0] = nP, out[1] = stops.length / 2, out[2] = nC, out[3] = wet.length / 3, out[4] = deep.length / 2;
  let k = 5;
  for (let q = 0; q < nP; q++) {
    const [lng, lat] = lngLat(xs[q], ys[q]);
    out[k++] = s[q], out[k++] = lng, out[k++] = lat, out[k++] = hs[q];
  }
  for (const part of [stops, crosses, wet, deep]) out.set(part, k), (k += part.length);
  return out;
}

/** Where segments ab and pq cross: the share along each, or null (touching ends count). */
function intersect(ax: number, ay: number, bx: number, by: number, px: number, py: number, qx: number, qy: number): [number, number] | null {
  const rx = bx - ax, ry = by - ay, sx = qx - px, sy = qy - py;
  const d = rx * sy - ry * sx;
  if (Math.abs(d) < 1e-9) return null;
  const t = ((px - ax) * sy - (py - ay) * sx) / d, u = ((px - ax) * ry - (py - ay) * rx) / d;
  return t >= 0 && t <= 1 && u >= 0 && u <= 1 ? [t, u] : null;
}
