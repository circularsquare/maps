// T-4210, T-5443: the track tool's ghost between the worker's answers, laid on the page by the track model's own code
// (`ghost_tangent`, sim/src/track/wasm/stroke.rs: `tangent_arc` and its fit), so as the pointer moves the ghost is the
// segment the worker will build for the pointer's spot, from every kind of start and for every kind and width of
// track. From rails spread by a station the page reuses the worker's start ramps. It keeps the worker's drawing
// where those ramps reach the far end or the route differs (map/trackDraw.ts `localAs`). Checks and price always
// come from the worker.

import { trackLook } from "../game/trackKinds";
import type { PreviewAnswer } from "../workers/clockClient";
import { lngLatToPack, packToLngLat } from "../game/coords";
import { getWorldFrame } from "../game/cities";
import { toLngLat, toLocal } from "./geo";
import { nextRules } from "../game/trackBuild";
import { strokeLook, strokesFromPreview } from "./trackStrokes";

type Sim = typeof import("../wasm/track/sim");
let sim: Sim | null = null;
let loading: Promise<void> | null = null;

/** Load the track model's code on the page (once, on the track tool's first use; about 25 ms and 1 MB). `init`: the
 * module's bytes where it cannot be fetched (a unit test). */
export function warmGhostLocal(init?: { module_or_path: BufferSource }): Promise<void> {
  loading ??= import("../wasm/track/sim").then(async (m) => {
    await m.default(init);
    if (nextRules()) m.use_next_rules();
    sim = m;
  }).catch(() => { loading = null; });
  return loading ?? Promise.resolve();
}

export const ghostLocalReady = () => !!sim;

/** How far apart on screen, px, a ghost laid here and the worker's answer for the same spot may be and still be one route */
export const LOCAL_PX = 2;

/** Whether the routes `a` and `b` (`PreviewAnswer.verts`) lie within `px` of each other on screen, both ways. */
export function sameRoute(a: Float64Array, b: Float64Array, screen: (x: number, y: number) => [number, number], px: number): boolean {
  const pa = toScreen(a, screen), pb = toScreen(b, screen);
  return within(pa, pb, px) && within(pb, pa, px);
}
function toScreen(v: Float64Array, screen: (x: number, y: number) => [number, number]): number[] {
  const o: number[] = [];
  for (let k = 0; k + 3 < v.length; k += 4) o.push(...screen(v[k], v[k + 1]));
  return o;
}
/** every point of `a` within `px` of the polyline `b` (x, y pairs) */
function within(a: number[], b: number[], px: number): boolean {
  for (let i = 0; i < a.length; i += 2) {
    let best = b.length === 2 ? Math.hypot(b[0] - a[i], b[1] - a[i + 1]) : Infinity;
    for (let k = 0; k + 3 < b.length && best > px; k += 2) {
      const x0 = b[k], y0 = b[k + 1], dx = b[k + 2] - x0, dy = b[k + 3] - y0, l2 = dx * dx + dy * dy;
      const t = l2 ? Math.max(0, Math.min(1, ((a[i] - x0) * dx + (a[i + 1] - y0) * dy) / l2)) : 0;
      best = Math.min(best, Math.hypot(x0 + t * dx - a[i], y0 + t * dy - a[i + 1]));
    }
    if (best > px) return false;
  }
  return true;
}

/** Where a ghost leaves its start: local units, the way it leaves (unit length; none from open ground with no heading,
 * whose segment is straight) and its height, m. */
export interface Leave { lx: number; ly: number; dir?: [number, number]; z: number; startRows?: Float64Array }

/** How answer `a` (its route from the start) leaves: its first vertex (a start on wide track already moved onto its
 * line, T-5128) along the heading the worker chose there: the way to its next vertex, or where it curves the tangent
 * there of the curve's circle (`arc`, which `tangent_arc` lays from that vertex; a vertex row is the middle of its
 * curve, off the heading). Both from the centre line's vertices, never the drawn points, which an eased or tapered
 * start moves aside; null for a route of fewer than two points. */
export function leaveOf(a: PreviewAnswer): Leave | null {
  const v = a.verts, p = a.pts;
  if (v.length < 8 || p.length < 3) return null;
  let ux = v[4] - v[0], uy = v[5] - v[1];
  const l = Math.hypot(ux, uy);
  if (!(l > 1e-9)) return null;
  [ux, uy] = [ux / l, uy / l];
  const c = a.arc;
  if (c && c.length >= 2) {
    const rx = v[0] - c[0], ry = v[1] - c[1], r = Math.hypot(rx, ry);
    if (r > 1e-9) {
      const sg = -ry * ux + rx * uy < 0 ? -1 : 1;
      [ux, uy] = [(-ry / r) * sg, (rx / r) * sg];
    }
  }
  return { lx: v[0], ly: v[1], dir: [ux, uy], z: p[2], startRows: a.startRows };
}

/** T-5443: leave `o` from a start at (sx, sy) on track that runs both ways (mid-track, a through node or station),
 * turned to the way nearer the pointer at (ex, ey), as the worker picks (stroke.rs `nearer_dir`): the heading reversed
 * and a start moved aside onto wide track's line (draw.rs `on_track`, left of the way out) moved to the other side */
export function facing(o: Leave, sx: number, sy: number, ex: number, ey: number): Leave {
  const d = o.dir;
  if (!d || d[0] * (ex - sx) + d[1] * (ey - sy) >= 0) return o;
  const dx = o.lx - sx, dy = o.ly - sy, along = dx * d[0] + dy * d[1];
  return { z: o.z, lx: sx + 2 * along * d[0] - dx, ly: sy + 2 * along * d[1] - dy, dir: [-d[0], -d[1]] };
}

/** What a laid ghost needs besides its ends: the drawing tool's settings as its route request gives them
 * (`routeReq`; `kind` is the simulation id). */
export interface TangentSpec { level: number; design: number; kind: number; tracks: number; spacing: number }

/** The plane a ghost is laid in from the page's local units, and back; the world's projection. */
export interface Plane { pack(lx: number, ly: number): { x: number; y: number }; local(x: number, y: number): [number, number]; merc: boolean }
const worldPlane: Plane = {
  pack: (lx, ly) => lngLatToPack(...toLngLat(lx, ly)),
  local: (x, y) => toLocal(...packToLngLat(x, y)),
  get merc() { return getWorldFrame().kind === "merc"; },
};

type Laid = { a: PreviewAnswer; end: [number, number] } | null;
/** the last ghost laid, for its every input: a ghost asked again (each frame drawn) is not laid again, and one asked
 * with anything changed (a setting under a still pointer) is */
let last: { plane: Plane; key: string; g: Laid } | null = null;

/** The ghost from `o` to (ex, ey) at height ez (m), local units, as a preview answer with no figures of its own (`ok`,
 * cost and the rest are the caller's), and the way it leaves its end (local unit vector); null when the code is not
 * loaded yet, the pointer is on the start or the route would be refused (more than `TANGENT_MAX_OFF` behind the
 * heading). */
export function ghostTangent(o: Leave, ex: number, ey: number, ez: number, s: TangentSpec, plane: Plane = worldPlane): Laid {
  if (!sim) return null;
  const key = JSON.stringify([o.lx, o.ly, o.dir, o.z, o.startRows, ex, ey, ez, s, plane.merc]);
  if (last?.plane === plane && last.key === key) return last.g;
  const g = lay(sim, o, ex, ey, ez, s, plane);
  last = { plane, key, g };
  return g;
}

const noRows = new Float64Array();

function lay(code: Sim, o: Leave, ex: number, ey: number, ez: number, s: TangentSpec, plane: Plane): Laid {
  const span = Math.hypot(ex - o.lx, ey - o.ly);
  if (span < 1e-9) return null;
  const dir = o.dir ?? [(ex - o.lx) / span, (ey - o.ly) / span];
  const p0 = plane.pack(o.lx, o.ly), p1 = plane.pack(ex, ey);
  // the heading in the track model's plane: a step along `dir` a thousandth of the way, carried over
  const q = plane.pack(o.lx + dir[0] * span * 1e-3, o.ly + dir[1] * span * 1e-3);
  const th = Math.atan2(q.y - p0.y, q.x - p0.x);
  const out = code.ghost_tangent(p0.x, p0.y, th, p1.x, p1.y, s.level, plane.merc, s.design, s.kind, trackLook(s) === "hsr", s.tracks, s.spacing, o.startRows ?? noRows);
  if (out.length < 11) return null;
  const member = !!out[4], b = 6 + out[5], nv = out[b + 3];
  const verts = new Float64Array(nv * 4);
  for (let i = 0; i < nv; i++) {
    const k = b + 5 + i * 4, [x, y] = plane.local(out[k], out[k + 1]);
    verts.set([x, y, out[k + 2], out[k + 3]], i * 4);
  }
  const p = b + 5 + nv * 4, pts = new Float32Array(out.length - p);
  for (let k = p; k + 2 < out.length; k += 3) {
    const [x, y] = plane.local(out[k], out[k + 1]);
    pts.set([x, y, 0], k - p);
  }
  const speeds = Float32Array.from(out.subarray(6, b));
  // heights from the start's to the end's along each part (between -1 speed breaks), as the stand-in ghost has them
  const m = pts.length / 3;
  for (let start = 0; start < m; ) {
    let end = start;
    while (end + 1 < m && speeds[end] >= 0) end++;
    const cum = [0];
    for (let i = start + 1; i <= end; i++) {
      cum.push(cum[cum.length - 1] + Math.hypot(pts[i * 3] - pts[(i - 1) * 3], pts[i * 3 + 1] - pts[(i - 1) * 3 + 1]));
    }
    const total = cum[cum.length - 1] || 1;
    for (let i = start; i <= end; i++) pts[i * 3 + 2] = o.z + (ez - o.z) * (cum[i - start] / total);
    start = end + 1;
  }
  let arc: Float64Array | undefined;
  if (Number.isFinite(out[3])) {
    const [x, y] = plane.local(out[1], out[2]);
    arc = new Float64Array([x, y, out[3], 0]);
  }
  // the end heading, back in local units
  const [lx, ly] = [pts[pts.length - 3], pts[pts.length - 2]];
  const d = Math.max(1e-6, Math.hypot(p1.x - p0.x, p1.y - p0.y) * 1e-3);
  const [fx, fy] = plane.local(out[out.length - 3] + Math.cos(out[0]) * d, out[out.length - 2] + Math.sin(out[0]) * d);
  const ux = fx - lx, uy = fy - ly, l = Math.hypot(ux, uy) || 1;
  const lanes = new Uint8Array(speeds.length).fill(member || s.tracks === 1 ? 0 : 255);
  const a: PreviewAnswer = { ok: true, cost: NaN, lengthM: out[b + 2], mult: NaN, issues: [], verts, pts, speeds, lanes, ...(member ? { member: true as const } : {}), arc };
  return { a, end: [ux / l, uy / l] };
}

/** A laid ghost's strokes: drawn from the sim's laid tracks (`ghost_tangent`). */
export function laidStrokes(a: PreviewAnswer, s: TangentSpec) {
  return strokesFromPreview(a.pts, !a.ok, a.speeds, true, undefined, a.lanes ?? (s.tracks === 1 ? 0 : 255), strokeLook(s.kind), !!a.member);
}
