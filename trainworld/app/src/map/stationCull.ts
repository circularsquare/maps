// T-1763 Stages 2–3: Cull overlay stations, platform rectangles, bridges and connectors to the view,
// and accelerate stationAt() spatial picking on flat and globe cameras.
// Renderer-side 16-bit Hilbert spatial index + hierarchical ChunkBoxes (reusing strokeLod.ts)
// -> gathered into small DYNAMIC_DRAW VAOs (StationGather, PlatGather, BridgeGather) with 0-byte static uploads
// while the camera is still. Exact ascending canonical order preserved for 0-pixel diff.

import type { NetworkBuffers } from "./networkTypes";
import { EARTH_C, type Anchor } from "./geo";
import { clipToCss, mercToCss, type Camera, type LocalCamera } from "./gl";
import { PLATFORM_POINTS, ST_ROOM } from "./stationGeometry";
import { CHUNK, FAN, visibleRanges, type ChunkBoxes } from "./strokeLod";

/** Above this many visible stations, fall back to full `stationVao` to avoid gather cost. */
const STATION_GATHER_MAX = 4096;
/** Minimum ground padding half-width (local units, >= boxHalfLoc at BOX_WIDTH_ZOOM). */
const MIN_HW_LOC = 20;
/** Minimum capacity for dynamic gather buffers. */
const MIN_CAP = 64;

/** Static per-station floats in `StationGather`: a_st(3) + a_axis(2) + a_shape(4) + a_idx(1). */
const ST_STATIC_F = 10;
const ST_STATIC_B = ST_STATIC_F * 4;
/** Crowd per-station floats in `StationGather`: a_dcrowd(2) + a_crowd(4). */
const ST_CROWD_F = 6;
const ST_CROWD_B = ST_CROWD_F * 4;

/** Static per-platform floats in `PlatGather`: a_st(3) + a_axis(2) + a_shape(4) + a_plat(4). */
const PL_STATIC_F = 13;
const PL_STATIC_B = PL_STATIC_F * 4;

/** Static per-bridge/connector floats in `BridgeGather`: a_ends(4) + a_idx(1). */
const BR_STATIC_F = 5;
const BR_STATIC_B = BR_STATIC_F * 4;
/** Flag per-bridge/connector floats in `BridgeGather`: a_bflag(2). */
const BR_FLAG_F = 2;
const BR_FLAG_B = BR_FLAG_F * 4;

/** 16-bit 2D Hilbert curve index in `[0, 2^32 - 1]`. */
function hilbert16(x: number, y: number): number {
  let d = 0;
  for (let s = 1 << 15; s > 0; s >>= 1) {
    const rx = x & s ? 1 : 0;
    const ry = y & s ? 1 : 0;
    d += s * s * ((3 * rx) ^ ry);
    if (ry === 0) {
      if (rx === 1) {
        x = 0xffff - x;
        y = 0xffff - y;
      }
      const t = x;
      x = y;
      y = t;
    }
  }
  return d >>> 0;
}

/** Result of `StationIndex.query` (reused across frames). */
export interface StationQuery {
  /** Ascending canonical station indices in `[0 .. count - 1]`. */
  idx: Int32Array;
  /** Number of visible stations, or `-1` when caller should fall back to full `stationVao`. */
  count: number;
  /** Monotonic counter incremented whenever the visible station set or network changed. */
  seq: number;
}

export class StationIndex {
  private net: NetworkBuffers | null = null;
  private count = 0;
  /** Hilbert-sorted canonical station indices (`length === count`). */
  private order = new Uint32Array(0);
  /** Hierarchical AABBs over `order`, `strokeLod.ts` `ChunkBoxes` layout. */
  private boxes: ChunkBoxes = [];
  /** Generational visibility stamp (`visMark[si] === visGen` iff station `si` is in the last culled view). */
  private visMark = new Uint8Array(0);
  private visGen = 0;
  private allVisible = true;

  /** Camera cache for `visibleRanges`. */
  private camKey = new Float64Array(45);
  private camValid = false;
  private seq = 0;

  /** Reusable scratch buffers. */
  private visIdx = new Int32Array(MIN_CAP);
  private pickIdx = new Int32Array(MIN_CAP);
  private pt: [number, number] = [0, 0];
  private out: StationQuery = { idx: this.visIdx, count: -1, seq: 0 };

  /** Per-network CSR mapping `station index -> platform indices` in `n.stationPlatforms`, built lazily. */
  private platNet: NetworkBuffers | null = null;
  private platOff = new Int32Array(0);
  private platByStation = new Int32Array(0);

  private syncNetwork(n: NetworkBuffers) {
    const prev = this.net;
    const sp = prev && n.patch?.stations && prev.serial === n.patch.base ? n.patch.stations : null;
    if (sp && sp.runs === null && sp.changed.length === 0 && this.count === n.stationCount && prev!.stationLinkIdx === n.stationLinkIdx) {
      this.net = n;
      return;
    }
    this.net = n;
    const count = n.stationCount;
    this.count = count;
    this.camValid = false;
    this.allVisible = true;
    this.seq++;
    if (count === 0) {
      this.order = new Uint32Array(0);
      this.boxes = [];
      this.visMark = new Uint8Array(0);
      return;
    }
    const st = n.stations, sh = n.stationShape, ax = n.stationAxis, sl = n.stationLine;
    const hasSh = !!sh && sh.length >= count * 4;
    const hasAx = !!ax && ax.length >= count * 2;
    const P = PLATFORM_POINTS, P2 = P * 2;
    const hasSl = !!sl && sl.length >= count * P2;

    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (let i = 0; i < count; i++) {
      const mx = st[i * 3] + (hasSh ? sh![i * 4] : 0);
      const my = st[i * 3 + 1] + (hasSh ? sh![i * 4 + 1] : 0);
      if (mx < minX) minX = mx;
      if (mx > maxX) maxX = mx;
      if (my < minY) minY = my;
      if (my > maxY) maxY = my;
    }
    const sx = maxX > minX ? 65535 / (maxX - minX) : 0;
    const sy = maxY > minY ? 65535 / (maxY - minY) : 0;
    const keys = new Uint32Array(count);
    const order = new Uint32Array(count);
    for (let i = 0; i < count; i++) {
      const mx = st[i * 3] + (hasSh ? sh![i * 4] : 0);
      const my = st[i * 3 + 1] + (hasSh ? sh![i * 4 + 1] : 0);
      const hx = Math.max(0, Math.min(65535, ((mx - minX) * sx) | 0));
      const hy = Math.max(0, Math.min(65535, ((my - minY) * sy) | 0));
      keys[i] = hilbert16(hx, hy);
      order[i] = i;
    }
    order.sort((a, b) => keys[a] - keys[b]);
    this.order = order;

    // Build ChunkBoxes over Hilbert-ordered stations.
    const chunks = Math.max(1, Math.ceil(count / CHUNK));
    const l0 = new Float32Array(chunks * 4);
    const chunkOf = new Int32Array(count);
    for (let c = 0; c < chunks; c++) {
      let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
      for (let k = c * CHUNK, e = Math.min(count, k + CHUNK); k < e; k++) {
        const si = order[k];
        chunkOf[si] = c;
        const nx = st[si * 3], ny = st[si * 3 + 1];
        const mx = hasSh ? sh![si * 4] : 0, my = hasSh ? sh![si * 4 + 1] : 0;
        const axx = hasAx ? ax![si * 2] : 0, axy = hasAx ? ax![si * 2 + 1] : 0;
        const hw = Math.max(hasSh ? sh![si * 4 + 3] : 0, MIN_HW_LOC);
        // 4x hw covers platform half-width + waiting-room annex (up to 3x hw) + one-track bulge + short-platform ext
        const pad = hw * 4;
        let bx0 = nx, by0 = ny, bx1 = nx, by1 = ny;
        const p1x = nx + mx + axx, p1y = ny + my + axy;
        const p2x = nx + mx - axx, p2y = ny + my - axy;
        if (p1x < bx0) bx0 = p1x;
        if (p1x > bx1) bx1 = p1x;
        if (p1y < by0) by0 = p1y;
        if (p1y > by1) by1 = p1y;
        if (p2x < bx0) bx0 = p2x;
        if (p2x > bx1) bx1 = p2x;
        if (p2y < by0) by0 = p2y;
        if (p2y > by1) by1 = p2y;
        if (hasSl) {
          const o = si * P2;
          for (let j = 0; j < P; j++) {
            const qx = nx + sl![o + j * 2], qy = ny + sl![o + j * 2 + 1];
            if (qx < bx0) bx0 = qx;
            if (qx > bx1) bx1 = qx;
            if (qy < by0) by0 = qy;
            if (qy > by1) by1 = qy;
          }
        }
        if (bx0 - pad < x0) x0 = bx0 - pad;
        if (by0 - pad < y0) y0 = by0 - pad;
        if (bx1 + pad > x1) x1 = bx1 + pad;
        if (by1 + pad > y1) y1 = by1 + pad;
      }
      l0[c * 4] = x0;
      l0[c * 4 + 1] = y0;
      l0[c * 4 + 2] = x1;
      l0[c * 4 + 3] = y1;
    }
    // Expand each chunk's box to enclose incident bridges so a bridge crossing a viewport corner
    // always marks at least one endpoint visible (zero clipping even when both stations are off-screen).
    const lIdx = n.stationLinkIdx, lEnds = n.stationLinks;
    if (lIdx && lEnds) {
      for (let k = 0, lc = lIdx.length >> 1; k < lc; k++) {
        const si = lIdx[k * 2];
        if (si < 0 || si >= count) continue;
        const o = chunkOf[si] * 4, e = k * 4;
        const bx0 = Math.min(lEnds[e], lEnds[e + 2]) - MIN_HW_LOC;
        const by0 = Math.min(lEnds[e + 1], lEnds[e + 3]) - MIN_HW_LOC;
        const bx1 = Math.max(lEnds[e], lEnds[e + 2]) + MIN_HW_LOC;
        const by1 = Math.max(lEnds[e + 1], lEnds[e + 3]) + MIN_HW_LOC;
        if (bx0 < l0[o]) l0[o] = bx0;
        if (by0 < l0[o + 1]) l0[o + 1] = by0;
        if (bx1 > l0[o + 2]) l0[o + 2] = bx1;
        if (by1 > l0[o + 3]) l0[o + 3] = by1;
      }
    }
    const levels: ChunkBoxes = [l0];
    for (let below = l0; below.length / 4 > FAN; ) {
      const m = Math.ceil(below.length / 4 / FAN);
      const up = new Float32Array(m * 4);
      for (let g = 0; g < m; g++) {
        let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
        for (let k = g * FAN, e = Math.min(below.length / 4, (g + 1) * FAN); k < e; k++) {
          const o = k * 4;
          if (below[o] < x0) x0 = below[o];
          if (below[o + 1] < y0) y0 = below[o + 1];
          if (below[o + 2] > x1) x1 = below[o + 2];
          if (below[o + 3] > y1) y1 = below[o + 3];
        }
        up[g * 4] = x0;
        up[g * 4 + 1] = y0;
        up[g * 4 + 2] = x1;
        up[g * 4 + 3] = y1;
      }
      levels.push(up);
      below = up;
    }
    this.boxes = levels;
    if (this.visMark.length < count) this.visMark = new Uint8Array(count);
    else this.visMark.fill(0, 0, count);
    this.visGen = 0;
  }

  /** Whether station `si` was visible in the last culled `query()` (true on fallback). */
  isVisible(si: number): boolean {
    return this.allVisible || (si >= 0 && si < this.visMark.length && this.visMark[si] === this.visGen);
  }

  /** Build CSR `station -> platform indices` lazily when platform rectangles are drawn (`zoom > 14.5`). */
  platCsr(n: NetworkBuffers): { off: Int32Array; idx: Int32Array } {
    if (this.platNet !== n) {
      this.platNet = n;
      const sc = n.stationCount, plats = n.stationPlatforms, pc = plats ? Math.floor(plats.length / 4) : 0;
      const off = new Int32Array(sc + 1);
      for (let k = 0; k < pc; k++) {
        const si = Math.round(plats![k * 4]);
        if (si >= 0 && si < sc) off[si + 1]++;
      }
      for (let i = 1; i <= sc; i++) off[i] += off[i - 1];
      const idx = new Int32Array(off[sc]);
      const cur = off.slice(0, sc);
      for (let k = 0; k < pc; k++) {
        const si = Math.round(plats![k * 4]);
        if (si >= 0 && si < sc) idx[cur[si]++] = k;
      }
      this.platOff = off;
      this.platByStation = idx;
    }
    return { off: this.platOff, idx: this.platByStation };
  }

  query(
    n: NetworkBuffers,
    cam: Camera,
    a: Anchor,
    lc: LocalCamera,
    w: number,
    h: number,
    margin: number,
    minLevel: number,
    isSnap: boolean,
  ): StationQuery {
    if (this.net !== n) this.syncNetwork(n);
    const count = this.count;
    if (count === 0) {
      this.allVisible = false;
      this.out.idx = this.visIdx;
      this.out.count = 0;
      this.out.seq = this.seq;
      return this.out;
    }
    const key = this.camKey;
    let same = this.camValid && key[0] === w && key[1] === h && key[2] === margin && key[3] === minLevel && key[4] === (isSnap ? 1 : 0);
    if (same) {
      let k = 5;
      for (let i = 0; i < 16; i++, k++) if (key[k] !== lc.m[i]) { same = false; break; }
      if (same) for (let i = 0; i < 16; i++, k++) if (key[k] !== lc.globe[i]) { same = false; break; }
      if (same) for (let i = 0; i < 4; i++, k++) if (key[k] !== lc.plane[i]) { same = false; break; }
      if (same) for (let i = 0; i < 4; i++, k++) if (key[k] !== lc.at[i]) { same = false; break; }
    }
    if (same) return this.out;

    key[0] = w; key[1] = h; key[2] = margin; key[3] = minLevel; key[4] = isSnap ? 1 : 0;
    let k = 5;
    for (let i = 0; i < 16; i++, k++) key[k] = lc.m[i];
    for (let i = 0; i < 16; i++, k++) key[k] = lc.globe[i];
    for (let i = 0; i < 4; i++, k++) key[k] = lc.plane[i];
    for (let i = 0; i < 4; i++, k++) key[k] = lc.at[i];
    this.camValid = true;
    this.seq++;

    const pt = this.pt, globe = !!cam.globe, m = lc.m, ax = a.merc[0], ay = a.merc[1];
    const proj = (x: number, y: number): [number, number] => {
      if (globe) mercToCss(cam, ax + x / EARTH_C, ay + y / EARTH_C, w, h, pt);
      else clipToCss(m, x, y, w, h, pt);
      return pt;
    };
    const ranges = visibleRanges(this.boxes, count, proj, w, h, margin, minLevel);
    if (!ranges) {
      this.allVisible = true;
      this.out.idx = this.visIdx;
      this.out.count = -1;
      this.out.seq = this.seq;
      return this.out;
    }
    let total = 0;
    for (let i = 0; i < ranges.length; i += 2) total += ranges[i + 1];
    const maxGather = Math.min(STATION_GATHER_MAX, Math.floor(count * 0.75));
    if (total > maxGather) {
      this.allVisible = true;
      this.out.idx = this.visIdx;
      this.out.count = -1;
      this.out.seq = this.seq;
      return this.out;
    }

    this.allVisible = false;
    this.visGen = (this.visGen + 1) & 0xff;
    if (this.visGen === 0) {
      this.visMark.fill(0, 0, count);
      this.visGen = 1;
    }
    const gen = this.visGen, mark = this.visMark, order = this.order;
    if (total > this.visIdx.length) {
      let cap = Math.max(MIN_CAP, this.visIdx.length);
      while (cap < total) cap *= 2;
      this.visIdx = new Int32Array(cap);
    }
    const visIdx = this.visIdx;
    let at = 0;
    for (let r = 0; r < ranges.length; r += 2) {
      const s = ranges[r], e = s + ranges[r + 1];
      for (let j = s; j < e; j++) {
        const si = order[j];
        visIdx[at++] = si;
        mark[si] = gen;
      }
    }
    if (total > 1) visIdx.subarray(0, total).sort();
    this.out.idx = visIdx;
    this.out.count = total;
    this.out.seq = this.seq;
    return this.out;
  }

  /** Candidate station indices whose chunk box projects within `margin` CSS px of `(px, py)`,
   * sorted descending to match `stationAt()`'s topmost-first tie-breaking order. Does not clobber
   * the render query cache or `visMark`. When `affine` is given (`[ox, oy, a, b, c, e]` on a flat
   * camera), box tests run in 4 multiplies with zero `project()` calls. */
  queryPoint(
    n: NetworkBuffers,
    px: number,
    py: number,
    project: (x: number, y: number) => [number, number],
    margin: number,
    affine?: readonly [number, number, number, number, number, number] | null,
  ): { idx: Int32Array; count: number } {
    if (this.net !== n) this.syncNetwork(n);
    const count = this.count;
    if (count === 0) return { idx: this.pickIdx, count: 0 };
    const levels = this.boxes, order = this.order;
    const ox = affine ? affine[0] : 0, oy = affine ? affine[1] : 0;
    const a = affine ? affine[2] : 0, b0 = affine ? affine[3] : 0;
    const c0 = affine ? affine[4] : 0, e0 = affine ? affine[5] : 0;
    const absA = Math.abs(a), absB = Math.abs(b0), absC = Math.abs(c0), absE = Math.abs(e0);
    let at = 0;
    const ensure = (need: number) => {
      if (need <= this.pickIdx.length) return;
      let cap = Math.max(MIN_CAP, this.pickIdx.length);
      while (cap < need) cap *= 2;
      const next = new Int32Array(cap);
      next.set(this.pickIdx.subarray(0, at));
      this.pickIdx = next;
    };
    const visit = (level: number, k: number) => {
      const b = levels[level], span = CHUNK * FAN ** level, start = k * span, end = Math.min(count, start + span);
      if (start >= end) return;
      const o = k * 4, x0 = b[o], y0 = b[o + 1], x1 = b[o + 2], y1 = b[o + 3];
      if (affine) {
        const cx = 0.5 * (x0 + x1), cy = 0.5 * (y0 + y1);
        const hx = 0.5 * (x1 - x0), hy = 0.5 * (y1 - y0);
        const sx = ox + a * cx + b0 * cy, sy = oy + c0 * cx + e0 * cy;
        if (Math.abs(px - sx) > absA * hx + absB * hy + margin || Math.abs(py - sy) > absC * hx + absE * hy + margin) return;
      } else if (!(level > 0 && (x1 - x0 > 200_000 || y1 - y0 > 200_000))) {
        // Huge top-level boxes (> 200 km) can bow past their 4-corner screen AABB on globe cameras; descend directly.
        let l = 0, r = 0, t = 0, d = 0;
        for (let j = 0; j < 4; j++) {
          const [sx, sy] = project(j & 1 ? x1 : x0, j & 2 ? y1 : y0);
          if (!(sx === sx && sy === sy)) { l = r = t = d = 0; break; }
          if (sx < px - margin) l++;
          if (sx > px + margin) r++;
          if (sy < py - margin) t++;
          if (sy > py + margin) d++;
        }
        if (l === 4 || r === 4 || t === 4 || d === 4) return;
      }
      if (level === 0) {
        ensure(at + (end - start));
        const dst = this.pickIdx;
        for (let j = start; j < end; j++) dst[at++] = order[j];
      } else {
        const nextLen = levels[level - 1].length / 4;
        for (let c = k * FAN, e = Math.min(nextLen, (k + 1) * FAN); c < e; c++) visit(level - 1, c);
      }
    };
    const top = levels.length - 1;
    for (let k = 0; k < levels[top].length / 4; k++) visit(top, k);
    if (at > 1) this.pickIdx.subarray(0, at).sort((a, b) => b - a);
    return { idx: this.pickIdx, count: at };
  }
}

export class StationGather {
  readonly vao: WebGLVertexArrayObject;
  private staticBuf: WebGLBuffer;
  private selBuf: WebGLBuffer;
  private crowdBuf: WebGLBuffer;
  private cap = 0;
  private staticStaging = new Float32Array(0);
  private selStaging = new Float32Array(0);
  private crowdStaging = new Float32Array(0);

  private lastNet: NetworkBuffers | null = null;
  private lastKey = -1;
  private lastSelV = -1;
  private lastCrowdV = -1;

  count = 0;
  annexes = 0;
  hasCrowd = false;

  constructor(private gl: WebGL2RenderingContext, prog: WebGLProgram) {
    this.staticBuf = gl.createBuffer()!;
    this.selBuf = gl.createBuffer()!;
    this.crowdBuf = gl.createBuffer()!;
    const vao = (this.vao = gl.createVertexArray()!);
    gl.bindVertexArray(vao);
    const bind = (buf: WebGLBuffer, name: string, size: number, strideB: number, offsetF: number) => {
      const l = gl.getAttribLocation(prog, name);
      if (l < 0) return;
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.enableVertexAttribArray(l);
      gl.vertexAttribPointer(l, size, gl.FLOAT, false, strideB, offsetF * 4);
      gl.vertexAttribDivisor(l, 1);
    };
    bind(this.staticBuf, "a_st", 3, ST_STATIC_B, 0);
    bind(this.staticBuf, "a_axis", 2, ST_STATIC_B, 3);
    bind(this.staticBuf, "a_shape", 4, ST_STATIC_B, 5);
    bind(this.staticBuf, "a_idx", 1, ST_STATIC_B, 9);
    bind(this.selBuf, "a_sel", 1, 4, 0);
    bind(this.crowdBuf, "a_dcrowd", 2, ST_CROWD_B, 0);
    bind(this.crowdBuf, "a_crowd", 4, ST_CROWD_B, 2);
    gl.bindVertexArray(null);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
  }

  private grow(n: number) {
    const gl = this.gl;
    let cap = Math.max(MIN_CAP, this.cap);
    while (cap < n) cap *= 2;
    this.cap = cap;
    this.staticStaging = new Float32Array(cap * ST_STATIC_F);
    this.selStaging = new Float32Array(cap);
    this.crowdStaging = new Float32Array(cap * ST_CROWD_F);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.staticBuf);
    gl.bufferData(gl.ARRAY_BUFFER, cap * ST_STATIC_B, gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.selBuf);
    gl.bufferData(gl.ARRAY_BUFFER, cap * 4, gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.crowdBuf);
    gl.bufferData(gl.ARRAY_BUFFER, cap * ST_CROWD_B, gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
    this.lastKey = -1;
    this.lastSelV = -1;
    this.lastCrowdV = -1;
  }

  sync(
    n: NetworkBuffers,
    idx: ArrayLike<number>,
    count: number,
    key: number,
    selFlags: Float32Array,
    selV: number,
    crowds: Float32Array,
    dotCrowds: Float32Array,
    crowdV: number,
  ) {
    if (count === 0) {
      this.count = 0;
      this.annexes = 0;
      this.hasCrowd = false;
      return;
    }
    if (count > this.cap) this.grow(count);
    const gl = this.gl;
    const setChanged = this.lastNet !== n || this.lastKey !== key;
    if (setChanged) {
      const dst = this.staticStaging;
      const st = n.stations, ax = n.stationAxis, sh = n.stationShape;
      const axLen = ax?.length ?? 0, shLen = sh?.length ?? 0;
      let annexes = 0;
      for (let k = 0; k < count; k++) {
        const si = idx[k], o = k * ST_STATIC_F, s3 = si * 3, s2 = si * 2, s4 = si * 4;
        const fl = st[s3 + 2];
        dst[o] = st[s3];
        dst[o + 1] = st[s3 + 1];
        dst[o + 2] = fl;
        annexes |= Math.round(fl) & ST_ROOM;
        if (s2 + 1 < axLen) { dst[o + 3] = ax![s2]; dst[o + 4] = ax![s2 + 1]; }
        else { dst[o + 3] = 0; dst[o + 4] = 0; }
        if (s4 + 3 < shLen) { dst[o + 5] = sh![s4]; dst[o + 6] = sh![s4 + 1]; dst[o + 7] = sh![s4 + 2]; dst[o + 8] = sh![s4 + 3]; }
        else { dst[o + 5] = 0; dst[o + 6] = 0; dst[o + 7] = 0; dst[o + 8] = 0; }
        dst[o + 9] = si;
      }
      gl.bindBuffer(gl.ARRAY_BUFFER, this.staticBuf);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, dst, 0, count * ST_STATIC_F);
      this.lastNet = n;
      this.lastKey = key;
      this.annexes = annexes;
    }
    if (setChanged || this.lastSelV !== selV) {
      const dst = this.selStaging;
      for (let k = 0; k < count; k++) dst[k] = selFlags[idx[k]] ?? 0;
      gl.bindBuffer(gl.ARRAY_BUFFER, this.selBuf);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, dst, 0, count);
      this.lastSelV = selV;
    }
    if (setChanged || this.lastCrowdV !== crowdV) {
      const dst = this.crowdStaging;
      let hasCrowd = false;
      for (let k = 0; k < count; k++) {
        const si = idx[k], o = k * ST_CROWD_F, s2 = si * 2, s4 = si * 4;
        dst[o] = dotCrowds[s2];
        dst[o + 1] = dotCrowds[s2 + 1];
        const c0 = crowds[s4], c1 = crowds[s4 + 1];
        dst[o + 2] = c0;
        dst[o + 3] = c1;
        dst[o + 4] = crowds[s4 + 2];
        dst[o + 5] = crowds[s4 + 3];
        if (c0 > 0 || c1 > 0) hasCrowd = true;
      }
      gl.bindBuffer(gl.ARRAY_BUFFER, this.crowdBuf);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, dst, 0, count * ST_CROWD_F);
      this.lastCrowdV = crowdV;
      this.hasCrowd = hasCrowd;
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
    this.count = count;
  }

  dispose() {
    const gl = this.gl;
    gl.deleteVertexArray(this.vao);
    gl.deleteBuffer(this.staticBuf);
    gl.deleteBuffer(this.selBuf);
    gl.deleteBuffer(this.crowdBuf);
  }
}

export class PlatGather {
  readonly vao: WebGLVertexArrayObject;
  private staticBuf: WebGLBuffer;
  private selBuf: WebGLBuffer;
  private cap = 0;
  private staticStaging = new Float32Array(0);
  private selStaging = new Float32Array(0);
  private platIdx = new Int32Array(MIN_CAP);

  private lastNet: NetworkBuffers | null = null;
  private lastKey = -1;
  private lastSelV = -1;

  count = 0;

  constructor(private gl: WebGL2RenderingContext, prog: WebGLProgram) {
    this.staticBuf = gl.createBuffer()!;
    this.selBuf = gl.createBuffer()!;
    const vao = (this.vao = gl.createVertexArray()!);
    gl.bindVertexArray(vao);
    const bind = (buf: WebGLBuffer, name: string, size: number, strideB: number, offsetF: number) => {
      const l = gl.getAttribLocation(prog, name);
      if (l < 0) return;
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.enableVertexAttribArray(l);
      gl.vertexAttribPointer(l, size, gl.FLOAT, false, strideB, offsetF * 4);
      gl.vertexAttribDivisor(l, 1);
    };
    bind(this.staticBuf, "a_st", 3, PL_STATIC_B, 0);
    bind(this.staticBuf, "a_axis", 2, PL_STATIC_B, 3);
    bind(this.staticBuf, "a_shape", 4, PL_STATIC_B, 5);
    bind(this.staticBuf, "a_plat", 4, PL_STATIC_B, 9);
    bind(this.selBuf, "a_sel", 1, 4, 0);
    gl.bindVertexArray(null);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
  }

  private grow(n: number) {
    const gl = this.gl;
    let cap = Math.max(MIN_CAP, this.cap);
    while (cap < n) cap *= 2;
    this.cap = cap;
    this.staticStaging = new Float32Array(cap * PL_STATIC_F);
    this.selStaging = new Float32Array(cap);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.staticBuf);
    gl.bufferData(gl.ARRAY_BUFFER, cap * PL_STATIC_B, gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.selBuf);
    gl.bufferData(gl.ARRAY_BUFFER, cap * 4, gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
    this.lastKey = -1;
    this.lastSelV = -1;
  }

  sync(
    n: NetworkBuffers,
    stIndex: StationIndex,
    stIdx: ArrayLike<number>,
    stCount: number,
    key: number,
    selFlags: Float32Array,
    selV: number,
  ) {
    const plats = n.stationPlatforms;
    if (!plats || stCount === 0) {
      this.count = 0;
      return;
    }
    const gl = this.gl;
    const setChanged = this.lastNet !== n || this.lastKey !== key;
    if (setChanged) {
      const { off, idx } = stIndex.platCsr(n);
      let pc = 0;
      for (let k = 0; k < stCount; k++) {
        const si = stIdx[k];
        pc += off[si + 1] - off[si];
      }
      if (pc > this.platIdx.length) {
        let cap = Math.max(MIN_CAP, this.platIdx.length);
        while (cap < pc) cap *= 2;
        this.platIdx = new Int32Array(cap);
      }
      let at = 0;
      for (let k = 0; k < stCount; k++) {
        const si = stIdx[k];
        for (let j = off[si], e = off[si + 1]; j < e; j++) this.platIdx[at++] = idx[j];
      }
      if (pc > 1) this.platIdx.subarray(0, pc).sort();
      this.count = pc;
      if (pc > 0) {
        if (pc > this.cap) this.grow(pc);
        const dst = this.staticStaging;
        const st = n.stations, ax = n.stationAxis, sh = n.stationShape;
        const axLen = ax?.length ?? 0, shLen = sh?.length ?? 0;
        for (let k = 0; k < pc; k++) {
          const pk = this.platIdx[k], po = pk * 4, si = Math.round(plats[po]);
          const o = k * PL_STATIC_F, s3 = si * 3, s2 = si * 2, s4 = si * 4;
          dst[o] = st[s3];
          dst[o + 1] = st[s3 + 1];
          dst[o + 2] = st[s3 + 2];
          if (s2 + 1 < axLen) { dst[o + 3] = ax![s2]; dst[o + 4] = ax![s2 + 1]; }
          else { dst[o + 3] = 0; dst[o + 4] = 0; }
          if (s4 + 3 < shLen) { dst[o + 5] = sh![s4]; dst[o + 6] = sh![s4 + 1]; dst[o + 7] = sh![s4 + 2]; dst[o + 8] = sh![s4 + 3]; }
          else { dst[o + 5] = 0; dst[o + 6] = 0; dst[o + 7] = 0; dst[o + 8] = 0; }
          dst[o + 9] = plats[po];
          dst[o + 10] = plats[po + 1];
          dst[o + 11] = plats[po + 2];
          dst[o + 12] = plats[po + 3];
        }
        gl.bindBuffer(gl.ARRAY_BUFFER, this.staticBuf);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, dst, 0, pc * PL_STATIC_F);
      }
      this.lastNet = n;
      this.lastKey = key;
    }
    if (this.count > 0 && (setChanged || this.lastSelV !== selV)) {
      const dst = this.selStaging;
      for (let k = 0; k < this.count; k++) {
        const si = Math.round(plats[this.platIdx[k] * 4]);
        dst[k] = selFlags[si] ?? 0;
      }
      gl.bindBuffer(gl.ARRAY_BUFFER, this.selBuf);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, dst, 0, this.count);
      this.lastSelV = selV;
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
  }

  dispose() {
    const gl = this.gl;
    gl.deleteVertexArray(this.vao);
    gl.deleteBuffer(this.staticBuf);
    gl.deleteBuffer(this.selBuf);
  }
}

export class BridgeGather {
  readonly vao: WebGLVertexArrayObject;
  private staticBuf: WebGLBuffer;
  private flagBuf: WebGLBuffer;
  private cap = 0;
  private staticStaging = new Float32Array(0);
  private flagStaging = new Float32Array(0);
  private pairIdx = new Int32Array(MIN_CAP);

  private lastSrc: Float32Array | null = null;
  private lastKey = -1;
  private lastSelV = -1;

  count = 0;

  constructor(private gl: WebGL2RenderingContext, prog: WebGLProgram) {
    this.staticBuf = gl.createBuffer()!;
    this.flagBuf = gl.createBuffer()!;
    const vao = (this.vao = gl.createVertexArray()!);
    gl.bindVertexArray(vao);
    const bind = (buf: WebGLBuffer, name: string, size: number, strideB: number, offsetF: number) => {
      const l = gl.getAttribLocation(prog, name);
      if (l < 0) return;
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.enableVertexAttribArray(l);
      gl.vertexAttribPointer(l, size, gl.FLOAT, false, strideB, offsetF * 4);
      gl.vertexAttribDivisor(l, 1);
    };
    bind(this.staticBuf, "a_ends", 4, BR_STATIC_B, 0);
    bind(this.staticBuf, "a_idx", 1, BR_STATIC_B, 4);
    bind(this.flagBuf, "a_bflag", 2, BR_FLAG_B, 0);
    gl.bindVertexArray(null);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
  }

  private grow(n: number) {
    const gl = this.gl;
    let cap = Math.max(MIN_CAP, this.cap);
    while (cap < n) cap *= 2;
    this.cap = cap;
    this.staticStaging = new Float32Array(cap * BR_STATIC_F);
    this.flagStaging = new Float32Array(cap * BR_FLAG_F);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.staticBuf);
    gl.bufferData(gl.ARRAY_BUFFER, cap * BR_STATIC_B, gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.flagBuf);
    gl.bufferData(gl.ARRAY_BUFFER, cap * BR_FLAG_B, gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
    this.lastKey = -1;
    this.lastSelV = -1;
  }

  sync(
    ends: Float32Array,
    pairs: Int32Array,
    key: number,
    flags: Float32Array,
    selV: number,
    keep: (k: number, i: number, j: number) => boolean,
  ) {
    const total = pairs.length >> 1;
    if (total === 0) {
      this.count = 0;
      return;
    }
    const gl = this.gl;
    const setChanged = this.lastSrc !== ends || this.lastKey !== key;
    if (setChanged) {
      let pc = 0;
      for (let k = 0; k < total; k++) {
        if (!keep(k, pairs[k * 2], pairs[k * 2 + 1])) continue;
        if (pc >= this.pairIdx.length) {
          let cap = Math.max(MIN_CAP, this.pairIdx.length);
          while (cap <= pc) cap *= 2;
          const next = new Int32Array(cap);
          next.set(this.pairIdx);
          this.pairIdx = next;
        }
        this.pairIdx[pc++] = k;
      }
      this.count = pc;
      if (pc > 0) {
        if (pc > this.cap) this.grow(pc);
        const dst = this.staticStaging;
        for (let m = 0; m < pc; m++) {
          const k = this.pairIdx[m], o = m * BR_STATIC_F, e = k * 4;
          dst[o] = ends[e];
          dst[o + 1] = ends[e + 1];
          dst[o + 2] = ends[e + 2];
          dst[o + 3] = ends[e + 3];
          dst[o + 4] = k;
        }
        gl.bindBuffer(gl.ARRAY_BUFFER, this.staticBuf);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, dst, 0, pc * BR_STATIC_F);
      }
      this.lastSrc = ends;
      this.lastKey = key;
    }
    if (this.count > 0 && (setChanged || this.lastSelV !== selV)) {
      const dst = this.flagStaging;
      for (let m = 0; m < this.count; m++) {
        const f = this.pairIdx[m] * 2;
        dst[m * 2] = flags[f] ?? 0;
        dst[m * 2 + 1] = flags[f + 1] ?? 0;
      }
      gl.bindBuffer(gl.ARRAY_BUFFER, this.flagBuf);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, dst, 0, this.count * BR_FLAG_F);
      this.lastSelV = selV;
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
  }

  dispose() {
    const gl = this.gl;
    gl.deleteVertexArray(this.vao);
    gl.deleteBuffer(this.staticBuf);
    gl.deleteBuffer(this.flagBuf);
  }
}
