// T-1763 Stage 1: Cull overlay trains to the view with zero shader changes.
// Two-level culling: per-network line AABBs (cached while camera is still) -> active-time +
// 16-sample LineBlocks (shared with pick.ts) -> gathered into one interleaved DYNAMIC_DRAW VAO.

import { backBaseOf, profileS, trainFrameInto } from "./networkEval";
import { carsOf, type NetworkBuffers } from "./networkTypes";
import { profileLine } from "./profiles";
import { LAG_DROPPED } from "./trainGuard";
import { EARTH_C, kAtY, type Anchor } from "./geo";
import { clipToCss, mercToCss, type Camera, type LocalCamera } from "./gl";

/** Each line's samples in blocks of LINE_BLOCK stretches (T-724): every block's box, local units,
 * and the first block of each line; `mark` is the scratch of `pick.ts`'s `markNearBlocks`. */
export interface LineBlocks {
  first: Int32Array;
  box: Float32Array;
  mark: Uint8Array;
}

export const LINE_BLOCK = 16;
const blocksOf = new WeakMap<NetworkBuffers, LineBlocks>();

/** A network's line blocks, built when first asked for (T-1020). Shared by `pick.ts` and `TrainIndex`. */
export function lineBlocks(n: NetworkBuffers): LineBlocks {
  let lb = blocksOf.get(n);
  if (!lb) blocksOf.set(n, (lb = buildBlocks(n)));
  return lb;
}

function buildBlocks(n: NetworkBuffers): LineBlocks {
  const T = n.lineTable, S = n.samples, lines = (T.length / 4) | 0;
  const blocks = (count: number) => Math.max(1, Math.ceil((count - 1) / LINE_BLOCK));
  let total = 0;
  for (let l = 0; l < lines; l++) total += blocks(Math.max(1, T[l * 4 + 1]));
  const first = new Int32Array(lines + 1), box = new Float32Array(total * 4);
  let at = 0;
  for (let l = 0; l < lines; l++) {
    first[l] = at;
    const s0 = T[l * 4], count = Math.max(1, T[l * 4 + 1]);
    for (let b = 0; b === 0 || b * LINE_BLOCK < count - 1; b++) {
      let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
      for (let j = b * LINE_BLOCK; j <= Math.min(count - 1, (b + 1) * LINE_BLOCK); j++) {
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
      box[at * 4] = x0;
      box[at * 4 + 1] = y0;
      box[at * 4 + 2] = x1;
      box[at * 4 + 3] = y1;
      at++;
    }
  }
  first[lines] = at;
  return { first, box, mark: new Uint8Array(at) };
}

/** Ground metres of padding around line/block AABBs: covers 16-car half-length + siding + track offset. */
const TRAIN_PAD_M = 250;
/** Time-cull slack (s) so float64 CPU vs float32 GPU boundary rounding never drops a visible train. */
const TIME_EPS_S = 1e-3;
/** Above this many visible trips, fall back to the full `trainVao` to avoid gather cost. */
const TRAIN_GATHER_MAX = 2048;
/** On the globe, line boxes wider than this (local units, ~2000 km) pass Level 1 to Level 2 block tests. */
const GLOBE_WIDE_U = 2e6;
/** Floats per interleaved train instance in `TrainGather`: trip(2)+end(1)+load(2)+stand(4)+lag(1)+bay(4). */
const STRIDE_F = 14;
const STRIDE_B = STRIDE_F * 4;
const MIN_CAP = 256;

/** Drawn car count matching `TRAIN_VS` (boats and buses draw as 1; trams floor off +0.5). */
export function drawnCars(raw: number): number {
  return raw < 1 ? 1 : Math.max(1, Math.floor(raw));
}

/** CPU-side per-trip arrays read by `TrainGather`. */
export interface TrainCpu {
  trips: Float32Array;
  ends: Float32Array | null;
  loads: Float32Array | null;
  stands: Float32Array | null;
  lag: Float32Array | null;
  bays: Float32Array | null;
}

/** Result of `TrainIndex.query` (reused across frames). */
export interface TrainQuery {
  /** Ascending canonical trip indices in `[0 .. count - 1]`. */
  idx: Int32Array;
  /** Number of visible active trips, or `-1` when the caller should fall back to full `trainVao`. */
  count: number;
  /** Maximum drawn car count among visible active trips (`>= 1`). */
  maxCars: number;
}

export class TrainIndex {
  private net: NetworkBuffers | null = null;
  private lb: LineBlocks | null = null;
  private backBase = 0;
  private rows = 0;
  private lineCount = 0;
  /** Per line: padded AABB `(x0, y0, x1, y1)` in local units; `x0 = Infinity` when empty. */
  private lineBoxes = new Float32Array(0);
  /** Per line: local-unit padding used for both line and block AABBs. */
  private linePad = new Float32Array(0);
  /** Per block of `lb`: 1 if visible for the cached camera, 0 otherwise. */
  private blockVis = new Uint8Array(0);

  /** Per-epoch CSR mapping `line -> trip indices` in `0 .. tripCount - 1`. */
  private trips: Float32Array | null = null;
  private tripCount = -1;
  private lineOff = new Int32Array(0);
  private lineTrips = new Int32Array(0);

  /** Camera cache for `visLines` and `blockVis`. */
  private camKey = new Float64Array(44);
  private camValid = false;
  private visLines = new Int32Array(0);
  private visLineCount = 0;

  /** Reusable scratch buffers for zero-allocation queries. */
  private visTrips = new Int32Array(MIN_CAP);
  private pt: [number, number] = [0, 0];
  private frame = { geo: 0, gr: 0, d: 0 };
  private out: TrainQuery = { idx: this.visTrips, count: 0, maxCars: 1 };

  private syncNetwork(n: NetworkBuffers, a: Anchor) {
    this.net = n;
    const lb = lineBlocks(n);
    this.lb = lb;
    const backBase = backBaseOf(n.lineTable, n.meta);
    const rows = (n.lineTable.length / 4) | 0;
    const lineCount = backBase > 0 ? backBase : rows;
    this.backBase = backBase;
    this.rows = rows;
    this.lineCount = lineCount;
    const lineBoxes = new Float32Array(lineCount * 4);
    const linePad = new Float32Array(lineCount);
    const T = n.lineTable, b = lb.box, first = lb.first;
    for (let l = 0; l < lineCount; l++) {
      let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
      const addRow = (r: number) => {
        if (r >= rows || T[r * 4 + 1] < 1.5) return;
        for (let k = first[r], e = first[r + 1]; k < e; k++) {
          const o = k * 4;
          if (b[o] < x0) x0 = b[o];
          if (b[o + 1] < y0) y0 = b[o + 1];
          if (b[o + 2] > x1) x1 = b[o + 2];
          if (b[o + 3] > y1) y1 = b[o + 3];
        }
      };
      addRow(l);
      if (backBase > 0 && l + backBase < rows) addRow(l + backBase);
      if (x0 <= x1) {
        const kLine = kAtY(0.5 * (y0 + y1), a);
        const cars = drawnCars(n.lineCars?.[l] ?? 8);
        const pad = Math.max(TRAIN_PAD_M, cars * 10 + 100) * kLine;
        linePad[l] = pad;
        lineBoxes[l * 4] = x0 - pad;
        lineBoxes[l * 4 + 1] = y0 - pad;
        lineBoxes[l * 4 + 2] = x1 + pad;
        lineBoxes[l * 4 + 3] = y1 + pad;
      } else {
        lineBoxes[l * 4] = Infinity;
      }
    }
    this.lineBoxes = lineBoxes;
    this.linePad = linePad;
    this.blockVis = new Uint8Array(lb.box.length / 4);
    if (this.visLines.length < lineCount) this.visLines = new Int32Array(lineCount);
    this.camValid = false;
    this.trips = null;
    this.tripCount = -1;
  }

  private syncTrips(trips: Float32Array, tripCount: number) {
    this.trips = trips;
    this.tripCount = tripCount;
    const lc = this.lineCount;
    const off = new Int32Array(lc + 1);
    for (let i = 0; i < tripCount; i++) {
      const l = profileLine(Math.round(trips[i * 2]));
      if (l >= 0 && l < lc) off[l + 1]++;
    }
    for (let l = 1; l <= lc; l++) off[l] += off[l - 1];
    const total = off[lc];
    const lt = new Int32Array(total);
    const cur = off.slice(0, lc);
    for (let i = 0; i < tripCount; i++) {
      const l = profileLine(Math.round(trips[i * 2]));
      if (l >= 0 && l < lc) lt[cur[l]++] = i;
    }
    this.lineOff = off;
    this.lineTrips = lt;
  }

  private boxVisible(x0: number, y0: number, x1: number, y1: number, cam: Camera, a: Anchor, lc: LocalCamera, w: number, h: number, margin: number): boolean {
    if (cam.globe && (x1 - x0 > GLOBE_WIDE_U || y1 - y0 > GLOBE_WIDE_U)) return true;
    let left = 0, right = 0, top = 0, bot = 0;
    const pt = this.pt, globe = !!cam.globe, m = lc.m;
    const ax = a.merc[0], ay = a.merc[1];
    for (let j = 0; j < 4; j++) {
      const x = j & 1 ? x1 : x0, y = j & 2 ? y1 : y0;
      if (globe) mercToCss(cam, ax + x / EARTH_C, ay + y / EARTH_C, w, h, pt);
      else clipToCss(m, x, y, w, h, pt);
      const px = pt[0], py = pt[1];
      if (!(px === px && py === py)) return true;
      if (px < -margin) left++;
      if (px > w + margin) right++;
      if (py < -margin) top++;
      if (py > h + margin) bot++;
    }
    return !(left === 4 || right === 4 || top === 4 || bot === 4);
  }

  private updateCamera(cam: Camera, a: Anchor, lc: LocalCamera, w: number, h: number, margin: number, isSnap: boolean) {
    const key = this.camKey;
    let same = this.camValid && key[0] === w && key[1] === h && key[2] === margin && key[3] === (isSnap ? 1 : 0);
    if (same) {
      let k = 4;
      for (let i = 0; i < 16; i++, k++) if (key[k] !== lc.m[i]) { same = false; break; }
      if (same) for (let i = 0; i < 16; i++, k++) if (key[k] !== lc.globe[i]) { same = false; break; }
      if (same) for (let i = 0; i < 4; i++, k++) if (key[k] !== lc.plane[i]) { same = false; break; }
      if (same) for (let i = 0; i < 4; i++, k++) if (key[k] !== lc.at[i]) { same = false; break; }
    }
    if (same) return;
    key[0] = w; key[1] = h; key[2] = margin; key[3] = isSnap ? 1 : 0;
    let k = 4;
    for (let i = 0; i < 16; i++, k++) key[k] = lc.m[i];
    for (let i = 0; i < 16; i++, k++) key[k] = lc.globe[i];
    for (let i = 0; i < 4; i++, k++) key[k] = lc.plane[i];
    for (let i = 0; i < 4; i++, k++) key[k] = lc.at[i];
    this.camValid = true;

    const lb = this.lb!, boxes = this.lineBoxes, pads = this.linePad;
    const visLines = this.visLines, bBox = lb.box, first = lb.first, bVis = this.blockVis;
    const backBase = this.backBase, rows = this.rows;
    let vc = 0;
    const markRow = (r: number, pad: number) => {
      if (r >= rows) return;
      const f = first[r], e = first[r + 1];
      if (e - f <= 2) return;
      for (let bi = f; bi < e; bi++) {
        const o = bi * 4;
        bVis[bi] = this.boxVisible(bBox[o] - pad, bBox[o + 1] - pad, bBox[o + 2] + pad, bBox[o + 3] + pad, cam, a, lc, w, h, margin) ? 1 : 0;
      }
    };
    for (let l = 0; l < this.lineCount; l++) {
      const o = l * 4, x0 = boxes[o];
      if (x0 === Infinity) continue;
      if (!this.boxVisible(x0, boxes[o + 1], boxes[o + 2], boxes[o + 3], cam, a, lc, w, h, margin)) continue;
      visLines[vc++] = l;
      const pad = pads[l];
      markRow(l, pad);
      if (backBase > 0 && l + backBase < rows) markRow(l + backBase, pad);
    }
    this.visLineCount = vc;
  }

  query(
    n: NetworkBuffers,
    trips: Float32Array,
    tripCount: number,
    ends: Float32Array | null,
    lag: Float32Array | null,
    hiddenLines: ReadonlySet<number>,
    uTime: number,
    cam: Camera,
    a: Anchor,
    lc: LocalCamera,
    w: number,
    h: number,
    margin: number,
    isSnap: boolean,
  ): TrainQuery {
    if (this.net !== n) this.syncNetwork(n, a);
    if (this.trips !== trips || this.tripCount !== tripCount) this.syncTrips(trips, tripCount);
    this.updateCamera(cam, a, lc, w, h, margin, isSnap);

    const maxGather = Math.min(TRAIN_GATHER_MAX, Math.floor(tripCount * 0.75));
    const lb = this.lb!, first = lb.first, bVis = this.blockVis;
    const lineOff = this.lineOff, lineTrips = this.lineTrips;
    const meta = n.meta, T = n.lineTable, lineCars = n.lineCars;
    const frame = this.frame;
    let visCount = 0, maxCars = 1;

    for (let vi = 0; vi < this.visLineCount; vi++) {
      const l = this.visLines[vi];
      if (hiddenLines.has(l)) continue;
      const start = lineOff[l], endOff = lineOff[l + 1];
      if (start === endOff) continue;
      const rawCars = lineCars?.[l] ?? 8;
      const cars = drawnCars(rawCars);
      const blockMarginM = Math.max(1, Math.abs(carsOf(rawCars))) * 20 + 60;
      for (let p = start; p < endOff; p++) {
        const i = lineTrips[p];
        const lagI = lag ? (lag[i] ?? 0) : 0;
        if (lagI >= LAG_DROPPED) continue;
        const prof = Math.round(trips[i * 2]), dep = trips[i * 2 + 1];
        const mo = prof * 4;
        if (mo + 3 >= meta.length) continue;
        const metaCount = meta[mo + 1];
        const tau = uTime - dep - lagI;
        const endT = ends ? ends[i] : -1e9;
        if (metaCount < 0.5 || tau < -TIME_EPS_S || (tau > meta[mo + 2] + TIME_EPS_S && uTime > endT + TIME_EPS_S)) continue;

        trainFrameInto(n, prof, profileS(n, prof, Math.max(0, tau)), frame);
        const geo = frame.geo;
        const f = first[geo], nb = first[geo + 1] - f;
        if (nb > 2) {
          const count = T[geo * 4 + 1], len = T[geo * 4 + 2], step = T[geo * 4 + 3];
          if (step > 0 && count >= 2) {
            const d = frame.d;
            const loD = Math.max(0, Math.min(len, d - blockMarginM));
            const hiD = Math.max(0, Math.min(len, d + blockMarginM));
            const bLo = Math.min(nb - 1, Math.floor(Math.min(Math.floor(loD / step), count - 2) / LINE_BLOCK));
            const bHi = Math.min(nb - 1, Math.floor(Math.min(Math.floor(hiD / step), count - 2) / LINE_BLOCK));
            let hit = false;
            for (let b = bLo; b <= bHi; b++) {
              if (bVis[f + b]) { hit = true; break; }
            }
            if (!hit) continue;
          }
        }

        if (visCount >= maxGather) {
          this.out.idx = this.visTrips;
          this.out.count = -1;
          this.out.maxCars = 0;
          return this.out;
        }
        if (visCount === this.visTrips.length) {
          const more = new Int32Array(this.visTrips.length * 2);
          more.set(this.visTrips);
          this.visTrips = more;
        }
        this.visTrips[visCount++] = i;
        if (cars > maxCars) maxCars = cars;
      }
    }

    if (visCount > 1) this.visTrips.subarray(0, visCount).sort();
    this.out.idx = this.visTrips;
    this.out.count = visCount;
    this.out.maxCars = maxCars;
    return this.out;
  }
}

function packTrip(dst: Float32Array, at: number, cpu: TrainCpu, i: number) {
  const i2 = i * 2, i4 = i * 4;
  dst[at] = cpu.trips[i2];
  dst[at + 1] = cpu.trips[i2 + 1];
  dst[at + 2] = cpu.ends ? cpu.ends[i] : -1e9;
  if (cpu.loads) {
    dst[at + 3] = cpu.loads[i2];
    dst[at + 4] = cpu.loads[i2 + 1];
  } else {
    dst[at + 3] = -1;
    dst[at + 4] = -1;
  }
  if (cpu.stands) {
    dst[at + 5] = cpu.stands[i4];
    dst[at + 6] = cpu.stands[i4 + 1];
    dst[at + 7] = cpu.stands[i4 + 2];
    dst[at + 8] = cpu.stands[i4 + 3];
  } else {
    dst[at + 5] = -1;
    dst[at + 6] = -1;
    dst[at + 7] = -1;
    dst[at + 8] = -1;
  }
  dst[at + 9] = cpu.lag ? (cpu.lag[i] ?? 0) : 0;
  if (cpu.bays) {
    dst[at + 10] = cpu.bays[i4];
    dst[at + 11] = cpu.bays[i4 + 1];
    dst[at + 12] = cpu.bays[i4 + 2];
    dst[at + 13] = cpu.bays[i4 + 3];
  } else {
    dst[at + 10] = -1;
    dst[at + 11] = -1;
    dst[at + 12] = -1;
    dst[at + 13] = -1;
  }
}

export class TrainGather {
  readonly vao: WebGLVertexArrayObject;
  readonly selVao: WebGLVertexArrayObject;
  private buf: WebGLBuffer;
  private selBuf: WebGLBuffer;
  private cap = 0;
  private staging = new Float32Array(0);
  private selStaging = new Float32Array(STRIDE_F);

  constructor(private gl: WebGL2RenderingContext, prog: WebGLProgram) {
    this.buf = gl.createBuffer()!;
    this.vao = this.makeVao(prog, this.buf);
    this.selBuf = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.selBuf);
    gl.bufferData(gl.ARRAY_BUFFER, STRIDE_B, gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
    this.selVao = this.makeVao(prog, this.selBuf);
  }

  private makeVao(prog: WebGLProgram, buf: WebGLBuffer): WebGLVertexArrayObject {
    const gl = this.gl;
    const vao = gl.createVertexArray()!;
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    const bind = (name: string, size: number, offsetF: number) => {
      const l = gl.getAttribLocation(prog, name);
      if (l < 0) return;
      gl.enableVertexAttribArray(l);
      gl.vertexAttribPointer(l, size, gl.FLOAT, false, STRIDE_B, offsetF * 4);
      gl.vertexAttribDivisor(l, 1);
    };
    bind("a_trip", 2, 0);
    bind("a_end", 1, 2);
    bind("a_load", 2, 3);
    bind("a_stand", 4, 5);
    bind("a_lag", 1, 9);
    bind("a_bay", 4, 10);
    gl.bindVertexArray(null);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
    return vao;
  }

  private grow(n: number) {
    const gl = this.gl;
    let cap = Math.max(MIN_CAP, this.cap);
    while (cap < n) cap *= 2;
    this.cap = cap;
    this.staging = new Float32Array(cap * STRIDE_F);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buf);
    gl.bufferData(gl.ARRAY_BUFFER, cap * STRIDE_B, gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
  }

  fill(cpu: TrainCpu, idx: Int32Array, count: number) {
    if (count > this.cap) this.grow(count);
    const dst = this.staging;
    for (let k = 0; k < count; k++) packTrip(dst, k * STRIDE_F, cpu, idx[k]);
    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buf);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, dst, 0, count * STRIDE_F);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
  }

  fillOne(cpu: TrainCpu, tripIdx: number) {
    packTrip(this.selStaging, 0, cpu, tripIdx);
    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.selBuf);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.selStaging);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
  }

  dispose() {
    const gl = this.gl;
    gl.deleteVertexArray(this.vao);
    gl.deleteVertexArray(this.selVao);
    gl.deleteBuffer(this.buf);
    gl.deleteBuffer(this.selBuf);
  }
}
