// Riders changing trains, drawn (T-1124): when a train stops, those of its riders who change to a
// line at another station walk there as one grey bubble, from the middle of the platform they left to
// the middle of the one they go to, over demand's walk between the two (the boarding account's pulses,
// T-554), and join that platform's crowd as they reach it. In a complex they walk where its white is
// (the network's `stationWalkRows`), elsewhere straight. A change at the same station walks nothing and
// joins at once. One instanced pass after the stations, built once a game hour from the account's
// slice; each frame only sets the time, and the vertex shader puts each bubble where it is then or
// off the screen.

import { QUEUE_STRIDE, type BoardHour } from "../game/boarding";
import { compileOptional, PROJECT_GLSL, PROJECT_UNIFORMS, setCamera, uniforms, type LocalCamera } from "./gl";
import type { NetworkBuffers } from "./networkTypes";
import { pxPerUnitAt } from "./geo";
import type { GameTimeLayer } from "./rendererParts";
import { TEX_W } from "./rendererShaders";
import { texture } from "./rendererStrokes";

/** Floats per bubble: the place its walk's points are from (x, y), the walk's first point and count; set off, arrival
 * (s from the hour's epoch), riders, line. */
const STRIDE = 8;
/** Numbers per point of a walk, a texel: x, y; the share of the walk done there. */
const POINT = 4;
/** A bubble of this many riders is as wide as a platform box's white; the radius goes with the
 * square root of the riders, between these shares of that width's half. */
export const BUBBLE_RIDERS = 250;
const MIN_SHARE = 0.35, MAX_SHARE = 1.3;
/** Walks shorter than this (s) are not drawn. */
const MIN_WALK_S = 1;

const VS = `#version 300 es
precision highp float;
${PROJECT_GLSL}
uniform vec2 u_viewport;
uniform float u_time;
uniform float u_r;           // a box's white half width, device px
uniform highp sampler2D u_walks;
in vec4 a_walk;              // place (local units), first point, points
in vec4 a_when;              // set off, arrival, riders, (line)
out vec2 v_p;
flat out float v_r;
void main() {
  float span = a_when.y - a_when.x;
  if (!(u_time >= a_when.x && u_time < a_when.y) || span <= 0.0) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  float done = (u_time - a_when.x) / span;
  int first = int(a_walk.z + 0.5), count = int(a_walk.w + 0.5);
  vec2 at = vec2(0.0);
  vec3 was = vec3(0.0);
  for (int k = 0; k < count; k++) {
    vec3 p = texelFetch(u_walks, ivec2((first + k) % ${TEX_W}, (first + k) / ${TEX_W}), 0).xyz;
    at = k == 0 ? p.xy : mix(was.xy, p.xy, clamp((done - was.z) / max(p.z - was.z, 1e-9), 0.0, 1.0));
    if (k > 0 && done <= p.z) break;
    was = p;
  }
  v_r = u_r * clamp(sqrt(a_when.z / ${BUBBLE_RIDERS.toFixed(1)}), ${MIN_SHARE.toFixed(2)}, ${MAX_SHARE.toFixed(2)});
  vec2 corner = vec2(float(gl_VertexID & 1) * 2.0 - 1.0, gl_VertexID < 2 ? -1.0 : 1.0);
  v_p = corner * (v_r + 1.5);
  vec4 c = project(a_walk.xy + at);
  c.xy += v_p / (u_viewport * 0.5) * c.w;
  gl_Position = c;
}`;

const FS = `#version 300 es
precision highp float;
uniform vec3 u_fill;
uniform vec3 u_rim;
uniform float u_rim_px;
in vec2 v_p;
flat in float v_r;
out vec4 o;
void main() {
  float d = length(v_p);
  float a = clamp(v_r + u_rim_px - d + 0.5, 0.0, 1.0);
  if (a <= 0.0) discard;
  vec3 c = mix(u_rim, u_fill, clamp(v_r - d + 0.5, 0.0, 1.0));
  o = vec4(c * a, a);
}`;

/** What `init` compiles, which the renderer begins beforehand (renderer.ts `PROGRAMS`). */
export const PROGRAMS = [[VS, FS]] as const;

/** A walk in the hour's table: where its points are from, its first point and count, and its length, local units. */
interface Walk { x: number; y: number; first: number; n: number; length: number }

export class TransferBubbles implements GameTimeLayer {
  private gl!: WebGL2RenderingContext;
  /** the hour's fastest bubble, local units per game second */
  private fastest = 0;
  private prog: WebGLProgram | null = null;
  private u: Record<string, WebGLUniformLocation | null> = {};
  private vao: WebGLVertexArrayObject | null = null;
  private buf: WebGLBuffer | null = null;
  private walkTex: WebGLTexture | null = null;
  private count = 0;
  /** the bubbles as built, STRIDE floats each, and their walks, POINT floats each point, for the hover */
  private data = new Float32Array(0);
  private walks = new Float32Array(0);
  private src: { board: BoardHour | null; net: NetworkBuffers | null; hid: Uint8Array | null } = { board: null, net: null, hid: null };
  /** T-4153: station indices in `src.net` that participate in at least one drawn bubble, and whether `src.board` had any
   * pulse skipped because its from or to station was missing or hidden (in which case an added or unhidden station could
   * restore a bubble) */
  private usedIdx = new Set<number>();
  private hadMissing = false;
  /** ms the last build took (`?debug=1`) */
  buildMs = 0;

  init(gl: WebGL2RenderingContext) {
    this.gl = gl;
    // (a new context has nothing of the old one's)
    this.walkTex = null;
    this.src = { board: null, net: null, hid: null };
    this.count = 0;
    this.prog = compileOptional(gl, VS, FS, "transfer bubbles"); // i18n-ignore: diagnostics, not shown to players
    if (!this.prog) return;
    this.u = uniforms(gl, this.prog, [...PROJECT_UNIFORMS, "u_viewport", "u_time", "u_r", "u_fill", "u_rim", "u_rim_px", "u_walks"]);
    this.vao = gl.createVertexArray();
    this.buf = gl.createBuffer();
    gl.bindVertexArray(this.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(STRIDE), gl.DYNAMIC_DRAW);
    for (const [name, at] of [["a_walk", 0], ["a_when", 4]] as const) {
      const loc = gl.getAttribLocation(this.prog, name);
      if (loc < 0) continue;
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, 4, gl.FLOAT, false, STRIDE * 4, at * 4);
      gl.vertexAttribDivisor(loc, 1);
    }
    gl.bindVertexArray(null);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
  }

  /** The bubbles of `board`'s hour on `net`, when either changed. `station[q]` is queue q's station in the station buffer (-1 for none); `hid`, per station in it,
   * 1 for one the player hid (T-4400: no walk to or from it; a new array each time what is hidden changes). */
  sync(board: BoardHour | null, net: NetworkBuffers | null, station: Int32Array | null, hid: Uint8Array | null = null) {
    if (board === this.src.board && net === this.src.net && hid === this.src.hid) return;
    // T-4460 / T-4153: a patched network keeps the bubbles when every station that has one is unchanged in position and
    // hidden state, the walks inside complexes are the same ones (a passage added or removed moves no station), and no
    // pulse of this hour was missing or hidden before (a station placed or an unrelated one removed)
    const was = this.src.net, sp = net?.patch?.stations;
    if (board === this.src.board && net && was && sp && was.serial !== undefined && net.patch!.base === was.serial && net.stationWalkRows === was.stationWalkRows && net.stationWalkPts === was.stationWalkPts) {
      const sameHid = hid === this.src.hid || (!!hid && !!this.src.hid && hid.length === this.src.hid.length && hid.every((v, i) => v === this.src.hid![i]));
      if (sp.runs === null && !sp.changed.length && sameHid) {
        this.src = { board, net, hid };
        return;
      }
      if (!this.hadMissing) {
        if (sp.runs === null) {
          let ok = true;
          for (const c of sp.changed) if (this.usedIdx.has(c)) { ok = false; break; }
          if (ok && hid) for (const u of this.usedIdx) if (hid[u]) { ok = false; break; }
          if (ok) {
            this.src = { board, net, hid };
            return;
          }
        } else {
          const runs = sp.runs, nextUsed = new Set<number>();
          let ok = true;
          for (const u of this.usedIdx) {
            let mapped = -1;
            for (let k = 0; k < runs.length; k += 3) {
              const from = runs[k + 1], cnt = runs[k + 2];
              if (u >= from && u < from + cnt) { mapped = runs[k] + (u - from); break; }
            }
            if (mapped < 0 || hid?.[mapped]) { ok = false; break; }
            nextUsed.add(mapped);
          }
          if (ok) {
            this.usedIdx = nextUsed;
            this.src = { board, net, hid };
            return;
          }
        }
      }
    }
    this.src = { board, net, hid };
    this.usedIdx.clear();
    this.hadMissing = false;
    const t0 = performance.now();
    // T-1207: written straight into typed arrays, sized by a first pass over the pulses (a growing
    // number array and its copies took 40-47 ms at 4x CPU throttling each game hour)
    let count = 0, fastest = 0, data = new Float32Array(0);
    const walks: number[] = [];
    if (board && net && station && board.pulseFrom.length === board.pulses.length) {
      const index = new Map<number, number>();
      net.stationIds.forEach((id, i) => index.set(Number(id), i));
      const S = net.stations, sh = net.stationShape;
      const mx = (i: number) => S[i * 3] + (sh?.[i * 4] ?? 0), my = (i: number) => S[i * 3 + 1] + (sh?.[i * 4 + 1] ?? 0);
      const P = board.pulses, F = board.pulseFrom, Q = board.queues;
      /** each pulse's walk from station (index in the station buffer), -1 for none drawn */
      const fromOf = new Int32Array(P.length / 2).fill(-1);
      for (let q = 0; q < board.queueCount; q++) {
        const to = station[q];
        const base = q * QUEUE_STRIDE, first = Q[base + 10], end = first + Q[base + 11];
        if (to < 0 || hid?.[to]) {
          if (!this.hadMissing) for (let p = first; p < end; p++) if (F[p * 2 + 1] >= MIN_WALK_S && P[p * 2 + 1] >= 1) { this.hadMissing = true; break; }
          continue;
        }
        for (let p = first; p < end; p++) {
          const walk = F[p * 2 + 1];
          if (!(walk >= MIN_WALK_S) || !(P[p * 2 + 1] >= 1)) continue;
          const from = index.get(F[p * 2]);
          if (from === undefined || hid?.[from]) { this.hadMissing = true; continue; }
          if (from === to) continue;
          fromOf[p] = from;
          this.usedIdx.add(from);
          this.usedIdx.add(to);
          count++;
        }
      }
      data = new Float32Array(count * STRIDE);
      const walkOf = new Map<string, Walk>(), rowOf = new Map<string, number>(), W = net.stationWalkRows, O = net.stationWalkPts;
      if (W && O) for (let r = 0; r < W.length; r += 4) rowOf.set(`${W[r]}|${W[r + 1]}`, r);
      /** the walk from station `a` to `b` (indices), put in `walks` the first time */
      const walkFrom = (a: number, b: number): Walk => {
        const key = `${a}|${b}`, had = walkOf.get(key);
        if (had) return had;
        const ia = net.stationIds[a], ib = net.stationIds[b], there = rowOf.get(`${ia}|${ib}`), back = there === undefined ? rowOf.get(`${ib}|${ia}`) : undefined;
        const row = there ?? back, origin = back === undefined ? a : b, x = S[origin * 3], y = S[origin * 3 + 1];
        const n = row === undefined ? 2 : W![row + 3], first = walks.length / POINT, xy: number[] = [];
        if (row === undefined) xy.push(mx(a) - x, my(a) - y, mx(b) - x, my(b) - y);
        else for (let k = 0; k < n; k++) {
          const p = W![row + 2] + (back === undefined ? k : n - 1 - k);
          xy.push(O![p * 2], O![p * 2 + 1]);
        }
        const along = [0];
        for (let k = 1; k < n; k++) along.push(along[k - 1] + Math.hypot(xy[k * 2] - xy[k * 2 - 2], xy[k * 2 + 1] - xy[k * 2 - 1]));
        const length = along[n - 1];
        for (let k = 0; k < n; k++) walks.push(xy[k * 2], xy[k * 2 + 1], k === n - 1 ? 1 : length > 0 ? along[k] / length : 0, 0);
        const w = { x, y, first, n, length };
        walkOf.set(key, w);
        return w;
      };
      let i = 0;
      for (let q = 0; q < board.queueCount; q++) {
        const to = station[q];
        if (to < 0) continue;
        const base = q * QUEUE_STRIDE, first = Q[base + 10], end = first + Q[base + 11];
        for (let p = first; p < end; p++) {
          const from = fromOf[p];
          if (from < 0) continue;
          const walk = F[p * 2 + 1], o = i * STRIDE, w = walkFrom(from, to);
          data[o] = w.x;
          data[o + 1] = w.y;
          data[o + 2] = w.first;
          data[o + 3] = w.n;
          data[o + 4] = P[p * 2] - walk;
          data[o + 5] = P[p * 2];
          data[o + 6] = P[p * 2 + 1];
          data[o + 7] = Q[base + 1];
          fastest = Math.max(fastest, w.length / walk);
          i++;
        }
      }
    }
    this.data = data;
    this.walks = new Float32Array(walks);
    this.count = count;
    this.fastest = fastest;
    const gl = this.gl;
    if (gl && this.buf) {
      gl.bindBuffer(gl.ARRAY_BUFFER, this.buf);
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.DYNAMIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, null);
      if (this.walkTex) gl.deleteTexture(this.walkTex);
      this.walkTex = texture({ gl, res: [] }, this.walks, "rgba32f", TEX_W);
    }
    this.buildMs = performance.now() - t0;
  }

  /** How many bubbles the hour has. */
  get size() {
    return this.count;
  }

  /** Draw the bubbles walking at `t` (s from the hour's epoch); `r` a box's white half width and
   * `rim` the casing's width, device px. */
  draw(lc: LocalCamera, vp: readonly [number, number], t: number, r: number, fill: Float32List, rim: Float32List, rimPx: number) {
    if (!this.count || !this.prog) return;
    const gl = this.gl, u = this.u;
    gl.useProgram(this.prog);
    setCamera(gl, u, lc);
    gl.uniform2f(u.u_viewport, vp[0], vp[1]);
    gl.uniform1f(u.u_time, t);
    gl.uniform1f(u.u_r, r);
    gl.uniform3fv(u.u_fill, fill);
    gl.uniform3fv(u.u_rim, rim);
    gl.uniform1f(u.u_rim_px, rimPx);
    gl.uniform1i(u.u_walks, 0);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.walkTex);
    gl.bindVertexArray(this.vao);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, this.count);
    gl.bindVertexArray(null);
    // the hover's flat matrix: bubbles are drawn only from zoom 14, where the globe is flat (T-033)
    this.last = { m: Array.from(lc.m), t, r, w: vp[0], h: vp[1] };
  }
  private last: { m: number[]; t: number; r: number; w: number; h: number } | null = null;

  stillWaitMs(zoom: number, speed: number): number {
    return this.last ? (1000 * 0.5) / (this.fastest * speed * pxPerUnitAt(zoom)) : Infinity;
  }

  /** Not drawn this frame: nothing to hover. */
  hide() {
    this.last = null;
  }

  /** The bubble under (`x`, `y`), shares of the canvas from its top left, as last drawn: its
   * riders and the line they change to; null for none. Only on hover, never per frame. */
  at(fx: number, fy: number): { riders: number; line: number } | null {
    const L = this.last, d = this.data, w = this.walks;
    if (!L || !this.count) return null;
    const m = L.m, x = fx * L.w, y = fy * L.h;
    let best: { riders: number; line: number } | null = null, bestD = Infinity;
    for (let i = 0; i < this.count; i++) {
      const o = i * STRIDE, s0 = d[o + 4], s1 = d[o + 5];
      if (!(L.t >= s0 && L.t < s1)) continue;
      const f = (L.t - s0) / (s1 - s0);
      // the stretch it is on, as the shader finds it
      let b = (d[o + 2] + 1) * POINT;
      for (let k = 2; k < d[o + 3] && f > w[b + 2]; k++) b += POINT;
      const a = b - POINT, g = Math.min(1, (f - w[a + 2]) / Math.max(w[b + 2] - w[a + 2], 1e-9));
      const px = d[o] + w[a] + (w[b] - w[a]) * g, py = d[o + 1] + w[a + 1] + (w[b + 1] - w[a + 1]) * g;
      const cx = m[0] * px + m[4] * py + m[12], cy = m[1] * px + m[5] * py + m[13], cw = m[3] * px + m[7] * py + m[15];
      const sx = ((cx / cw + 1) / 2) * L.w, sy = ((1 - cy / cw) / 2) * L.h;
      const r = L.r * Math.max(MIN_SHARE, Math.min(MAX_SHARE, Math.sqrt(d[o + 6] / BUBBLE_RIDERS))) + 2;
      const dd = Math.hypot(sx - x, sy - y);
      if (dd <= r && dd < bestD) {
        bestD = dd;
        best = { riders: d[o + 6], line: d[o + 7] };
      }
    }
    return best;
  }
}
