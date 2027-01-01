// WebGL and canvas helpers the map's layers share: shader programs, uniform lookup, the GPU timer,
// canvas sizing, and the camera: MapLibre's flat map or globe, to clip space or CSS px (T-033).

import { painted } from "../game/busy";
import { EARTH_C, localToMercMatrix, middleOver180, mul4, worldsEast, type Anchor } from "./geo";

/** T-4073: the error a program compiled on a lost context throws (every WebGL answer is then null, so a shader would
 * read as failing to compile); the page's setup takes it as its graphics' failure (ui/LoadingScreen.tsx) */
export const GL_LOST = "the graphics context was lost"; // i18n-ignore: error code, shown through loadText

/** What `compile` throws. A real error always has a log: an empty one means the graphics card is gone and the browser
 * has not said so yet. */
const compileError = (gl: WebGL2RenderingContext, step: "shader" | "link", log: string | null) =>
  new Error(gl.isContextLost() || !log?.trim() ? GL_LOST : `${step}: ${log}`);

/** Compile and link without asking for a result: the first question waits for the browser to finish. */
function begin(gl: WebGL2RenderingContext, vs: string, fs: string, feedback?: string[]): WebGLProgram {
  const prog = gl.createProgram()!;
  // a phone may compute a fragment shader's whole numbers in 16 bits unless told otherwise (T-7670); put before the
  // second line's own text, so an error's line numbers are the source's
  const whole = fs.replace("\n", "\nprecision highp int; ");
  for (const [type, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, whole]] as const) {
    const sh = gl.createShader(type)!;
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    gl.attachShader(prog, sh);
  }
  if (feedback) gl.transformFeedbackVaryings(prog, feedback, gl.INTERLEAVED_ATTRIBS);
  gl.linkProgram(prog);
  return prog;
}

/** Programs `startPrograms` began that `compile` has not taken yet, by their source. */
const started = new WeakMap<WebGL2RenderingContext, Map<string, WebGLProgram>>();

/** Begin these programs together, so the browser can prepare several at once; `compile` with the same source then takes
 * each. A restored context is the same object: `isProgram` is false for what was begun before it was lost, which
 * `deleteProgram` would answer with an error. */
export function startPrograms(gl: WebGL2RenderingContext, pairs: readonly (readonly [vs: string, fs: string])[]) {
  for (const p of started.get(gl)?.values() ?? []) if (gl.isProgram(p)) gl.deleteProgram(p);
  started.delete(gl);
  if (!gl.isContextLost()) started.set(gl, new Map(pairs.map(([vs, fs]) => [vs + fs, begin(gl, vs, fs)])));
}

/** How often the browser is asked whether a program is ready, ms. */
const READY_ASK_MS = 30;

/** Once the browser has prepared the programs begun, or lost the context, with the page drawn and answering meanwhile.
 * Never throws: `compile` takes each program afterwards and says what is wrong with it. */
export async function programsReady(gl: WebGL2RenderingContext): Promise<void> {
  const ext = gl.getExtension("KHR_parallel_shader_compile");
  for (const p of started.get(gl)?.values() ?? []) {
    if (gl.isContextLost()) return;
    // (true on a lost context, null for a program from before one that came back)
    while (ext && gl.getProgramParameter(p, ext.COMPLETION_STATUS_KHR) === false) await new Promise((r) => setTimeout(r, READY_ASK_MS));
    // Asked of a ready one too: until then Chrome keeps no copy for another context, which would prepare its own from the start.
    gl.getProgramParameter(p, gl.LINK_STATUS);
    // Without the extension that answer waited for the program, so the page gets a frame before the next one's; a hidden
    // page has none to draw, and its timers are slow
    if (!ext && document.visibilityState !== "hidden") await painted();
  }
}

export function compile(gl: WebGL2RenderingContext, vs: string, fs: string, feedback?: string[]): WebGLProgram {
  if (gl.isContextLost()) {
    started.delete(gl);
    throw new Error(GL_LOST);
  }
  // (`startPrograms` begins none with feedback)
  const ready = feedback ? undefined : started.get(gl), prog = ready?.get(vs + fs) ?? begin(gl, vs, fs, feedback);
  ready?.delete(vs + fs);
  if (gl.getProgramParameter(prog, gl.LINK_STATUS)) return prog;
  for (const sh of gl.getAttachedShaders(prog) ?? [])
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw compileError(gl, "shader", gl.getShaderInfoLog(sh));
  throw compileError(gl, "link", gl.getProgramInfoLog(prog));
}

/** How often `takeErrors` took each code since the page opened: reading an error clears it, and a report wants them all. */
const taken = new Map<number, number>();
export const errorsTaken = () => [...taken].map(([code, n]) => (n > 1 ? `${code} x${n}` : code)).join(", ") || "none"; // i18n-ignore: sent in a report

/** Take every error WebGL holds (`getError` gives one at a time): whether there was any. A lost context can go on
 * answering with one, so the loop is bounded. */
export function takeErrors(gl: WebGL2RenderingContext): boolean {
  let any = false;
  for (let i = 0; i < 8; i++) {
    const code = gl.getError();
    if (code === gl.NO_ERROR) break;
    taken.set(code, (taken.get(code) ?? 0) + 1);
    any = true;
    if (gl.isContextLost()) break;
  }
  return any;
}

/** A decorative layer's program, or null where the browser will not compile or link it (T-3192): the
 * game carries on without that layer, logged, rather than stopping at startup. */
export function compileOptional(gl: WebGL2RenderingContext, vs: string, fs: string, layer: string): WebGLProgram | null {
  try {
    return compile(gl, vs, fs);
  } catch (e) {
    console.warn(`${layer} not drawn: ${(e as Error).message}`);
    return null;
  }
}

export function uniforms(gl: WebGL2RenderingContext, prog: WebGLProgram, names: string[]) {
  const u: Record<string, WebGLUniformLocation | null> = {};
  for (const n of names) u[n] = gl.getUniformLocation(prog, n);
  return u;
}

/** Piecewise-linear in zoom, like a MapLibre "interpolate" expression: flat before the first stop
 * and after the last. */
export function interp(z: number, stops: [number, number][]): number {
  if (z <= stops[0][0]) return stops[0][1];
  for (let i = 1; i < stops.length; i++) {
    const [z1, v1] = stops[i];
    if (z <= z1) {
      const [z0, v0] = stops[i - 1];
      return v0 + ((v1 - v0) * (z - z0)) / (z1 - z0);
    }
  }
  return stops[stops.length - 1][1];
}

/** The time one frame's draws took on the GPU, where the browser has the timer extension. `begin`
 * and `end` bracket the draws; a query still pending when the next frame begins skips that frame's. */
export class GpuTimer {
  /** the last result, ms; null until one has come, or without the extension */
  ms: number | null = null;
  private ext: any;
  private query: WebGLQuery | null = null;
  private timing = false;

  constructor(private gl: WebGL2RenderingContext) {
    this.ext = gl.getExtension("EXT_disjoint_timer_query_webgl2");
  }

  begin() {
    const gl = this.gl, q = this.query;
    if (q && gl.getQueryParameter(q, gl.QUERY_RESULT_AVAILABLE)) {
      if (!gl.getParameter(this.ext.GPU_DISJOINT_EXT)) this.ms = gl.getQueryParameter(q, gl.QUERY_RESULT) / 1e6;
      gl.deleteQuery(q);
      this.query = null;
    }
    this.timing = !!this.ext && !this.query;
    if (this.timing) {
      this.query = gl.createQuery();
      gl.beginQuery(this.ext.TIME_ELAPSED_EXT, this.query!);
    }
  }

  end() {
    if (this.timing) this.gl.endQuery(this.ext.TIME_ELAPSED_EXT);
  }
}

/** Size a canvas laid over the map's: its backing store at the map's pixel ratio, its CSS size the
 * map canvas's. Returns the CSS size. */
export function sizeCanvasLike(canvas: HTMLCanvasElement, map: { getPixelRatio(): number; getCanvas(): HTMLCanvasElement }): [number, number] {
  // MapLibre's own buffer and CSS size, which can be a fraction of a px off w (T-1418)
  const dpr = map.getPixelRatio(), c = map.getCanvas(), w = c.clientWidth, h = c.clientHeight;
  canvas.width = c.width || Math.round(w * dpr);
  canvas.height = c.height || Math.round(h * dpr);
  canvas.style.width = c.style.width || w + "px";
  canvas.style.height = c.style.height || h + "px";
  return [w, h];
}

/** T-3497: an overlay canvas that is blank most of the time (the station circles, the demand discs, a trip's
 * routes, the gap flash, the faces) holds no backing store while blank: `on` false makes it 0 by 0, true sizes it
 * like the map's if it is not already. A change of size clears it. Blank, it is also hidden (T-956): Safari can
 * go on showing a WebGL canvas's last frame after it shrinks to 0 by 0, stretched over the map and left there. */
export function fitSparse(canvas: HTMLCanvasElement, map: { getPixelRatio(): number; getCanvas(): HTMLCanvasElement }, on: boolean) {
  if (!on) {
    if (canvas.width || canvas.height) canvas.width = canvas.height = 0;
    if (!canvas.style.visibility) canvas.style.visibility = "hidden";
    return;
  }
  if (canvas.style.visibility) canvas.style.visibility = "";
  const dpr = map.getPixelRatio(), c = map.getCanvas();
  if (canvas.width !== (c.width || Math.round(c.clientWidth * dpr)) || canvas.height !== (c.height || Math.round(c.clientHeight * dpr))) sizeCanvasLike(canvas, map);
}

/** A point through a camera matrix `m` (column-major, as MapLibre's) to CSS px in a `w` by `h` view,
 * y down, into `out[at]` and `out[at + 1]`. The point is in the space `m` maps from (local units
 * for a matrix made with `localToMercMatrix`, Mercator 0..1 for the camera's). */
export function clipToCss(m: ArrayLike<number>, x: number, y: number, w: number, h: number, out: { [i: number]: number }, at = 0) {
  const cx = m[0] * x + m[4] * y + m[12], cy = m[1] * x + m[5] * y + m[13], cw = m[3] * x + m[7] * y + m[15];
  out[at] = ((cx / cw + 1) / 2) * w;
  out[at + 1] = ((1 - cy / cw) / 2) * h;
}

/** The camera MapLibre last drew with (T-033), from a custom layer's `defaultProjectionData`. On the
 * flat map, and on the globe from zoom 12 where MapLibre has blended it into the flat map, `t` is 0
 * and `merc` is the whole camera. */
export interface Camera {
  /** Mercator 0..1 to clip space, float64: the flat map's camera, which the globe blends to */
  merc: ArrayLike<number>;
  /** the unit sphere to clip space while the globe is drawn (`t` > 0), else null */
  globe: ArrayLike<number> | null;
  /** the plane through the horizon, on the unit sphere: points with dot(p, xyz) + w < 0 are behind it */
  plane: ArrayLike<number>;
  /** 0 the flat map, 1 the globe; between from zoom 11 to 12 (MapLibre's "globe" projection) */
  t: number;
  /** the view's middle, mercator x */
  mid?: number;
  /** that of a flat view over 180 (`middleOver180`) */
  over?: number | null;
}

const NO_PLANE = [0, 0, 0, 1];

/** The camera out of a custom layer's render arguments. */
export function cameraFrom(d: { mainMatrix: ArrayLike<number>; fallbackMatrix?: ArrayLike<number>; clippingPlane?: ArrayLike<number>; projectionTransition?: number }): Camera {
  const t = d.projectionTransition ?? 0;
  const cam: Camera = t > 0 && d.fallbackMatrix
    ? { merc: Array.from(d.fallbackMatrix), globe: Array.from(d.mainMatrix), plane: Array.from(d.clippingPlane ?? NO_PLANE), t }
    : { merc: Array.from(d.mainMatrix), globe: null, plane: NO_PLANE, t: 0 };
  const mid = viewCentreMerc(cam);
  if (mid) cam.mid = mid[0];
  if (mid && t < FULL_GLOBE) {
    // the map is never tilted, so clip x and y of 1 are the same ground distance all over the view
    const m = cam.merc, half = ((Math.abs(m[4]) + Math.abs(m[5])) * Math.abs(m[15])) / Math.abs(m[0] * m[5] - m[4] * m[1]);
    cam.over = middleOver180(mid[0] - half, mid[0] + half);
  }
  return cam;
}
/** How many worlds east a camera shows what anchor `a` holds: with a round one, nearest the view's middle. */
export const heldWorlds = (cam: Camera, a: Anchor): number => (a.round ? worldsEast(cam.mid ?? null, a.merc[0]) : 0);

/** Mercator 0..1 through a camera to CSS px, as `clipToCss` (the same arithmetic on the flat map) and
 * the shaders' `project` (PROJECT_GLSL) on the globe, `k` worlds east. False, with NaN written, for a point
 * behind the globe's horizon. */
export function mercToCss(cam: Camera, mx: number, my: number, w: number, h: number, out: { [i: number]: number }, at = 0, k = worldsEast(cam.over ?? null, mx)): boolean {
  const m = cam.merc, g = cam.globe, fx = mx + k;
  let cx = m[0] * fx + m[4] * my + m[12], cy = m[1] * fx + m[5] * my + m[13], cw = m[3] * fx + m[7] * my + m[15];
  if (g) {
    const lon = mx * 2 * Math.PI + Math.PI, e = Math.exp(Math.PI - my * 2 * Math.PI), d = e * e + 1;
    const cl = (2 * e) / d, sx = Math.sin(lon) * cl, sy = (e * e - 1) / d, sz = Math.cos(lon) * cl;
    const p = cam.plane, t = cam.t;
    // MapLibre's globe hides the far side by depth from 20% globe up; the blend is closer in than any horizon
    if (t > GLOBE_Z_FROM && sx * p[0] + sy * p[1] + sz * p[2] + p[3] < 0) {
      out[at] = out[at + 1] = NaN;
      return false;
    }
    const gx = g[0] * sx + g[4] * sy + g[8] * sz + g[12], gy = g[1] * sx + g[5] * sy + g[9] * sz + g[13], gw = g[3] * sx + g[7] * sy + g[11] * sz + g[15];
    cx += (gx - cx) * t;
    cy += (gy - cy) * t;
    cw += (gw - cw) * t;
  }
  out[at] = ((cx / cw + 1) / 2) * w;
  out[at + 1] = ((1 - cy / cw) / 2) * h;
  return true;
}
const GLOBE_Z_FROM = 0.2;

/** Mercator 0..1 of the flat map's point at the canvas's middle, which the globe shares; null for a
 * camera that sees no ground there. */
export function viewCentreMerc(cam: Camera): [number, number] | null {
  // clip x = clip y = 0 on the ground plane
  const m = cam.merc, det = m[0] * m[5] - m[4] * m[1];
  if (!(Math.abs(det) > 0)) return null;
  return [(m[4] * m[13] - m[12] * m[5]) / det, (m[1] * m[12] - m[0] * m[13]) / det];
}

/** A place (lng, lat) is on the globe's far side, out of sight: what `mercToCss` returns NaN for. */
export function behindHorizon(cam: Camera | null | undefined, lng: number, lat: number): boolean {
  if (!cam?.globe || cam.t <= GLOBE_Z_FROM) return false;
  const lo = (lng * Math.PI) / 180, la = (lat * Math.PI) / 180, p = cam.plane;
  return Math.sin(lo) * Math.cos(la) * p[0] + Math.sin(la) * p[1] + Math.cos(lo) * Math.cos(la) * p[2] + p[3] < 0;
}

/** A camera for positions in local units of one anchor, as the shaders take it. */
export interface LocalCamera {
  /** local units to clip space on the flat map (u_matrix) */
  m: Float32Array;
  globe: Float32Array;
  plane: Float32Array;
  /** the anchor's mercator x, y, mercator per local unit, `t` (u_globe_at) */
  at: Float32Array;
}

/** `cam` for positions in local units of anchor `a`. */
export function localCamera(cam: Camera, a: Anchor): LocalCamera {
  const local = localToMercMatrix(a);
  local[12] += heldWorlds(cam, a);
  return {
    m: mul4(cam.merc, local),
    globe: new Float32Array(cam.globe ?? IDENTITY),
    plane: new Float32Array(cam.plane),
    at: new Float32Array([a.merc[0], a.merc[1], 1 / EARTH_C, cam.globe ? cam.t : 0]),
  };
}
const IDENTITY = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];

const FULL_GLOBE = 0.999;

interface ViewPlane {
  x: number;
  y: number;
  sx: number;
  sy: number;
  sz: number;
  offset: number;
  norm: number;
}

export interface ViewPlanes {
  at: Float32Array;
  edges: ViewPlane[];
}

/** Each clip edge is a half-space in local x,y and unit sphere x,y,z together.
 * Keeping w in the inequality also handles boxes crossing the camera plane. */
export function viewPlanes(lc: LocalCamera, w: number, h: number, margin: number): ViewPlanes {
  const { at, m, globe, plane } = lc;
  const edges: ViewPlane[] = [];
  if (w <= 0 || h <= 0) return { at, edges };
  const t = at[3] >= FULL_GLOBE ? 1 : at[3];
  function add(x: number, y: number, sx: number, sy: number, sz: number, offset: number) {
    edges.push({ x, y, sx, sy, sz, offset, norm: Math.hypot(sx, sy, sz) });
  }
  for (let axis = 0; axis < 2; axis++) {
    const span = 1 + 2 * margin / (axis ? h : w);
    for (const sign of [-1, 1]) {
      const flat = (i: number) => (1 - t) * (span * m[i + 3] + sign * m[i + axis]);
      const sphere = (i: number) => t * (span * globe[i + 3] + sign * globe[i + axis]);
      add(flat(0), flat(4), sphere(0), sphere(4), sphere(8), flat(12) + sphere(12));
    }
  }
  // During the blend the shader scales depth and mixes w, so the horizon alone cannot reject a box.
  if (t === 1) add(0, 0, plane[0], plane[1], plane[2], plane[3]);
  return { at, edges };
}

/** The uniforms PROJECT_GLSL reads, for `uniforms()`. */
export const PROJECT_UNIFORMS = ["u_matrix", "u_globe", "u_globe_plane", "u_globe_at"];

export function setCamera(gl: WebGL2RenderingContext, u: Record<string, WebGLUniformLocation | null>, c: LocalCamera) {
  gl.uniformMatrix4fv(u.u_matrix, false, c.m);
  gl.uniformMatrix4fv(u.u_globe, false, c.globe);
  gl.uniform4fv(u.u_globe_plane, c.plane);
  gl.uniform4fv(u.u_globe_at, c.at);
}

/** `project(p)`: local units to clip space through a LocalCamera, the flat map's `u_matrix * p`
 * exactly while the globe is off, else MapLibre's globe (its _projection_globe.vertex.glsl:
 * Mercator onto the unit sphere, the horizon's clipping depth, the blend to flat close in). */
export const PROJECT_GLSL = `
uniform mat4 u_matrix;
uniform mat4 u_globe;
uniform vec4 u_globe_plane;
uniform vec4 u_globe_at;
vec4 project(vec2 p) {
  vec4 f = u_matrix * vec4(p, 0.0, 1.0);
  float t = u_globe_at.w;
  if (t <= 0.0) return f;
  vec2 m = u_globe_at.xy + p * u_globe_at.z;
  float lon = m.x * 6.28318531 + 3.14159265;
  float e = exp(3.14159265 - m.y * 6.28318531), d = e * e + 1.0, cl = 2.0 * e / d;
  vec3 s = vec3(sin(lon) * cl, (e * e - 1.0) / d, cos(lon) * cl);
  // the poles, past Mercator's square (the realm shade's caps)
  if (m.y < -1.0) s = vec3(0.0, 1.0, 0.0);
  if (m.y > 2.0) s = vec3(0.0, -1.0, 0.0);
  vec4 g = u_globe * vec4(s, 1.0);
  g.z = (1.0 - (dot(s, u_globe_plane.xyz) + u_globe_plane.w)) * g.w;
  if (t >= ${FULL_GLOBE}) return g;
  vec4 r = g;
  r.z = mix(0.0, g.z, clamp((t - ${GLOBE_Z_FROM}) / ${(1 - GLOBE_Z_FROM).toFixed(1)}, 0.0, 1.0));
  r.xyw = mix(f.xyw, g.xyw, t);
  return r;
}`;

export type FloatAttr = readonly [name: string, size: number];

/** Dynamic VAO of one or more packed instanced `gl.FLOAT` buffers (`divisor = 1`) with power-of-two staging growth. */
export class InstanceGather {
  readonly vao: WebGLVertexArrayObject;
  private bufs: WebGLBuffer[] = [];
  private strides: number[] = [];
  private stagings: Float32Array[] = [];
  private cap = 0;

  constructor(private gl: WebGL2RenderingContext, prog: WebGLProgram, specs: readonly (readonly FloatAttr[])[], private minCap = 64) {
    const vao = (this.vao = gl.createVertexArray()!);
    gl.bindVertexArray(vao);
    for (const attrs of specs) {
      const buf = gl.createBuffer()!;
      let stride = 0;
      for (const [, size] of attrs) stride += size;
      this.bufs.push(buf);
      this.strides.push(stride);
      this.stagings.push(new Float32Array(0));
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      let offF = 0;
      for (const [name, size] of attrs) {
        const l = gl.getAttribLocation(prog, name);
        const at = offF;
        offF += size;
        if (l < 0) continue;
        gl.enableVertexAttribArray(l);
        gl.vertexAttribPointer(l, size, gl.FLOAT, false, stride * 4, at * 4);
        gl.vertexAttribDivisor(l, 1);
      }
    }
    gl.bindVertexArray(null);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
  }

  /** Grow buffers and staging arrays to hold at least `n` instances; true iff reallocated. */
  ensure(n: number): boolean {
    if (n <= this.cap) return false;
    let cap = Math.max(this.minCap, this.cap);
    while (cap < n) cap *= 2;
    this.cap = cap;
    const gl = this.gl;
    for (let i = 0; i < this.bufs.length; i++) {
      const f = this.strides[i];
      this.stagings[i] = new Float32Array(cap * f);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.bufs[i]);
      gl.bufferData(gl.ARRAY_BUFFER, cap * f * 4, gl.DYNAMIC_DRAW);
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
    return true;
  }

  staging(i: number): Float32Array { return this.stagings[i]; }

  upload(i: number, count: number) {
    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.bufs[i]);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.stagings[i], 0, count * this.strides[i]);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
  }
}

/** Zero-allocation equality cache for a `LocalCamera` plus up to five scalar query parameters. */
export class CameraKey {
  private buf = new Float64Array(45);
  private valid = false;

  reset() { this.valid = false; }

  same(lc: LocalCamera, a: number, b: number, c: number, d: number, e = 0): boolean {
    const key = this.buf;
    let eq = this.valid && key[0] === a && key[1] === b && key[2] === c && key[3] === d && key[4] === e;
    if (eq) {
      let k = 5;
      for (let i = 0; i < 16; i++, k++) if (key[k] !== lc.m[i]) { eq = false; break; }
      if (eq) for (let i = 0; i < 16; i++, k++) if (key[k] !== lc.globe[i]) { eq = false; break; }
      if (eq) for (let i = 0; i < 4; i++, k++) if (key[k] !== lc.plane[i]) { eq = false; break; }
      if (eq) for (let i = 0; i < 4; i++, k++) if (key[k] !== lc.at[i]) { eq = false; break; }
    }
    if (eq) return true;
    key[0] = a; key[1] = b; key[2] = c; key[3] = d; key[4] = e;
    let k = 5;
    for (let i = 0; i < 16; i++, k++) key[k] = lc.m[i];
    for (let i = 0; i < 16; i++, k++) key[k] = lc.globe[i];
    for (let i = 0; i < 4; i++, k++) key[k] = lc.plane[i];
    for (let i = 0; i < 4; i++, k++) key[k] = lc.at[i];
    this.valid = true;
    return false;
  }
}
