// T-5907: the map's two shades, outside the focused zone (T-139) and outside the realms shown (T-1006), as one
// MapLibre custom layer. Each is a cover over the whole world, left out where its clear shapes are: the shapes
// mark the stencil, then the cover shades each unmarked pixel once. Nothing computes "the world minus the
// zones": triangles cut from a world-sized shape have dark lines and bands wherever one goes wrong (T-1025,
// T-1617), and a bad triangle of a clear shape can only be wrong inside that shape.
import { effect } from "@preact/signals";
import type { CustomLayerInterface, Map as MlMap } from "maplibre-gl";
import { mapBlank } from "../game/loading";
import { rgbf } from "../game/palette";
import { shadeColours } from "../game/shades";
import { mapShade } from "../game/ui";
import type { ShadeMeshIn, ShadeMeshOut } from "../workers/shadeMesh.worker";
import { firstSymbolId } from "./basemap";
import { cameraFrom, compile, PROJECT_GLSL, PROJECT_UNIFORMS, uniforms } from "./gl";
import { GLOBE_EDGE, mercator, shadeMesh, type Poly, type ShadeMesh } from "./shadeMesh";
import { travelOpen } from "./travelState";

/** A shape that can be left clear: `key` names it for good, `polys` is asked for when it has to be made. */
export interface ClearShape { key: string; polys: () => Poly[] }

/** `a_xy` is from the shape's corner; `u_corner` is that corner from the view's centre */
const VERTEX = `#version 300 es
in vec2 a_xy;
${PROJECT_GLSL}
uniform vec2 u_corner;
uniform vec2 u_scale;
void main() { gl_Position = project(a_xy * u_scale + u_corner); }`;
const FRAGMENT = `#version 300 es
precision mediump float;
uniform vec4 u_color;
out vec4 fragColor;
void main() { fragColor = u_color; }`;

type Drawn = ShadeMesh & { vao?: WebGLVertexArrayObject; buffers?: WebGLBuffer[] };
type Frame = { clearStencil(): void };

/** The stencil bit each shade's clear shapes mark. */
const BIT = { focus: 1, realms: 2 } as const;
type Which = keyof typeof BIT;

class ShadeLayer implements CustomLayerInterface {
  readonly id = "tw-shade";
  readonly type = "custom";
  readonly renderingMode = "2d";
  private map: MlMap | null = null;
  private gl: WebGL2RenderingContext | null = null;
  private program: WebGLProgram | null = null;
  private loc: Record<string, WebGLUniformLocation | null> = {};
  private matrix = new Float32Array(16);
  private globeMatrix = new Float32Array(16);
  /** the shapes each shade was last told to leave clear: only these are kept, any other is made again when asked for */
  private meshes: Record<Which, Map<string, Promise<Drawn>>> = { focus: new Map(), realms: new Map() };
  /** what each shade leaves clear in this frame; null: that shade is not drawn */
  private clear: Record<Which, Drawn[] | null> = { focus: [], realms: null };
  private asked: Record<Which, number> = { focus: 0, realms: 0 };
  private focusLoading = false;
  private square: Drawn = { x: 0, y: 0, w: 1, h: 1, xy: Float32Array.of(0, 0, 1, 0, 1, 1, 0, 1), index: Uint32Array.of(0, 1, 2, 0, 2, 3) };
  private sphere: Drawn = worldGrid();
  private poles: Drawn = poleCaps();
  private warned = false;

  private worker: Worker | null | undefined;
  private building = new Map<string, { polys: Poly[]; done: (m: ShadeMesh) => void }>();

  /** The shapes a shade leaves clear from now on, in one step once all have their triangles; null: the
   * shade is not drawn. */
  setClear(which: Which, shapes: ClearShape[] | null) {
    const mine = ++this.asked[which];
    const had = this.meshes[which];
    this.meshes[which] = new Map(shapes?.map(({ key, polys }) => [key, had.get(key) ?? this.build(key, polys())]));
    if (!shapes) return this.apply(which, null);
    void Promise.all(this.meshes[which].values()).then((ms) => { if (mine === this.asked[which]) this.apply(which, ms); });
  }

  /** The focused zone's figures have not arrived: it is shaded like the rest (T-343). */
  setFocusLoading(loading: boolean) {
    if (loading === this.focusLoading) return;
    this.focusLoading = loading;
    this.map?.triggerRepaint();
  }

  private apply(which: Which, next: Drawn[] | null) {
    const now = this.clear[which];
    if (now?.length === next?.length && (next ?? []).every((m, i) => m === now![i])) return;
    const kept = new Set(next);
    for (const m of now ?? []) if (!kept.has(m)) this.free(m);
    this.clear[which] = next;
    this.map?.triggerRepaint();
  }

  /** In a worker that ends once it has nothing left to do; here if it cannot run. */
  private build(key: string, polys: Poly[]): Promise<ShadeMesh> {
    return new Promise((done) => {
      if (this.worker === undefined) this.worker = this.startWorker();
      if (!this.worker) return done(shadeMesh(polys));
      this.building.set(key, { polys, done });
      this.worker.postMessage({ key, polys } satisfies ShadeMeshIn);
    });
  }

  private startWorker(): Worker | null {
    const failed = (why: unknown) => {
      console.warn("Shade worker unavailable", why);
      this.worker?.terminate();
      this.worker = null;
      for (const { polys, done } of this.building.values()) done(shadeMesh(polys));
      this.building.clear();
    };
    try {
      const w = new Worker(new URL("../workers/shadeMesh.worker.ts", import.meta.url), { type: "module" });
      w.onmessage = ({ data: { key, mesh } }: MessageEvent<ShadeMeshOut>) => {
        this.building.get(key)?.done(mesh);
        this.building.delete(key);
        if (this.building.size) return;
        w.terminate();
        this.worker = undefined;
      };
      w.onerror = (e) => failed(e.message);
      return w;
    } catch (error) {
      failed(error);
      return null;
    }
  }

  onAdd(map: MlMap, gl: WebGL2RenderingContext) {
    this.map = map;
    this.gl = gl;
    this.program = compile(gl, VERTEX, FRAGMENT);
    this.loc = uniforms(gl, this.program, [...PROJECT_UNIFORMS, "u_corner", "u_scale", "u_color"]);
    // after lost graphics MapLibre adds the layer again without taking it off: the old buffers went with them
    for (const m of this.drawn()) m.vao = m.buffers = undefined;
  }

  onRemove(_map: MlMap, gl: WebGL2RenderingContext) {
    gl.deleteProgram(this.program);
    for (const m of this.drawn()) this.free(m);
    this.map = this.gl = this.program = null;
  }

  private drawn = () => [...(this.clear.focus ?? []), ...(this.clear.realms ?? []), this.square, this.sphere, this.poles];

  private free(m: Drawn) {
    if (m.vao) this.gl?.deleteVertexArray(m.vao);
    for (const b of m.buffers ?? []) this.gl?.deleteBuffer(b);
    m.vao = m.buffers = undefined;
  }

  private upload(gl: WebGL2RenderingContext, m: Drawn) {
    m.vao = gl.createVertexArray()!;
    m.buffers = [gl.createBuffer()!, gl.createBuffer()!];
    gl.bindVertexArray(m.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, m.buffers[0]);
    gl.bufferData(gl.ARRAY_BUFFER, m.xy, gl.STATIC_DRAW);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, m.buffers[1]);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, m.index, gl.STATIC_DRAW);
    const at = gl.getAttribLocation(this.program!, "a_xy");
    gl.enableVertexAttribArray(at);
    gl.vertexAttribPointer(at, 2, gl.FLOAT, false, 0, 0);
  }

  render(gl: WebGL2RenderingContext, args: { defaultProjectionData: Parameters<typeof cameraFrom>[0] }) {
    // the isochrone map colors every city alike, opened or not
    if (mapBlank.peek() || travelOpen.peek() || !this.program || !this.map) return;
    // MapLibre remembers whose tile masks the stencil holds, so only its own clear makes it draw them again
    const frame = (this.map as unknown as { painter?: { frameRenderContext?: Frame } }).painter?.frameRenderContext;
    if (!frame) {
      if (!this.warned) console.warn("Shade not drawn: MapLibre's frameRenderContext is missing");
      this.warned = true;
      return;
    }
    const cam = cameraFrom(args.defaultProjectionData), u = this.loc, m = cam.merc;
    const c = this.map.getCenter(), [cx, cy] = mercator(c.lng, c.lat);
    gl.useProgram(this.program);
    // the camera's matrix with the centre moved to the origin, in doubles, then sent as floats
    this.matrix.set(m);
    for (let r = 0; r < 4; r++) this.matrix[12 + r] = m[r] * cx + m[4 + r] * cy + m[12 + r];
    gl.uniformMatrix4fv(u.u_matrix, false, this.matrix);
    if (cam.globe) this.globeMatrix.set(cam.globe);
    gl.uniformMatrix4fv(u.u_globe, false, this.globeMatrix);
    gl.uniform4fv(u.u_globe_plane, cam.plane as Float32List);
    // project() takes positions relative to the centre in Mercator units here
    gl.uniform4f(u.u_globe_at, cx, cy, 1, cam.globe ? cam.t : 0);

    const b = this.map.getBounds(), [x0, y0] = mercator(b.getWest(), b.getNorth()), [x1, y1] = mercator(b.getEast(), b.getSouth());
    const draw = (mesh: Drawn, x = mesh.x, y = mesh.y, sx = 1, sy = 1) => {
      if (mesh.vao) gl.bindVertexArray(mesh.vao); else this.upload(gl, mesh);
      gl.uniform2f(u.u_corner, x - cx, y - cy);
      gl.uniform2f(u.u_scale, sx, sy);
      gl.drawElements(gl.TRIANGLES, mesh.index.length, gl.UNSIGNED_INT, 0);
    };
    /** in every world copy in view; the globe has one */
    const mark = (mesh: Drawn) => {
      if (cam.globe) return draw(mesh);
      if (mesh.y > y1 || mesh.y + mesh.h < y0) return;
      for (let w = Math.ceil(x0 - mesh.x - mesh.w); mesh.x + w <= x1; w++) draw(mesh, mesh.x + w);
    };
    const cover = () => {
      if (cam.globe) {
        draw(this.sphere);
        // the caps only on the whole globe: blending to flat, MapLibre's own poles fade out
        if (cam.t >= 0.999) draw(this.poles);
      } else {
        // the view and a little around it, never the whole world: at street zooms that is too large to draw exactly
        const px = (x1 - x0) / 8, top = Math.max(0, y0 - (y1 - y0) / 8), bottom = Math.min(1, y1 + (y1 - y0) / 8);
        draw(this.square, x0 - px, top, x1 - x0 + 2 * px, bottom - top);
      }
    };

    frame.clearStencil();
    gl.enable(gl.STENCIL_TEST);
    gl.stencilOp(gl.KEEP, gl.KEEP, gl.REPLACE);
    const colours = shadeColours();
    for (const [which, css, opacity] of [["focus", colours.outside, colours.outsideOpacity], ["realms", colours.inactive, colours.inactiveOpacity]] as const) {
      const clear = this.clear[which], bit = BIT[which];
      if (!clear) continue;
      gl.stencilMask(bit);
      if (which !== "focus" || !this.focusLoading) {
        gl.colorMask(false, false, false, false);
        gl.stencilFunc(gl.ALWAYS, bit, bit);
        for (const mesh of clear) mark(mesh);
        gl.colorMask(true, true, true, true);
      }
      // a pixel the cover shades is marked too, so it is shaded once
      gl.stencilFunc(gl.NOTEQUAL, bit, bit);
      const [r, g, bl] = rgbf(css);
      gl.uniform4f(u.u_color, r * opacity, g * opacity, bl * opacity, opacity);
      cover();
    }
    gl.disable(gl.STENCIL_TEST);
    gl.stencilMask(0xff);
    gl.bindVertexArray(null);
    frame.clearStencil();
  }
}
export type { ShadeLayer };

/** Mercator's square as a grid for the globe, one column past its start so no line opens where it closes. */
function worldGrid(): Drawn {
  const n = 1 / GLOBE_EDGE, xy: number[] = [], index: number[] = [];
  for (let j = 0; j <= n; j++) for (let i = 0; i <= n + 1; i++) {
    xy.push(i * GLOBE_EDGE, j * GLOBE_EDGE);
    const a = j * (n + 2) + i, b = a + n + 2;
    if (i <= n && j < n) index.push(a, a + 1, b, a + 1, b + 1, b);
  }
  return { x: 0, y: 0, w: 1, h: 1, xy: Float32Array.from(xy), index: Uint32Array.from(index) };
}

/** Triangles from the edges of Mercator's square to the poles, which `project` takes y < -1 and
 * y > 2 for. */
function poleCaps(): Drawn {
  const xy: number[] = [], index: number[] = [];
  for (let i = 0; i < 1 / GLOBE_EDGE; i++) {
    const x0 = i * GLOBE_EDGE, x1 = x0 + GLOBE_EDGE, xm = x0 + GLOBE_EDGE / 2;
    xy.push(x0, 0, x1, 0, xm, -4, x0, 1, x1, 1, xm, 5);
    for (let k = 0; k < 6; k++) index.push(6 * i + k);
  }
  return { x: 0, y: 0, w: 1, h: 1, xy: Float32Array.from(xy), index: Uint32Array.from(index) };
}

/** The shade, over the basemap and under its labels, the zones' outlines and the network. main.ts starts it
 * before the other map layers, and they say what it leaves clear. */
export function startShade(map: MlMap): ShadeLayer {
  const layer = new ShadeLayer();
  const add = () => { if (!map.getLayer(layer.id)) map.addLayer(layer, firstSymbolId(map)); };
  map.on("style.load", add);
  if (map.isStyleLoaded()) add();
  effect(() => {
    void mapShade.value;
    void mapBlank.value;
    void travelOpen.value;
    map.triggerRepaint();
  });
  return layer;
}
