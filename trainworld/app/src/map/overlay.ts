// The network is drawn on its own WebGL2 canvas over the map (T-015), so MapLibre stays idle while
// trains move and the camera is still: no basemap repaint per train frame (notes/T-002.md).
//
// Staying glued to the basemap: an empty custom layer hands over MapLibre's camera matrix on each
// frame MapLibre draws, and the overlay is drawn right there, in the same frame with the same
// matrix. The clock's animation loop skips its draw when MapLibre has a frame queued, avoiding
// a second draw with the previous camera during panning (T-075). With the camera still, the
// clock loop draws normally and MapLibre stays idle.
//
// Frames (SPEC 7): every frame while the clock runs and the window has focus, or (T-1640, camera still)
// only as often as something visible moves half a pixel, by the least wait of the trains and each layer
// drawn from game time (`NetworkRenderer.stillWaitMs`), at least once a second; 10 fps while visible
// but unfocused; none while hidden or paused, apart from MapLibre's own frames (camera moves,
// tiles) and one-off redraws after a state change (`invalidate`).

import type { Map as MlMap } from "maplibre-gl";
import { clock } from "../game/clock";
import { tracePhase } from "../game/freezeTrace";
import { watchGraphics } from "../game/loading";
import { lighter } from "../game/lighter";
import type { DrawOptions, NetworkRenderer } from "./renderer";
import { anchor, EARTH_C, toLocal, worldsEast } from "./geo";
import { drawnRatio } from "./graphicsInfo";
import { cameraFrom, errorsTaken, heldWorlds, mercToCss, sizeCanvasLike, takeErrors, type Camera } from "./gl";
import { hidden } from "./visibility";
import { warmLines } from "./pick";
import { checkStrokes } from "./rendererStrokes";
import { cameraMoving } from "../game/ui";

/** Frame interval while the window is visible but does not have focus. */
const UNFOCUSED_MS = 100;
/** Whether the network's canvas is multisampled: only below pixel ratio 3, the screen's own as well as the one drawn
 * at (T-955; T-3497: a 3x phone drawn at a capped 2 had it back), and not for a save on a step (T-7759) */
export const msaaHere = (drawn: number) => drawn < 3 && (devicePixelRatio || 1) < 3 && !lighter().step;
/** A redraw due sooner than this is a frame, not a timer. */
const FULL_RATE_MS = 17;
/** A view of the network drawn into another canvas (T-1289, ui/inspector/ComplexMap.tsx). */
export interface Snapshot {
  canvas: HTMLCanvasElement;
  /** its size, CSS px */
  w: number;
  h: number;
  /** its centre, Mercator 0..1, and its zoom */
  mx: number;
  my: number;
  zoom: number;
}

/** The network's canvas and its context, made before the map so that the renderer's programs are prepared on it
 * (renderer.ts `prepareRenderer`); `Overlay` puts it in the map. */
export function overlayCanvas(): WebGL2RenderingContext {
  const canvas = document.createElement("canvas");
  canvas.className = "overlay";
  // a stencil for the track drawn through the station boxes (T-236, renderer.ts). MSAA only below dpr 3: the
  // strokes' side edges rely on it, and at dpr 3 its 4x buffers cost about 80 MB on a phone (T-955). T-3497: by
  // the screen's own ratio too, so a 3x phone drawn at a capped 2 (T-2794) goes without (about 70 MB less)
  const gl = canvas.getContext("webgl2", { antialias: msaaHere(drawnRatio()), premultipliedAlpha: true, alpha: true, stencil: true });
  if (!gl) throw new Error("no WebGL2");
  // Phones drop WebGL contexts (a tab in the background, memory short, a GPU reset): taking the
  // loss lets the browser hand the canvas a new context, which the renderer rebuilds into (T-953).
  canvas.addEventListener("webglcontextlost", (e) => e.preventDefault());
  watchGraphics(canvas);
  return gl;
}

const RING = 120;
export class Ring {
  a = new Float64Array(RING);
  n = 0;
  i = 0;
  push(v: number) {
    this.a[this.i] = v;
    this.i = (this.i + 1) % RING;
    this.n = Math.min(RING, this.n + 1);
  }
  avg() {
    let s = 0;
    for (let k = 0; k < this.n; k++) s += this.a[k];
    return this.n ? s / this.n : 0;
  }
  max() {
    let m = 0;
    for (let k = 0; k < this.n; k++) m = Math.max(m, this.a[k]);
    return m;
  }
  clear() {
    this.n = this.i = 0;
  }
}

export class Overlay {
  readonly canvas: HTMLCanvasElement;
  /** The camera MapLibre last drew with (flat or globe, gl.ts). */
  cam: Camera | null = null;
  /** Its flat map's matrix, Mercator 0..1 to clip space, float64: the whole camera while `cam.globe`
   * is null (the flat map, and the globe from zoom 12). */
  camMatrix: ArrayLike<number> | null = null;
  private focused = document.hasFocus();
  private rafId = 0;
  private slowTimer = 0;
  private lastTick = 0;
  private lastFrame = 0;
  // stats for ?debug=1
  readonly drawMs = new Ring();
  readonly frameGap = new Ring();
  frames = 0;
  mapFrames = 0;
  /** matrix of the last overlay draw, for the T-015 lag probe */
  lastDrawnMatrix: ArrayLike<number> | null = null;
  /** called after each MapLibre frame (the camera may have moved), e.g. to move DOM labels */
  readonly afterMapFrame: (() => void)[] = [];
  /** The camera is moving (MapLibre's movestart to moveend): DOM placers re-place at most every
   * `MOVING_PLACE_MS` meanwhile (`placeDue`), and once more on the frame after it stops (T-1207). */
  moving = false;
  /** Runs after each draw, set while the camera follows a train (map/cameraFollow.ts); every frame is then
   * drawn, as while the camera moves. */
  afterDraw: (() => void) | null = null;
  private lastOpt: DrawOptions | null = null;
  lastDrawnTime?: number;

  /** `gl`: `overlayCanvas`'s, its programs prepared. */
  constructor(
    private map: MlMap,
    readonly gl: WebGL2RenderingContext,
    readonly renderer: NetworkRenderer,
    private options: (time: number) => DrawOptions,
  ) {
    this.canvas = gl.canvas as HTMLCanvasElement;
    map.getContainer().appendChild(this.canvas);
    renderer.init(gl);
    renderer.onDirty = () => this.invalidate();
    this.canvas.addEventListener("webglcontextrestored", () => {
      renderer.restore();
      this.invalidate();
    });
    this.size();
    map.on("resize", () => {
      this.size();
      this.invalidate();
    });
    const addCamera = () => {
      if (map.getLayer("tw-camera")) return;
      map.addLayer({
        id: "tw-camera",
        type: "custom",
        renderingMode: "2d",
        render: (_gl, args) => {
          this.cam = cameraFrom(args.defaultProjectionData);
          this.camMatrix = this.cam.merc;
          this.mapFrames++;
          this.draw();
          for (let i = 0; i < this.afterMapFrame.length; i++) tracePhase(`map-frame-hook-${i}`, this.afterMapFrame[i]);
          // the view may have changed what moves: zoomed in to the trains, say
          if (this.slowTimer && !this.rafId) this.replan();
        },
      });
    };
    if (map.isStyleLoaded()) addCamera();
    else map.on("load", addCamera);
    // MapLibre restores its style after a lost context without custom layers (T-953)
    map.on("style.load", addCamera);
    map.on("movestart", () => {
      this.moving = this.renderer.moving = cameraMoving.now = true;
    });
    // the frame after the move: every placer places in full again
    map.on("moveend", () => {
      this.moving = this.renderer.moving = cameraMoving.now = false;
      map.triggerRepaint();
    });

    window.addEventListener("blur", () => {
      this.focused = false;
      this.lastFrame = 0;
    });
    window.addEventListener("focus", () => {
      this.focused = true;
      this.lastFrame = 0;
      this.kick();
    });
    clock.onChange(() => {
      this.lastFrame = 0;
      this.kick();
      this.invalidate();
    });
  }

  private size() {
    [this.cssW, this.cssH] = sizeCanvasLike(this.canvas, this.map);
  }

  /** The canvas size in CSS px, kept from the last resize: reading clientWidth in `toScreen` forced
   * a layout per call while DOM labels were being rebuilt (T-063). DOM markers read it too (T-496). */
  cssW = 0;
  cssH = 0;

  /** T-1289: a second view drawn with each frame, the station panel's complex map; null for none. */
  private snap: Snapshot | null = null;

  /** Draw `s` along with every frame from now on (null: stop). The caller sizes nothing: the
   * target's backing store is set here, at the map's pixel ratio unless the map's canvas is smaller. */
  setSnapshot(s: Snapshot | null) {
    this.snap = s;
    if (s) this.invalidate();
    else this.renderer.snapCache?.free();
  }

  /** Draw now with the camera MapLibre last drew. */
  draw() {
    return tracePhase("map-overlay", () => this.drawFrame());
  }
  private drawFrame() {
    if (!this.cam || !this.renderer.net) return;
    const a = performance.now();
    const gl = this.gl;
    const time = clock.frameTime();
    clock.tick(time);
    const opt = this.options(time);
    if (this.lastOpt?.paint && !opt.paint) warmLines(this.renderer.net, this.map.getZoom());
    this.lastOpt = opt;
    // the snapshot first, so the main draw leaves the renderer's picking state as the map's
    if (this.snap && !gl.isContextLost()) this.drawSnapshot(this.snap, opt, time);
    this.drawMain(this.cam, opt, time);
    this.lastDrawnMatrix = this.camMatrix;
    const now = performance.now();
    this.drawMs.push(now - a);
    if (this.lastFrame && clock.ticking && now - this.lastFrame < 1000) this.frameGap.push(now - this.lastFrame);
    this.lastFrame = now;
    this.frames++;
    this.afterDraw?.();
  }

  private drawMain(cam: Camera, opt: DrawOptions, time = clock.pictureTime(this)) {
    const gl = this.gl;
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    if (!gl.isContextLost()) {
      this.renderer.draw(cam, time, this.map.getZoom(), this.map.getPixelRatio(), opt);
      this.lastDrawnTime = time;
    }
  }

  /** The snapshot drawn by the network renderer with a flat camera of its own into the bottom left of
   * this canvas, copied to its target while the frame is still unpresented, then cleared by the
   * frame's own draw: the same shaders, antialiasing and stencil as the map, no second context. */
  private drawSnapshot(s: Snapshot, opt: DrawOptions, time: number) {
    const gl = this.gl, cv = this.canvas;
    const dpr = Math.min(this.map.getPixelRatio(), cv.width / s.w, cv.height / s.h);
    const w = Math.floor(s.w * dpr), h = Math.floor(s.h * dpr);
    if (w < 2 || h < 2) return;
    // Mercator 0..1 to clip space, as MapLibre's flat camera at `zoom` (512 px tiles), north up
    const S = 512 * 2 ** s.zoom, kx = (2 * S) / s.w, ky = (2 * S) / s.h;
    const merc = [kx, 0, 0, 0, 0, -ky, 0, 0, 0, 0, 1, 0, -s.mx * kx, s.my * ky, 0, 1];
    gl.viewport(0, 0, w, h);
    gl.enable(gl.SCISSOR_TEST);
    gl.scissor(0, 0, w, h);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    try {
      this.renderer.draw({ merc, globe: null, plane: [0, 0, 0, 1], t: 0 }, time, s.zoom, dpr, opt, [w, h]);
    } finally {
      // left on, it would clip the whole map to this corner
      gl.disable(gl.SCISSOR_TEST);
    }
    const t = s.canvas;
    if (t.width !== w || t.height !== h) {
      t.width = w;
      t.height = h;
    }
    const ctx = t.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, w, h);
    ctx.drawImage(cv, 0, cv.height - h, w, h, 0, 0, w, h);
  }

  /** T-7665: one line for a feedback report on what the map was showing at its last draw, so a report of vanished lines
   * tells whether they were faded, hidden, never drawn or lost by the graphics card (notes/T-7665.md has how to
   * read it). "" while no game is drawn. No place, name or id goes in it (app/public/privacy.html). */
  report(): string {
    const r = this.renderer, o = this.lastOpt, gl = this.gl, a = r.ahead;
    if (!r.net || !o) return "";
    const bits = (mask: number) => { let n = 0; for (let m = mask; m; m &= m - 1) n++; return n; };
    const picked = o.selEdges.length ? "track" : o.selLines?.length ? "a line group" : o.selTrain ? "a train" : o.selLine >= 0 ? "one line" : o.selStation >= 0 ? "a station" : "nothing"; // i18n-ignore
    try {
      takeErrors(gl);
      const { track, lines } = r.mapStrokesFrom;
      // (a lost context reads back zeros)
      const bad = track === "whole" && !gl.isContextLost() ? checkStrokes(r, "track", r.track, r.net.track) : null;
      const buffers = !bad ? "" : bad.length ? `, buffers differ in ${bad.join(", ")}` : ", buffers right"; // i18n-ignore
      return [
        `view ${o.paint ?? (r.trafficWidths ? "traffic" : "line")}, zoom ${this.map.getZoom().toFixed(1)}, ${picked} selected${(o.dimOthers ?? 1) < 1 ? ", the rest faded" : ""}`, // i18n-ignore // view: ridersWidth
        `hidden: ${hidden.lines.size} lines, ${bits(hidden.levels)} levels, ${bits(hidden.modes)} kinds${hidden.blueprints ? ", blueprints" : ""}`, // i18n-ignore
        `ahead hides ${a.lines.size + a.hideLines.size} lines, ${a.edges.size + a.hideEdges.size} track`, // i18n-ignore
        `strokes ${r.mapStrokes} from ${track ?? "none"} (track)${buffers}, ${lines ?? "none"} (lines)${r.strokeCheck.wholeOnly ? ", second set failed" : ""}`, // i18n-ignore
        // (a lost context reads back as an empty picture)
        gl.isContextLost() ? "graphics lost" : this.pictureReport(o), // i18n-ignore
        `WebGL errors ${errorsTaken()}`, // i18n-ignore
      ].join("; ");
    } catch (e) {
      return `not read: ${String(e).slice(0, 80)}`; // i18n-ignore
    }
  }

  /** T-7650: the kept picture's painted pixels as shown and, when track or lines came from the second buffers, as drawn from
   * the network's own; then drawn as usual again before the browser shows anything. */
  private pictureReport(o: DrawOptions): string {
    const { gl, cam } = this, { mainCache: cache, mapStrokesFrom: from } = this.renderer;
    const samples = cache?.madeWith(gl.drawingBufferWidth, gl.drawingBufferHeight) ?? null;
    if (!cache || !cam || samples === null) return "no picture"; // i18n-ignore
    const shown = `picture ${samples}x, coloured pixels ${cache.coloured()}`; // i18n-ignore
    if ([from.track, from.lines].every((f) => !f || f === "whole")) return shown;
    try {
      cache.clear();
      this.drawMain(cam, { ...o, recount: true });
      return `${shown}, whole ${cache.coloured()}`; // i18n-ignore
    } finally {
      cache.clear();
      this.drawMain(cam, o);
    }
  }

  /** Something drawn changed (selection, settings, network): redraw once if no loop is running. */
  invalidate() {
    if (!this.rafId) this.rafId = requestAnimationFrame(() => this.tick());
  }

  private tick() {
    this.rafId = 0;
    // MapLibre draws the overlay itself in a frame it renders (camera layer); ours would be a
    // second draw of the same frame.
    // (MapLibre has a frame queued: its own draw covers this one)
    if (this.mapFrameQueued()) return this.scheduleNext();
    this.draw();
    this.replan();
  }

  /** ms the next draw can wait with the camera still, by the last draw's options and the view */
  private stillWait(): number {
    if (!this.lastOpt) return 0;
    return this.renderer.stillWaitMs(this.map.getZoom(), this.map.getCenter().lat, clock.rate(), this.lastOpt);
  }

  /** Plan the next frame again from what is drawn now (a pending timer was set for the last plan). */
  private replan() {
    if (this.slowTimer) {
      clearTimeout(this.slowTimer);
      this.slowTimer = 0;
    }
    this.scheduleNext();
  }

  /** MapLibre has a frame queued: anything drawn now with the camera of its last frame is redrawn
   * by `afterMapFrame` in that frame, maybe with a moved camera. */
  mapFrameQueued(): boolean {
    return !!(this.map as unknown as { _frameRequest?: unknown })._frameRequest;
  }

  private frameNow() {
    this.lastTick = performance.now();
    if (!this.rafId) this.rafId = requestAnimationFrame(() => this.tick());
  }

  /** After a frame: the next one at full rate with focus, at 10 fps without, none if stopped. */
  private scheduleNext() {
    if (!clock.ticking) return;
    if (this.renderer.net && this.renderer.tripCount === 0) {
      // Nothing moves (no trips this hour): one frame when the game minute turns, for the clock.
      if (this.slowTimer) return;
      const t = clock.now();
      const wait = (((Math.floor(t / 60) + 1) * 60 - t) / clock.rate()) * 1000;
      this.slowTimer = window.setTimeout(() => {
        this.slowTimer = 0;
        if (clock.ticking) this.frameNow();
      }, Math.max(1, wait));
      return;
    }
    // Nothing visible moves faster than this: the next draw waits (T-1640). The game minute still
    // turns on time, and the camera moving or a snapshot drawing take every frame.
    const still = !this.moving && !this.snap && !this.afterDraw && this.renderer.net ? this.stillWait() : 0;
    if (this.focused && still <= FULL_RATE_MS) return this.frameNow();
    if (this.slowTimer) return;
    if (this.focused) {
      const drawIn = Math.max(0, still - (performance.now() - this.lastFrame));
      const t = clock.now();
      const minuteIn = (((Math.floor(t / 60) + 1) * 60 - t) / clock.rate()) * 1000 + 1;
      this.slowTimer = window.setTimeout(() => {
        this.slowTimer = 0;
        clock.tick();
        if (drawIn <= minuteIn) this.frameNow();
        else this.scheduleNext();
      }, Math.max(1, Math.min(drawIn, minuteIn)));
      return;
    }
    // The frame itself lands on the next animation frame after the timer, ~8 ms later on average.
    const wait = Math.max(0, Math.max(UNFOCUSED_MS, still) - 8 - (performance.now() - this.lastTick));
    this.slowTimer = window.setTimeout(() => {
      this.slowTimer = 0;
      if (clock.ticking) this.frameNow();
    }, wait);
  }

  kick() {
    if (clock.ticking) this.frameNow();
  }

  /** local units (of the current anchor, which the drawn network shares, T-307) -> CSS px in the
   * map container, with the camera of the last frame; NaN behind the globe's horizon */
  toScreen(x: number, y: number): [number, number] {
    const out: [number, number] = [NaN, NaN];
    this.toScreenInto(x, y, out);
    return out;
  }

  /** `toScreen` into `out[at]`, `out[at + 1]`, allocating nothing (T-180: hovering a big network
   * projects every segment on each pointer move, and the two arrays per point were most of the
   * cost). */
  toScreenInto(x: number, y: number, out: { [i: number]: number }, at = 0) {
    const c = this.cam;
    if (!c) { out[at] = out[at + 1] = NaN; return; }
    const a = anchor(), o = a.merc;
    mercToCss(c, o[0] + x / EARTH_C, o[1] + y / EARTH_C, this.cssW, this.cssH, out, at, heldWorlds(c, a));
  }

  /** Mercator 0..1 -> CSS px in the map container, as `toScreenInto`. */
  mercToScreen(mx: number, my: number, out: { [i: number]: number }, at = 0, east?: number) {
    const c = this.cam;
    if (!c) { out[at] = out[at + 1] = NaN; return; }
    mercToCss(c, mx, my, this.cssW, this.cssH, out, at, east);
  }

  // The first point can be opposite the view even when the other end is visible.
  mercRunToScreen(points: ArrayLike<number>, out: { [i: number]: number }) {
    const mid = this.cam?.over ?? null;
    let start = 0, best = Infinity;
    if (mid !== null) for (let i = 0; i < points.length; i += 2) {
      const d = Math.abs(points[i] + worldsEast(mid, points[i]) - mid);
      if (d < best) best = d, start = i;
    }
    const project = (i: number, near: number | null) => {
      const x = points[i], east = worldsEast(near, x);
      this.mercToScreen(x, points[i + 1], out, i, east);
      return near === null ? null : x + east;
    };
    let near: number | null = points[start] + worldsEast(mid, points[start]);
    for (let i = start - 2; i >= 0; i -= 2) near = project(i, near);
    near = mid;
    for (let i = start; i < points.length; i += 2) near = project(i, near);
  }

  /** CSS px in the map container -> local units of the current anchor on the globe's surface, or
   * null off it (MapLibre's own unproject, checked by projecting back). */
  screenToLocal(px: number, py: number): [number, number] | null {
    const ll = this.map.unproject([px, py]);
    let [x, y] = toLocal(ll.lng, ll.lat);
    const back = [0, 0];
    // MapLibre's move event can be a frame ahead. Invert the last drawn camera at the pointer.
    for (let step = 0; ; step++) {
      this.toScreenInto(x, y, back);
      const dx = px - back[0], dy = py - back[1], miss = Math.hypot(dx, dy);
      if (miss < 0.1) return [x, y];
      if (step === 4 || !Number.isFinite(miss)) return miss < 2 ? [x, y] : null;
      this.toScreenInto(x + 1, y, back, 2);
      this.toScreenInto(x, y + 1, back, 4);
      const a = back[2] - back[0], b = back[4] - back[0], c = back[3] - back[1], d = back[5] - back[1];
      const det = a * d - b * c;
      if (!det) return null;
      x += (d * dx - b * dy) / det;
      y += (a * dy - c * dx) / det;
    }
  }

  /** The globe is drawn (MapLibre's globe, short of zoom 12 where it is flat). */
  get globe(): boolean {
    return !!this.cam?.globe;
  }
}
