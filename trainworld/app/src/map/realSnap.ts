// Snapping the track tool to the real network (T-727d, notes/T-727.md), called from tools.ts while
// the snap switch is on. Where a click would snap: the nearest drawn real line within 12 px (the
// layer's own rendered features, so only what is seen). With the segment's start within reach of
// real track and the pointer resting near real track for 120 ms, the router worker
// (workers/realRoute.worker.ts) finds the route and fits it; its real line is drawn as the ghost,
// then the fitted track's preview replaces it with the usual tag. Nothing joining the two is a red
// ghost and t("realSnap.noTrack"); a pointer away from real track (or where there is no
// graph) is an ordinary segment, which tools.ts draws.

import { t } from "../i18n";
import type { Map as MlMap } from "maplibre-gl";
import type { ClockClient, PreviewAnswer } from "../workers/clockClient";
import type { PiInput, RouteEnd } from "../workers/protocol";
import type { FromRouter, ToRouter } from "../workers/realRoute.worker";
import type { Level } from "../game/types";
import { effect } from "@preact/signals";
import { designSpeed, display, singleTrack, trackSpacing } from "../game/ui";
import { buildMode } from "../game/buildMode";
import { dataUrl } from "../game/dataBase";
import { regionsJson } from "./regionsJson";
import type { Overlay } from "./overlay";
import { strokesFromPreview } from "./trackStrokes";
import { realReach } from "./realNetwork";
import { inRing, nearRing, ringBox } from "../game/rings";
import { toLocal, unitPerPxAt } from "./geo";
import type { SnapMode } from "../game/realFollow";
import { getWorldFrame } from "../game/cities";

/** the snap radius, px; and the pointer's rest before a route is searched, ms */
const SNAP_PX = 12;
const REST_MS = 120;
/** a pointer this far from the spot asked about is a new spot, px */
const SAME_PX = 4;
/** a search or fit taking longer shows the spinner in the tag, ms */
const SLOW_MS = 300;
/** the fit's tolerance, ground m (DECISIONS 2026-10-19) */
const TOL_M = 25;
/** graph and tiles can differ by a few metres; the router looks this much further, m */
const SLACK_M = 20;
/** the reach's vertices are kept this far apart, px (T-839) */
const REACH_STEP_PX = 1.5;
/** a point this near a covered region's outline counts as covered, degrees (T-913) */
const COVER_PAD = 0.05;

/** The route the second click places: its real ends (lng, lat) and the fitted corners between. */
export interface RealRoute { first: [number, number]; last: [number, number]; pis: PiInput[] }

/** What a click places: a route, a refusal (t("realSnap.noTrack")), or nothing to do
 * with the real network (an ordinary segment). */
export type RealClick = { kind: "route"; route: RealRoute } | { kind: "refuse" } | null;

interface Spot {
  seq: number;
  px: number;
  py: number;
  lng: number;
  lat: number;
  t0: number;
  phase: "rest" | "search" | "fit" | "preview" | "done" | "none" | "off";
  line?: Float64Array;
  route?: RealRoute;
  preview?: PreviewAnswer;
  waiters: (() => void)[];
}

export class RealSnap {
  private worker: Worker | null = null;
  private seq = 0;
  /** the segment's start, if a drawn real line was within reach of it: lng, lat, radius m */
  private from: { lng: number; lat: number; r: number } | null = null;
  private spot: Spot | null = null;
  private timer = 0;
  /** T-3018: what this snap has on the map for the segment: an earlier spot's ghost stays until the
   * new spot's is ready, so the ghost never blanks while the pointer moves */
  private shown: "route" | "line" | "red" | null = null;
  /** the ring: where a click at the pointer would snap to real track */
  ringAt: [number, number] | null = null;
  /** timings of the last route, for checks (`window.tw.tools.real.last`) */
  last: { searchMs: number; waitMs: number; states: number; fitMs: number; lengthM: number; corners: number; previewMs: number; worst: number } | null = null;

  private reachSeq = 0;
  private reachAt = 0;

  constructor(
    private map: MlMap,
    private overlay: Overlay,
    private client: ClockClient,
    /** the route request (ends, corners, track) for a real route, as tools.ts builds them */
    private request: (r: RealRoute) => { from: RouteEnd; to: RouteEnd; pis: PiInput[]; tracks: number; through?: boolean },
    /** show a preview answer as the drawing tool's own (null: none), with the request it answers */
    private show: (a: PreviewAnswer | null, req?: object) => void,
    private redraw: () => void,
    /** the elevation a route on open ground is laid at (tools.ts `freeLevel`) */
    private level: () => Level,
  ) {
    map.on("moveend", () => {
      this.sendView();
      if (this.from) this.askReach();
    });
  }

  /** The real track reachable from the segment's start, for the part of the map in view and a
   * quarter of it around (T-839). */
  private askReach() {
    const f = this.from;
    if (!f) {
      if (realReach.peek() || this.reachAt) this.post({ kind: "reach", seq: ++this.reachSeq, a: null, ra: 0, box: [0, 0, 0, 0], step: 0, mode: this.mode });
      this.reachAt = 0;
      realReach.value = null;
      return;
    }
    const b = this.map.getBounds(), pw = (b.getEast() - b.getWest()) / 4, ph = (b.getNorth() - b.getSouth()) / 4;
    this.reachAt = performance.now();
    this.post({
      kind: "reach", seq: ++this.reachSeq, a: [f.lng, f.lat], ra: f.r,
      box: [b.getWest() - pw, b.getSouth() - ph, b.getEast() + pw, b.getNorth() + ph],
      step: (REACH_STEP_PX * 360) / (512 * 2 ** this.map.getZoom()),
      mode: this.mode,
    });
  }

  private regionsSent = false;
  private regionsAsking = false;
  private regionsNullSent = false;

  private ensureRegions() {
    if (this.regionsSent || this.regionsAsking || !this.worker) return;
    this.regionsAsking = true;
    void regionsJson().then((j) => {
      this.regionsAsking = false;
      if (j?.regions) {
        this.regionsSent = true;
        this.worker?.postMessage({ kind: "regions", regions: j.regions } satisfies ToRouter);
      } else if (!this.regionsNullSent) {
        this.regionsNullSent = true;
        this.worker?.postMessage({ kind: "regions", regions: null } satisfies ToRouter);
      }
    });
  }

  private router(): Worker {
    if (!this.worker) {
      this.worker = new Worker(new URL("../workers/realRoute.worker.ts", import.meta.url), { type: "module" });
      this.worker.onmessage = (e: MessageEvent<FromRouter>) => this.answer(e.data);
      this.post({ kind: "init", graphs: dataUrl("realgraph/") });
      // freight and abandoned track are in extra graph files, fetched only while the setting is All
      effect(() => this.worker?.postMessage({ kind: "extra", on: display.value.realNetwork === "all" } satisfies ToRouter));
      this.ensureRegions();
    }
    return this.worker;
  }

  private post(m: ToRouter) {
    this.router().postMessage(m);
  }

  /** The view, so the regions in it are fetched before a click needs them. */
  sendView() {
    if (!this.on) return;
    const b = this.map.getBounds();
    this.post({ kind: "view", w: b.getWest(), s: b.getSouth(), e: b.getEast(), n: b.getNorth() });
    this.ensureRegions();
  }

  private on = false;
  /** the track type snapping: which kinds the router follows (T-3069) */
  private mode: SnapMode = "rail";
  /** The snap switch with the track tool in hand, for track type `mode` (null: off). */
  setOn(mode: SnapMode | null) {
    const on = mode !== null;
    if (on === this.on && (!on || mode === this.mode)) return;
    if (on && this.on) this.reset(); // another track type: the segment's start no longer follows the same rail
    this.on = on;
    if (mode) this.mode = mode;
    if (on) this.sendView();
    else (this.ringAt = null), this.reset();
  }

  /** Ground metres per screen px at a latitude. */
  private perPx(lat: number) {
    return Math.cos((lat * Math.PI) / 180) * unitPerPxAt(this.map.getZoom());
  }

  /** The outlines of the regions that have a graph, from the router; null until it answers (T-913). */
  private cover: { r: Float64Array; box: [number, number, number, number] }[] | "all" | null = null;
  private coverCache = new Map<number, boolean>();

  /** Whether a real-network graph covers (lng, lat): inside a covered region's outline or within
   * COVER_PAD of one (outlines are coarse at coasts and borders). Kept per 0.01 degree cell. */
  covers(lng: number, lat: number): boolean {
    const c = this.cover;
    if (c === "all") return true;
    if (!c) return false;
    const key = (Math.floor(lng * 100) + 18000) * 20000 + Math.floor(lat * 100) + 9000;
    let v = this.coverCache.get(key);
    if (v === undefined) {
      v = c.some(({ r, box }) => lng >= box[0] && lng <= box[2] && lat >= box[1] && lat <= box[3] && inRing(r, lng, lat))
        || c.some(({ r, box }) => lng >= box[0] - COVER_PAD && lng <= box[2] + COVER_PAD && lat >= box[1] - COVER_PAD && lat <= box[3] + COVER_PAD && nearRing(r, lng, lat, COVER_PAD));
      this.coverCache.set(key, v);
    }
    return v;
  }

  /** The nearest point on a drawn real line within SNAP_PX of screen point (px, py), lng and lat;
   * null too where no graph covers it, so the track tool draws an ordinary segment there (T-913). */
  ring(px: number, py: number): [number, number] | null {
    const at = this.nearestDrawn(px, py);
    return at && this.covers(at[0], at[1]) ? at : null;
  }

  private nearestDrawn(px: number, py: number): [number, number] | null {
    const layers = this.map.getStyle().layers.filter((l) => l.id.startsWith("tw-real-") || l.id.startsWith("tw-realx-")).map((l) => l.id);
    if (!layers.length) return null;
    const fs = this.map.queryRenderedFeatures([[px - SNAP_PX, py - SNAP_PX], [px + SNAP_PX, py + SNAP_PX]], { layers });
    let best = SNAP_PX * SNAP_PX, at: [number, number] | null = null;
    for (const f of fs) {
      const g = f.geometry;
      const lines = g.type === "LineString" ? [g.coordinates] : g.type === "MultiLineString" ? g.coordinates : [];
      for (const l of lines) {
        let p0 = this.map.project(l[0] as [number, number]);
        for (let i = 1; i < l.length; i++) {
          const p1 = this.map.project(l[i] as [number, number]);
          const dx = p1.x - p0.x, dy = p1.y - p0.y, l2 = dx * dx + dy * dy;
          const t = l2 ? Math.max(0, Math.min(1, ((px - p0.x) * dx + (py - p0.y) * dy) / l2)) : 0;
          const x = p0.x + t * dx, y = p0.y + t * dy, d = (x - px) ** 2 + (y - py) ** 2;
          if (d < best) {
            best = d;
            const ll = this.map.unproject([x, y]);
            at = [ll.lng, ll.lat];
          }
          p0 = p1;
        }
      }
    }
    return at;
  }

  /** The pointer moved (screen px): the ring, and the route to it searched once it rests. */
  move(px: number, py: number) {
    this.ringAt = this.on ? this.ring(px, py) : null;
    if (!this.from || this.held) return;
    const s = this.spot;
    if (s && Math.hypot(s.px - px, s.py - py) < SAME_PX) return;
    this.drop(!!this.ringAt);
    if (!this.ringAt) return;
    this.spot = { seq: ++this.seq, px, py, lng: this.ringAt[0], lat: this.ringAt[1], t0: 0, phase: "rest", waiters: [] };
    this.timer = setTimeout(() => this.ask(), REST_MS) as unknown as number;
  }

  /** The first click of a segment, at (lng, lat), or null when no real line was within reach. */
  begin(at: [number, number] | null) {
    this.drop();
    this.from = at ? { lng: at[0], lat: at[1], r: SNAP_PX * this.perPx(at[1]) + SLACK_M } : null;
    this.askReach();
  }

  /** The route between this segment's clicks is the real network's, not an ordinary segment's. */
  get active() {
    return !!this.from && !!this.spot && this.spot.phase !== "off";
  }

  /** the last search that found nothing ran out of budget (the points are too far apart for it) */
  private limited = false;

  private noTrackText() {
    return t(this.limited ? "realSnap.tooFar" : "realSnap.noTrack");
  }

  /** The route at the pointer is still being found and has taken a while (the tag's spinner). */
  get slow() {
    const s = this.spot;
    return this.active && !!s && s.phase !== "done" && s.phase !== "none" && s.t0 > 0 && performance.now() - s.t0 > SLOW_MS;
  }

  /** The tag's rows while a real route is being found or was not found (null: the usual tag, which
   * while the last route's ghost stands is that route's). */
  tag(): { text: string; bad: boolean; spin: boolean } | null {
    const s = this.spot;
    if (!this.active || !s) return null;
    if (s.phase === "none") return { text: this.noTrackText(), bad: true, spin: false };
    if (s.phase === "done" || this.shown === "route") return null;
    return { text: this.shown === "red" ? this.noTrackText() : "", bad: this.shown === "red", spin: this.slow };
  }

  /** The second click at (px, py): waits for the route if it is still being found. */
  async click(px: number, py: number): Promise<RealClick> {
    if (!this.from) return null;
    this.move(px, py);
    const s = this.spot;
    if (!s || s.phase === "off") return null;
    if (s.phase === "rest") {
      clearTimeout(this.timer);
      this.ask();
    }
    if (s.phase !== "done" && s.phase !== "none") {
      // held while the click waits: moving the pointer meanwhile does not drop it
      this.held = true;
      await new Promise<void>((r) => s.waiters.push(r));
      this.held = false;
    }
    if (this.spot !== s || (s.phase as Spot["phase"]) === "off") return null;
    // a fitted route the track model refuses goes to the edit, which says why
    if (s.phase === "none" || !s.route) return { kind: "refuse" };
    return { kind: "route", route: s.route };
  }

  private held = false;

  /** The elevation, the track or the target max speed changed: the route at the pointer fitted again. */
  again() {
    const s = this.spot;
    if (!s || !this.from || this.held) return;
    this.drop(true);
    this.spot = { ...s, seq: ++this.seq, t0: 0, phase: "rest", line: undefined, route: undefined, preview: undefined, waiters: [] };
    this.ask();
  }

  /** Road tiles landed in the track model (T-2760): only the price of the fitted route can have
   * changed, so it is priced again where it stands; the route is not searched and fitted again and
   * the tag is not blanked meanwhile (tiles keep landing for as long as a long route's last ones
   * take, and a new search each time made the tag blink the whole while). */
  roadsLanded() {
    const s = this.spot;
    if (!s || !this.from || this.held) return;
    if (s.phase === "preview") this.roadsDirty = true;
    else if (s.phase === "done" && s.route) this.reprice(s, s.route);
  }

  private roadsDirty = false;

  private reprice(s: Spot, route: RealRoute) {
    const req = this.request(route);
    this.client.preview(req, (a) => {
      if (this.spot !== s) return;
      s.preview = a;
      this.display(a, req);
    });
  }

  /** The segment is placed or dropped. */
  reset() {
    this.from = null;
    this.drop();
    this.askReach();
  }

  /** The spot dropped; with `keep` its ghost stays on the map until the next spot's replaces it. */
  private drop(keep = false) {
    clearTimeout(this.timer);
    this.roadsDirty = false;
    const s = this.spot;
    this.spot = null;
    if (s) {
      // the router stops a search or fit for it; the clock worker's preview for it is dropped
      if (s.phase === "search" || s.phase === "fit") this.post({ kind: "drop", seq: s.seq });
      else if (s.phase === "preview") this.client.dropPreview();
      // a click waiting on it gets nothing (an ordinary segment)
      s.phase = "off";
      for (const w of s.waiters.splice(0)) w();
      if (!keep) this.display(null);
    }
    if (!keep) this.shown = null;
  }

  private display(a: PreviewAnswer | null, req?: object) {
    this.shown = a ? "route" : null;
    this.show(a, req);
  }

  private ask() {
    const s = this.spot, f = this.from;
    if (!s || !f || s.phase !== "rest") return;
    s.phase = "search";
    s.t0 = performance.now();
    setTimeout(() => this.redraw(), SLOW_MS + 20);
    const fr = getWorldFrame();
    this.post({ kind: "route", seq: s.seq, a: [f.lng, f.lat], b: [s.lng, s.lat], ra: f.r, rb: SNAP_PX * this.perPx(s.lat) + SLACK_M, tracks: buildMode(true).count, level: this.level(), tol: TOL_M, design: designSpeed.peek(), spacing: trackSpacing.peek(), mode: this.mode, frame: { kind: fr.kind, lon: fr.lon, lat: fr.lat } });
  }

  private finish(s: Spot, phase: "done" | "none" | "off") {
    s.phase = phase;
    for (const w of s.waiters.splice(0)) w();
    this.redraw();
  }

  /** the lane the stand-in ghosts draw: single track close in (T-3134), tram track is double */
  private lane() {
    return singleTrack.peek() ? 0 : 255;
  }

  private answer(m: FromRouter) {
    if (m.kind === "cover") {
      this.cover = m.all ? "all" : m.rings.map((r) => ({ r, box: ringBox(r) }));
      this.coverCache.clear();
      return;
    }
    if (m.kind === "reach") {
      if (m.seq !== this.reachSeq || !this.from) return;
      realReach.value = { xy: m.xy, off: m.off, cls: m.cls };
      return;
    }
    const s = this.spot;
    if (!s || s.seq !== m.seq) return;
    this.limited = m.kind === "line" && m.why === "limit";
    if (m.kind === "line") {
      this.last = { searchMs: m.ms, waitMs: m.waitMs, states: m.states, fitMs: 0, lengthM: m.lengthM, corners: 0, previewMs: 0, worst: 0 };
      if (!m.line) {
        if (m.why === "off") {
          this.finish(s, "off");
          this.display(null);
          return;
        }
        // red, straight from the start to the pointer; the last route's figures go with its ghost
        if (this.shown === "route") this.display(null);
        this.shown = "red";
        const [ax, ay] = toLocal(this.from!.lng, this.from!.lat), [bx, by] = toLocal(s.lng, s.lat);
        this.overlay.renderer.setPreview(strokesFromPreview(new Float32Array([ax, ay, 0, bx, by, 0]), true, undefined, true, undefined, this.lane()));
        this.overlay.invalidate();
        this.finish(s, "none");
        return;
      }
      s.phase = "fit";
      s.line = m.line;
      // the real line stands in until the fit is ready, unless a fitted route already shows
      if (this.shown !== "route") {
        this.shown = "line";
        this.overlay.renderer.setPreview(strokesFromPreview(this.ghostPts(m.line), false, undefined, true, undefined, this.lane()));
        this.overlay.invalidate();
      }
      this.redraw();
      return;
    }
    if (!m.pis || !s.line) {
      if (this.shown === "route" && s.line) {
        // the last route's ghost and figures give way to the real line this spot found
        this.display(null);
        this.shown = "line";
        this.overlay.renderer.setPreview(strokesFromPreview(this.ghostPts(s.line), false, undefined, true, undefined, this.lane()));
        this.overlay.invalidate();
      }
      this.finish(s, "none");
      return;
    }
    const pis: PiInput[] = [];
    for (let k = 0; k + 3 < m.pis.length; k += 4) pis.push({ x: m.pis[k], y: m.pis[k + 1], level: m.pis[k + 3] as Level, ...(m.pis[k + 2] > 0 ? { radius: m.pis[k + 2] } : {}) });
    const L = s.line.length;
    s.route = { first: [s.line[0], s.line[1]], last: [s.line[L - 2], s.line[L - 1]], pis };
    s.phase = "preview";
    if (this.last) Object.assign(this.last, { fitMs: m.ms, corners: pis.length, worst: m.worst });
    const t = performance.now();
    const req = this.request(s.route);
    this.client.preview(req, (a) => {
      if (this.spot !== s) return;
      s.preview = a;
      if (this.last) this.last.previewMs = performance.now() - t;
      this.display(a, req);
      this.finish(s, "done");
      if (this.roadsDirty) {
        this.roadsDirty = false;
        this.reprice(s, s.route!);
      }
    }, true);
  }

  /** The real line in local units for the ghost, a vertex kept only half a pixel or more from the last. */
  private ghostPts(line: Float64Array): Float32Array {
    const step = 0.5 * unitPerPxAt(this.map.getZoom());
    const [x0, y0] = toLocal(line[0], line[1]);
    const out = [x0, y0, 0];
    let lx = x0, ly = y0;
    for (let k = 2; k < line.length; k += 2) {
      const [x, y] = toLocal(line[k], line[k + 1]);
      if (k + 2 < line.length && Math.hypot(x - lx, y - ly) < step) continue;
      out.push(x, y, 0);
      lx = x, ly = y;
    }
    return new Float32Array(out);
  }
}
