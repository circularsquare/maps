// The blueprint tool (T-333): a drag draws a box on the map, and the blueprint track with both ends
// inside it and the blueprint stations inside it are picked (game/blueprintPick.ts, T-2019);
// dragging the pick moves the nodes that were inside the box (T-1898). Shift adds to what is picked.
// A click picks the piece under the pointer, a click on nothing clears. Shift+click adds the track on
// the shortest way there from the pick, or takes a picked piece out; a double click picks the run
// junction to junction (T-1680). The bar's One track, flipped by Ctrl, takes one track in each (T-5542).
//
// Why a tool: a plain drag on the map is the map's pan and shift+drag is MapLibre's zoom box, so a
// box needs a mode of its own. While the tool is on the left button draws the box; the right or
// middle button drags the map instead (the wheel and the arrow keys work as always). A finger pans
// as always; a tap adds or takes out a piece, a hold then drag adds a box (T-1260).
// Construct and the quote leave out switched-off pieces; they are drawn grey (renderer.ts).

import { t } from "../i18n";
import type { Map as MlMap } from "maplibre-gl";
import { bpHover } from "../game/blueprintStretches";
import { rebuildQuote } from "../game/rebuild";
import { addPath, bpPicked, clickPick, dragNodes, growPick, oneAsked, onlyOneKind, pathTo, pickedTracks, removePicked, traceTrack, trackPathTo, runOf, togglePicked, unionPicked, withoutPicked, type BpPicked } from "../game/blueprintPick";
import type { Stretch } from "../game/rebuild";
import type { PickPart } from "../game/pickParts";
import type { PickShape } from "./rendererParts";
import { trimPolyline } from "./toolParts";
import { SWITCH_PICK_KEY } from "../game/keys";
import { designSpeed, highSpeed, selectMode, tool } from "../game/ui";
import { lngLatToPack } from "../game/coords";
import { describeIssues } from "../game/issues";
import { touchInput } from "./touch";
import { edit, say, stationsByNum, world } from "../game/world";
import { dragAhead } from "../game/pieceAhead";
import type { ClockClient } from "../workers/clockClient";
import { effect } from "@preact/signals";
import { toLocal } from "./geo";
import { isNodeInMovePlan, nodeHandleLocal, plannedNodeLocal, plannedNodePack } from "./movePlan";
import { drawnEach, midOf, previewStrokes, railOffsetsM, slotLines, strokesFromEdges } from "./trackStrokes";
import { edgeOf } from "../game/worldDiff";
import { endDrag, setGrabbing } from "./nodeDrag";
import type { Overlay } from "./overlay";
import { SLOP_PX, topSeg, trackAt } from "./pick";
import { STATIONS_ZOOM } from "./stationGeometry";
import { packToLngLat } from "../game/coords";
import type { PreviewAnswer } from "../workers/clockClient";
import { MARKS_ZOOM, NODE_HIT_PX } from "./dragHandles";
import { marksLayer, onScreen, placeAt } from "./screenPlace";
import { edgeOff, hidden, nodeOff, onBlueprintsHidden, stationOff } from "./visibility";
import { clickTracks, narrowsAt, onePick, pickAt, traceAt, trackUnder, type TrackPick } from "./trackPick";
import { curveLabels, CurveLabelPool, rampLabels, slowestFirst } from "./trackTagRows";

/** A click, not a drag: the pointer moved less than this (px). */
const CLICK_PX = 4;

/** T-4330: the Select tool picks demand bubbles, so the left button and a finger are the bubbles' (map/commuterView.ts). */
const pickingBubbles = () => tool.peek() === "blueprint" && selectMode.peek() === "demand";

/** The part of an edge's polyline (x, y, z triples, a to b) from `s0` to `s1` of its `len` (m from its end a). */
function spanOf(pts: Float32Array, s0: number, s1: number, len: number): Float32Array {
  if (pts.length < 6 || !(len > 0) || (s0 <= 0 && s1 >= len)) return pts;
  return trimPolyline(pts, Math.max(0, s0 / len), Math.max(0, 1 - s1 / len));
}

/** T-5748: the stretches of a piece between and beyond its picked `parts` (metres along it), none of no length */
function gapsOf(parts: readonly PickPart[]): [number, number][] {
  const out: [number, number][] = [];
  let at = 0;
  for (const x of [...parts].sort((a, b) => a.s0 - b.s0)) {
    if (x.s0 > at) out.push([at, x.s0]);
    at = Math.max(at, x.s1);
  }
  if (parts.length && at < parts[0].len) out.push([at, parts[0].len]);
  return out;
}

/** T-5748: the stroke shader measures every point of a piece picked in part against these lines (`PickShape`), so
 * each is kept to at most this many points, its ends kept */
const SHAPE_POINTS = 64;
function sparse(l: Float32Array): Float32Array {
  const n = l.length / 3;
  if (n <= SHAPE_POINTS) return l;
  const out = new Float32Array(SHAPE_POINTS * 3);
  for (let k = 0; k < SHAPE_POINTS; k++) {
    const i = Math.round((k * (n - 1)) / (SHAPE_POINTS - 1)) * 3;
    out.set(l.subarray(i, i + 3), k * 3);
  }
  return out;
}

/** T-4608: the drawn line of quote id `id`: a stretch of a piece where parts were cut out (`cuts`), else the piece. */
function quotedLine(edgePts: Map<number, Float32Array>, cuts: Map<number, Stretch> | undefined, id: number): Float32Array | undefined {
  const c = cuts?.get(id), a = edgePts.get(c ? c.edge : id);
  return a && c ? spanOf(a, c.s0, c.s1, c.len) : a;
}
/** T-1260: a finger held this long without moving more than HOLD_SLOP_PX draws a box (ms) */
const HOLD_MS = 450;
const HOLD_SLOP_PX = 8;
/** at most this many squares on the pick's nodes, as map/endMarkers.ts */
const MAX_SQUARES = 400;

type Rect = [number, number, number, number];

export class BlueprintBox {
  private box: HTMLDivElement;
  private drag: { x0: number; y0: number; x: number; y: number; add: boolean; base: BpPicked; pan: boolean; moved: boolean } | null = null;
  private frame = 0;
  /** T-475: a press on a picked node or picked track moves every movable node of the pick; `px, py`
   * the pointer, `preview` the last answer (T-1869: its curve speeds and why not are shown) */
  private move: { x0: number; y0: number; nodes: number[]; at: { x: number; y: number }; dx: number; dy: number; moved: boolean; ok: boolean; issues: string[]; px?: number; py?: number; preview?: PreviewAnswer } | null = null;
  /** T-1869: a square on every movable node of the pick, following a drag; the curves' speeds and
   * why it cannot be moved while dragging */
  private marks: HTMLDivElement;
  private squares: HTMLDivElement[] = [];
  /** T-3897: the pick's node under the pointer, which lights up (the one a press would drag) */
  private hot: number | null = null;
  private labels: CurveLabelPool;
  private tag: HTMLDivElement;

  constructor(private map: MlMap, private overlay: Overlay, private client: ClockClient) {
    this.box = document.createElement("div");
    this.box.className = "bp-box";
    this.box.style.display = "none";
    map.getContainer().appendChild(this.box);
    this.marks = marksLayer(map);
    this.labels = new CurveLabelPool(this.marks);
    this.tag = document.createElement("div");
    this.tag.className = "tool-tag bad";
    this.tag.style.display = "none";
    this.marks.appendChild(this.tag);
    overlay.afterMapFrame.push(() => this.place());
    const host = map.getCanvasContainer();
    host.addEventListener("pointerdown", (e) => this.onDown(e as PointerEvent));
    host.addEventListener("dblclick", (e) => this.onDblClick(e));
    host.addEventListener("contextmenu", (e) => { if (tool.peek() === "blueprint") e.preventDefault(); });
    addEventListener("pointermove", (e) => this.onMove(e));
    // a finger's box or pick drag over, the map pans again (T-1260)
    addEventListener("pointerup", (e) => void this.onUp(e).finally(() => {
      if (e.pointerType === "touch" && touchInput.peek() && !this.drag && !this.move) this.map.dragPan.enable();
    }));
    // the left button is the box's while the tool is on; the map's own drag would pan under it. A
    // finger pans as everywhere, and draws a box after a hold (T-1260)
    // (the Fare zones tool's loop too, T-3740: map/fareZoneTool.ts)
    effect(() => {
      if ((tool.value === "blueprint" || tool.value === "fares") && !touchInput.value) map.dragPan.disable();
      else map.dragPan.enable();
      if (tool.value !== "blueprint") this.cancel();
    });
    host.addEventListener("pointercancel", (e) => this.endTouch(e));
    onBlueprintsHidden(() => this.place());
    // the highlight follows the pick and the world (a new network has new buffers)
    effect(() => {
      bpPicked.value;
      bpHover.value;
      rebuildQuote.value;
      world.value;
      tool.value;
      this.refreshHighlight();
      this.place();
    });
  }

  /** The pick's squares, moved with a drag, and while dragging each curve's speed and why not. */
  place() {
    const w = world.peek();
    const nodes = w && tool.peek() === "blueprint" && this.map.getZoom() >= MARKS_ZOOM ? this.movable() : [];
    const m = this.move?.moved ? this.move : null;
    const cw = this.overlay.cssW, ch = this.overlay.cssH;
    const pickedEdges = w ? bpPicked.peek().edges.map((id) => edgeOf(w, id)).filter((e): e is NonNullable<typeof e> => !!e) : [];
    const net = this.overlay.renderer.net;
    let k = 0;
    for (const id of nodes) {
      const n = w!.nodes.get(id);
      if (!n) continue;
      const [bx, by] = plannedNodeLocal(w!.movePlan, id, n);
      const [hx, hy] = nodeHandleLocal(w!, net, id, n, pickedEdges);
      const base = m ? plannedNodePack(w!.movePlan, id, n) : null;
      const [lx, ly] = base ? toLocal(...packToLngLat(base.x + m!.dx, base.y + m!.dy)) : [bx, by];
      const [x, y] = this.overlay.toScreen(lx + (hx - bx), ly + (hy - by));
      if (!onScreen(x, y, cw, ch, 8)) continue;
      if (k >= MAX_SQUARES) break;
      const sq = this.square(k++);
      sq.classList.toggle("hot", id === this.hot && !m);
      placeAt(sq, x, y);
    }
    for (let i = k; i < this.squares.length; i++) this.squares[i].style.display = "none";
    const pv = m?.preview;
    this.labels.place(pv ? slowestFirst(rampLabels(pv.ramps), curveLabels(pv.verts)) : [],(x, y) => this.overlay.toScreen(x, y), cw, ch);
    if (m && pv && !pv.ok && m.px !== undefined) {
      this.tag.textContent = describeIssues(pv.issues) || t("blueprintBox.cannotMove");
      this.tag.style.display = "";
      placeAt(this.tag, m.px, m.py!, 14, -30);
    } else this.tag.style.display = "none";
  }

  private square(i: number): HTMLDivElement {
    let e = this.squares[i];
    if (!e) {
      e = this.squares[i] = document.createElement("div");
      e.className = "pi-mark";
      this.marks.appendChild(e);
    }
    e.style.display = "";
    return e;
  }

  private movableOf: { pick: BpPicked | null; version: number; visV: number; nodes: number[] } = { pick: null, version: -1, visV: -1, nodes: [] };
  /** The pick's nodes that can move: blueprint or built track/stations (excluding trackless bus/port/BRT;
   * built items enter MovePlan, T-4864). */
  private movable(): number[] {
    const w = world.peek(), p = bpPicked.peek();
    if (!w || (!p.edges.length && !p.stations.length)) return [];
    const was = this.movableOf;
    if (was.pick === p && was.version === w.version && was.visV === hidden.v) return was.nodes;
    const ids = dragNodes(p);
    const stByNum = stationsByNum(w);
    const nodes: number[] = [];
    for (const id of ids) {
      const n = w.nodes.get(id);
      if (!n || n.bus || n.port || n.brtStation) continue;
      const st = stByNum.get(id);
      if (st ? stationOff(st.id, st.built) : nodeOff(id, n.builtPorts)) continue;
      nodes.push(id);
    }
    this.movableOf = { pick: p, version: w.version, visV: hidden.v, nodes };
    return nodes;
  }

  /** The pick's movable nodes, when a press at (x, y) px is on one of them or on picked track; else null. */
  private grabAt(x: number, y: number): number[] | null {
    const w = world.peek(), nodes = this.movable();
    if (!w || !nodes.length) return null;
    const pickedEdges = bpPicked.peek().edges.map((id) => edgeOf(w, id)).filter((e): e is NonNullable<typeof e> => !!e);
    const net = this.overlay.renderer.net;
    for (const id of nodes) {
      const n = w.nodes.get(id)!;
      const [sx, sy] = this.overlay.toScreen(...nodeHandleLocal(w, net, id, n, pickedEdges));
      if ((sx - x) ** 2 + (sy - y) ** 2 < NODE_HIT_PX * NODE_HIT_PX) return nodes;
    }
    const under = this.under(x, y).edges[0];
    if (under !== undefined && bpPicked.peek().edges.includes(under)) return nodes;
    const mp = !hidden.blueprints ? this.overlay.renderer.movePlanSrc : null;
    if (mp) {
      const [ti] = topSeg(this.overlay, mp.seg, mp.count, x, y, SLOP_PX * SLOP_PX + 1);
      if (ti >= 0 && bpPicked.peek().edges.includes(mp.edge[ti])) return nodes;
    }
    return null;
  }

  /** The pick's movable node within `NODE_HIT_PX` of (x, y) px, the nearest. */
  private nodeAt(x: number, y: number): number | null {
    const w = world.peek();
    if (!w || this.map.getZoom() < MARKS_ZOOM) return null;
    let best = NODE_HIT_PX * NODE_HIT_PX, hit: number | null = null;
    const pickedEdges = bpPicked.peek().edges.map((id) => edgeOf(w, id)).filter((e): e is NonNullable<typeof e> => !!e);
    const net = this.overlay.renderer.net;
    for (const id of this.movable()) {
      const n = w.nodes.get(id);
      if (!n) continue;
      const [sx, sy] = this.overlay.toScreen(...nodeHandleLocal(w, net, id, n, pickedEdges));
      const d = (sx - x) ** 2 + (sy - y) ** 2;
      if (d < best) [best, hit] = [d, id];
    }
    return hit;
  }

  /** Esc while dragging the pick: it goes back, nothing changes. */
  private cancelMove(): boolean {
    if (!this.move) return false;
    this.move = null;
    this.client.dropPreview();
    this.endMove();
    return true;
  }

  private endMove() {
    endDrag(this.overlay);
    this.place();
  }

  /** Esc while dragging a box: the box goes away and the pick goes back. */
  cancel(): boolean {
    if (this.cancelMove()) return true;
    const d = this.drag;
    if (!d) return false;
    this.drag = null;
    this.box.style.display = "none";
    if (!d.pan) bpPicked.value = d.base;
    return true;
  }

  /** The picked track as an ink band under the track (renderer `setHighlight`); call after the
   * network buffers were replaced. */
  refreshHighlight() {
    const n = this.overlay.renderer.net;
    // T-2269: the Build tab's breakdown row under the pointer first
    const p = bpPicked.peek(), picked = p.edges.length > 0, hover = bpHover.peek().length > 0;
    // T-3956: one track picked (T-3957: or a traced track): that track alone, on its own track of each piece; T-4847: a
    // piece of more than two tracks, each of its tracks
    const tracks = picked ? pickedTracks(p) : null;
    const side = new Map(tracks?.map((o) => [o.edge, o.slot]));
    // T-4608: a piece picked between stations, that part alone (T-5748: or parts, shift-click adding more)
    const parts = new Map<number, PickPart[]>();
    if (picked) for (const x of p.parts ?? []) parts.set(x.edge, [...(parts.get(x.edge) ?? []), x]);
    const wv = world.peek();
    // each picked piece's tracks as drawn, `slot` alone where one track is picked, cut to its parts
    const pickedLines = (e: number, whole = false) => {
      const a = n?.edgePts.get(e), s = whole ? undefined : side.get(e), row = wv && edgeOf(wv, e);
      if (!a) return null;
      const d = n?.edgeDraw?.get(e);
      const each = row && (s !== undefined || row.tracks === 1 || drawnEach(row, d)) ? slotLines(a, row) : null;
      const all = each ?? [d ? midOf(d) : a], spans = whole ? [] : parts.get(e) ?? [];
      // (T-6116: `offs`, per line of `on`, its metres off the piece's centre line where the piece is drawn track by track,
      // so its highlight moves with the track far out; the pick shapes stay at the tracks' true places, as the shader
      // measures them)
      const on: Float32Array[] = [], off: Float32Array[] = [], offs: (Float64Array | undefined)[] = [];
      const moves = !!each && each.length > 1;
      all.forEach((l, k) => {
        if (s !== undefined && each && k !== s) return void off.push(l);
        if (!spans.length) return void (on.push(l), offs.push(moves ? railOffsetsM(l, a) : undefined));
        for (const x of spans) {
          const p = spanOf(l, x.s0, x.s1, x.len);
          on.push(p);
          offs.push(moves ? railOffsetsM(p, spanOf(a, x.s0, x.s1, x.len)) : undefined);
        }
        for (const [s0, s1] of gapsOf(spans)) off.push(spanOf(l, s0, s1, spans[0].len));
      });
      return { on, off, offs, ones: !!each };
    };
    // T-5735, T-5748: plain selecting draws the picked track selected (main.ts `selEdges`), everything else muted as for
    // a selected line; a piece picked in part is selected only where picked (renderer `setPickShapes`), so the map shows
    // exactly what is picked, with no mark of its own
    const plain = tool.peek() === "select";
    const shapes = new Map<number, PickShape>();
    if (plain) for (const e of new Set([...side.keys(), ...parts.keys()])) {
      const l = pickedLines(e);
      if (l?.off.length) shapes.set(e, { on: l.on.map(sparse), off: l.off.map(sparse) });
    }
    this.overlay.renderer.setPickShapes(shapes.size ? shapes : null);
    const edges = hover ? bpHover.peek() : picked && !plain ? p.edges : [];
    const quote = picked ? rebuildQuote.peek() : null;
    if (!n || !edges.length) {
      this.overlay.renderer.setHighlight(null);
    } else {
      // (the lines of single tracks first, drawn single width: `strokesFromEdges`)
      const ones: Float32Array[] = [], pts: Float32Array[] = [], offs: (Float64Array | undefined)[] = [];
      for (const e of edges) {
        const l = pickedLines(e, hover);
        if (l?.ones) (ones.push(...l.on), offs.push(...l.offs));
        else if (l) pts.push(...l.on);
      }
      // T-3241: the track beyond the pick that the stations' ramps take, as far as it changes (T-4608: on a stretch of a
      // piece cut out, from the cut's joint or the piece's own end)
      const q = quote, w = world.peek();
      if (q && w && !hover) for (const b of q.beyond) {
        const c = q.cuts.get(b.edge), e = c ? undefined : w.edges.find((x) => x.id === b.edge);
        const a = n.edgePts.get(c ? c.edge : b.edge);
        if (a && c) pts.push(c.a === b.from ? spanOf(a, c.s0, Math.min(c.s1, c.s0 + b.m), c.len) : spanOf(a, Math.max(c.s0, c.s1 - b.m), c.s1, c.len));
        else if (a && e && e.lengthM > 0) pts.push(e.a === b.from ? spanOf(a, 0, b.m, e.lengthM) : spanOf(a, e.lengthM - b.m, e.lengthM, e.lengthM));
      }
      this.overlay.renderer.setHighlight(strokesFromEdges([...ones, ...pts], ones.length, offs));
    }
    // T-3059: the pieces a rebuild would refuse for their own sake, in red over the pick (T-3088)
    const refused = quote?.red ?? [];
    const rp: Float32Array[] = [];
    if (n && !bpHover.peek().length) for (const e of refused) {
      const a = quotedLine(n.edgePts, quote?.cuts, e);
      if (a) rp.push(a);
    }
    this.overlay.renderer.setRefused(rp.length ? strokesFromEdges(rp) : null);
    this.overlay.invalidate();
  }

  private point(e: PointerEvent): [number, number] {
    const r = this.map.getCanvasContainer().getBoundingClientRect();
    return [e.clientX - r.left, e.clientY - r.top];
  }

  /** T-1260, a finger: the press waiting to become a box (held still HOLD_MS) or a tap, and the fingers down */
  private hold: { x0: number; y0: number; timer: number } | null = null;
  private fingers = new Set<number>();

  /** A finger on the map with the tool on: a tap adds or takes out the piece under it, a hold then
   * drag adds what a box holds, a press on the pick drags it, anything else pans or zooms. */
  private touchDown(e: PointerEvent) {
    this.fingers.add(e.pointerId);
    if (this.fingers.size > 1) return void this.dropHold(); // a pinch
    if (this.drag || this.move) return;
    const [x, y] = this.point(e);
    const grab = this.grabAt(x, y);
    if (grab) {
      this.map.dragPan.disable();
      const ll = this.map.unproject([x, y]);
      this.move = { x0: x, y0: y, nodes: grab, at: lngLatToPack(ll.lng, ll.lat), dx: 0, dy: 0, moved: false, ok: true, issues: [] };
      return;
    }
    this.hold = { x0: x, y0: y, timer: setTimeout(() => {
      const h = this.hold;
      if (!h) return;
      this.hold = null;
      this.map.dragPan.disable();
      this.drag = { x0: h.x0, y0: h.y0, x: h.x0, y: h.y0, add: true, base: bpPicked.peek(), pan: false, moved: false };
    }, HOLD_MS) as unknown as number };
  }

  private dropHold() {
    if (this.hold) clearTimeout(this.hold.timer);
    this.hold = null;
  }

  /** A finger lifted or lost: a tap if it was still waiting, and the map pans again. */
  private endTouch(e: PointerEvent): boolean {
    if (e.pointerType !== "touch") return false;
    this.fingers.delete(e.pointerId);
    const h = this.hold;
    if (h && e.type === "pointerup") {
      this.dropHold();
      const [x, y] = this.point(e);
      const hit = this.scoped(this.under(x, y, true), this.overlay.screenToLocal(x, y), oneAsked(false));
      if (hit.edges.length || hit.stations.length) this.toggle(hit);
      return true;
    }
    this.dropHold();
    if (e.type === "pointercancel") this.cancel();
    return false;
  }

  private onDown(e: PointerEvent) {
    if (tool.peek() !== "blueprint") return;
    if (pickingBubbles() && (e.pointerType === "touch" || e.button === 0)) return;
    if (e.pointerType === "touch") return this.touchDown(e);
    if (this.drag || this.move) return;
    const [x, y] = this.point(e);
    const grab = e.button === 0 && !e.shiftKey ? this.grabAt(x, y) : null;
    if (grab) {
      e.preventDefault();
      const ll = this.map.unproject([x, y]);
      this.move = { x0: x, y0: y, nodes: grab, at: lngLatToPack(ll.lng, ll.lat), dx: 0, dy: 0, moved: false, ok: true, issues: [] };
    } else if (e.button === 0) {
      e.preventDefault();
      this.drag = { x0: x, y0: y, x, y, add: e.shiftKey, base: e.shiftKey ? bpPicked.peek() : { edges: [], stations: [] }, pan: false, moved: false };
    } else if (e.button === 1 || e.button === 2) {
      e.preventDefault();
      this.drag = { x0: x, y0: y, x, y, add: false, base: bpPicked.peek(), pan: true, moved: false };
    }
  }

  private onMove(e: PointerEvent) {
    const h = this.hold;
    if (h && e.pointerType === "touch") {
      const [x, y] = this.point(e);
      if (Math.hypot(x - h.x0, y - h.y0) > HOLD_SLOP_PX) this.dropHold(); // a pan
      return;
    }
    const m = this.move;
    if (m) return this.moveTo(m, ...this.point(e));
    const d = this.drag;
    if (!d) {
      // the grab cursor over what a press would drag (T-474)
      const over = tool.peek() === "blueprint" && !pickingBubbles() && e.buttons === 0 && e.target === this.map.getCanvas();
      if (over) {
        const c = this.grabAt(...this.point(e)) ? "grab" : "crosshair";
        if (this.map.getCanvas().style.cursor !== c) this.map.getCanvas().style.cursor = c;
      }
      const hot = over ? this.nodeAt(...this.point(e)) : null;
      if (hot !== this.hot) {
        this.hot = hot;
        this.place();
      }
      return;
    }
    const [x, y] = this.point(e);
    if (d.pan) {
      this.map.panBy([d.x - x, d.y - y], { animate: false });
      d.x = x;
      d.y = y;
      return;
    }
    d.x = x;
    d.y = y;
    if (!d.moved && Math.hypot(x - d.x0, y - d.y0) < CLICK_PX) return;
    d.moved = true;
    const [l, t, r, b] = [Math.min(d.x0, x), Math.min(d.y0, y), Math.max(d.x0, x), Math.max(d.y0, y)];
    Object.assign(this.box.style, { display: "", left: `${l}px`, top: `${t}px`, width: `${r - l}px`, height: `${b - t}px` });
    // the pick follows the box, at most once a frame
    if (!this.frame)
      this.frame = requestAnimationFrame(() => {
        this.frame = 0;
        if (this.drag && !this.drag.pan && this.drag.moved) bpPicked.value = unionPicked(this.drag.base, this.within([l, t, r, b]));
      });
  }

  private moveTo(m: NonNullable<BlueprintBox["move"]>, x: number, y: number) {
    if (!m.moved && Math.hypot(x - m.x0, y - m.y0) < CLICK_PX) return;
    if (!m.moved) setGrabbing(true);
    m.moved = true;
    const ll = this.map.unproject([x, y]);
    const p = lngLatToPack(ll.lng, ll.lat);
    m.dx = p.x - m.at.x;
    m.dy = p.y - m.at.y;
    m.px = x;
    m.py = y;
    this.client.previewNodes(m.nodes, m.dx, m.dy, (a) => {
      if (this.move !== m) return;
      m.ok = a.ok;
      m.issues = a.issues;
      m.preview = a;
      this.overlay.renderer.setPreview(previewStrokes(a, !!world.peek()?.edges.some((x) => x.hsr && (m.nodes.includes(x.a) || m.nodes.includes(x.b)))));
      this.overlay.invalidate();
      this.place();
    });
    this.place();
  }

  private async onUp(e: PointerEvent) {
    if (this.endTouch(e)) return;
    const m = this.move;
    if (m) {
      this.move = null;
      if (!m.moved) {
        // a press without a drag is a click, as without the pick under it (a finger's adds or takes out)
        const add = e.pointerType === "touch";
        this.drag = { x0: m.x0, y0: m.y0, x: m.x0, y: m.y0, add, base: add ? bpPicked.peek() : { edges: [], stations: [] }, pan: false, moved: false };
      } else {
        this.client.dropPreview();
        const w = world.peek(), touching = w?.edges.filter((x) => m.nodes.includes(x.a) || m.nodes.includes(x.b)) ?? [];
        const strokes = m.preview?.ok ? previewStrokes(m.preview, touching.some((x) => x.hsr)) : null;
        const stByNum = w ? stationsByNum(w) : null;
        const usesPlan = !!w && m.nodes.some((id) => {
          const nd = w.nodes.get(id);
          return !!(nd && (nd.builtPorts > 0 || stByNum?.get(id)?.built || isNodeInMovePlan(w.movePlan, id)));
        });
        const a = await dragAhead(strokes, usesPlan ? [] : touching.map((x) => x.id), () => edit({ op: "moveNodes", nodes: m.nodes, dx: m.dx, dy: m.dy, design: designSpeed.peek(), hsr: highSpeed.peek() }));
        if (!a.ok && !a.issues.length) say(m.issues.length ? describeIssues(m.issues) : t("blueprintBox.cannotMoveThis"), true);
        this.endMove();
        return;
      }
    }
    const d = this.drag;
    if (!d) return;
    this.drag = null;
    this.box.style.display = "none";
    if (d.pan) return;
    if (this.frame) cancelAnimationFrame(this.frame);
    this.frame = 0;
    const [x, y] = this.point(e);
    if (d.moved) {
      bpPicked.value = unionPicked(d.base, this.within([Math.min(d.x0, x), Math.min(d.y0, y), Math.max(d.x0, x), Math.max(d.y0, y)]));
      return;
    }
    // a click: the piece under the pointer
    const hit = this.under(x, y, true), ctrl = e.ctrlKey || e.metaKey;
    if (!hit.edges.length && !hit.stations.length) {
      if (!d.add) bpPicked.value = { edges: [], stations: [] };
      return;
    }
    if (!d.add) {
      // T-3950: track by the shared rule, whole there; a second click on the whole pick narrows it to one track (T-3956)
      const cur = bpPicked.peek();
      // T-3957: the pick before a double click's first click decides what it traces (pointer events carry no click
      // count, so the picks before the last two clicks are kept)
      const before = { edges: cur.edges, tracks: pickedTracks(cur) ?? undefined, parts: cur.parts };
      this.picksBefore = [this.picksBefore[1], before];
      const at = this.overlay.screenToLocal(x, y);
      if (!hit.edges.length) bpPicked.value = hit;
      else clickPick(onlyOneKind({ ...clickTracks(before, hit.edges[0], at, oneAsked(ctrl)), stations: [] }), at);
      return;
    }
    this.shiftAdd(hit, this.overlay.screenToLocal(x, y), ctrl);
  }

  /** T-3950: a hit on track as the pick takes it at local point `at`: `one` track, or whole by the shared rule, the
   * piece hit first. */
  private scoped(hit: BpPicked, at: [number, number] | null, one: boolean): BpPicked {
    if (!hit.edges.length) return hit;
    return one ? { ...hit, ...onePick(hit.edges[0], at) } : { ...hit, edges: pickAt(hit.edges[0], at) };
  }

  /** T-1680: Shift+click on track adds the shortest way there from the pick; on a picked piece or a station it
   * takes it out or adds it. A pick narrowed to tracks stays on its rail (T-5542), the clicked track alone where
   * the rail does not get there. */
  private shiftAdd(raw: BpPicked, at: [number, number] | null, ctrl: boolean) {
    const cur = bpPicked.peek(), tracks = pickedTracks(cur);
    const hit = this.scoped(raw, at, !!tracks || oneAsked(ctrl)), edge = hit.edges[0];
    if (edge !== undefined && !cur.edges.includes(edge)) {
      const way = tracks && trackPathTo(cur, tracks, edge);
      if (way) bpPicked.value = unionPicked(cur, { edges: way.map((o) => o.edge), stations: [], tracks: way });
      else if ((tracks && hit.tracks) || !cur.edges.length) bpPicked.value = unionPicked(cur, hit);
      else bpPicked.value = addPath(cur, [...pathTo(cur, edge), ...hit.edges.slice(1)]);
      return;
    }
    // T-4608: on a piece picked between stations, off that part: the parts from it to there
    if (edge !== undefined && at && growPick(cur, edge, at)) return;
    this.toggle(hit);
  }

  /** T-3746: Shift+click while plain selecting, on the same pick by the tool's own rule (main.ts). False with
   * nothing under the point (px). */
  shiftClick(x: number, y: number, ctrl: boolean): boolean {
    const hit = this.under(x, y, true);
    if (!hit.edges.length && !hit.stations.length) return false;
    this.shiftAdd(hit, this.overlay.screenToLocal(x, y), ctrl);
    return true;
  }

  /** The track piece drawn under the point (px), even where a station is drawn over it. */
  trackAt(x: number, y: number): number | null {
    const edge = trackAt(this.overlay, x, y);
    return edge < 0 ? null : edge;
  }

  /** Whether a station or track piece is under the point (px). */
  hitAt(x: number, y: number): boolean {
    const hit = this.under(x, y);
    return hit.edges.length + hit.stations.length > 0;
  }

  /** T-1680: a double click on track picks its run, junction to junction (Shift adds it); T-3950: on 4 tracks the runs
   * of all of them. T-3957: on track that was already the pick there (whole or one track), it traces the track under
   * the pointer out to the junctions instead (`traceAt`), as it does whenever one track is asked for (Shift adds it).
   * Plain selecting calls it too (main.ts). */
  dblClickAt(x: number, y: number, shift: boolean, ctrl: boolean): boolean {
    const edge = this.trackAt(x, y);
    if (edge === null) return false;
    const at = this.overlay.screenToLocal(x, y), one = oneAsked(ctrl);
    const trace = one ? trackUnder(edge, at) ?? { edge, slot: null } : shift ? null : traceAt(this.picksBefore[0] ?? { edges: [] }, edge, at);
    if (trace) {
      void traceTrack(trace, one && shift);
      return true;
    }
    const run: BpPicked = { edges: [...new Set(pickAt(edge, at).flatMap(runOf))], stations: [] };
    bpPicked.value = shift ? unionPicked(bpPicked.peek(), run) : onlyOneKind(run);
    return true;
  }

  /** The picks before the last two clicks, oldest first (`dblClickAt`). */
  private picksBefore: [TrackPick | null, TrackPick | null] = [null, null];

  /** The pick before a plain selecting click (main.ts), kept as the tool's own clicks keep theirs. */
  noteClick(before: TrackPick) {
    this.picksBefore = [this.picksBefore[1], before];
  }

  private onDblClick(e: MouseEvent) {
    if (tool.peek() !== "blueprint" || e.button !== 0 || pickingBubbles()) return;
    const [x, y] = this.point(e as PointerEvent);
    this.dblClickAt(x, y, e.shiftKey, e.ctrlKey || e.metaKey);
  }

  /** The piece hit added to the pick, or taken out if it is in it. */
  private toggle(hit: BpPicked) {
    const cur = bpPicked.peek();
    const has = hit.edges.length ? cur.edges.includes(hit.edges[0]) : cur.stations.includes(hit.stations[0]);
    bpPicked.value = has ? withoutPicked(cur, hit) : unionPicked(cur, hit);
  }

  /** What a box holds: the track with both its ends inside it and the stations (drawn, so zoomed in
   * enough) inside it; the blueprint ones if there are any, else the constructed ones (T-829). Track
   * only partly inside is not picked (T-2019, Anita), so the pick shows what a drag moves: the
   * nodes inside the box (T-1898, "only move the waypoints that are in the selection box"). */
  private within(r: Rect): BpPicked {
    const n = this.overlay.renderer.net, w = world.peek();
    const out: BpPicked = { edges: [], stations: [], nodes: [] };
    if (!n || !w) return out;
    const p = new Float64Array(4);
    if (this.map.getZoom() >= STATIONS_ZOOM) {
      for (let i = 0; i < n.stationCount; i++) {
        if (this.overlay.renderer.stationHidden(i)) continue;
        this.overlay.toScreenInto(n.stations[i * 3], n.stations[i * 3 + 1], p, 0);
        if (p[0] >= r[0] && p[0] <= r[2] && p[1] >= r[1] && p[1] <= r[3]) out.stations.push(Number(n.stationIds[i]));
      }
    }
    const inside = new Set(out.stations);
    const held = new Map<number, boolean>();
    const holds = (id: number) => {
      let v = held.get(id);
      if (v === undefined) {
        const node = w.nodes.get(id);
        if (!node) v = false;
        else {
          const [x, y] = this.overlay.toScreen(...nodeHandleLocal(w, n, id, node));
          v = x >= r[0] && x <= r[2] && y >= r[1] && y <= r[3];
        }
        held.set(id, v);
      }
      return v;
    };
    for (const e of w.edges) {
      if (edgeOff(e) || !holds(e.a) || !holds(e.b) || !n.edgePts.has(e.id)) continue;
      out.edges.push(e.id);
      inside.add(e.a);
      inside.add(e.b);
    }
    out.nodes = [...inside];
    return onlyOneKind(out);
  }

  /** The station or track piece under a point (px), a station first, blueprint before constructed. `click`: a click,
   * which, again where the last took track the pick holds and does not narrow, takes the next track there (T-5823). */
  private under(x: number, y: number, click = false): BpPicked {
    const n = this.overlay.renderer.net, w = world.peek();
    const none: BpPicked = { edges: [], stations: [] };
    if (!n || !w) return none;
    const hits: BpPicked[] = [];
    if (this.map.getZoom() >= STATIONS_ZOOM) {
      const i = this.overlay.renderer.stationAt(x, y, (a, b) => this.overlay.toScreen(a, b), SLOP_PX);
      if (i >= 0) hits.push({ edges: [], stations: [Number(n.stationIds[i])] });
    }
    const at = this.overlay.screenToLocal(x, y), cur = bpPicked.peek();
    const edge = trackAt(this.overlay, x, y, click ? (e) => cur.edges.includes(e) && !narrowsAt(cur, e, at) : undefined, click);
    if (edge >= 0) hits.push({ edges: [edge], stations: [] });
    // a hit the mode leaves out (T-4330: blueprint under Built track only) is empty, so the next one under it counts
    const bp = hits.map(onlyOneKind).filter((h) => h.edges.length || h.stations.length);
    return bp.find((h) => !h.built) ?? bp[0] ?? none;
  }

  /** The E key: switch the pick on, or off when all of it is on (T-2338); Delete removes it (T-829). True if used. */
  key(e: KeyboardEvent): boolean {
    if (tool.peek() !== "blueprint" || e.ctrlKey || e.metaKey || e.altKey) return false;
    if (e.key === "Delete" || e.key === "Backspace") {
      void removePicked();
      return true;
    }
    if (e.key.toLowerCase() !== SWITCH_PICK_KEY) return false;
    void togglePicked();
    return true;
  }
}
