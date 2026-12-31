// The blueprint tool (T-333): a drag draws a box on the map, and the blueprint track with both ends
// inside it and the blueprint stations inside it are picked (game/blueprintPick.ts, T-2019);
// dragging the pick moves the nodes that were inside the box (T-1898). Shift adds to what is picked.
// A click picks the piece under the pointer, a click on nothing clears. Shift+click, and a finger's tap, adds the track
// on the shortest way there from the pick, or takes a picked piece out; by default a double click picks the run
// junction to junction (T-1680). The bar's One track, flipped by Ctrl, takes one track in each (T-5542).
//
// Why a tool: a plain drag on the map is the map's pan and shift+drag is MapLibre's zoom box, so a
// box needs a mode of its own. While the tool is on the left button draws the box; the right or
// middle button drags the map instead (the wheel and the arrow keys work as always). A finger pans
// as always; a tap is a Shift+click, a hold then drag adds a box (T-1260).
// Construct and the quote leave out switched-off pieces; they are drawn grey (renderer.ts).

import { t } from "../i18n";
import { bpHover } from "../game/blueprintStretches";
import { rebuildQuote } from "../game/rebuild";
import { addPath, bpPicked, dragNodes, oneAsked, onlyOneKind, pathTo, pickedTracks, placesOf, removePicked, toggleTrack, traceTrack, tracksTo, runOf, togglePicked, unionPicked,withoutPicked, type BpPicked } from "../game/blueprintPick";
import type { WorldView } from "../game/types";
import type { NetworkBuffers } from "./networkTypes";
import type { PickShape } from "./rendererParts";
import { trimPolyline } from "./toolParts";
import { SWITCH_PICK_KEY } from "../game/keys";
import { pointClick } from "./toolPoint";
import { reshapeSettings, display, selection, selectMode, tool } from "../game/ui";
import { lngLatToPack } from "../game/coords";
import { describeIssues } from "../game/issues";
import { touchInput } from "./touch";
import { worldStep } from "../game/frame";
import { edit, say, stationsByNum, world } from "../game/world";
import { dragAhead } from "../game/pieceAhead";
import { effect } from "@preact/signals";
import { kAtY, simplifyLine, toLocal } from "./geo";
import { isNodeInMovePlan, movePlanStationAt, plannedNodePack } from "./movePlan";
import { drawnEach, midOf, dragTrack, previewStrokes, slotLines, strokesFromEdges } from "./trackStrokes";
import { areaPoints, freshArea, freshPick, pickPoints } from "./areaPoints";
import { checkPatches, edgeOf, sameBuilt } from "../game/worldDiff";
import { endDrag, setGrabbing } from "./nodeDrag";
import type { Tools } from "./tools";
import { SLOP_PX, topSeg, trackAt } from "./pick";
import { directionClick } from "./directionClicks";
import { packToLngLat } from "../game/coords";
import type { PreviewAnswer } from "../workers/clockClient";
import { MARKS_ZOOM, NODE_HIT_PX } from "./dragHandles";
import { marksLayer, onScreen, placeAt } from "./screenPlace";
import { hidden, nodeOff, onBlueprintsHidden, stationOff } from "./visibility";
import { clickTracks, narrowsAt, onePick, pickAt, traceAt, trackUnder, type TrackPick } from "./trackPick";
import { curveLabels, CurveLabelPool, rampLabels, slowestFirst } from "./trackTagRows";
import { CLICK_PX, type DragBox, insideBox, type Rect } from "./dragBox";

/** T-4330: the Select tool picks demand bubbles, so the left button and a finger are the bubbles' (map/commuterView.ts). */
const pickingBubbles = () => tool.peek() === "blueprint" && selectMode.peek() === "demand";

/** The part of an edge's polyline (x, y, z triples, a to b) from `s0` to `s1` of its `len` (m from its end a). */
function spanOf(pts: Float32Array, s0: number, s1: number, len: number): Float32Array {
  if (pts.length < 6 || !(len > 0) || (s0 <= 0 && s1 >= len)) return pts;
  return trimPolyline(pts, Math.max(0, s0 / len), Math.max(0, 1 - s1 / len));
}

/** T-5748: the stroke shader measures every point of a piece picked in part against these lines (`PickShape`), so
 * each is kept to at most this many points. Thinned by shape: tracks are 4 m apart, so points dropped from a curve
 * would swap which track is nearer. z, which the shader doesn't read, is left 0. */
const SHAPE_POINTS = 64;
function sparse(l: Float32Array): Float32Array {
  const xy: number[] = [];
  for (let i = 0; i < l.length; i += 3) xy.push(l[i], l[i + 1]);
  let tol = 0.5 * kAtY(l[1]), kept = simplifyLine(xy, tol);
  while (kept.length > 2 * SHAPE_POINTS) kept = simplifyLine(xy, (tol *= 2));
  const out = new Float32Array((kept.length / 2) * 3);
  for (let i = 0; i < kept.length; i += 2) out.set([kept[i], kept[i + 1]], (i / 2) * 3);
  return out;
}

/** T-1260: a finger held this long without moving more than HOLD_SLOP_PX draws a box (ms) */
const HOLD_MS = 450;
const HOLD_SLOP_PX = 8;
/** at most this many squares on the pick's nodes, as map/endMarkers.ts */
const MAX_SQUARES = 400;

export class BlueprintBox {
  private pan: { x0: number; y0: number; x: number; y: number; moved: boolean; right: boolean } | null = null;
  /** T-475: a press on a picked node or picked track moves every movable node of the pick; `px, py`
   * the pointer, `preview` the last answer (T-1869: its curve speeds and why not are shown) */
  private move: { x0: number; y0: number; nodes: number[]; at: { x: number; y: number }; dx: number; dy: number; moved: boolean; ok: boolean; issues: string[]; px?: number; py?: number; preview?: PreviewAnswer; track?: ReturnType<typeof dragTrack> } | null = null;
  /** T-1869: a square on every movable node of the pick, following a drag; the curves' speeds and
   * why it cannot be moved while dragging */
  private marks: HTMLDivElement;
  private squares: HTMLDivElement[] = [];
  /** T-3897: the pick's node under the pointer, which lights up (the one a press would drag) */
  private hot: number | null = null;
  private labels: CurveLabelPool;
  private tag: HTMLDivElement;

  private get map() { return this.tools.map; }
  private get overlay() { return this.tools.overlay; }
  private get client() { return this.tools.client; }

  constructor(private tools: Tools, private box: DragBox) {
    const { map, overlay } = tools;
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
      if (tool.peek() === "blueprint" && e.pointerType === "touch" && touchInput.peek() && !this.pan && !this.box.active && !this.move) this.map.dragPan.enable();
    }));
    effect(() => {
      if (tool.value !== "blueprint") {
        this.dropHold();
        this.cancel();
      }
    });
    host.addEventListener("pointercancel", (e) => this.endTouch(e));
    onBlueprintsHidden(() => this.place());
    // the highlight follows the pick and the world (a new network has new buffers)
    effect(() => {
      const pick = bpPicked.value;
      bpHover.value;
      rebuildQuote.value;
      const w = world.value;
      if (this.movableOf && (!w || this.movableOf.pick !== pick || !this.movableOf.points.current(w, overlay.renderer.net))) this.movableOf = null;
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
    const check = w && nodes.length ? this.checkPick(w, nodes) : undefined;
    let k = 0;
    for (const id of nodes) {
      if (k >= MAX_SQUARES) break;
      const point = this.handle(w!, id, check, m);
      if (!point) continue;
      const [x, y] = point;
      if (!onScreen(x, y, cw, ch, 8)) continue;
      const sq = this.square(k++);
      sq.classList.toggle("hot", id === this.hot && !m);
      placeAt(sq, x, y);
    }
    for (let i = k; i < this.squares.length; i++) this.squares[i].style.display = "none";
    const pv = m?.preview;
    this.labels.place(pv ? slowestFirst(rampLabels(pv.ramps), curveLabels(pv.verts, m.track!.vCapKmh)) : [],(x, y) => this.overlay.toScreen(x, y), cw, ch);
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

  private movableOf: { pick: BpPicked; nodes: number[]; points: ReturnType<typeof pickPoints> } | null = null;
  /** The pick's nodes that can move: blueprint or built track/stations (excluding trackless bus/port/BRT;
   * built items enter MovePlan, T-4864). */
  private movable(): number[] {
    const w = world.peek(), p = bpPicked.peek();
    if (!w || (!p.edges.length && !p.stations.length)) return [];
    const was = this.movableOf, net = this.overlay.renderer.net;
    if (was?.pick === p && was.points.current(w, net)) return was.nodes;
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
    this.movableOf = { pick: p, nodes, points: pickPoints(w, net, nodes, p.edges) };
    return nodes;
  }

  /** The pick's movable nodes, when a press at (x, y) px is on one of them or on picked track; else null. */
  private grabAt(x: number, y: number): { nodes: number[]; hit: number | null } | null {
    const w = world.peek(), nodes = this.movable();
    if (!w || !nodes.length) return null;
    const hit = this.nodeAt(w, nodes, x, y);
    if (hit !== null) return { nodes, hit };
    const under = this.under(x, y).edges[0];
    if (under !== undefined && bpPicked.peek().edges.includes(under)) return { nodes, hit };
    const mp = !hidden.blueprints ? this.overlay.renderer.movePlanSrc : null;
    if (mp) {
      const [ti] = topSeg(this.overlay, mp.seg, mp.count, x, y, SLOP_PX * SLOP_PX + 1);
      if (ti >= 0 && bpPicked.peek().edges.includes(mp.edge[ti])) return { nodes, hit };
    }
    return null;
  }

  private checkPick(w: WorldView, nodes: number[]) {
    return checkPatches() ? freshPick(w, this.overlay.renderer.net, nodes, bpPicked.peek().edges) : undefined;
  }

  private handle(w: WorldView, id: number, check: ReturnType<typeof freshPick> | undefined, move?: { dx: number; dy: number } | null) {
    const n = w.nodes.get(id);
    if (!n) return null;
    const { points } = this.movableOf!;
    const xy = points.base(id);
    check?.base(id, xy);
    const [bx, by] = xy;
    const base = move && plannedNodePack(w.movePlan, id, n);
    const [lx, ly] = base && move ? toLocal(...packToLngLat(base.x + move.dx, base.y + move.dy)) : [bx, by];
    const point = this.overlay.toScreen(lx, ly);
    // Leave room for handles shifted from the node to the drawn track.
    if (!onScreen(point[0], point[1], this.overlay.cssW, this.overlay.cssH, NODE_HIT_PX * 2)) return null;
    const handle = points.handle(id);
    check?.handle(id, handle);
    const [, , hx, hy] = handle;
    return hx === bx && hy === by ? point : this.overlay.toScreen(lx + (hx - bx), ly + (hy - by));
  }

  private nodeAt(w: WorldView, nodes: number[], x: number, y: number): number | null {
    let best = NODE_HIT_PX * NODE_HIT_PX, hit: number | null = null;
    const check = this.checkPick(w, nodes);
    for (const id of nodes) {
      const point = this.handle(w, id, check);
      if (!point) continue;
      const [sx, sy] = point;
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

  cancel(): boolean {
    if (this.cancelMove()) return true;
    if (!this.pan) return false;
    this.pan = null;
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
    const side = new Map<number, Set<number>>();
    for (const o of tracks ?? []) side.set(o.edge, (side.get(o.edge) ?? new Set()).add(o.slot));
    const wv = world.peek();
    // A hover shows all tracks even when the pick is narrowed.
    const pickedLines = (e: number, whole = false) => {
      const a = n?.edgePts.get(e), s = whole ? undefined : side.get(e), row = wv && edgeOf(wv, e);
      if (!a) return null;
      const d = n?.edgeDraw?.get(e);
      const each = row && (s !== undefined || row.tracks === 1 || drawnEach(row, d)) ? slotLines(a, row) : null;
      const all = each ?? [d ? midOf(d) : a];
      const on: Float32Array[] = [], off: Float32Array[] = [];
      all.forEach((l, k) => {
        (s !== undefined && each && !s.has(k) ? off : on).push(l);
      });
      return { on, off, ones: !!each };
    };
    // T-5735, T-5748: plain selecting draws the picked track selected (main.ts `selEdges`), everything else muted as for
    // a selected line. Only a narrowed pick needs the renderer to distinguish tracks on the same piece.
    const plain = tool.peek() === "select";
    const shapes = new Map<number, PickShape>();
    if (plain) for (const e of side.keys()) {
      const l = pickedLines(e);
      if (l?.off.length) shapes.set(e, { on: l.on.map(sparse), off: l.off.map(sparse) });
    }
    this.overlay.renderer.setPickShapes(shapes.size ? shapes : null);
    const edges = hover ? bpHover.peek() : picked && !plain ? p.edges : [];
    const quote = picked ? rebuildQuote.peek() : null;
    const beyond = hover ? [] : quote?.beyond ?? [];
    if (!n || (!edges.length && !beyond.length)) {
      this.overlay.renderer.setHighlight(null);
    } else {
      // (the lines of single tracks first, drawn single width: `strokesFromEdges`)
      const ones: Float32Array[] = [], pts: Float32Array[] = [];
      for (const e of edges) {
        const l = pickedLines(e, hover);
        if (l?.ones) ones.push(...l.on);
        else if (l) pts.push(...l.on);
      }
      // Station ramps can extend beyond the pick.
      if (wv) for (const b of beyond) {
        const e = edgeOf(wv, b.edge), a = n.edgePts.get(b.edge);
        if (a && e && e.lengthM > 0) pts.push(e.a === b.from ? spanOf(a, 0, b.m, e.lengthM) : spanOf(a, e.lengthM - b.m, e.lengthM, e.lengthM));
      }
      this.overlay.renderer.setHighlight({ ...strokesFromEdges([...ones, ...pts], ones.length), tracks: !hover && !!tracks });
    }
    // T-3059: the pieces a rebuild would refuse, in red over the pick (T-3088)
    const refused = quote?.refused ?? [];
    const rOnes: Float32Array[] = [], rPts: Float32Array[] = [];
    if (n && !bpHover.peek().length) for (const e of refused) {
      const l = pickedLines(e, true);
      if (l?.ones) rOnes.push(...l.on);
      else if (l) rPts.push(...l.on);
    }
    this.overlay.renderer.setRefused(rOnes.length || rPts.length ? strokesFromEdges([...rOnes, ...rPts], rOnes.length) : null);
    this.overlay.invalidate();
  }

  private startBox(e: PointerEvent, x: number, y: number, add: boolean) {
    const base = add ? bpPicked.peek() : { edges: [], stations: [] };
    let points: ReturnType<typeof areaPoints> | undefined;
    const update = (next: BpPicked) => {
      if (!sameBuilt(bpPicked.peek(), next)) bpPicked.value = next;
    };
    const pick = (rect: Rect) => {
      const w = world.peek(), net = this.overlay.renderer.net;
      if (!w || !net) return update(unionPicked(base, { edges: [], stations: [], nodes: [] }));
      if (!points?.current(w, net)) points = areaPoints(w, net);
      update(unionPicked(base, this.within(rect, points, w, net)));
    };
    this.box.start(e, {
      preview: pick, finish: pick,
      click: (up) => this.click(up, add),
      cancel: () => update(base),
    }, [x, y]);
  }

  /** T-1260, a finger: the press waiting to become a box (held still HOLD_MS) or a tap, and the fingers down */
  private hold: { x0: number; y0: number; timer: number } | null = null;
  private fingers = new Set<number>();

  /** A finger on the map with the tool on: a tap is a Shift+click there, a hold then
   * drag adds what a box holds, a press on the pick drags it, anything else pans or zooms. */
  private touchDown(e: PointerEvent) {
    this.fingers.add(e.pointerId);
    if (this.fingers.size > 1) return void this.dropHold(); // a pinch
    if (this.pan || this.box.active || this.move) return;
    const [x, y] = this.box.point(e);
    const grab = this.grabAt(x, y)?.nodes;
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
      this.startBox(e, h.x0, h.y0, true);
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
      this.click(e, true);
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
    if (this.pan || this.box.active || this.move) return;
    const [x, y] = this.box.point(e);
    const grab = e.button === 0 && !e.shiftKey ? this.grabAt(x, y)?.nodes : null;
    if (grab) {
      e.preventDefault();
      const ll = this.map.unproject([x, y]);
      this.move = { x0: x, y0: y, nodes: grab, at: lngLatToPack(ll.lng, ll.lat), dx: 0, dy: 0, moved: false, ok: true, issues: [] };
    } else if (e.button === 0) {
      e.preventDefault();
      this.startBox(e, x, y, e.shiftKey);
    } else if (e.button === 1 || e.button === 2) {
      e.preventDefault();
      this.pan = { x0: x, y0: y, x, y, moved: false, right: e.button === 2 };
    }
  }

  private onMove(e: PointerEvent) {
    const h = this.hold;
    if (h && e.pointerType === "touch") {
      const [x, y] = this.box.point(e);
      if (Math.hypot(x - h.x0, y - h.y0) > HOLD_SLOP_PX) this.dropHold(); // a pan
      return;
    }
    const m = this.move;
    if (m) return this.moveTo(m, ...this.box.point(e));
    if (this.box.active) return;
    const d = this.pan;
    if (!d) {
      // the grab cursor over what a press would drag (T-474)
      const over = tool.peek() === "blueprint" && !pickingBubbles() && e.buttons === 0 && e.target === this.map.getCanvas();
      const grab = over ? this.grabAt(...this.box.point(e)) : null;
      if (over) {
        const c = grab ? "grab" : "crosshair";
        if (this.map.getCanvas().style.cursor !== c) this.map.getCanvas().style.cursor = c;
      }
      const hot = grab && this.map.getZoom() >= MARKS_ZOOM ? grab.hit : null;
      if (hot !== this.hot) {
        this.hot = hot;
        this.place();
      }
      return;
    }
    const [x, y] = this.box.point(e);
    if (!d.moved && Math.hypot(x - d.x0, y - d.y0) >= CLICK_PX) d.moved = true;
    this.map.panBy([d.x - x, d.y - y], { animate: false });
    d.x = x;
    d.y = y;
  }

  private moveTo(m: NonNullable<BlueprintBox["move"]>, x: number, y: number) {
    if (!m.moved && Math.hypot(x - m.x0, y - m.y0) < CLICK_PX) return;
    if (!m.moved) {
      setGrabbing(true);
      m.track = dragTrack(world.peek()?.edges ?? [], m.nodes);
    }
    m.moved = true;
    const ll = this.map.unproject([x, y]);
    const p = lngLatToPack(ll.lng, ll.lat);
    m.dx = worldStep(p.x - m.at.x);
    m.dy = p.y - m.at.y;
    m.px = x;
    m.py = y;
    this.client.previewNodes(m.nodes, m.dx, m.dy, (a) => {
      if (this.move !== m) return;
      m.ok = a.ok;
      m.issues = a.issues;
      m.preview = a;
      this.overlay.renderer.setPreview(previewStrokes(a, m.track!));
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
        return this.click(e, e.pointerType === "touch");
      } else {
        this.client.dropPreview();
        const w = world.peek(), touching = w?.edges.filter((x) => m.nodes.includes(x.a) || m.nodes.includes(x.b)) ?? [];
        const strokes = m.preview?.ok ? previewStrokes(m.preview, m.track!) : null;
        const stByNum = w ? stationsByNum(w) : null;
        const usesPlan = !!w && m.nodes.some((id) => {
          const nd = w.nodes.get(id);
          return !!(nd && (nd.builtPorts > 0 || stByNum?.get(id)?.built || isNodeInMovePlan(w.movePlan, id)));
        });
        const a = await dragAhead(strokes, usesPlan ? [] : touching.map((x) => x.id), () => edit({ op: "moveNodes", nodes: m.nodes, dx: m.dx, dy: m.dy, ...reshapeSettings() }));
        if (!a.ok && !a.issues.length) say(m.issues.length ? describeIssues(m.issues) : t("blueprintBox.cannotMoveThis"), true);
        this.endMove();
        return;
      }
    }
    const d = this.pan;
    this.pan = null;
    if (d?.right && !d.moved) {
      const [px, py] = this.box.point(e);
      directionClick(this.overlay, px, py, true, e);
    }
  }

  private click(e: PointerEvent, add: boolean) {
    const [x, y] = this.box.point(e);
    if (directionClick(this.overlay, x, y, false, e)) return;
    // a click: the piece under the pointer
    const hit = this.under(x, y, true), ctrl = e.ctrlKey || e.metaKey;
    if (!hit.edges.length && !hit.stations.length) {
      if (!add) bpPicked.value = { edges: [], stations: [] };
      return;
    }
    if (!add) {
      // T-3950: track by the shared rule, whole there; a second click on the whole pick narrows it to one track (T-3956)
      const cur = bpPicked.peek();
      // T-3957: the pick before a double click's first click decides what it traces (pointer events carry no click
      // count, so the picks before the last two clicks are kept)
      const before = { edges: cur.edges, tracks: pickedTracks(cur) ?? undefined };
      this.noteClick(before);
      const at = this.overlay.screenToLocal(x, y);
      if (!hit.edges.length) bpPicked.value = hit;
      else bpPicked.value = onlyOneKind({ ...clickTracks(before, hit.edges[0], at, oneAsked(ctrl)), stations: [] });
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
   * takes it out or adds it. A pick narrowed to tracks takes in or out a track at its own places (T-8494), and further
   * along stays on its rails (T-5542), the clicked track alone where none gets there. */
  private shiftAdd(raw: BpPicked, at: [number, number] | null, ctrl: boolean) {
    const cur = bpPicked.peek(), tracks = pickedTracks(cur);
    const hit = this.scoped(raw, at, !!tracks || oneAsked(ctrl)), edge = hit.edges[0];
    if (edge === undefined) return this.toggle(hit);
    const there = pickAt(edge, at), places = tracks ? placesOf(cur.edges) : new Set(cur.edges);
    if ((tracks ? there : [edge]).some((id) => places.has(id))) return this.toggle(hit, there);
    const way = tracks && tracksTo(cur, there);
    if (way) bpPicked.value = unionPicked(cur, { edges: way.map((o) => o.edge), stations: [], tracks: way });
    else if ((tracks && hit.tracks) || !cur.edges.length) bpPicked.value = unionPicked(cur, hit);
    else bpPicked.value = addPath(cur, [...pathTo(cur, edge), ...hit.edges.slice(1)]);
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

  /** T-1680: a double click on track normally picks its run, junction to junction (Shift adds it); T-3950: on 4 tracks the runs
   * of all of them. T-3957: on track that was already the pick there (whole or one track), it traces the track under
   * the pointer out to the junctions instead (`traceAt`), as it does whenever one track is asked for (Shift adds it).
   * Plain selecting calls it too (main.ts). */
  dblClickAt(x: number, y: number, shift: boolean, ctrl: boolean): boolean {
    const edge = this.trackAt(x, y);
    if (edge === null) return false;
    if (!shift && display.peek().splitOnDoubleClick && !touchInput.peek() && bpPicked.peek().edges.length
      && selection.peek()?.kind !== "line" && !this.picksBefore.some((pick) => pick?.line)) {
      this.tools.carrying(pointClick(this.tools, x, y));
      return false;
    }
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
  private picksBefore: ((TrackPick & { line: boolean }) | null)[] = [null, null];

  /** Either click can replace a line selection before the double click arrives. */
  noteClick(before: TrackPick) {
    this.picksBefore = [this.picksBefore[1], { ...before, line: selection.peek()?.kind === "line" }];
  }

  private onDblClick(e: MouseEvent) {
    if (tool.peek() !== "blueprint" || e.button !== 0 || pickingBubbles()) return;
    const [x, y] = this.box.point(e);
    this.dblClickAt(x, y, e.shiftKey, e.ctrlKey || e.metaKey);
  }

  /** The piece or, on a narrowed pick, the track hit added to the pick, or taken out if it is in it. `there`: the
   * pieces level with the hit. */
  private toggle(hit: BpPicked, there: readonly number[] = hit.edges) {
    const cur = bpPicked.peek(), track = hit.tracks?.[0];
    if (cur.tracks && track) {
      bpPicked.value = toggleTrack(cur, track, there);
      return;
    }
    const has = hit.edges.length ? cur.edges.includes(hit.edges[0]) : cur.stations.includes(hit.stations[0]);
    bpPicked.value = has ? withoutPicked(cur, hit) : unionPicked(cur, hit);
  }

  /** An area must cost the same even when zoomed out past the station drawing threshold. Track
   * only partly inside is not picked (T-2019, Anita), so the pick shows what a drag moves: the
   * nodes inside the box (T-1898, "only move the waypoints that are in the selection box"). */
  private within(r: Rect, points: ReturnType<typeof areaPoints>, w: WorldView, n: NetworkBuffers): BpPicked {
    const stations: number[] = [];
    const p = new Float64Array(4);
    for (let i = 0; i < n.stationCount; i++) {
      if (this.overlay.renderer.stationHidden(i)) continue;
      this.overlay.toScreenInto(n.stations[i * 3], n.stations[i * 3 + 1], p, 0);
      if (insideBox(r, p[0], p[1])) stations.push(Number(n.stationIds[i]));
    }
    const out = points.within(r, this.overlay, stations);
    if (checkPatches() && !sameBuilt(out, freshArea(w, n, r, this.overlay, stations)))
      console.error("T-8364 check: box pick differs from a fresh walk");
    return onlyOneKind(out);
  }

  /** The station or track piece under a point (px), a station first, blueprint before constructed. `click`: a click,
   * which, again where the last took track the pick holds and does not narrow, takes the next track there (T-5823). */
  private under(x: number, y: number, click = false): BpPicked {
    const n = this.overlay.renderer.net, w = world.peek();
    const none: BpPicked = { edges: [], stations: [] };
    if (!n || !w) return none;
    const hits: BpPicked[] = [];
    const r = this.overlay.renderer, project = (a: number, b: number) => this.overlay.toScreen(a, b);
    if (!hidden.blueprints && r.movePlanStCount > 0) {
      const station = movePlanStationAt(r.movePlanStSrc, r.movePlanStIds, x, y, project, r.stationStyle, SLOP_PX);
      if (station >= 0) hits.push({ edges: [], stations: [station] });
    }
    const i = r.stationAt(x, y, project, SLOP_PX);
    if (i >= 0) hits.push({ edges: [], stations: [Number(n.stationIds[i])] });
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
