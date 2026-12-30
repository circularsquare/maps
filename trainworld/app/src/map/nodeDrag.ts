// Dragging track nodes (T-093): with the select or the track tool, press on a track end, a junction or a
// station that has handles (map/dragHandles.ts) and drag it. The blueprint track meeting there follows (the track model's
// `move_node`: its corners stay, a junction or station keeps its heading). While dragging, the
// clock worker previews every edge there as a trial edit, with each curve's radius and speed or
// why it cannot be built; letting go applies it as one undoable edit, Escape cancels. A press
// that does not move is an ordinary click (selection, map/pick.ts; with the track tool, track is
// placed or branched from the node as usual).
//
// T-1869: either end of a blueprint station's platform (map/dragHandles.ts) moves the station as
// its node does, the end held under the pointer.
//
// The press is caught on the map container before MapLibre sees it, so the map does not pan. A node
// without handles is left to the map: a drag there pans, a click selects.

import { t } from "../i18n";
import type { Map as MlMap } from "maplibre-gl";
import { bpPicked, dragNodes } from "../game/blueprintPick";
import { lngLatToPack } from "../game/coords";
import { describeIssues } from "../game/issues";
import { reshapeSettings, selection, tool } from "../game/ui";
import type { TrackNode, WorldView } from "../game/types";
import { edit, say, stationsByNum, world } from "../game/world";
import { travelOpen } from "./travelState";
import { edgeOf } from "../game/worldDiff";
import { dragAhead } from "../game/pieceAhead";
import type { ClockClient, PreviewAnswer } from "../workers/clockClient";
import { handleRule, MARKS_ZOOM, NODE_HIT_PX, selectedNodes, stationEnds } from "./dragHandles";
import { drawTangent, endHeading } from "./curveCircle";
import { toLocal } from "./geo";
import { live } from "./live";
import { isNodeInMovePlan, nodeHandleLocal, plannedNodeLocal, plannedNodePack } from "./movePlan";
import { pointerLocal } from "./pick";
import { edgePad, edgesNear, nodesNear } from "./snapIndex";
import { dragTrack, previewStrokes } from "./trackStrokes";
import type { Overlay } from "./overlay";
import { suppressTap, TOUCH_HANDLE_PX, TOUCH_SLOP_PX } from "./touch";
import { marksLayer, placeAt, placeDirectionTag } from "./screenPlace";
import { nodeOff, stationOff } from "./visibility";
import { curveLabels, CurveLabelPool, rampLabels, slowestFirst } from "./trackTagRows";

/** a press becomes a drag once the pointer has moved this far, px (MapLibre's click tolerance) */
const DRAG_PX = 3;

interface Hit {
  node: number;
  /** a platform's end (T-1869), px: the node keeps its offset from it */
  end?: { x: number; y: number };
}

/** The grabbing cursor everywhere while something is dragged (T-474), so it holds off the handle. */
export function setGrabbing(on: boolean) {
  document.documentElement.classList.toggle("grabbing", on);
}

/** A drag over: the grabbing cursor and the preview strokes go. */
export function endDrag(overlay: Overlay) {
  setGrabbing(false);
  overlay.renderer.setPreview(null);
  overlay.invalidate();
}

/** The points that can have a handle (`handleRule`) within `radius` px of a screen point, with others, in the world's order:
 * what is selected or picked, and with the track tool what is near. A handle is drawn at its point, on the drawn end of its
 * track (`nodeHandleLocal`; the network drawn can be older than the world) or where a pending move puts it. */
function handlePoints(w: WorldView, overlay: Overlay, px: number, py: number, radius: number): Iterable<TrackNode> {
  const p = bpPicked.peek(), ids = new Set([...selectedNodes(), ...(p.built ? [] : dragNodes(p))]);
  if (tool.peek() === "track") {
    const at = pointerLocal(overlay, px, py), net = overlay.renderer.net;
    if (!at) return w.nodes.values();
    const reach = radius * at[2] + (net ? edgePad(net) : 0);
    const near = nodesNear(w, at[0], at[1], reach), drawn = net ? edgesNear(net, at[0], at[1], reach) : [];
    if (!near || !drawn) return w.nodes.values();
    for (const n of near) ids.add(n.id);
    for (const { edge } of drawn) {
      const e = edgeOf(w, edge);
      if (e) ids.add(e.a), ids.add(e.b);
    }
    for (const id of w.movePlan?.nodes.keys() ?? []) ids.add(id);
    for (const id of w.movePlan?.anchors.keys() ?? []) ids.add(id);
  }
  return [...ids].sort((a, b) => a - b).flatMap((id) => w.nodes.get(id) ?? []);
}

export class NodeDrag {
  private box: HTMLDivElement;
  private ring: HTMLDivElement;
  private tag: HTMLDivElement;
  private tangent: SVGSVGElement;
  private labels: CurveLabelPool;
  private press: (Hit & { px: number; py: number; pointerId: number }) | null = null;
  /** `x, y`: where the node goes, pack metres (node + `ox, oy` from the pointer); `lx, ly`: the pointer, local */
  private drag: { track: ReturnType<typeof dragTrack>; node: number; x: number; y: number; lx: number; ly: number; ox: number; oy: number } | null = null;
  private preview: PreviewAnswer | null = null;

  constructor(private map: MlMap, private overlay: Overlay, private client: ClockClient) {
    this.box = marksLayer(map);
    this.labels = new CurveLabelPool(this.box);
    this.ring = document.createElement("div");
    this.ring.className = "snap-ring";
    this.tag = document.createElement("div");
    this.tag.className = "tool-tag bad";
    this.box.append(this.ring, this.tag);
    const NS = "http://www.w3.org/2000/svg";
    this.tangent = document.createElementNS(NS, "svg");
    this.tangent.setAttribute("width", "1");
    this.tangent.setAttribute("height", "1");
    this.tangent.appendChild(document.createElementNS(NS, "line"));
    this.tangent.style.display = "none";
    this.box.insertBefore(this.tangent, this.box.firstChild);
    overlay.afterMapFrame.push(() => this.place());
    // capture: before MapLibre's own handlers on the canvas
    map.getContainer().addEventListener("pointerdown", (e) => this.onDown(e), true);
    addEventListener("pointermove", (e) => this.onMove(e));
    addEventListener("pointerup", (e) => {
      if (this.press?.pointerId === e.pointerId) void this.onUp(e);
    });
    addEventListener("pointercancel", (e) => {
      if (this.press?.pointerId === e.pointerId) this.cancel();
    });
    this.place();
  }

  get dragging() {
    return this.drag !== null;
  }

  /** The node a press at a screen point (px from the map's top left) would drag, if any. */
  hit(px: number, py: number, radius = NODE_HIT_PX): Hit | null {
    const w = world.peek();
    const t = tool.peek();
    if (travelOpen.peek() || !w || (t !== "select" && t !== "track")) return null;
    let best = radius * radius, hit: Hit | null = null;
    const stByNum = stationsByNum(w);
    const s = selection.peek();
    const selEdge = s?.kind === "track" ? edgeOf(w, s.edge) : undefined;
    const net = this.overlay.renderer.net;
    const handle = handleRule();
    for (const n of handlePoints(w, this.overlay, px, py, radius)) {
      if (n.bus || n.port || n.brtStation) continue; // a bus stop, a port (T-2194) or a BRT station (T-3378) is no node of the track (T-1464)
      const st = n.platform > 0 ? stByNum.get(n.id) : undefined;
      if (st ? stationOff(st.id, st.built) : nodeOff(n.id, n.builtPorts)) continue;
      if (!handle(n.id, n.builtPorts === 0 && !st?.built)) continue;
      const [px0, py0] = plannedNodeLocal(w.movePlan, n.id, n);
      const [hx, hy] = nodeHandleLocal(w, net, n.id, n, n.builtPorts > 0 && selEdge ? [selEdge] : undefined);
      const [x, y] = this.overlay.toScreen(hx, hy);
      const d = (x - px) ** 2 + (y - py) ** 2;
      if (d < best) {
        best = d;
        const shifted = Math.hypot(hx - px0, hy - py0) > 1e-3;
        hit = { node: n.id, ...(shifted ? { end: { x, y } } : {}) };
      }
    }
    if (hit || this.map.getZoom() < MARKS_ZOOM) return hit;
    // T-1869: a platform's end
    for (const e of stationEnds(this.overlay)) {
      const d = (e.x - px) ** 2 + (e.y - py) ** 2;
      if (d < best) [best, hit] = [d, { node: e.node, end: { x: e.x, y: e.y } }];
    }
    return hit;
  }

  private onDown(e: PointerEvent) {
    const touch = e.pointerType === "touch";
    if (touch && !e.isPrimary) return void this.cancel();
    if (this.press || (touch && tool.peek() !== "select")) return;
    if (e.button !== 0 || e.target !== this.map.getCanvas() || e.shiftKey || e.ctrlKey || e.metaKey || e.altKey) return;
    const r = this.map.getContainer().getBoundingClientRect();
    const px = e.clientX - r.left, py = e.clientY - r.top;
    const h = this.hit(px, py, touch ? TOUCH_HANDLE_PX : NODE_HIT_PX);
    if (!h) return;
    // ours, over a demand bubble too (T-474): the map must not pan; a press without a drag still reaches MapLibre as a click
    this.map.dragPan.disable();
    this.press = { ...h, px, py, pointerId: e.pointerId };
  }

  private packAt(px: number, py: number): { x: number; y: number } {
    const ll = this.map.unproject([px, py]);
    return lngLatToPack(ll.lng, ll.lat);
  }

  private onMove(e: PointerEvent) {
    const p = this.press;
    if (p?.pointerId !== e.pointerId) return;
    // A release outside the window can leave us without a pointerup.
    if (!(e.buttons & 1)) {
      void this.onUp(e);
      return;
    }
    const r = this.map.getContainer().getBoundingClientRect();
    const px = e.clientX - r.left, py = e.clientY - r.top;
    if (!this.drag) {
      if (Math.hypot(px - p.px, py - p.py) < (e.pointerType === "touch" ? TOUCH_SLOP_PX : DRAG_PX)) return;
      let ox = 0, oy = 0;
      if (p.end) {
        const w = world.peek(), n = w?.nodes.get(p.node), at = this.packAt(p.end.x, p.end.y);
        if (n) {
          const pos = plannedNodePack(w?.movePlan, p.node, n);
          [ox, oy] = [pos.x - at.x, pos.y - at.y];
        }
      }
      this.drag = { track: dragTrack(world.peek()?.edges ?? [], [p.node]), node: p.node, x: 0, y: 0, lx: 0, ly: 0, ox, oy };
      setGrabbing(true);
      live.edgeEditor?.place(); // its squares hide while a node moves
      this.map.triggerRepaint(); // and map/endMarkers.ts' marks, placed on map frames, which a paused game has none of
    }
    const ll = this.map.unproject([px, py]);
    const at = lngLatToPack(ll.lng, ll.lat);
    const [lx, ly] = toLocal(ll.lng, ll.lat);
    const d = this.drag!;
    Object.assign(d, { x: at.x + d.ox, y: at.y + d.oy, lx, ly });
    this.client.previewNode(d.node, d.x, d.y, (a) => {
      if (this.drag !== d) return;
      this.preview = a;
      this.overlay.renderer.setPreview(previewStrokes(a, d.track));
      this.overlay.invalidate();
      this.place();
    });
    this.place();
  }

  private async onUp(e: PointerEvent) {
    const d = this.drag;
    this.press = null;
    this.drag = null;
    this.map.dragPan.enable();
    if (!d) return;
    if (e.pointerType === "touch") suppressTap();
    this.client.dropPreview();
    const w = world.peek(), pv = this.preview, touching = w?.edges.filter((x) => x.a === d.node || x.b === d.node) ?? [];
    const strokes = pv?.ok ? previewStrokes(pv, d.track) : null;
    const nd = w?.nodes.get(d.node), st = nd && nd.platform > 0 ? stationsByNum(w!).get(d.node) : undefined;
    const usesPlan = !!(nd && (nd.builtPorts > 0 || st?.built || isNodeInMovePlan(w?.movePlan, d.node)));
    const a = await dragAhead(strokes, usesPlan ? [] : touching.map((x) => x.id), () => edit({ op: "moveNode", node: d.node, x: d.x, y: d.y, ...reshapeSettings() }));
    if (!a.ok && !a.issues.length) say(t("nodeDrag.cannotMoveThis"), true);
    this.clear();
    if (a.ok) live.tools?.nodeMoved(d.node);
  }

  /** Escape: drop the drag, nothing changes. */
  cancel(): boolean {
    if (!this.drag && !this.press) return false;
    const was = this.drag !== null;
    this.drag = null;
    this.press = null;
    this.map.dragPan.enable();
    this.client.dropPreview();
    this.clear();
    return was;
  }

  private clear() {
    endDrag(this.overlay);
    this.preview = null;
    this.place();
    live.edgeEditor?.place();
    this.map.triggerRepaint();
  }

  /** The ring at the point held, the curve labels and the reason it cannot be built. */
  place() {
    const d = this.drag;
    const pv = d ? this.preview : null;
    const tangent = this.placeTangent(d, pv);
    if (d) {
      const [x, y] = this.overlay.toScreen(d.lx, d.ly);
      this.ring.style.display = "";
      placeAt(this.ring, x, y);
      if (pv && !pv.ok) {
        this.tag.style.display = "";
        this.tag.textContent = describeIssues(pv.issues) || t("nodeDrag.cannotMove");
        placeDirectionTag(this.tag, x, y, tangent);
      } else this.tag.style.display = "none";
    } else {
      this.ring.style.display = "none";
      this.tag.style.display = "none";
    }
    this.labels.place(pv && d ? slowestFirst(rampLabels(pv.ramps), curveLabels(pv.verts, d.track.vCapKmh)) : [],(x, y) => this.overlay.toScreen(x, y), this.overlay.cssW, this.overlay.cssH);
  }

  /** T-2765: dragging a loose end (the only track at the node), the line on from where the track arrives
   * at it, as the track tool draws while placing (map/curveCircle.ts). */
  private placeTangent(d: NodeDrag["drag"], pv: PreviewAnswer | null) {
    let h = null;
    const w = world.peek();
    if (d && pv && w) {
      const es = w.edges.filter((e) => e.a === d.node || e.b === d.node);
      if (es.length === 1 && pv.verts.length >= 8 && pv.pts.length >= 6) {
        if (es[0].b === d.node) h = endHeading(pv.verts, pv.pts, pv.arc, pv.speeds);
        else {
          // the node is the edge's first end: read the preview from the other way round
          const v: number[] = [], p: number[] = [];
          for (let i = pv.verts.length - 4; i >= 0; i -= 4) v.push(pv.verts[i], pv.verts[i + 1], pv.verts[i + 2], pv.verts[i + 3]);
          for (let i = pv.pts.length - 3; i >= 0; i -= 3) p.push(pv.pts[i], pv.pts[i + 1], pv.pts[i + 2]);
          const sp = pv.speeds ? Array.from(pv.speeds).reverse() : undefined;
          h = endHeading(v, p, undefined, sp);
        }
      }
    }
    return drawTangent(this.tangent, h, !!pv?.ok, (x, y) => this.overlay.toScreen(x, y));
  }
}
