// Reshaping blueprint track (T-064, T-092): with a stretch of blueprint track selected, its points
// of intersection (PIs, the corners the track turns at) show as squares that can be dragged, each
// curve labelled with its speed. While dragging, the clock worker previews the new
// shape as a trial edit (the same check an edit gets, one request in flight); letting go commits
// it as one undoable edit, Escape puts the square back. Constructed track cannot be reshaped (SPEC
// 6.4). Track drawn while the track ran through the clicked points (T-079) shows its clicks as
// the squares; its first reshape makes them corners like on any other track.
//
// T-2951: a double click on blueprint track (the select tool, a mouse) adds a point there, a plain
// node that then drags as any node does (map/nodeDrag.ts); a finger has the track inspector's button.

import { t } from "../i18n";
import type { Map as MlMap } from "maplibre-gl";
import { lngLatToPack, packToLngLat } from "../game/coords";
import { describeIssues } from "../game/issues";
import { designSpeed, highSpeed, selection, tool } from "../game/ui";
import { edit, world } from "../game/world";
import { dragAhead } from "../game/pieceAhead";
import type { ClockClient, PreviewAnswer } from "../workers/clockClient";
import { queryClock } from "../workers/clockClient";
import type { PiInput } from "../workers/protocol";
import type { Level, TrackEdge } from "../game/types";
import { kAtY, toLocal } from "./geo";
import { live } from "./live";
import { plannedNodeLocal } from "./movePlan";
import { strokesFromPreview, strokesFromPreviewTracks } from "./trackStrokes";
import { endDrag, setGrabbing } from "./nodeDrag";
import type { Overlay } from "./overlay";
import { trackAt } from "./pick";
import { marksLayer, placeAt } from "./screenPlace";
import { touchInput } from "./touch";
import { edgeOff, onBlueprintsHidden } from "./visibility";
import { curveLabelled, curveLabels, CurveLabelPool, rampLabels, slowestFirst, type CurveLabel } from "./trackTagRows";

/** A PI of a stretch, pack metres. */
export interface EdgePi {
  x: number;
  y: number;
  /** set radius m, 0 = auto (SPEC 6.1) */
  radius: number;
  level: number;
  /** the radius the curve has (0 = no curve) and its speed limit */
  used: number;
  kmh: number;
  /** the middle of its curve, pack metres */
  mx: number;
  my: number;
}

export interface EdgePis {
  /** drawn while the track ran through the clicks (T-079): the PIs are those clicks, and the
   * curves are what the first reshape will make */
  legacy: boolean;
  pis: EdgePi[];
}

/** `TrackApi.edge_pis` in objects. */
export function parseEdgePis(d: Float64Array): EdgePis {
  const pis: EdgePi[] = [];
  for (let i = 1; i + 8 <= d.length; i += 8)
    pis.push({ x: d[i], y: d[i + 1], radius: d[i + 2], level: d[i + 3], used: d[i + 4], kmh: d[i + 5], mx: d[i + 6], my: d[i + 7] });
  return { legacy: d[0] === 1, pis };
}

const toInput = (p: EdgePi): PiInput => ({ x: p.x, y: p.y, level: p.level as Level, radius: p.radius });

function edgePreviewStrokes(a: PreviewAnswer, bad: boolean, d: TrackEdge | undefined) {
  const l0 = a.lanes?.[0];
  const tracks = l0 && l0 < 255 ? l0 : d?.tracks ?? 2;
  if (tracks >= 3) return strokesFromPreviewTracks(a.pts, tracks, bad, undefined, a.marks, !!d?.hsr, !!d?.kind, undefined, false);
  return strokesFromPreview(a.pts, bad, undefined, false, a.marks, a.lanes ?? (tracks === 1 ? 0 : 255), !!d?.hsr, !!d?.kind);
}

export class EdgeEditor {
  private box: HTMLDivElement;
  private marks: HTMLDivElement[] = [];
  private labels: CurveLabelPool;
  private tag: HTMLDivElement;
  private edge = -1;
  private version = -1;
  private loading = false;
  private shape: EdgePis = { legacy: false, pis: [] };
  private drag: { i: number; moved: boolean; from: EdgePi; ox: number; oy: number } | null = null;
  private preview: PreviewAnswer | null = null;

  constructor(private map: MlMap, private overlay: Overlay, private client: ClockClient) {
    this.box = marksLayer(map);
    onBlueprintsHidden(() => this.place());
    this.labels = new CurveLabelPool(this.box);
    this.tag =document.createElement("div");
    this.tag.className = "tool-tag";
    this.tag.style.display = "none";
    this.box.appendChild(this.tag);
    overlay.afterMapFrame.push(() => this.place());
    addEventListener("pointermove", (e) => this.onMove(e));
    addEventListener("pointerup", () => void this.onUp());
    map.getCanvasContainer().addEventListener("dblclick", (e) => this.addPoint(e));
  }

  /** A double click on track: a point there (T-2951). Not on a node, a platform's end or a station,
   * which already have their own. */
  private addPoint(e: MouseEvent) {
    if (tool.peek() !== "select" || touchInput.peek() || e.target !== this.map.getCanvas()) return;
    const r = this.map.getContainer().getBoundingClientRect();
    const px = e.clientX - r.left, py = e.clientY - r.top;
    const ov = this.overlay;
    if (live.nodeDrag?.hit(px, py) || ov.renderer.stationAt(px, py, (x, y) => ov.toScreen(x, y)) >= 0) return;
    const edge = trackAt(ov, px, py);
    if (edge < 0) return;
    const ll = this.map.unproject([px, py]), at = lngLatToPack(ll.lng, ll.lat);
    void edit({ op: "addPoint", edge, x: at.x, y: at.y });
  }

  /** The edge being edited, or -1: a selected stretch with the select tool (built track enters MovePlan, T-4864). */
  private target(): number {
    const s = selection.peek();
    if (tool.peek() !== "select" || s?.kind !== "track") return -1;
    const e = world.peek()?.edges.find((x) => x.id === s.edge);
    return e ? e.id : -1;
  }

  /** Call when the selection, tool or world changes. */
  async refresh() {
    const e = this.target();
    const v = world.peek()?.version ?? -1;
    if (e === this.edge && v === this.version) return;
    this.edge = e;
    this.version = v;
    if (this.drag) return;
    this.loading = e >= 0;
    this.place();
    const shape = e >= 0 ? parseEdgePis((await queryClock({ what: "edgePis", edge: e })) ?? new Float64Array(0)) : { legacy: false, pis: [] };
    if (this.edge !== e || this.version !== v || this.drag) return;
    this.loading = false;
    this.shape = shape;
    this.place();
  }

  /** Escape while dragging: the square goes back, nothing changes. */
  cancel(): boolean {
    const d = this.drag;
    if (!d) return false;
    this.drag = null;
    this.shape.pis[d.i] = d.from;
    this.client.dropPreview();
    this.endPreview();
    return true;
  }

  private local(p: { x: number; y: number }): [number, number] {
    const [lng, lat] = packToLngLat(p.x, p.y);
    return toLocal(lng, lat);
  }

  /** Local position of interior PI `i` on `ed`: offset onto the drawn rail for shifted single tracks. */
  private piLocal(ed: TrackEdge | undefined, pis: EdgePi[], i: number): [number, number] {
    const cur = this.local(pis[i]);
    if (!ed || ed.tracks !== 1 || !ed.offsets?.length || Math.abs(ed.offsets[0]) <= 0.01) return cur;
    const w = world.peek(), na = w?.nodes.get(ed.a), nb = w?.nodes.get(ed.b);
    if (!na || !nb) return cur;
    const prev = i === 0 ? plannedNodeLocal(w!.movePlan, ed.a, na) : this.local(pis[i - 1]);
    const next = i === pis.length - 1 ? plannedNodeLocal(w!.movePlan, ed.b, nb) : this.local(pis[i + 1]);
    const dx0 = cur[0] - prev[0], dy0 = cur[1] - prev[1], l0 = Math.hypot(dx0, dy0);
    const dx1 = next[0] - cur[0], dy1 = next[1] - cur[1], l1 = Math.hypot(dx1, dy1);
    if (!(l0 > 1e-9 && l1 > 1e-9)) return cur;
    // Left normal in local coords (y south) is (+dy/l, -dx/l), matching trackStrokes.ts.
    const nx0 = dy0 / l0, ny0 = -dx0 / l0, nx1 = dy1 / l1, ny1 = -dx1 / l1;
    const c = 1 + nx0 * nx1 + ny0 * ny1;
    if (c <= 1e-3) return cur;
    let mx = (nx0 + nx1) / c, my = (ny0 + ny1) / c;
    const ml = Math.hypot(mx, my);
    if (ml > 4) (mx *= 4 / ml), (my *= 4 / ml);
    const o = ed.offsets[0] * kAtY(cur[1]);
    return [cur[0] + mx * o, cur[1] + my * o];
  }

  private onDown(i: number, e: PointerEvent) {
    if (this.loading || this.target() !== this.edge) return;
    e.preventDefault();
    e.stopPropagation();
    const r = this.map.getContainer().getBoundingClientRect();
    const ll = this.map.unproject([e.clientX - r.left, e.clientY - r.top]);
    const down = lngLatToPack(ll.lng, ll.lat);
    const from = { ...this.shape.pis[i] };
    this.drag = { i, moved: false, from, ox: from.x - down.x, oy: from.y - down.y };
    this.map.dragPan.disable();
    setGrabbing(true);
  }

  private onMove(e: PointerEvent) {
    if (!this.drag || this.edge < 0) return;
    const r = this.map.getContainer().getBoundingClientRect();
    const ll = this.map.unproject([e.clientX - r.left, e.clientY - r.top]);
    const p = lngLatToPack(ll.lng, ll.lat);
    const pis = this.shape.pis;
    pis[this.drag.i] = { ...pis[this.drag.i], x: p.x + this.drag.ox, y: p.y + this.drag.oy };
    this.drag.moved = true;
    const edge = this.edge;
    this.client.previewEdge(edge, pis.map(toInput), (a) => {
      if (!this.drag || this.edge !== edge) return;
      this.preview = a;
      const d = world.peek()?.edges.find((x) => x.id === edge);
      this.overlay.renderer.setPreview(a.pts.length >= 6 ? edgePreviewStrokes(a, !a.ok, d) : null);
      this.overlay.invalidate();
      this.place();
    });
    this.place();
  }

  private async onUp() {
    const d = this.drag;
    if (!d) return;
    this.drag = null;
    const edge = this.edge;
    if (d.moved && edge >= 0) {
      const pv = this.preview, e = world.peek()?.edges.find((x) => x.id === edge);
      const strokes = pv?.ok && pv.pts.length >= 6 ? edgePreviewStrokes(pv, false, e) : null;
      await dragAhead(strokes, e?.built ? [] : [edge], () => edit({ op: "edgePis", edge, pis: this.shape.pis.map(toInput), design: designSpeed.peek(), hsr: highSpeed.peek() }));
    }
    this.endPreview();
  }

  private endPreview() {
    this.map.dragPan.enable();
    endDrag(this.overlay);
    this.preview = null;
    this.version = -1; // reload the PIs as the worker has them (refused or not)
    void this.refresh();
  }

  private mark(i: number): HTMLDivElement {
    let m = this.marks[i];
    if (!m) {
      m = this.marks[i] = document.createElement("div");
      this.box.appendChild(m);
      m.addEventListener("pointerdown", (e) => this.onDown(this.marks.indexOf(m!), e));
    }
    m.className = "pi-mark drag";
    m.style.display = "";
    return m;
  }

  /** Squares and curve labels to the camera. */
  place() {
    // hidden while a node of the stretch is being dragged (map/nodeDrag.ts): they would be stale
    const ed = this.edge >= 0 ? world.peek()?.edges.find((x) => x.id === this.edge) : undefined;
    const on = !this.loading && !!ed && this.target() === this.edge && !live.nodeDrag?.dragging && !edgeOff(ed);
    const pis = on ? this.shape.pis : [];
    for (let i = 0; i < pis.length; i++) {
      const [x, y] = this.overlay.toScreen(...this.piLocal(ed, pis, i));
      const m = this.mark(i);
      // the game's own tag (ui/tip.ts, T-210), set only when it changes as this runs every frame
      const tip = t("edgeEdit.dragCorner", { num: i + 1 });
      if (m.dataset.tip !== tip) m.dataset.tip = tip;
      placeAt(m, x, y);
    }
    for (let i = pis.length; i < this.marks.length; i++) this.marks[i].style.display = "none";
    // curve labels: from the preview while dragging (local units), else the stretch's own (a
    // T-079 stretch shows none until it is reshaped: its curves are not the ones listed)
    const pv = this.drag ? this.preview : null;
    const labels: CurveLabel[] = !on
      ? []
      : pv
        ? slowestFirst(rampLabels(pv.ramps), curveLabels(pv.verts))
        : this.shape.legacy
          ? []
          : slowestFirst(this.shape.pis
              .filter((c) => curveLabelled(c.used, c.kmh))
              .map((c) => {
                const [x, y] = this.local({ x: c.mx, y: c.my });
                return { x, y, kmh: c.kmh };
              }));
    this.labels.place(labels, (x, y) => this.overlay.toScreen(x, y), this.overlay.cssW, this.overlay.cssH);
    if (pv && !pv.ok && this.drag) {
      const [x, y] = this.overlay.toScreen(...this.piLocal(ed, pis, this.drag.i));
      this.tag.className = "tool-tag bad";
      this.tag.textContent = describeIssues(pv.issues) || t("edgeEdit.cannotMove");
      this.tag.style.display = "";
      placeAt(this.tag, x, y, 14, -30);
    } else this.tag.style.display = "none";
  }
}
