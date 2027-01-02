// The tools' touch screen part (T-1260): the tap's preview, the control bar's confirm, back and stop, and the handle (T-2374, moved out of tools.ts).

import { t as tr } from "../i18n";
import { type MapMouseEvent } from "maplibre-gl";
import { inClickOrder, tool } from "../game/ui";
import { hiddenOnGlobe } from "./live";
import { SAME_TAP_PX, suppressTap, touchCtl, touchInput, type TouchCtl } from "./touch";
import type { LngLatish } from "./toolParts";
import { placeMapTagRect, type TagRect } from "./labelLayout";
import { stationClick } from "./stationTool";
import { freeCancel, freeFirst, freeStarted } from "./stationFree";
import { deleteClick } from "./toolDelete";
import type { Tools } from "./tools";

export function nearTouch(tk: Tools, x: number, y: number) {
  const p = tk.touchAt && tk.map.project([tk.touchAt.lng, tk.touchAt.lat]);
  return !!p && Math.hypot(p.x - x, p.y - y) < SAME_TAP_PX;
}

/** a click's event at a map point, for the touch bar's confirm */
export function evAt(tk: Tools, ll: LngLatish): MapMouseEvent {
  const p = tk.map.project([ll.lng, ll.lat]);
  return { point: p, lngLat: tk.map.unproject(p), originalEvent: { detail: 1, shiftKey: false } } as unknown as MapMouseEvent;
}

/** After a placement made by touch nothing is under the finger: no ghost, ring or tag until the next tap (T-1756). */
function dropHover(tk: Tools) {
  tk.hover = tk.hoverBeside = null;
  tk.place();
}

/** The station tool's click made by touch: the confirm, or a tap that places at once. */
export async function touchStation(tk: Tools, e: MapMouseEvent) {
  const placed = stationClick(tk, e);
  // (a first end on open ground places nothing yet: its ring and tag stay)
  if (freeStarted()) tk.place();
  else dropHover(tk);
  await placed;
  tk.place();
}

/** The bar's confirm, or a second tap on the point: what a click there does. */
export async function touchConfirm(tk: Tools) {
  const t = tool.peek(), at = tk.touchAt, d = tk.drawTool(t);
  if (d) return d.confirm();
  if (t === "track") {
    const from = tk.start;
    if (!from || !at || tk.placing) return;
    tk.touchAt = null;
    const ev = evAt(tk, at);
    await tk.segmentClick(ev, tk.hover ?? tk.snap(ev.point.x, ev.point.y, ev.lngLat));
    // (a tap made meanwhile has a preview of its own)
    if (tk.touchAt) return;
    // refused: the end stays, to be moved or confirmed again
    if (tk.start === from) {
      tk.touchAt = at;
      tk.place();
    } else dropHover(tk);
  } else if (t === "station") {
    if (at) {
      tk.touchAt = null;
      tk.place();
      await touchStation(tk, evAt(tk, at));
    }
  } else if (t === "delete" && at) {
    tk.touchAt = null;
    await deleteClick(tk, evAt(tk, at));
  }
}

/** The bar's back button: a segment being drawn (start and waiting end) is dropped whole, the
 * tool staying on (T-1703); else the last segment is taken back (Backspace), else the start goes. */
export function touchBack(tk: Tools) {
  const d = tk.drawTool(tool.peek());
  if (d) return d.touchBack();
  if (tool.peek() !== "track") return touchStop(tk);
  if (tk.touchAt && tk.start) {
    tk.hover = null;
    tk.reset();
  } else if (tk.chain.length) void tk.takeBackSegment();
  else tk.reset();
}

/** The bar's stop button: the run ends (its placed track stays) or the placement is dropped; the tool stays on. */
export function touchStop(tk: Tools) {
  const t = tool.peek();
  if (tk.drawTool(t)) return tk.exit();
  // (a run ends after the taps still waiting, whose segments belong to it, T-4311)
  if (t === "track") return inClickOrder(() => { tk.hover = null; tk.reset(); });
  tk.touchAt = null;
  tk.hover = null;
  if (t === "station") {
    freeCancel(tk);
  }
  if (t === "delete") {
    tk.delHover = null;
    tk.clearPreview();
  }
  tk.place();
}

/** Dragging the handle moves the point being previewed; a tap on it confirms. */
export function dragHandle(tk: Tools, e: PointerEvent) {
  e.preventDefault();
  const el = tk.handle;
  el.setPointerCapture(e.pointerId);
  let moved = false;
  const move = (m: PointerEvent) => {
    const r = tk.map.getContainer().getBoundingClientRect();
    const x = m.clientX - r.left, y = m.clientY - r.top;
    if (!moved && Math.hypot(m.clientX - e.clientX, m.clientY - e.clientY) < 6) return;
    moved = true;
    const ll = tk.map.unproject([x, y]);
    tk.touchAt = { lng: ll.lng, lat: ll.lat };
    tk.move({ point: { x, y }, lngLat: ll, originalEvent: m } as unknown as MapMouseEvent);
  };
  const up = (u: PointerEvent) => {
    el.removeEventListener("pointermove", move);
    el.removeEventListener("pointerup", up);
    el.removeEventListener("pointercancel", up);
    suppressTap();
    // a tap on the handle is a second tap on the point
    if (!moved && u.type === "pointerup") void touchConfirm(tk);
  };
  el.addEventListener("pointermove", move);
  el.addEventListener("pointerup", up);
  el.addEventListener("pointercancel", up);
}

/** What the touch bar offers now; null hides it. */
export function touchState(tk: Tools): TouchCtl | null {
  if (!touchInput.peek()) return null;
  const t = tool.peek(), d = tk.drawTool(t);
  if (d) return d.touchState();
  if (t === "track" && tk.start) {
    const pv = tk.lastPreview;
    const bad = !!pv && !pv.ok && tk.previewKey === tk.wantKey && !tk.snapped;
    return { confirm: tk.touchAt ? !bad && !tk.placing : null, confirmTip: tr("tools.placeTrack"), back: !!tk.touchAt || tk.chain.length > 0, stopTip: tr("tools.stopDrawing") };
  }
  // T-3999: the first end of a station on open ground placed, the next tap its direction
  if (t === "station" && freeStarted()) return { confirm: null, confirmTip: tr("tools.placeStation"), back: false, stopTip: tr("tools.cancelStation") };
  if (t === "station" && tk.touchAt && tk.hover && tk.hover.kind !== "free") return { confirm: tk.shown?.ok !== false, confirmTip: tr("tools.placeStation"), back: false, stopTip: tr("tools.cancelStation") };
  if (t === "delete" && tk.touchAt && tk.delHover) return { confirm: true, confirmTip: tr("tools.remove"), back: false, stopTip: tr("tools.cancelRemove") };
  return null;
}

/** Half the square round the point that the figures leave clear, px: a finger's target, the drag ring's. */
const POINT_CLEAR_PX = 22;
/** What the figures keep off: every bar, button row and note over the map, each its own box so the narrow
 * icons at a side don't take the whole width from them. */
const FIGURES_CLEAR = ".map-top-left > *, .map-search, .map-sky, .map-top-notices > *, #tools > *, .tool-bar, .tool-bar-pop, .tool-chip, .blueprint-bar, .blueprint-levels, .map-zoom, .demand-stopped-note"; // i18n-ignore: code id

/** What the touch bar offers, and by the point being placed the tool's tag, its figures, clear of the finger
 * and the bars, and the drag handle. The bar's buttons stay in the note row (ui/ToolNotes.tsx). */
export function placeTouch(tk: Tools) {
  if (!tk.handle) return; // during construction
  const ctl = touchState(tk);
  const key = JSON.stringify(ctl);
  if (key !== tk.touchKey) {
    tk.touchKey = key;
    touchCtl.value = ctl;
  }
  const t = tool.peek(), d = tk.drawTool(t);
  const at = tk.touchAt ?? (t === "track" && tk.start ? tk.start : t === "station" ? freeFirst() : null) ?? d?.touchPoint?.() ?? null;
  const hidden = !!at && hiddenOnGlobe(at.lng, at.lat);
  const p = ctl && at && !hidden ? tk.map.project([at.lng, at.lat]) : null;
  const drag = p && tk.touchAt && t === "track";
  tk.handle.style.display = drag ? "" : "none";
  if (drag) tk.handle.style.transform = `translate(${Math.round(p.x)}px, ${Math.round(p.y)}px)`;
  if (ctl && hidden) tk.tag.style.display = "none";
  if (!p || tk.tag.style.display === "none") return;
  // off the side the track comes from: past a waiting end, away from the start (the ghost lies
  // between); at a run's new start, behind it, where the last segment came from (the next
  // segment usually goes on ahead, where the next tap will be)
  const from = tk.touchAt ? (t === "track" ? tk.start : null) : t === "track" ? tk.chain[tk.chain.length - 1] ?? null : null;
  const q = from && tk.map.project([from.lng, from.lat]);
  const above = !q ? true : tk.touchAt ? q.y > p.y : q.y < p.y;
  const box = tk.map.getContainer().getBoundingClientRect();
  const point: TagRect = { l: p.x - POINT_CLEAR_PX, t: p.y - POINT_CLEAR_PX, r: p.x + POINT_CLEAR_PX, b: p.y + POINT_CLEAR_PX };
  const boxes = (all: string) => [...document.querySelectorAll(all)].map((el) => el.getBoundingClientRect())
    .filter((r) => r.width > 0 && r.height > 0).map((r) => ({ l: r.left - box.left, t: r.top - box.top, r: r.right - box.left, b: r.bottom - box.top }));
  // where nothing is clear of every bar, the finger's own buttons still stay in sight
  const [x, y] = placeMapTagRect(p.x, p.y, tk.tag.offsetWidth, tk.tag.offsetHeight, tk.overlay.cssW, tk.overlay.cssH, above,
    [point, ...boxes(FIGURES_CLEAR)], [point, ...boxes(".touch-bar")]);
  tk.tag.style.transform = `translate(${x}px, ${y}px)`; // i18n-ignore (CSS)
}
