// Hovering the demand views' discs (T-097): a small tag by the pointer with the number of people
// in the bubble under it. Each view registers a finder; the topmost layer's answer wins.

import type { Map as MlMap } from "maplibre-gl";
import { DISC } from "../workers/commutersProtocol";
import { toLocal, unitPerPxAt, type Anchor } from "./geo";
import { hoverHeld } from "../game/blurHold";
import { hoverOnly } from "./pick";
import { touchInput } from "./touch";
import { travelOpen, travelTag } from "./travelState";
import { restHolds } from "./hoverRest";
import { bubblePad, setPointerDisc, type DiscHit } from "./hovered";
import { placeMapTag } from "./labelLayout";
import { safeHoverHtml } from "./hoverHtml";

/** Where the pointer is on the ground. Each disc set is in the local units of its own draw anchor
 * (T-317, map/geo.ts), so a finder turns the pointer into those (`discAt`). */
export interface Pointer {
  lng: number;
  lat: number;
  /** local units per CSS px at the current zoom; without it discs have no minimum pick radius */
  lpx?: number;
}
/** A disc drawn smaller than this radius (CSS px) is still hit within it (T-566); a finger's is wider. */
const MIN_PICK_PX = 8, TOUCH_PICK_PX = 16;
/** A finder gets the pointer and answers the tag's lines, or null. */
export type Finder = (p: Pointer) => string[] | null;
const finders: { order: number; f: Finder; tagOnly: boolean }[] = [];

/** Higher `order` is drawn higher and asked first. `tagOnly`: a click there is not the finder's (marks
 * drawn under the network, the real stations' dots, T-3802). */
export function addFinder(order: number, f: Finder, tagOnly = false) {
  finders.push({ order, f, tagOnly });
  finders.sort((a, b) => b.order - a.order);
}

/** The topmost disc of a set (drawn last, built relative to anchor `a`) containing the pointer,
 * or -1; radii times `scale`. A disc drawn under the least pick radius counts as that wide, unless the
 * topmost disc containing the pointer is drawn above it; where those wider areas overlap the
 * nearest centre wins (T-566). */
export function discAt(discs: Float32Array | null, p: Pointer, a: Anchor, scale = 1): number {
  const i = discIn(discs, p, a, scale);
  if (asking && i >= 0) found = { discs: discs!, i };
  return i;
}

/** The disc a finder last found while `hoverAt` asked it: which one its answer is about (T-730). */
let asking = false;
let found: DiscHit | null = null;
let answered: DiscHit | null = null;

/** The disc the last `hoverAt` answered for, or null (an answer without a disc: an airport badge). */
export function hoverDisc(): DiscHit | null {
  return answered;
}

function discIn(discs: Float32Array | null, p: Pointer, a: Anchor, scale: number): number {
  if (!discs) return -1;
  const [x, y] = toLocal(p.lng, p.lat, a);
  const n = discs.length / DISC, minR = (p.lpx ?? 0) * (touchInput.peek() ? TOUCH_PICK_PX : MIN_PICK_PX), pad = (p.lpx ?? 0) * bubblePad.px;
  let top = -1;
  for (let i = n - 1; i >= 0; i--) {
    const dx = discs[i * DISC] - x, dy = discs[i * DISC + 1] - y, r = discs[i * DISC + 2] * scale + pad;
    if (dx * dx + dy * dy <= r * r) {
      top = i;
      break;
    }
  }
  if (!minR) return top;
  let best = top, bestD = Infinity;
  for (let i = n - 1; i > top; i--) {
    const r = discs[i * DISC + 2] * scale + pad;
    if (!(discs[i * DISC + 2] > 0) || r >= minR || !(discs[i * DISC + 6] > 0)) continue;
    const dx = discs[i * DISC] - x, dy = discs[i * DISC + 1] - y, d = dx * dx + dy * dy;
    if (d <= minR * minR && d < bestD) (best = i), (bestD = d);
  }
  return best;
}

/** Pointer (CSS px in the map) to a place on the ground. */
export function pointerAt(map: MlMap, px: number, py: number): Pointer {
  const ll = map.unproject([px, py]);
  return { lng: ll.lng, lat: ll.lat, lpx: unitPerPxAt(map.getZoom()) };
}

/** Points where something drawn above the discs is (the selected station, T-189): no disc there. */
export const hoverAbove: { at: ((px: number, py: number) => boolean) | null } = { at: null };

/** `under`: the bubble even beneath what is drawn above the discs (the resting hover's list, T-732).
 * `click`: asked for a click, so `tagOnly` finders are passed over. */
export function hoverAt(map: MlMap, px: number, py: number, under = false, click = false): string[] | null {
  answered = null;
  if (travelOpen.peek()) return click ? null : travelTag();
  if (!finders.length || (!under && hoverAbove.at?.(px, py))) return null;
  const p = pointerAt(map, px, py);
  asking = true;
  try {
    for (const { f, tagOnly } of finders) {
      if (click && tagOnly) continue;
      found = null;
      const t = f(p);
      if (t) {
        answered = found;
        return t;
      }
    }
  } finally {
    asking = false;
  }
  return null;
}

let redoHover: (() => void) | null = null;
/** Ask the finders again at the pointer's last place, when a tag showing is waiting on an answer that has landed (T-4606). */
export const refreshHover = () => redoHover?.();

/** The tag itself: one DOM element in the map, moved and filled on mouse moves. */
export function startHover(map: MlMap) {
  const tag = document.createElement("div");
  tag.className = "tool-tag demand-tag";
  tag.style.display = "none";
  map.getContainer().appendChild(tag);
  let last = "";
  let at: { px: number; py: number } | null = null;
  const hide = () => {
    at = null;
    tag.style.display = "none";
    last = "";
    setPointerDisc(null);
  };
  const show = (px: number, py: number, move?: MouseEvent) => hoverOnly(() => {
    at = { px, py };
    if (restHolds(px, py)) return; // on the way to the resting hover's list (T-732)
    if (move?.buttons) return hide();
    const t = hoverAt(map, px, py);
    if (!t) return hide();
    setPointerDisc(hoverDisc());
    const html = t.filter(Boolean).map((s) => (s.startsWith("<div") ? s : `<div>${s}</div>`)).join(""); // i18n-ignore
    if (html !== last) {
      tag.replaceChildren(safeHoverHtml(html));
      last = html;
    }
    tag.style.display = "";
    placeMapTag(tag, map.getContainer(), px, py);
  }, move);
  redoHover = () => { if (at && tag.style.display !== "none") show(at.px, at.py); };
  // after the move's other handlers, so a build tool's tag is up to date (main.ts, T-526)
  map.on("mousemove", (e) => queueMicrotask(() => show(e.point.x, e.point.y, e.originalEvent)));
  // A lower capacity tag is a DOM target even when an upper demand disc covers it. MapLibre
  // canvas events need not fire there, so use the actual pointer for those targets too.
  map.getContainer().addEventListener("mousemove", (e) => {
    if (!(e.target as HTMLElement | null)?.closest?.(".cap-mark")) return;
    const r = map.getContainer().getBoundingClientRect();
    show(e.clientX - r.left, e.clientY - r.top, e);
  });
  map.getContainer().addEventListener("mouseleave", () => hoverHeld() || hide());
  map.on("movestart", hide);
}
