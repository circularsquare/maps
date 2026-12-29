// Moving what is drawn over the map in screen space (tool marks, ghosts, rings, tags at a place,
// markers and names) to where its place is on the screen (T-1777). Every placer that projects a
// map point goes through `placeAt`. Mark content goes through `keepKids` or `keepHtml` so camera
// frames can change geometry and text without replacing live rows or restarting animations.
//
// A point with no place on the screen projects to NaN (the far side of the globe, `mercToCss`). The
// browser refuses a NaN transform and keeps the element where it last was, so it stays put on the
// screen while the map moves under it; NaN also passes every "is it off the screen" comparison. Here
// such an element is hidden (visibility, so the callers' own display switching is untouched) until
// its point is on the globe's near side again.

import type { Map as MlMap } from "maplibre-gl";

export function keepKids(parent: Element, next: readonly Node[]) {
  const kids = parent.childNodes;
  for (const [i, node] of next.entries()) {
    const old = kids[i];
    if (!old) parent.appendChild(node);
    else if (old.isEqualNode(node)) continue;
    else if (old instanceof Text && node instanceof Text) old.data = node.data;
    else if (old instanceof Element && node instanceof Element &&
        old.nodeName === node.nodeName && old.namespaceURI === node.namespaceURI) {
      for (const name of old.getAttributeNames()) {
        if (!node.hasAttribute(name)) old.removeAttribute(name);
      }
      for (const { name, value } of node.attributes) {
        if (old.getAttribute(name) !== value) old.setAttribute(name, value);
      }
      keepKids(old, Array.from(node.childNodes));
    } else old.replaceWith(node);
  }
  while (kids.length > next.length) parent.lastChild!.remove();
}

let template: HTMLTemplateElement | undefined;
export function keepHtml(svg: SVGElement, html: string) {
  template ??= document.createElement("template");
  template.innerHTML = `<svg>${html}</svg>`;
  keepKids(svg, Array.from(template.content.firstElementChild!.childNodes));
}

type Placed = HTMLElement | SVGElement;
// Repeated pans must round from the full position, never from the last CSS pixel.
const positions = new WeakMap<Placed, { x: number; y: number; round: boolean; above: boolean }>();

/** An empty layer over the map for a tool's marks (style.css `.tool-marks`). */
export function marksLayer(map: MlMap): HTMLDivElement {
  const box = document.createElement("div");
  box.className = "tool-marks";
  map.getContainer().appendChild(box);
  return box;
}

/**
 * Move `el` to (x, y) CSS px in the map container, plus (dx, dy), rounded to whole px unless
 * `round` is false, writing only what changed. Hidden while (x, y) has no place on the screen.
 * Whether it shows.
 */
export function placeAt(el: Placed, x: number, y: number, dx = 0, dy = 0, round = true, above = false): boolean {
  const ok = Number.isFinite(x) && Number.isFinite(y);
  const vis = ok ? "" : "hidden";
  if (el.style.visibility !== vis) el.style.visibility = vis;
  if (!ok) return false;
  x += dx;
  y += dy;
  positions.set(el, { x, y, round, above });
  const px = round ? Math.round(x) : x, py = round ? Math.round(y) : y;
  const t = `translate(${px}px, ${py}px)` + (above ? " translateY(-100%)" : "");
  if (el.style.transform !== t) el.style.transform = t;
  return true;
}

/** (x, y) is within `pad` px of a `w` by `h` screen; false for a point with no place on it (NaN). */
export function onScreen(x: number, y: number, w: number, h: number, pad = 0): boolean {
  return x >= -pad && y >= -pad && x <= w + pad && y <= h + pad;
}

export function placeDirectionTag(tag: HTMLElement, x: number, y: number, tangent?: { dx: number; dy: number }) {
  // Half the gap gives the tip of the dotted line room to jitter across either axis.
  const gap = 12;
  const threshold = positions.get(tag)?.above ? -gap / 2 : gap / 2;
  const above = !!tangent && tangent.dx > threshold && tangent.dy > threshold;
  placeAt(tag, x, y, 14, above ? -gap : gap, true, above);
}

export function shiftPlaced(el: Placed, dx: number, dy: number) {
  const p = positions.get(el);
  if (p) placeAt(el, p.x, p.y, dx, dy, p.round, p.above);
}
