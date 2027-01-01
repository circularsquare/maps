// Shared visibility and breathing room for network annotations, and the pieces their tags share.
import { keepKids } from "./screenPlace";
import type { Map as MlMap } from "maplibre-gl";

export const MIN_LABEL_ZOOM = 12;
/** T-2926: a tram stop's name shows from here, a zoom after a station's */
export const TRAM_NAME_ZOOM = 13;
/** T-4080: a named bus stop's name shows from street zoom */
export const BUS_NAME_ZOOM = 14;
export function labelPadding(zoom: number): [number, number] {
  return zoom < 14 ? [24, 14] : [10, 6];
}

/** px from the pointer to a tag beside it (the hover tags of the track, the bubbles and the rest
 * tag, which sits flush against them). */
export const TAG_OFFSET_PX = 14;

export interface TagRect { l: number; t: number; r: number; b: number }
const TAG_PAD = 4;

/** Place a map hover tag (`tw` x `th`) near pointer `(px, py)` inside a `cw` x `ch` container,
 * preferring below-right (or above-right when `above` is true), clamped to the container and
 * shifted clear of any `avoid` boxes (such as `.blueprint-bar`, `.tool-bar`, or `.demand-stopped-note`). */
export function placeMapTagRect(
  px: number, py: number, tw: number, th: number, cw: number, ch: number,
  above = false, avoid: readonly TagRect[] = [], keep: readonly TagRect[] = [],
): [number, number] {
  const clampX = (x: number) => Math.max(TAG_PAD, Math.min(cw - TAG_PAD - tw, x));
  const clampY = (y: number) => Math.max(TAG_PAD, Math.min(ch - TAG_PAD - th, y));
  const xRight = px + TAG_OFFSET_PX, xLeft = px - 10 - tw;
  const yBelow = py + TAG_OFFSET_PX, yAbove = py - 10 - th;
  const prefX = xRight + tw <= cw - TAG_PAD ? xRight : clampX(xLeft);
  const prefY = above
    ? (yAbove >= TAG_PAD ? yAbove : clampY(yBelow))
    : (yBelow + th <= ch - TAG_PAD ? yBelow : clampY(yAbove));
  const overlaps = (x: number, y: number, b: TagRect) => x < b.r && x + tw > b.l && y < b.b && y + th > b.t;
  const clear = (x: number, y: number) => avoid.every((b) => !overlaps(x, y, b));
  if (!avoid.length || clear(prefX, prefY)) return [Math.round(prefX), Math.round(prefY)];
  const cands: [number, number][] = [
    [prefX, clampY(above ? yBelow : yAbove)],
    [clampX(xLeft), prefY],
    [clampX(xLeft), clampY(above ? yBelow : yAbove)],
  ];
  for (const b of avoid) {
    if (!overlaps(prefX, prefY, b)) continue;
    if (b.b + TAG_PAD + th <= ch - TAG_PAD) cands.push([prefX, b.b + TAG_PAD]);
    if (b.t - TAG_PAD - th >= TAG_PAD) cands.push([prefX, b.t - TAG_PAD - th]);
    if (b.l - TAG_PAD - tw >= TAG_PAD) cands.push([b.l - TAG_PAD - tw, prefY]);
    if (b.r + TAG_PAD + tw <= cw - TAG_PAD) cands.push([b.r + TAG_PAD, prefY]);
  }
  for (const [cx, cy] of cands) {
    const x = clampX(cx), y = clampY(cy);
    if (clear(x, y)) return [Math.round(x), Math.round(y)];
  }
  // boxes can close off every spot beside any one of them: against one across and another down, the nearest first
  const xs = [prefX, ...avoid.flatMap((b) => [b.l - TAG_PAD - tw, b.r + TAG_PAD])].map(clampX);
  const ys = [prefY, ...avoid.flatMap((b) => [b.t - TAG_PAD - th, b.b + TAG_PAD])].map(clampY);
  let best: [number, number] = [prefX, prefY], from = Infinity;
  for (const x of xs) {
    for (const y of ys) {
      const d = Math.hypot(x - prefX, y - prefY);
      if (d < from && clear(x, y)) [best, from] = [[x, y], d];
    }
  }
  // no spot clears everything: the boxes in `keep` alone
  if (from === Infinity && keep.length) return placeMapTagRect(px, py, tw, th, cw, ch, above, keep);
  return [Math.round(best[0]), Math.round(best[1])];
}

/** Place a visible map hover tag near `(px, py)` inside `box`, keeping it clear of `.blueprint-bar`, `.tool-bar`, and `.demand-stopped-note`. */
export function placeMapTag(tag: HTMLElement, box: HTMLElement, px: number, py: number, above = false, boxRect?: DOMRect) {
  const br = boxRect ?? box.getBoundingClientRect();
  const avoid: TagRect[] = [];
  for (const bar of box.querySelectorAll<HTMLElement>(".blueprint-bar, .tool-bar, .demand-stopped-note")) {
    const r = bar.getBoundingClientRect();
    if (r.width > 0 && r.height > 0) avoid.push({ l: r.left - br.left, t: r.top - br.top, r: r.right - br.left, b: r.bottom - br.top });
  }
  const [x, y] = placeMapTagRect(px, py, tag.offsetWidth, tag.offsetHeight, br.width, br.height, above, avoid);
  tag.style.transform = `translate(${x}px, ${y}px)`; // i18n-ignore (CSS)
}

/** A tag's lines: one div each for a string, an element as it is. */
export function tagLines(el: HTMLElement, lines: readonly (string | HTMLElement)[]) {
  keepKids(el, lines.map((s) => (typeof s === "string" ? Object.assign(document.createElement("div"), { textContent: s }) : s)));
}

/** Show `tip` (filled with `lines`) 4 px below `el`, or to its right, in `container`'s px. */
export function tipBeside(tip: HTMLElement, el: HTMLElement, container: HTMLElement, lines: readonly string[], side: "below" | "right") {
  tagLines(tip, lines);
  const r = el.getBoundingClientRect(), c = container.getBoundingClientRect();
  const [x, y] = side === "below" ? [r.left - c.left, r.bottom - c.top + 4] : [r.right - c.left + 4, r.top - c.top];
  tip.style.transform = `translate(${Math.round(x)}px, ${Math.round(y)}px)`;
  tip.style.display = "";
}

const BIN = 64;
/** Boxes (left, top, right, bottom) filed by the 64 px grid cells they touch, so a new box is tested
 * only against its neighbours (T-689: against every one placed took most of a zoom frame). */
export class BoxGrid {
  private cells = new Map<number, number[][]>();

  private each(r: number[], f: (cell: number) => boolean | void): boolean {
    for (let bx = Math.floor(r[0] / BIN); bx <= Math.floor(r[2] / BIN); bx++)
      for (let by = Math.floor(r[1] / BIN); by <= Math.floor(r[3] / BIN); by++) if (f(bx * 4096 + by)) return true;
    return false;
  }

  /** Whether `r` overlaps a box added. */
  hits(r: number[]): boolean {
    return this.each(r, (k) => this.cells.get(k)?.some((t) => r[0] < t[2] && r[2] > t[0] && r[1] < t[3] && r[3] > t[1]));
  }

  add(r: number[]) {
    this.each(r, (k) => {
      const b = this.cells.get(k);
      if (b) b.push(r);
      else this.cells.set(k, [r]);
    });
  }
}

/** The part of a map box (west, south, east, north in degrees) that is on screen in a `w` by `h`
 * map, kept `edge` px inside it, as px: left, right, top, bottom. Nothing of it is on screen when
 * `left > right` or `top > bottom`. */
export function screenBounds(map: MlMap, box: readonly [number, number, number, number], w: number, h: number, edge: number) {
  const [x0, y0, x1, y1] = box;
  const corners = [[x0, y0], [x1, y0], [x0, y1], [x1, y1]].map(([x, y]) => map.project([x, y]));
  return {
    left: Math.max(edge, Math.min(...corners.map((p) => p.x))),
    right: Math.min(w - edge, Math.max(...corners.map((p) => p.x))),
    top: Math.max(edge, Math.min(...corners.map((p) => p.y))),
    bottom: Math.min(h - edge, Math.max(...corners.map((p) => p.y))),
  };
}

export interface LabelFont { ctx: CanvasRenderingContext2D; h: number }
let fontCtx: CanvasRenderingContext2D | null | undefined;
let measuredFont = "", fontHeight = 0;
const widths = new Map<string, number>();
// A downloaded face can replace the fallback without changing the CSS font string.
if (typeof document !== "undefined") document.addEventListener("tw-fontchange", () => { measuredFont = ""; });

export function textWidth(font: LabelFont, text: string): number {
  const key = text.trim();
  let w = widths.get(key);
  if (w === undefined) {
    w = Math.round(font.ctx.measureText(key).width);
    if (widths.size >= 4096) widths.clear();
    widths.set(key, w);
  }
  return w;
}

/** The size of a map name from the canvas, not from the page: the first read of a new element's
 * offsetWidth forces a layout of every name (T-1505, T-2749). Null where the canvas cannot say. */
export function labelFont(plane: HTMLElement): LabelFont | null {
  if (fontCtx === undefined) fontCtx = document.createElement("canvas").getContext("2d");
  if (!fontCtx) return null;
  const cs = getComputedStyle(plane);
  const ui = parseFloat(getComputedStyle(document.documentElement).getPropertyValue("--ui")) || 1;
  const font = `${12 * ui}px ${cs.fontFamily}`;
  if (font !== measuredFont) {
    measuredFont = fontCtx.font = font;
    widths.clear();
    const m = fontCtx.measureText("Hg"); // i18n-ignore: diagnostics, not shown to players
    fontHeight = m.fontBoundingBoxAscent + m.fontBoundingBoxDescent;
  }
  const h = parseFloat(cs.lineHeight) || fontHeight;
  return Number.isFinite(h) && h > 0 ? { ctx: fontCtx, h: Math.round(h) } : null;
}

/** From a bubble's middle to its name, and the room kept around a bubble, px (style-main.css `.city-pick`). */
const NAME_FROM = 13, DOT_ROOM = 10;

export function placeNames<T extends { el: HTMLElement; w: number; h: number }>(
  picks: T[], project: (p: T) => { x: number; y: number } | null, W: number, H: number, controls = 0,
) {
  const taken = new BoxGrid();
  const shown = picks.flatMap((p) => {
    const q = project(p);
    const on = !!q && q.x > -DOT_ROOM && q.y > -DOT_ROOM && q.x < W + DOT_ROOM && q.y < H + DOT_ROOM;
    if (p.el instanceof HTMLButtonElement) {
      // Off-screen buttons must stay reachable by Tab.
      if (!on) p.el.style.transform = "translate(-9999px, -9999px)"; // i18n-ignore (CSS)
    } else p.el.hidden = !on;
    if (!on) return [];
    const x = Math.round(q.x), y = Math.round(q.y);
    p.el.style.transform = `translate(${x}px, ${y}px)`; // i18n-ignore (CSS)
    taken.add([x - DOT_ROOM, y - DOT_ROOM, x + DOT_ROOM, y + DOT_ROOM]);
    return [{ p, x, y }];
  });
  for (const { p, x, y } of shown) {
    const box = (side: string) => {
      const l = side === "right" ? x + NAME_FROM : side === "left" ? x - NAME_FROM - p.w : x - p.w / 2;
      const t = side === "below" ? y + NAME_FROM : side === "above" ? y - NAME_FROM - p.h : y - p.h / 2;
      return [l, t, l + p.w, t + p.h];
    };
    const fits = (side: string) => { const b = box(side); return b[0] >= 0 && b[1] >= 0 && b[2] <= W - controls && b[3] <= H && !taken.hits(b); };
    const side = ["right", "left", "below", "above"].find(fits);
    if (side) taken.add(box(side));
    p.el.dataset.name = side ?? "hover";
  }
  return shown;
}
