// T-3979 / T-3859: Draw platform polygon gesture for the station tool ("draw" template).
// Click corners around or between tracks; click the first corner, double-click, or press Enter to close and place
// (compiled to ordinary PlatformAt::On records by TrackApi::add_drawn_platform). Backspace or right-click removes
// the last corner; Escape drops the polygon in progress, then leaves the station tool.

import type { MapMouseEvent } from "maplibre-gl";
import { lngLatToPack, packToLngLat } from "../game/coords";
import { length, moneyShort } from "../game/format";
import { describeIssues } from "../game/issues";
import { shadeColours } from "../game/shades";
import { DRAW_PLATFORM_ENABLED, stationKind, stationTemplate, tool } from "../game/ui";
import { edit, say, world } from "../game/world";
import { t as tr } from "../i18n";
import { PICK_COL, STATION_PICK_HEADER, STATION_PICK_STRIDE } from "../workers/infoRows";
import { playBuild } from "./buildSound";
import { nameFor, nameLater, placedSay } from "./stationTool";
import { touchInput, type TouchCtl } from "./touch";
import type { Tools } from "./tools";

type Pt = { x: number; y: number };
type ShowTag = (content: string | (string | Node)[], bad: boolean, x: number, y: number) => void;

const CLOSE_PX = 12;
const TOUCH_CLOSE_PX = 20;
const MAX_CORNERS = 24;

let pts: Pt[] = [];
let atPx: [number, number] | null = null;
let at: Pt | null = null;
let nearFirst = false;
let busy = false;
let asked = "";
let ans: { key: string; ok: boolean; why: string; cost: number; pick?: number[] } | null = null;
let svg: SVGSVGElement | null = null;

/** Whether the station tool is currently in Draw platform polygon mode. */
export function drawPlatformMode(): boolean {
  return DRAW_PLATFORM_ENABLED && tool.peek() === "station" && stationTemplate.peek() === "draw" && (stationKind.peek() === "rail" || stationKind.peek() === "tram");
}

export const drawStarted = () => pts.length > 0;

function flat(list: Pt[]): number[] {
  return list.flatMap((p) => [p.x, p.y]);
}

function toPx(tk: Tools, p: Pt): [number, number] {
  const q = tk.map.project(packToLngLat(p.x, p.y));
  return [q.x, q.y];
}

function isNearFirst(tk: Tools, px: number, py: number, tol = CLOSE_PX): boolean {
  if (pts.length < 3) return false;
  const [x, y] = toPx(tk, pts[0]);
  return Math.hypot(x - px, y - py) <= tol;
}

function previewPts(): Pt[] | null {
  if (nearFirst && pts.length >= 3) return pts;
  if (pts.length >= 2 && at && !touchInput.peek()) return [...pts, at];
  if (pts.length >= 3) return pts;
  return null;
}

function previewKey(list: Pt[]): string {
  return `${flat(list).map((v) => Math.round(v * 2) / 2).join()}:${world.peek()?.version}`;
}

function ask(tk: Tools) {
  const list = previewPts();
  if (!list) {
    asked = "";
    ans = null;
    return;
  }
  const key = previewKey(list);
  if (asked === key) return;
  asked = key;
  tk.client.checkStation({ kind: "drawn", corners: flat(list) }, 0, (ok, issues, cost, pick) => {
    ans = { key, ok, why: ok ? "" : describeIssues(issues, undefined, undefined, true) || tr("tools.cannotPlace"), cost, pick };
    if (drawPlatformMode()) tk.place();
  });
}

function ensureSvg(tk: Tools): SVGSVGElement {
  if (!svg || !svg.isConnected) {
    svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("class", "platform-draw");
    svg.style.cssText = "position:absolute;left:0;top:0;overflow:visible;display:none;pointer-events:none";
    tk.box.insertBefore(svg, tk.box.firstChild);
  }
  return svg;
}

export function hideDrawPlatform() {
  if (svg) svg.style.display = "none";
}

/** Drop the polygon in progress and reset preview state. */
export function drawCancel(tk?: Tools) {
  pts = [];
  atPx = null;
  at = null;
  nearFirst = false;
  asked = "";
  ans = null;
  hideDrawPlatform();
  if (tk && tk.map.getCanvas().style.cursor === "pointer") tk.map.getCanvas().style.cursor = "";
}

/** Pointer left the map canvas: hide the dangling ghost edge and hover tag. */
export function drawLeave(tk: Tools) {
  atPx = null;
  at = null;
  nearFirst = false;
  tk.place();
}

/** Remove the last placed corner. */
export function drawBack(tk: Tools) {
  if (busy || !pts.length) return;
  pts.pop();
  nearFirst = atPx ? isNearFirst(tk, atPx[0], atPx[1]) : false;
  ask(tk);
  tk.place();
}

export function drawMove(tk: Tools, e: MapMouseEvent) {
  atPx = [e.point.x, e.point.y];
  nearFirst = isNearFirst(tk, e.point.x, e.point.y);
  at = nearFirst ? pts[0] : lngLatToPack(e.lngLat.lng, e.lngLat.lat);
  const cur = nearFirst ? "pointer" : "crosshair";
  if (tk.map.getCanvas().style.cursor !== cur) tk.map.getCanvas().style.cursor = cur;
  ask(tk);
  tk.place();
}

export function drawClick(tk: Tools, e: MapMouseEvent) {
  if (busy) return;
  if (e.originalEvent.detail >= 2) {
    // the first click of the double-click placed a corner already
    if (pts.length >= 3) void drawFinish(tk);
    return;
  }
  if (isNearFirst(tk, e.point.x, e.point.y)) {
    void drawFinish(tk);
    return;
  }
  if (pts.length >= MAX_CORNERS) return;
  pts.push(lngLatToPack(e.lngLat.lng, e.lngLat.lat));
  atPx = [e.point.x, e.point.y];
  at = pts[pts.length - 1];
  nearFirst = false;
  ask(tk);
  tk.place();
}

export function drawTap(tk: Tools, e: MapMouseEvent) {
  if (busy) return;
  if (isNearFirst(tk, e.point.x, e.point.y, TOUCH_CLOSE_PX)) {
    void drawFinish(tk);
    return;
  }
  if (pts.length >= MAX_CORNERS) return;
  pts.push(lngLatToPack(e.lngLat.lng, e.lngLat.lat));
  atPx = null;
  at = null;
  nearFirst = false;
  ask(tk);
  tk.place();
}

export function drawKey(tk: Tools, e: KeyboardEvent): boolean {
  if (e.key === "Escape") {
    if (pts.length) {
      drawCancel(tk);
      tk.place();
    } else tk.exit();
    return true;
  }
  if (e.key === "Backspace" || e.key === "Delete") {
    if (pts.length) {
      drawBack(tk);
      return true;
    }
    return false;
  }
  if (e.key === "Enter") {
    if (pts.length >= 3) {
      void drawFinish(tk);
      return true;
    }
    return false;
  }
  return false;
}

/** Close the polygon and send `addStation` (`kind: "drawn"`). Refusal keeps the corners so the player can adjust. */
export async function drawFinish(tk: Tools) {
  if (busy || pts.length < 3) return;
  busy = true;
  try {
    const corners = flat(pts);
    const cx = pts.reduce((s, p) => s + p.x, 0) / pts.length;
    const cy = pts.reduce((s, p) => s + p.y, 0) / pts.length;
    const ll = packToLngLat(cx, cy);
    const sp = tk.map.project(ll);
    const naming = nameLater(tk, () => nameFor(tk, sp.x, sp.y));
    const r = await edit({ op: "addStation", at: { kind: "drawn", corners }, platform: 0, name: "", ticket: naming.ticket }, true, true, "click");
    naming.placed(r.ok);
    if (r.ok) {
      playBuild("station");
      placedSay(tk, ll, naming.name);
      drawCancel(tk);
    } else if (r.issues.length) {
      say(describeIssues(r.issues, undefined, undefined, true) || tr("tools.cannotPlace"), true);
    } else {
      say(tr("tools.cannotPlace"), true);
    }
    tk.place();
  } finally {
    busy = false;
  }
}

export function drawTouchState(): TouchCtl | null {
  if (!touchInput.peek() || !pts.length) return null;
  const list = previewPts();
  const a = list && ans?.key === previewKey(list) ? ans : null;
  const staleBad = !a && !!list && !!ans && !ans.ok;
  return {
    confirm: pts.length >= 3 && !busy ? (a ? a.ok !== false : !staleBad) : null,
    confirmTip: tr("tools.placeStation"),
    back: true,
    stopTip: tr("tools.cancelStation"),
  };
}

export function drawTouchPoint(): { lng: number; lat: number } | null {
  const p = pts[pts.length - 1];
  if (!p) return null;
  const [lng, lat] = packToLngLat(p.x, p.y);
  return { lng, lat };
}

/** Draw the polygon outline, corner handles, live matched-track preview, and cursor tag. */
export function drawPlace(tk: Tools, showTag: ShowTag) {
  const el = ensureSvg(tk);
  const ink = shadeColours().stationInk;
  const xy = pts.map((p) => toPx(tk, p));
  const f = (v: number) => v.toFixed(1);
  const list = previewPts();
  const a = list && ans?.key === previewKey(list) ? ans : null;
  const staleBad = !a && !!list && !!ans && !ans.ok;
  const bad = (!!a && !a.ok) || staleBad;
  const edge = bad ? "var(--bad, #d33)" : ink;
  const parts: string[] = [];

  if (xy.length) {
    const d = xy.map(([x, y], i) => `${i ? "L" : "M"}${f(x)} ${f(y)}`).join("");
    const cursor = at && !touchInput.peek() ? toPx(tk, at) : null;
    if (nearFirst && xy.length >= 3) {
      parts.push(`<path d="${d}Z" style="fill:#f9f7f3;fill-opacity:.3;stroke:${edge};stroke-width:2px;stroke-linejoin:round"/>`);
    } else {
      if (cursor && xy.length >= 2) {
        parts.push(`<path d="${d}L${f(cursor[0])} ${f(cursor[1])}Z" style="fill:#f9f7f3;fill-opacity:.25;stroke:none"/>`);
      } else if (xy.length >= 3) {
        parts.push(`<path d="${d}Z" style="fill:#f9f7f3;fill-opacity:.25;stroke:none"/>`);
      }
      if (xy.length >= 2) {
        parts.push(`<path d="${d}" style="fill:none;stroke:${edge};stroke-width:2px;stroke-linejoin:round"/>`);
      }
      if (cursor) {
        const [lx, ly] = xy[xy.length - 1];
        parts.push(`<path d="M${f(lx)} ${f(ly)}L${f(cursor[0])} ${f(cursor[1])}" style="fill:none;stroke:${edge};stroke-width:2px;stroke-dasharray:5 4"/>`);
        if (xy.length >= 2) {
          parts.push(`<path d="M${f(cursor[0])} ${f(cursor[1])}L${f(xy[0][0])} ${f(xy[0][1])}" style="fill:none;stroke:${edge};stroke-width:1.5px;stroke-opacity:.5;stroke-dasharray:3 4"/>`);
        }
      }
    }
  }

  // Live matched-track preview segments & direction chevrons from TrackApi::drawn_platform_pick
  if (a?.ok && a.pick && a.pick.length >= STATION_PICK_HEADER + STATION_PICK_STRIDE) {
    const pick = a.pick;
    const c = 4;
    for (let k = STATION_PICK_HEADER; k + STATION_PICK_STRIDE - 1 < pick.length; k += STATION_PICK_STRIDE) {
      const [x0, y0] = tk.screen(pick[k + PICK_COL.x0], pick[k + PICK_COL.y0]);
      const [x1, y1] = tk.screen(pick[k + PICK_COL.x1], pick[k + PICK_COL.y1]);
      const way = pick[k + PICK_COL.way], st = pick[k + PICK_COL.state];
      let d = `M${f(x0)} ${f(y0)}L${f(x1)} ${f(y1)}`;
      const mx = (x0 + x1) / 2, my = (y0 + y1) / 2;
      const dx = x1 - x0, dy = y1 - y0, l = Math.hypot(dx, dy) || 1;
      const ux = dx / l, uy = dy / l;
      for (const s of way === 3 ? [1, -1] : way === 2 ? [-1] : [1]) {
        const tx = mx + ux * s * c, ty = my + uy * s * c;
        d += `M${f(tx - ux * s * c * 2 - uy * c)} ${f(ty - uy * s * c * 2 + ux * c)}L${f(tx)} ${f(ty)}L${f(tx - ux * s * c * 2 + uy * c)} ${f(ty - uy * s * c * 2 - ux * c)}`;
      }
      const stroke = st === 1 ? "#1c4fb8" : st === 2 ? "#2a8a4a" : "#888";
      parts.push(`<path d="${d}" style="fill:none;stroke:${stroke};stroke-width:2.5px;stroke-linecap:round;stroke-linejoin:round"/>`);
    }
  }

  xy.forEach(([x, y], i) => {
    const hot = nearFirst && i === 0;
    parts.push(`<circle cx="${f(x)}" cy="${f(y)}" r="${hot ? 7 : 5}" style="fill:#fff;stroke:${edge};stroke-width:2.5px"/>`);
  });

  el.style.display = "";
  el.setAttribute("width", String(tk.overlay.cssW));
  el.setAttribute("height", String(tk.overlay.cssH));
  el.innerHTML = parts.join("");

  if (!atPx || touchInput.peek()) {
    tk.tag.style.display = "none";
    return;
  }
  const row = (text: string, isBad = false) => Object.assign(document.createElement("div"), { textContent: text, className: isBad ? "bad" : "" });
  const rows: HTMLDivElement[] = [];
  if (!pts.length) {
    rows.push(row(tr("stationDraw.start", { touch: false })));
  } else if (nearFirst) {
    rows.push(row(tr("stationDraw.clickClose")));
  }
  if (a) {
    if (!a.ok) {
      rows.push(row(a.why, true));
    } else if (a.pick && a.pick.length >= STATION_PICK_HEADER) {
      let served = 0;
      for (let k = STATION_PICK_HEADER; k + STATION_PICK_STRIDE - 1 < a.pick.length; k += STATION_PICK_STRIDE) if (a.pick[k + PICK_COL.state] === 1 || a.pick[k + PICK_COL.state] === 2) served++;
      rows.push(row(tr("stationDraw.summary", { length: length(a.pick[0]), tracks: served || Math.round(a.pick[1]), cost: moneyShort(a.cost * 1e6) })));
      if (pts.length >= 3 && !nearFirst) rows.push(row(tr("stationDraw.closeHint")));
    }
  } else if (staleBad) {
    rows.push(row(ans!.why, true));
  }
  if (rows.length) showTag(rows, rows.every((r) => r.className === "bad"), atPx[0], atPx[1]);
  else tk.tag.style.display = "none";
}
