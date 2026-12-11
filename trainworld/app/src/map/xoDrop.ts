// T-6127 / T-5834: hover and click a proposed blueprint auto crossover in Edit stops to drop it for this line.

import { t as tr } from "../i18n";
import { lineDraft, tool } from "../game/ui";
import { gameStamp, queryClock } from "../workers/clockClient";
import { clickWorld } from "./clickMap";
import { pointerLocal } from "./pick";
import { TRACK_EDGE_PX } from "./toolParts";
import { edgeById } from "./trackSnap";
import { drawnLines, railHit, strokesFromDrawn } from "./trackStrokes";
import type { Tools } from "./tools";

export interface DroppableXo {
  edge: number;
  at: [number, number];
}

let cache: { line: number; version: number; game: number; items: DroppableXo[] } | null = null;
let asking: { line: number; version: number; game: number } | null = null;
let hovered: { edge: number; line: number; version: number; game: number } | null = null;
let lastPtr: { px: number; py: number } | null = null;
let tag: HTMLDivElement | null = null;

function tagEl(tk: Tools): HTMLDivElement {
  if (!tag) {
    tag = document.createElement("div");
    tag.className = "tool-tag stop-tag";
    tag.style.display = "none";
    tk.map.getContainer().appendChild(tag);
  }
  return tag;
}

function droppableEdges(tk: Tools, line: number, version: number, game: number): DroppableXo[] | null {
  if (cache && cache.line === line && cache.version === version && cache.game === game) return cache.items;
  if (asking && asking.line === line && asking.version === version && asking.game === game) return null;
  const req = { line, version, game };
  asking = req;
  void queryClock({ what: "droppableCrossovers", line }).then((data) => {
    if (asking === req) asking = null;
    if (game !== gameStamp.peek() || clickWorld()?.version !== version) return;
    if (tool.peek() !== "line" || lineDraft.peek().line !== line) return;
    const items: DroppableXo[] = [];
    if (data) {
      for (let i = 0; i + 2 < data.length; i += 3) items.push({ edge: data[i], at: [data[i + 1], data[i + 2]] });
    }
    cache = { line, version, game, items };
    if (lastPtr && !tk.busStops?.active) xoHover(tk, lastPtr.px, lastPtr.py);
  }).catch(() => {
    if (asking === req) asking = null;
  });
  return null;
}

/** The droppable auto crossover under screen point `(px, py)` for the line being edited, else null. */
export function xoAt(tk: Tools, px: number, py: number): DroppableXo | null {
  const line = lineDraft.peek().line, w = clickWorld(), n = tk.pickNet, game = gameStamp.peek();
  if (line === null || !w || !n || !tk.stops?.hasLine()) return null;
  const items = droppableEdges(tk, line, w.version, game);
  if (!items?.length) return null;
  const at = pointerLocal(tk.overlay, px, py);
  if (!at) return null;
  const unit = at[2] / 1.25, laneOffPx = tk.overlay.renderer.laneOffPx;
  const byId = edgeById(tk, w);
  let best = Infinity, hit: DroppableXo | null = null;
  for (const item of items) {
    const e = byId.get(item.edge), pts = n.edgePts.get(item.edge);
    if (!e || !pts || pts.length < 6) continue;
    const r = railHit(pts, e, at[0], at[1], unit, laneOffPx);
    if (!r || r.px > TRACK_EDGE_PX || r.px >= best) continue;
    best = r.px;
    hit = item;
  }
  return hit;
}

function drawXoPreview(tk: Tools, edge: number) {
  const n = tk.pickNet;
  const pts = n?.edgePts.get(edge), d = n?.edgeDraw?.get(edge);
  const strokes: { pts: Float32Array; lane: number | Uint8Array }[] = [];
  if (d) {
    const lines = drawnLines(d);
    const lane = lines.length === 1 ? d.lane : 0;
    for (const l of lines) if (l.length >= 6) strokes.push({ pts: l, lane });
  } else if (pts && pts.length >= 6) {
    strokes.push({ pts, lane: 0 });
  }
  tk.overlay.renderer.setPreview(strokes.length ? strokesFromDrawn(strokes, true, false) : null);
  tk.overlay.invalidate();
}

/** Hover a droppable auto crossover in Edit stops: red preview stroke, pointer cursor and "Remove crossover" tag. */
export function xoHover(tk: Tools, px: number, py: number) {
  lastPtr = { px, py };
  const hit = xoAt(tk, px, py);
  if (hit === null) {
    if (tag) tag.style.display = "none";
    if (hovered) {
      hovered = null;
      tk.clearPreview();
    }
    return;
  }
  const edge = hit.edge;
  const line = lineDraft.peek().line!, version = clickWorld()!.version, game = gameStamp.peek();
  if (!hovered || hovered.edge !== edge || hovered.line !== line || hovered.version !== version || hovered.game !== game) {
    hovered = { edge, line, version, game };
    drawXoPreview(tk, edge);
  }
  tk.map.getCanvas().style.cursor = "pointer";
  const el = tagEl(tk);
  el.textContent = tr("tools.removeWhat", { what: tr("trackInspector.kind", { kind: "crossover" }) });
  el.style.display = "";
  el.style.transform = `translate(${Math.round(px + 14)}px, ${Math.round(py + 12)}px)`;
}

/** Clear the crossover drop hover, tag and shared red preview. */
export function clearXoHover(tk: Tools, resetCursor = false) {
  lastPtr = null;
  if (tag) tag.style.display = "none";
  if (!hovered) return;
  hovered = null;
  tk.clearPreview();
  if (resetCursor && tool.peek() === "line") tk.map.getCanvas().style.cursor = "crosshair";
}

export function hasXoHover(): boolean {
  return hovered !== null;
}

export function xoHoverVersion(): number | null {
  return hovered?.version ?? null;
}
