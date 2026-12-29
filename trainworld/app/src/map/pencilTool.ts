import { computed, effect } from "@preact/signals";
import type { GeoJSONSource, Map as MlMap } from "maplibre-gl";
import { addLine, coordinates, drawings, encodeLine, eraseAt, erasing } from "../game/drawings";
import { lonNear } from "../game/frame";
import { hexOf } from "../game/palette";
import { display, tool } from "../game/ui";
import { saveSlotsState } from "../workers/clockClient";
import { firstSymbolId } from "./basemap";
import { DragDraw, type Point } from "./dragDraw";
import { simplifyLine } from "./geo";
import { styleUp } from "./styleReady";

export const showDrawings = computed(() => display.value.drawings && !saveSlotsState.value.viewing);
const INK = "drawings", LIVE = "drawing-live";

function rounded(points: Point[], zoom: number): Point[] {
  if (points.length < 3) return points;
  const limit = (5 * 360) / (512 * 2 ** zoom);
  const path = [points[0]];
  for (let i = 1; i < points.length - 1; i++) {
    const [x, y] = points[i];
    const ax = points[i - 1][0] - x, ay = points[i - 1][1] - y;
    const bx = points[i + 1][0] - x, by = points[i + 1][1] - y;
    // Mercator stretches latitude, so measure both legs in longitude-equivalent degrees.
    const cos = Math.cos(y * Math.PI / 180);
    const a = Math.hypot(ax, ay / cos), b = Math.hypot(bx, by / cos);
    const cut = Math.min(0.18 * Math.min(a, b), limit);
    if (!cut || ax * by === ay * bx) { path.push(points[i]); continue; }
    // Tight turns need more samples near the tip to avoid a visible flat edge.
    const steps = ax * bx + ay * by > 0 ? 8 : 3;
    for (let j = 0; j <= steps; j++) {
      const t = j / steps, u = (1 - t) ** 2 * cut / a, v = t * t * cut / b;
      path.push([x + u * ax + v * bx, y + u * ay + v * by]);
    }
  }
  path.push(points[points.length - 1]);
  return path;
}

// Unchanged strokes retain their identity across edits, undo and style reloads.
const paths = new WeakMap<number[], Point[]>();
function feature(line: number[], id: number, map: MlMap) {
  let path = paths.get(line);
  if (!path) {
    path = rounded(coordinates(line), map.getZoom());
    paths.set(line, path);
  }
  return { type: "Feature" as const, id, properties: { colour: hexOf(line[0]) }, geometry: { type: "LineString" as const, coordinates: path } };
}

export class PencilTool {
  private drag: DragDraw;
  private line: Point[] = [];
  private kept: number[] = [];
  private removed = new Set<number>();
  private last: Point | null = null;

  constructor(private map: MlMap) {
    this.drag = new DragDraw(map, {
      active: () => tool.value === "draw",
      start: p => this.move(p),
      move: p => this.move(p),
      finish: p => this.finish(p),
      cancel: () => this.reset(),
    });
    effect(() => {
      if (!showDrawings.value && tool.value === "draw") tool.value = "select";
      if (tool.value !== "draw") erasing.value = false;
    });
    effect(() => this.paint());
    map.on("style.load", () => { this.paint(); this.preview(); });
  }

  cancel() { return this.drag.cancel(); }

  private source(id: string, features: ReturnType<typeof feature>[]) {
    const map = this.map;
    if (!styleUp(map)) return;
    const data = { type: "FeatureCollection" as const, features };
    const src = map.getSource<GeoJSONSource>(id);
    if (src) src.setData(data);
    else if (features.length) {
      map.addSource(id, { type: "geojson", data, tolerance: 0 });
      map.addLayer({
        id, type: "line", source: id,
        layout: { "line-cap": "round", "line-join": "round" },
        paint: { "line-color": ["get", "colour"], "line-width": 3,
          "line-opacity": ["case", ["boolean", ["feature-state", "removed"], false], 0, 0.7] },
      }, firstSymbolId(map));
    }
  }

  private paint() {
    this.source(INK, showDrawings.value ? drawings.value.map((line, i) => feature(line, i, this.map)) : []);
  }

  private preview() {
    this.source(LIVE, this.kept.length >= 5 ? [feature(this.kept, 0, this.map)] : []);
  }

  /** The place at `p`, on the side of the line's point before it: over 180 a line runs on past it. */
  private ground(p: Point, before?: Point): Point {
    const { lng, lat } = this.map.unproject(p);
    return [before ? lonNear(lng, before[0]) : lng, lat];
  }

  private sample(p: Point) {
    if (this.last && this.last[0] === p[0] && this.last[1] === p[1]) return;
    this.last = p;
    this.line.push(this.ground(p, this.line.at(-1)));
    const xy = simplifyLine(this.line.flatMap(ll => { const { x, y } = this.map.project(ll); return [x, y]; }), 1);
    const points: Point[] = [];
    for (let i = 0; i < xy.length; i += 2) points.push(this.ground([xy[i], xy[i + 1]], points.at(-1)));
    this.kept = encodeLine(display.peek().drawColour, points);
  }

  private move(p: Point) {
    if (erasing.peek()) {
      if (!styleUp(this.map) || !this.map.getLayer(INK)) return;
      // Sample between events too, so a fast sweep still catches a narrow line.
      const [x, y] = this.last ?? p, dx = p[0] - x, dy = p[1] - y;
      const steps = Math.max(1, Math.ceil(Math.hypot(dx, dy) / 8));
      for (let i = 1; i <= steps; i++) {
        const a = x + dx * i / steps, b = y + dy * i / steps;
        for (const f of this.map.queryRenderedFeatures([[a - 8, b - 8], [a + 8, b + 8]], { layers: [INK] })) {
          if (typeof f.id !== "number" || this.removed.has(f.id)) continue;
          this.removed.add(f.id);
          this.map.setFeatureState({ source: INK, id: f.id }, { removed: true });
        }
      }
      this.last = p;
    } else {
      this.sample(p);
      this.preview();
    }
  }

  private reset() {
    this.line = [];
    this.kept = [];
    this.last = null;
    if (this.removed.size && styleUp(this.map) && this.map.getSource(INK)) this.map.removeFeatureState({ source: INK });
    this.removed.clear();
    this.preview();
  }

  private finish(p: Point) {
    if (erasing.peek()) {
      this.move(p);
      eraseAt(this.removed);
    } else {
      this.sample(p);
      addLine(this.kept);
    }
    this.reset();
  }
}
