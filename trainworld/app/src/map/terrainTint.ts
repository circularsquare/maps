import * as maplibregl from "maplibre-gl";
import type { Map as MlMap } from "maplibre-gl";
import { computed, effect } from "@preact/signals";
import { display, isBuildTool, mapShade, tool } from "../game/ui";
import { HEX_WIDTH, mercLat, terrainGrids, terrainVersion } from "../game/terrain";
import { timed } from "../game/stepTimes";
import { checkPatches } from "../game/worldDiff";
import { covers, paint, snapshot, stillGood, type Tint } from "./terrainPaint";
import { firstSymbolId } from "./basemap";
import { styleUp } from "./styleReady";

const ID = "terrain-tint";
/** below this a view is wider than the view fetch reaches, and a patch of tint would show its edge (T-2901) */
const MIN_ZOOM = 9;
/** the image covers the view and this much of its size again on each side, so a pan shows it */
const MARGIN = 0.5;
/** canvas pixels at most a side */
const MAX_PX = 2048;

const shown = computed(() => display.value.hillshade && isBuildTool(tool.value));

export function rasterBox(map: MlMap, margin: number, cellWidth = Infinity) {
  const box = map.getContainer();
  const b = map.getBounds();
  const nw = maplibregl.MercatorCoordinate.fromLngLat([b.getWest(), Math.min(85, b.getNorth())]);
  const se = maplibregl.MercatorCoordinate.fromLngLat([b.getEast(), Math.max(-85, b.getSouth())]);
  const dx = (se.x - nw.x) * margin, dy = (se.y - nw.y) * margin;
  const top = maplibregl.MercatorCoordinate.fromLngLat([0, 85]).y, bottom = maplibregl.MercatorCoordinate.fromLngLat([0, -85]).y;
  const x0 = nw.x - dx, x1 = se.x + dx, y0 = Math.max(top, nw.y - dy), y1 = Math.min(bottom, se.y + dy);
  const lonW = x0 * 360 - 180, lonE = x1 * 360 - 180;
  // about a screen pixel to an image pixel, so with linear resampling a hex's edge is a smooth diagonal at any zoom (T-2902)
  const fine = Math.min(MAX_PX, box.clientWidth * (1 + 2 * margin));
  // a hex under a pixel of the image has no shape to show: half the image, a quarter of the work
  const W = Math.max(1, Math.round(fine * cellWidth / (x1 - x0) < 1 ? fine / 2 : fine));
  const H = Math.max(1, Math.round(Math.min(MAX_PX, W * (y1 - y0) / (x1 - x0))));
  const view = { x0: nw.x, y0: nw.y, x1: se.x, y1: se.y };
  return { x0, y0, x1, y1, W, H, lonW, lonE, view };
}
export type RasterBox = ReturnType<typeof rasterBox>;

/** `under`: the layer it stays beneath, when that one is on the map. */
export function mapRaster(map: MlMap, id: string, sampling: "nearest" | "linear", under?: string) {
  const hide = () => {
    if (!styleUp(map)) return;
    if (map.getLayer(id)) map.removeLayer(id);
    if (map.getSource(id)) map.removeSource(id);
  };
  const draw = (box: RasterBox, px: Uint8ClampedArray<ArrayBuffer>) => {
    const { W, H, lonW, lonE, y0, y1 } = box;
    const coordinates: [[number, number], [number, number], [number, number], [number, number]] = [
      [lonW, mercLat(y0)], [lonE, mercLat(y0)], [lonE, mercLat(y1)], [lonW, mercLat(y1)],
    ];
    if (!map.getSource(id)) map.addSource(id, { type: "image", coordinates });
    if (!map.getLayer(id)) {
      const before = [under, "water_over_shade", "waterway"].find(k => k && map.getLayer(k)) ?? firstSymbolId(map);
      map.addLayer({
        id, type: "raster", source: id,
        paint: { "raster-resampling": sampling, "raster-fade-duration": 0, "raster-opacity": 1 },
      }, before);
    }
    // Hand over the exact pixels synchronously so hover and colour change together.
    (map.getSource(id) as maplibregl.ImageSource).updateImage({ image: new ImageData(px, W, H), coordinates });
  };
  return { hide, draw };
}

export function startTerrainTint(map: MlMap): () => void {
  const { draw } = mapRaster(map, ID, "linear");
  let kept: Tint | undefined, running: Tint | undefined;
  let verify: ((box: RasterBox) => void) | undefined;
  let timer = 0;
  const cancel = () => {
    window.clearTimeout(timer);
    running = undefined;
  };
  const visible = (show: boolean) => {
    const value = show ? "visible" : "none";
    if (map.getLayer(ID) && (map.getLayoutProperty(ID, "visibility") ?? "visible") !== value)
      map.setLayoutProperty(ID, "visibility", value);
  };
  const enabled = () => shown.peek() && map.getZoom() >= MIN_ZOOM;
  const wanted = () => rasterBox(map, MARGIN, HEX_WIDTH);
  const redraw = () => {
    if (!styleUp(map)) return cancel();
    if (!enabled()) {
      cancel();
      return visible(false);
    }
    const box = wanted(), shade = mapShade.peek();
    if (kept && stillGood(kept, box, shade)) {
      cancel();
      visible(true);
      verify?.(box);
      return;
    }
    if (running && stillGood(running, box, shade)) return;
    cancel();
    if (!terrainGrids.size) return;
    const job = timed("terrain.paint", () => snapshot(box, shade));
    running = job.tint;
    const rows = paint(job);
    const slice = () => timed("terrain.slice", () => {
      const end = performance.now() + 4;
      do {
        const result = rows.next();
        if (!result.done) continue;
        running = undefined;
        if (!styleUp(map) || !enabled()) return;
        const current = wanted();
        if (!stillGood(job.tint, current, mapShade.peek())) return;
        draw(box, result.value);
        visible(true);
        kept = job.tint;
        verify = import.meta.env.DEV && checkPatches() ? verifier(job, result.value) : undefined;
        verify?.(current);
        return;
      } while (performance.now() < end);
      timer = window.setTimeout(slice, 0);
    });
    timer = window.setTimeout(slice, 0);
  };
  const add = () => {
    cancel();
    kept = verify = undefined;
    redraw();
  };

  map.on("style.load", add);
  map.on("moveend", redraw);
  if (styleUp(map)) add();
  // blocks come in bursts as the view reaches new land: one redraw for a burst
  let soon = 0;
  const dispose = effect(() => {
    void shown.value, terrainVersion.value, mapShade.value;
    window.clearTimeout(soon);
    soon = window.setTimeout(redraw, shown.peek() ? 50 : 0);
  });
  return () => {
    dispose();
    cancel();
    window.clearTimeout(soon);
    map.off("style.load", add);
    map.off("moveend", redraw);
  };
}

function verifier(job: ReturnType<typeof snapshot>, pixels: Uint8ClampedArray) {
  return (current: RasterBox) => {
    if (!covers(job.tint.box, current.view)) console.error("T-8339 check: terrain wash misses the view");
    const fresh = snapshot(job.tint.box, mapShade.peek());
    for (const [key, grid] of job.grids) if (!fresh.grids.has(key)) fresh.grids.set(key, grid);
    const rows = paint(fresh);
    let result = rows.next();
    while (!result.done) result = rows.next();
    if (result.value.some((v, i) => v !== pixels[i])) console.error("T-8339 check: terrain wash differs from a full paint");
  };
}

