import { Marker, MercatorCoordinate, type Map as MlMap } from "maplibre-gl";
import { computed, effect, untracked } from "@preact/signals";
import { cityById, getWorldFrame, widenBox, worldToLonLat, zonesTouching } from "../game/cities";
import { demandAskTurn } from "../game/demand";
import { isActive } from "../game/inactiveCities";
import { loadMarketRows, marketRow } from "../game/marketRule";
import { zoneShown } from "../game/realms";
import { mercLat } from "../game/terrain";
import { display } from "../game/ui";
import { placeAt } from "../game/zones";
import { t, tNumber } from "../i18n";
import { BUBBLE_RES, cellWidthM } from "../workers/commutersProtocol";
import { travelQueries } from "../workers/demandClient";
import type { TravelPin, TravelPoint } from "../workers/demandProtocol";
import { addFinder, refreshHover } from "./demandHover";
import { bubbleLevel } from "./demandOverlay";
import { styleUp } from "./styleReady";
import { mapRaster, rasterBox, type RasterBox } from "./terrainTint";
import { travelColour, travelParts, travelPending, travelPin, travelStatus, travelTarget as target, travelVersion, watchTravel, type TravelCells } from "./travelState";

const water = (map: MlMap, lng: number, lat: number) =>
  !!map.getLayer("water") && map.queryRenderedFeatures(map.project([lng, lat]), { layers: ["water"] }).length > 0;

export function placeTravelPin(map: MlMap, { lng, lat }: { lng: number; lat: number }) {
  const city = placeAt(lng, lat, true);
  const [x, y] = getWorldFrame().fromLonLat(lng, lat);
  target.value = city && zoneShown(city) && isActive(city) && !water(map, lng, lat) ? { x, y, city } : null;
}

function picture(box: RasterBox, parts: Float64Array[]) {
  const { W, H, x0, x1, y0, y1 } = box;
  const sx = W / (x1 - x0), sy = H / (y1 - y0);
  const minutes = new Float32Array(W * H).fill(NaN);
  const distance = new Float32Array(W * H).fill(Infinity);
  const pixels = new Uint8ClampedArray(W * H * 4);
  // Assign overlaps to the nearest centre. The radius limits each area's reach at gaps in the data.
  for (const part of parts) for (let i = 0; i < part.length; i += 4) {
    const p = MercatorCoordinate.fromLngLat([part[i], part[i + 1]]);
    const cx = (p.x - x0) * sx - 0.5, cy = (p.y - y0) * sy - 0.5;
    const r = part[i + 3] * p.meterInMercatorCoordinateUnits() * sx;
    const left = Math.max(0, Math.ceil(cx - r)), right = Math.min(W - 1, Math.floor(cx + r));
    const bottom = Math.min(H - 1, Math.floor(cy + r));
    const time = part[i + 2], rgb = travelColour(time);
    for (let y = Math.max(0, Math.ceil(cy - r)); y <= bottom; y++) {
      const dy = (y - cy) ** 2;
      for (let x = left; x <= right; x++) {
        const d = (x - cx) ** 2 + dy, j = y * W + x;
        if (d > r * r || d >= distance[j]) continue;
        distance[j] = d;
        minutes[j] = time;
        pixels[4 * j] = rgb >> 16;
        pixels[4 * j + 1] = rgb >> 8 & 255;
        pixels[4 * j + 2] = rgb & 255;
        pixels[4 * j + 3] = 186;
      }
    }
  }
  return { pixels, at(lng: number, lat: number) {
    const p = MercatorCoordinate.fromLngLat([lng, lat]);
    const x = Math.floor((p.x - x0) * sx), y = Math.floor((p.y - y0) * sy);
    return x >= 0 && x < W && y >= 0 && y < H ? minutes[y * W + x] : NaN;
  } };
}

type Request = { point: TravelPoint; version: number; pin?: TravelPin };

export function startTravelTime(map: MlMap) {
  const raster = mapRaster(map, "travel-time", "nearest");
  const element = document.createElement("div");
  element.className = "travel-pin";
  const marker = new Marker({ element, anchor: "bottom" });
  let hover: ReturnType<typeof picture>["at"] | undefined;
  const visible = new Map<string, TravelCells>();
  let current: Request | undefined, wanted = 0, busy = false;
  const reset = (pinChanged = false) => {
    if (current || pinChanged) travelQueries()?.clearTravel(target.peek()?.city);
    current = undefined;
    wanted++;
  };
  const clear = () => {
    reset(true);
    marker.remove();
    raster.hide();
    visible.clear();
    hover = undefined;
    refreshHover();
    travelStatus.value = "travel.pick";
  };
  addFinder(40, ({ lng, lat }) => {
    const m = hover?.(lng, lat);
    if (m === undefined || Number.isNaN(m) || water(map, lng, lat)) return null;
    return [Number.isFinite(m) ? t("travel.time", { time: t("inspector.min", { n: tNumber(Math.round(m)) }) }) : t("travel.none")];
  }, true);

  const ask = async (job: Request, turn: number) => {
    const pool = travelQueries();
    if (!pool || !styleUp(map)) return;
    const { point, version } = job;
    if (!job.pin) {
      const reply = await pool.travel(point.city, version, point);
      if (job !== current) return;
      const pin = travelPin(reply, !!hover);
      if (!pin) return;
      job.pin = pin;
    }
    if (turn !== wanted) return;
    const pin = job.pin, box = rasterBox(map, 0.08);
    const south = mercLat(box.y1), north = mercLat(box.y0);
    const cities = zonesTouching(box.lonW, south, box.lonE, north)
      .filter(c => isActive(c.id) && zoneShown(c.id) && pool.travelOpen(c.id));
    if (cities.some(c => c.id !== pin.city)) await loadMarketRows();
    const pinRoad = marketRow(cityById(pin.city).place)?.road ?? NaN;
    const metres = 1 / (512 * 2 ** map.getZoom() * MercatorCoordinate.fromLngLat(map.getCenter()).meterInMercatorCoordinateUnits());
    const limit = Math.min(300_000, Math.ceil(map.getCanvas().clientWidth * map.getCanvas().clientHeight / 16));
    let res: number = BUBBLE_RES[bubbleLevel(map.getZoom())];
    while (turn === wanted) {
      const width = cellWidthM(res);
      if (width < 4 * metres && res > 0) { res--; continue; }
      const [west, s, east, n] = widenBox([box.lonW, south, box.lonE, north], width);
      const replies = await Promise.all(cities.map(c => pool.travel(c.id, version, {
        pin, res, west, south: s, east, north: n, road: marketRow(c.place)?.road ?? NaN, pinRoad,
      })));
      if (turn !== wanted || !styleUp(map)) return;
      const parts = travelParts(replies, !!hover, i => visible.get(cities[i].id), res, limit);
      if (!parts) return;
      if (parts === "coarser") { res--; continue; }
      visible.clear();
      parts.forEach((cells, i) => { if (cells) visible.set(cities[i].id, { res, cells }); });
      const frame = picture(box, parts.filter(v => v !== undefined));
      raster.draw(box, frame.pixels);
      hover = frame.at;
      refreshHover();
      return;
    }
  };
  const run = async () => {
    if (busy) return;
    busy = true;
    try {
      while (current) {
        const turn = wanted;
        await ask(current, turn);
        if (turn === wanted) break;
      }
    } finally { busy = false; }
  };
  const redraw = () => { if (current) { wanted++; untracked(() => void run()); } };
  map.on("moveend", redraw);
  map.on("style.load", redraw);
  watchTravel();
  // Hover and marker work can read the changing network. Only a new destination retires the frame.
  target.subscribe(point => {
    clear();
    if (point) {
      travelPending(false);
      marker.setLngLat(worldToLonLat(point.x, point.y)).addTo(map);
    }
  });
  const detail = computed(() => display.value.bubbleDetail);
  effect(() => {
    const point = target.value;
    if (!point) return;
    void travelVersion.value, demandAskTurn.value, detail.value;
    // A snapshot with unchanged service advances both world counters in the same task.
    let obsolete = false;
    queueMicrotask(() => {
      if (obsolete) return;
      const version = travelVersion.peek();
      if (version === undefined) {
        reset();
        travelPending(!!hover);
        return;
      }
      if (current?.version !== version) {
        reset();
        travelPending(!!hover);
        current = { point, version };
      }
      redraw();
    });
    return () => { obsolete = true; };
  });
}
