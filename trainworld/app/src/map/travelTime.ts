import { Marker, MercatorCoordinate, type Map as MlMap } from "maplibre-gl";
import { effect } from "@preact/signals";
import { cityById, getWorldFrame, widenBox, worldToLonLat, zonesTouching } from "../game/cities";
import { demandAskTurn } from "../game/demand";
import { inactiveAt, isActive } from "../game/inactiveCities";
import { loadMarketRows, marketRow } from "../game/marketRule";
import { zoneShown } from "../game/realms";
import { mercLat } from "../game/terrain";
import { placeAt } from "../game/zones";
import { REST_MS } from "./hoverRest";
import { BUBBLE_RES, cellWidthM, parentIndex } from "../workers/commutersProtocol";
import { travelQueries } from "../workers/demandClient";
import { travelIndex, type TravelPoint } from "../workers/demandProtocol";
import { refreshHover } from "./demandHover";
import { styleUp } from "./styleReady";
import { mapRaster, rasterBox, type RasterBox } from "./terrainTint";
import { h3Outline } from "./h3Outline";
import { ownership, paint, sameView, travelGeometry, type Geometry } from "./travelPicture";
import { travelColour, travelOpen, travelParts, travelPending, travelPicture, travelPin, travelPinned, travelSpot,
  travelNetwork, travelQuestion, travelStatus, travelTarget, watchTravel, type TravelCells } from "./travelState";

const water = (map: MlMap, lng: number, lat: number) =>
  !!map.getLayer("water") && map.queryRenderedFeatures(map.project([lng, lat]), { layers: ["water"] }).length > 0;

export function travelPointer(map: MlMap, place: { lng: number; lat: number } | null, click: boolean) {
  if (!place) return travelSpot(null, false);
  const { lng, lat } = place;
  const inactive = inactiveAt(lng, lat);
  if (inactive) return travelSpot(null, click, { inactive });
  const city = placeAt(lng, lat, true);
  if (!city || !zoneShown(city) || water(map, lng, lat)) return travelSpot(null, click, {});
  const [x, y] = getWorldFrame().fromLonLat(lng, lat);
  travelSpot({ x, y, city }, click);
}

function picture(box: RasterBox, res: number, cities: string[], parts: (Float64Array | undefined)[], old?: Geometry) {
  const { W, H, x0, x1, y0, y1 } = box;
  const sx = W / (x1 - x0), sy = H / (y1 - y0);
  // the box can run past the antimeridian: a mercator x in the turn of the world nearest its middle
  const near = (x: number) => x + Math.round((x0 + x1) / 2 - x);
  function project(id: bigint, cx: number) {
    return h3Outline(id).map((ll): [number, number] => {
      const corner = MercatorCoordinate.fromLngLat(ll);
      // Unwrap corners on the center's side of the antimeridian.
      return [(corner.x + Math.round(cx - corner.x) - x0) * sx - 0.5, (corner.y - y0) * sy - 0.5];
    });
  }
  const parentOf = parentIndex(BUBBLE_RES[1]);
  function* cells(rows: Float64Array[]) {
    for (const part of rows) for (let i = 0; i < part.length; i += 4) {
      const p = MercatorCoordinate.fromLngLat([part[i], part[i + 1]]), cx = near(p.x);
      const id = travelIndex(part[i + 3]);
      const key = res === BUBBLE_RES[0] ? parentOf(id) : id;
      const parent = key === id ? undefined : { id: key, outline: () => project(key, cx) };
      yield { x: (cx - x0) * sx - 0.5, y: (p.y - y0) * sy - 0.5, outline: project(id, cx), parent };
    }
  }
  const geometry = travelGeometry(box, res, cities, parts, rows => ownership(W, H, cells(rows)), old);
  const { areas } = geometry;
  const { pixels, times } = paint(geometry, parts, travelColour);
  function index(point: TravelPoint) {
    const p = MercatorCoordinate.fromLngLat(worldToLonLat(point.x, point.y));
    const x = Math.floor((near(p.x) - x0) * sx), y = Math.floor((p.y - y0) * sy);
    return x >= 0 && x < W && y >= 0 && y < H ? y * W + x : -1;
  }
  const area = (p: TravelPoint) => areas[index(p)] ?? 0;
  return { geometry, pixels, area, minutes: (p: TravelPoint) => times[area(p)] };
}

type Request = NonNullable<ReturnType<typeof travelQuestion>>;

export function startTravelTime(map: MlMap) {
  const raster = mapRaster(map, "travel-time", "nearest");
  const element = document.createElement("div");
  element.className = "pi-mark travel-point";
  const marker = new Marker({ element });
  const visible = new Map<string, TravelCells>();
  let current: Request | undefined, queued = false, epoch = 0, busy = false;
  let geometry: Geometry | undefined;
  let rest = 0;
  // A solver may spend minutes between yields. Keep just the newest follow-up per city.
  const slow = new Map<string, () => Promise<void>>();
  async function askSlow(city: string, next: () => Promise<void>) {
    const running = slow.has(city);
    slow.set(city, next);
    if (running) return;
    try {
      for (;;) {
        const ask = slow.get(city)!;
        await ask();
        if (ask === slow.get(city)) break;
      }
    } finally { slow.delete(city); }
  }

  travelPicture.subscribe(frame => {
    if (frame) {
      element.classList.toggle("hot", frame.pinned);
      marker.setLngLat(worldToLonLat(frame.point.x, frame.point.y));
      if (!element.isConnected) marker.addTo(map);
    } else {
      epoch++;
      current = undefined;
      queued = false;
      marker.remove();
      geometry = undefined;
      raster.hide();
      visible.clear();
    }
    refreshHover();
  });

  const ask = async (job: Request) => {
    const turn = job.view.epoch;
    const pool = travelQueries();
    if (!pool || !styleUp(map)) return;
    const { point, version } = job;
    if (!job.pin) {
      const reply = await pool.travel(point.city, version, point);
      const target = travelTarget.peek();
      if (turn !== epoch || point.city !== target?.city || (reply === "noCell" && point !== target)) return;
      const pin = travelPin(reply, !!travelPicture.peek());
      if (!pin) return;
      job.pin = pin;
    }
    if (turn !== epoch) return;
    const pin = job.pin, box = rasterBox(map, 0.08);
    const south = mercLat(box.y1), north = mercLat(box.y0);
    const cities = zonesTouching(box.lonW, south, box.lonE, north)
      .filter(c => isActive(c.id) && zoneShown(c.id) && pool.travelOpen(c.id));
    const ids = cities.map(c => c.id);
    if (cities.some(c => c.id !== pin.city)) await loadMarketRows();
    const pinRoad = marketRow(cityById(pin.city).place)?.road ?? NaN;
    const metres = 1 / (512 * 2 ** map.getZoom() * MercatorCoordinate.fromLngLat(map.getCenter()).meterInMercatorCoordinateUnits());
    const limit = Math.min(300_000, Math.ceil(map.getCanvas().clientWidth * map.getCanvas().clientHeight / 16));
    const live = () => current === job && turn === epoch && styleUp(map);
    const level = async (res: number): Promise<void> => {
      if (!live()) return;
      const width = cellWidthM(res);
      if (width < 4 * metres && res > 0) return level(res - 1);
      // A weighted center can be near the far edge of a merged parent.
      const margin = 2 * cellWidthM(Math.min(res, BUBBLE_RES[1]));
      const [west, s, east, n] = widenBox([box.lonW, south, box.lonE, north], margin);
      const request = (c: typeof cities[number]) => pool.travel(c.id, job.version, {
        pin, res, west, south: s, east, north: n, road: marketRow(c.place)?.road ?? NaN, pinRoad,
      });
      const later: number[] = [];
      const replies = await Promise.all(cities.map((c, i) => {
        if (pool.travelHelper(c.id, job.version, pin.city)) return request(c);
        later.push(i);
        return null;
      }));
      let retired = false, drawing = false;
      const active = () => !retired && live();
      const draw = () => {
        drawing = false;
        if (!active()) return;
        const previous = travelPicture.peek();
        const parts = travelParts(replies, !!previous, i => previous?.point === point ? visible.get(cities[i].id) : undefined, res, limit);
        if (!parts) return;
        if (parts === "coarser") {
          retired = true;
          return level(res - 1);
        }
        const completeAt = travelStatus.peek() === null ? job.view : null;
        visible.clear();
        parts.forEach((cells, i) => { if (cells) visible.set(cities[i].id, { res, cells }); });
        const frame = picture(box, res, ids, parts, geometry);
        geometry = frame.geometry;
        const { pixels, area, minutes } = frame;
        raster.draw(box, pixels);
        travelPicture.value = { point, pinned: job.pinned, area, minutes, completeAt };
        return undefined;
      };
      const coarser = draw();
      if (!active()) return coarser;
      for (const i of later) void askSlow(cities[i].id, async () => {
        if (!active()) return;
        replies[i] = await request(cities[i]);
        if (!replies[i] || !active() || drawing) return;
        drawing = true;
        requestAnimationFrame(draw);
      });
    };
    // A late city may already have forced this view to coarsen.
    return level(geometry && sameView(geometry, box, ids) ? geometry.res : BUBBLE_RES[0]);
  };

  // Only a view or network change invalidates work in flight. Mouse moves replace the next job.
  const run = async () => {
    if (busy) return;
    busy = true;
    try {
      while (queued) {
        queued = false;
        const job = travelQuestion(epoch, current);
        if (!job) break;
        const frame = travelPicture.peek();
        current = job;
        const updating = !job.pinned && frame ? window.setTimeout(() => {
          if (epoch === job.view.epoch && travelTarget.peek()) travelPending(true);
        }, REST_MS) : undefined;
        try { await ask(job); }
        finally { clearTimeout(updating); }
        if (travelPinned.peek() && job.point !== travelPinned.peek()) travelPending(!!travelPicture.peek());
      }
    } finally { busy = false; }
  };
  let scheduled = false;
  const schedule = () => {
    if (scheduled) return;
    scheduled = true;
    queueMicrotask(() => {
      scheduled = false;
      if (!travelOpen.peek()) return;
      const point = travelTarget.peek(), network = travelNetwork.peek();
      const pool = travelQueries(), pinned = !!travelPinned.peek(), frame = travelPicture.peek();
      clearTimeout(rest);
      queued = false;
      if (current && network && current.view.svc === network.svc) current.version = network.version;
      else if (current) {
        epoch++;
        current = undefined;
        pool?.clearTravel(point?.city);
        if (frame) travelPending(true);
      }
      pool?.travelDestination(point?.city);
      if (!point || !network) {
        if (busy && current && current.point !== frame?.point) epoch++;
        return;
      }
      if (!frame || (pinned && point !== frame.point)) travelPending(!!frame);
      const submit = () => {
        queued = true;
        void run();
      };
      if (!pinned && !pool?.travelOpen(point.city)) rest = window.setTimeout(() => {
        travelPending(!!frame);
        submit();
      }, REST_MS);
      else submit();
    });
  };
  const redraw = () => {
    if (!travelOpen.peek()) return;
    epoch++;
    schedule();
  };
  map.on("moveend", redraw);
  map.on("style.load", redraw);
  watchTravel();
  effect(() => {
    if (!travelOpen.value) return;
    void loadMarketRows();
    return () => {
      epoch++;
      current = undefined;
      queued = false;
      clearTimeout(rest);
      travelQueries()?.clearTravel(undefined);
    };
  });
  effect(() => {
    if (!travelOpen.value) return;
    void travelTarget.value, travelNetwork.value, demandAskTurn.value;
    schedule();
  });
}
