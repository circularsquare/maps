import { Marker, MercatorCoordinate, type Map as MlMap } from "maplibre-gl";
import { effect } from "@preact/signals";
import { cityById, getWorldFrame, widenBox, worldToLonLat, zonesTouching } from "../game/cities";
import { demandAskTurn } from "../game/demand";
import { inactiveAt, isActive } from "../game/inactiveCities";
import { loadMarketRows, marketRow } from "../game/marketRule";
import { showZoneRealm, zoneShown } from "../game/realms";
import { mercLat } from "../game/terrain";
import { placeAt } from "../game/zones";
import { REST_MS } from "./hoverRest";
import { BUBBLE_RES, cellWidthM } from "../workers/commutersProtocol";
import { travelQueries } from "../workers/demandClient";
import type { TravelPoint } from "../workers/demandProtocol";
import { refreshHover } from "./demandHover";
import { styleUp } from "./styleReady";
import { mapRaster, rasterBox } from "./terrainTint";
import { drawTravel, endTravelDraw } from "./travelDraw";
import { boxFrame, sameView, travelGeometry, type Geometry } from "./travelPicture";
import { startTravelWorld } from "./travelWorld";
import { travelOpen, travelParts, travelPending, travelPicture, travelPin, travelPinned, travelSpot,
  travelNetwork, travelQuestion, travelStatus, travelTarget, watchTravel, type TravelCells } from "./travelState";

const water = (map: MlMap, lng: number, lat: number) =>
  !!map.getLayer("water") && map.queryRenderedFeatures(map.project([lng, lat]), { layers: ["water"] }).length > 0;

export function travelPointer(map: MlMap, place: { lng: number; lat: number } | null, click: boolean) {
  if (!place) return travelSpot(null, false);
  const { lng, lat } = place;
  const inactive = inactiveAt(lng, lat);
  if (inactive) return travelSpot(null, click, { inactive });
  const city = placeAt(lng, lat, true);
  // Around a pin every country has times. Without one, an unopened country has none to show until a click opens it.
  if (!city || !(zoneShown(city) || click || travelPinned.peek()) || water(map, lng, lat)) return travelSpot(null, click, {});
  if (click) showZoneRealm(city);
  const [x, y] = getWorldFrame().fromLonLat(lng, lat);
  travelSpot({ x, y, city }, click);
}

type Request = NonNullable<ReturnType<typeof travelQuestion>>;

export function startTravelTime(map: MlMap) {
  const raster = mapRaster(map, "travel-time", "nearest", "travel-edge");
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
      // `drawing`: a picture with every answer so far is yet to start
      let retired = false, drawing = false, last = Promise.resolve();
      const active = () => !retired && live();
      const picture = async () => {
        drawing = false;
        if (!active()) return;
        const whole = !replies.includes(null);
        const previous = travelPicture.peek();
        const parts = travelParts(replies, !!previous, i => previous?.point === point ? visible.get(cities[i].id) : undefined, res, limit);
        if (!parts) return;
        if (parts === "coarser") {
          retired = true;
          return level(res - 1);
        }
        const shape = travelGeometry(box, res, ids, parts, geometry), cell = width / metres;
        const drawn = await drawTravel("picture", { box, res, cell, parts: shape.parts, answers: parts, areas: shape.areas });
        if (!drawn || !active()) return;
        // Colors, hover and note change together, here.
        const { pixels, times, areas } = drawn, frame = boxFrame(box);
        visible.clear();
        parts.forEach((cells, i) => { if (cells) visible.set(cities[i].id, { res, cells }); });
        geometry = { ...shape, areas };
        raster.draw(box, pixels);
        const area = (p: TravelPoint) => areas[frame.index(...worldToLonLat(p.x, p.y))] ?? 0;
        travelPicture.value = { point, pinned: job.pinned, area, minutes: p => times[area(p)], completeAt: whole ? job.view : null, pin,
          drawn: { geometry, box, cell, times } };
        if (whole) travelStatus.value = null;
      };
      const draw = () => last = last.then(picture);
      await draw();
      if (!active()) return;
      for (const i of later) void askSlow(cities[i].id, async () => {
        if (!active()) return;
        replies[i] = await request(cities[i]);
        if (!replies[i] || !active() || drawing) return;
        drawing = true;
        requestAnimationFrame(() => void draw());
      });
    };
    // A late city may already have forced this view to coarsen.
    return level(geometry && sameView(geometry, box, ids) ? geometry.res : BUBBLE_RES[0]);
  };

  // Only another view, network or pin invalidates work in flight. Mouse moves replace the next job.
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
      // A hover must not, or a moving mouse would never get a picture.
      if (pinned && current && current.point !== point) epoch++;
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
  startTravelWorld(map);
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
      endTravelDraw();
    };
  });
  effect(() => {
    if (!travelOpen.value) return;
    void travelTarget.value, travelNetwork.value, demandAskTurn.value;
    schedule();
  });
}
