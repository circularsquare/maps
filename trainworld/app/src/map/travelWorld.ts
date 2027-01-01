// docs/ui-demand-views.md "Isochrone map": the world behind a pin. Under the times by network and on foot, every place with
// people takes the quickest trip by car or plane, by the market's rule for longer trips (game/marketRule.ts).
import type { Map as MlMap } from "maplibre-gl";
import { CITIES, cityById, worldToCity, worldToLonLat, zoneBox, zonesTouching, type City, type CityId } from "../game/cities";
import { EARTH_R } from "../game/frame";
import { isActive } from "../game/inactiveCities";
import { AIR_FROM_KM, CAR_KMH, CAR_SHARED_BY, carCost, crossingsOf, DRIVE_FIXED_MIN, driveOf, flightOf, leastDriveRatio,
  loadMarketRows, marketRow, marketRowsReady, ROAD_DETOUR, squareAt, type MarketRow, type Square } from "../game/marketRule";
import { timed } from "../game/stepTimes";
import { mercLat } from "../game/terrain";
import { BUBBLE_RES, cellWidthM } from "../workers/commutersProtocol";
import { travelQueries } from "../workers/demandClient";
import type { TravelPin, TravelPoint } from "../workers/demandProtocol";
import { patientFetch } from "../workers/patientFetch";
import { laterTask } from "../workers/yieldNow";
import { refreshHover } from "./demandHover";
import { h3Outline, isPentagon } from "./h3Outline";
import { regionWater } from "./regionWater";
import { styleUp } from "./styleReady";
import { mapRaster, rasterBox, type RasterBox } from "./terrainTint";
import { travelLineOpacity, travelWorldColour } from "./travelColours";
import { drawContours } from "./travelContours";
import { drawTravel } from "./travelDraw";
import { boxFrame, sameBox, scan } from "./travelPicture";
import { travelNetwork, travelPicture, travelPinned, travelWorld } from "./travelState";

// ---------------------------------------------------------------- the cells

/** the resolution of world-cells.bin */
const FILE_RES = 5;

/** A cell's number is its H3 base cell and digits: a child's is eight times its parent's and the child's digit. */
export const cellId = (n: number, res: number) => {
  const shift = BigInt(45 - 3 * res);
  return 1n << 59n | BigInt(res) << 52n | BigInt(n) << shift | (1n << shift) - 1n;
};

export function children(n: number, res: number) {
  const digits = 8 ** res, all = [0, 1, 2, 3, 4, 5, 6].map(d => n * 8 + d);
  return isPentagon(Math.floor(n / digits), n % digits) ? all.filter((_, d) => d !== 1) : all;
}

/** The numbers of each city's cells with people (the format is in pipeline/world_cells.py). */
export function readCells(bytes: Uint8Array): Map<CityId, Uint32Array> {
  let at = 0;
  const next = () => {
    let v = 0, shift = 0, b;
    do {
      b = bytes[at++];
      v |= (b & 127) << shift;
      shift += 7;
    } while (b > 127);
    return v;
  };
  const cities = Array.from({ length: next() }, () => {
    const length = next(), id = String.fromCharCode(...bytes.subarray(at, at += length));
    return { id, cells: new Uint32Array(next()) };
  });
  for (const { cells } of cities) for (let i = 0, n = 0; i < cells.length; i++) cells[i] = n += next();
  return new Map(cities.map(c => [c.id, c.cells]));
}

let cells: Map<CityId, Uint32Array> | undefined;
async function loadCells() {
  if (cells) return;
  const r = await patientFetch(new URL("../game/world-cells.bin", import.meta.url).href);
  if (!r.ok) throw new Error(`world cells: ${r.status}`);
  cells = readCells(new Uint8Array(await r.arrayBuffer()));
}

// ---------------------------------------------------------------- the times

type Vec = readonly [number, number, number];
export function unit(lng: number, lat: number): Vec {
  const a = lng * Math.PI / 180, b = lat * Math.PI / 180;
  return [Math.cos(b) * Math.cos(a), Math.cos(b) * Math.sin(a), Math.sin(b)];
}
const km = (a: Vec, b: Vec) => 2 * EARTH_R / 1000 * Math.asin(Math.min(1, Math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2) / 2));

/** Minutes by way of a place: `fixed`, and `perKm` of the straight drive to it. `parks`: the car goes all the way to the pin. */
type Way = { at: Vec; fixed: number; perKm: number; parks?: boolean };
/** `park`: what parking at the pin adds. */
export const minutesBy = (ways: Way[], at: Vec, park = 0) =>
  ways.reduce((least, w) => Math.min(least, w.fixed + (w.parks ? park : 0) + w.perKm * km(at, w.at)), Infinity);

/** The drive from city `a` to a spot in city `b`, with `then` minutes to go from there. `detour`: the spot's own square's. */
function wayOf(a: MarketRow, b: MarketRow, at: Vec, then: number, detour?: Square["detour"]): Way {
  const crossings = crossingsOf(a, b), pair = driveOf(a.place, b.place), drive = { ...pair, rt: pair.rt * (detour?.(a.place) ?? 1) };
  const minutes = (km: number) => carCost(km, 0, crossings, drive, 0, 0).driveMin;
  return { at, fixed: then + minutes(0) + crossings.reduce((s, c) => s + c.min, 0), perKm: minutes(1) - minutes(0) };
}

/** Somewhere a drive can end: the pin itself, or the middle of a city with a flight, `then` minutes from the pin. */
export interface Stop { row: MarketRow; at: Vec; then: number; flies: boolean; detour?: Square["detour"] }
/** where a plane may land for a pin in a city without airports: this many cities, the quickest to drive from */
const LANDINGS = 6;

/** The stops for a pin in `home`, by connected land. Yields between cities. */
export function* worldStops(pin: Vec, home: MarketRow, places: MarketRow[], { road: land, detour }: Square): Generator<void, Map<number, Stop[]>> {
  const airports = places.filter(p => p.air.length).map(row => ({ row, at: unit(row.lon, row.lat) }));
  const landings = home.air.length ? [{ row: home, at: unit(home.lon, home.lat), drive: 0 }] : airports.filter(a => a.row.road === land)
    .map(a => ({ ...a, drive: minutesBy([wayOf(a.row, home, pin, 0, detour)], a.at) }))
    .sort((a, b) => a.drive - b.drive).slice(0, LANDINGS);
  const stops = new Map<number, Stop[]>();
  if (land !== undefined) stops.set(land, [{ row: home, at: pin, then: 0, flies: false, detour }]);
  for (const { row, at } of airports) {
    yield;
    let then = Infinity;
    for (const land of landings) {
      const between = km(at, land.at);
      if (between < AIR_FROM_KM) continue;
      const flight = flightOf(row, land.row, between);
      // the drives to and from the airports are in it
      if (flight) then = Math.min(then, flight.min + land.drive);
    }
    if (then === Infinity) continue;
    const road = stops.get(row.road);
    const stop: Stop = { row, at, then, flies: true };
    if (road) road.push(stop);
    else stops.set(row.road, [stop]);
  }
  return stops;
}

const RULE_PER_KM = ROAD_DETOUR / CAR_KMH * 60;
const ruleMin = (km: number) => DRIVE_FIXED_MIN + RULE_PER_KM * km;

/** The ways that can be quickest from anywhere within `reach` km of `mid`, in city `row`. A city with a flight of its own flies by
 * no other city's, so that its time is the trip explorer's. They hold with `park` minutes of parking or without. */
export function waysNear(row: MarketRow, mid: Vec, reach: number, stops: Stop[], park = 0): Way[] {
  const way = (s: Stop): Way => ({ ...wayOf(row, s.row, s.at, s.then, s.detour), parks: !s.flies });
  const own = stops.find(s => s.flies && s.row === row);
  // the drive's fixed minutes are in the airport's
  if (own) return [...stops.filter(s => !s.flies).map(way), { at: own.at, fixed: own.then, perKm: RULE_PER_KM }];
  const far = stops.map(s => km(mid, s.at));
  // The rule's drive picks the one to beat. Looking up every pair's own drive would take most of the time.
  const rule = (i: number, ratio: number, km: number) => stops[i].then + ratio * ruleMin(km);
  let best = -1;
  for (let i = 0; i < stops.length; i++) if (best < 0 || rule(i, 1, far[i]) < rule(best, 1, far[best])) best = i;
  if (best < 0) return [];
  const atMost = (w: Way, i: number) => w.fixed + w.perKm * (far[i] + reach);
  const beat = atMost(way(stops[best]), best) + park, least = leastDriveRatio(row.place);
  const ways: { way: Way; from: number; to: number }[] = [];
  for (let i = 0; i < stops.length; i++) {
    const nearest = Math.max(0, far[i] - reach);
    // (the pin's own detour can beat `least`)
    if (stops[i].flies && rule(i, least, nearest) > beat) continue;
    const w = way(stops[i]);
    ways.push({ way: w, from: w.fixed + w.perKm * nearest, to: atMost(w, i) });
  }
  const bar = Math.min(...ways.map(w => w.to)) + park;
  return ways.filter(w => w.from <= bar).map(w => w.way);
}

/** The trip explorer's drives within the pin's own city (`rows`, a `TravelAnswer`), as parts of the rule's straight drive, by
 * resolution and cell number. Merged cells have their least part, which stands in for those of their children without one.
 * `park`: the pin's parking, which every row has and which doesn't grow with the distance, so the parts are of the rest.
 * Yields between cells. */
export function* ownDrives(rows: Float64Array, pin: Vec, park: number): Generator<void, Map<number, number>[]> {
  const levels = Array.from({ length: BUBBLE_RES[0] + 1 }, () => new Map<number, number>());
  for (let i = 0; i < rows.length; i += 4) {
    yield;
    levels[BUBBLE_RES[0]].set(Math.floor(rows[i + 3] / 4) % 2 ** 34, (rows[i + 2] - park) / ruleMin(km(pin, unit(rows[i], rows[i + 1]))));
  }
  for (let r = BUBBLE_RES[0]; r > 0; r--) for (const [n, part] of levels[r]) {
    yield;
    const up = Math.floor(n / 8);
    levels[r - 1].set(up, Math.min(levels[r - 1].get(up) ?? Infinity, part));
  }
  return levels;
}
export function ownDrive(levels: Map<number, number>[], n: number, res: number, at: Vec, pin: Vec) {
  while (res > 0 && !levels[res].has(n)) n = Math.floor(n / 8), res--;
  return (levels[res].get(n) ?? Infinity) * ruleMin(km(at, pin));
}

// ---------------------------------------------------------------- the picture

/** the smallest a cell is drawn, in pixels across */
const CELL_PX = 5;
/** The finest cells to draw at `metres` a pixel, none finer than the network's. */
export function resolutionFor(metres: number) {
  let res: number = BUBBLE_RES[0];
  while (res > 0 && cellWidthM(res) < CELL_PX * metres) res--;
  return res;
}

/** What a pin keeps between views. */
interface Pinned {
  point: TravelPoint; at: Vec; asking?: boolean; target: TravelPin; stops?: Map<number, Stop[]>; ways: Map<CityId, { pad: number; ways: Way[] }>;
  square?: Square; drives?: Float64Array; own?: Map<number, number>[];
}
/** `parked`: `times` with parking at the pin, for the darker line */
type Picture = { box: RasterBox; cell: number; areas: Uint32Array; times: number[]; parked: number[]; pixels: Uint8ClampedArray<ArrayBuffer> };

/** Gets what a pin's world is worked out from: the cells and the rows, its square, and the trip explorer's drives within its own
 * city, with its Parking. True once it has all of it. */
async function prepare(pin: Pinned) {
  const queries = travelQueries(), { target } = pin, { city } = target;
  const [, rows, pack] = await Promise.all([loadCells(), loadMarketRows(), pin.square ? undefined : queries?.marketPack(city)]);
  if (pack) {
    const { x, y } = worldToCity(target.x, target.y, city);
    pin.square = squareAt(...pack, x, y);
  }
  // Asked last: without an answer (the pack is closed for now) a new picture follows, which must find nothing else still on its way.
  const version = travelNetwork.peek()?.version;
  const drives = version === undefined ? null : await queries?.travel(city, version,
    { byCar: true, pin: target, res: BUBBLE_RES[0], west: -180, south: -90, east: 180, north: 90, road: NaN, pinRoad: NaN });
  if (drives instanceof Float64Array && drives.length) pin.drives = drives;
  return rows && !!pin.square && !!pin.drives;
}

function middle(c: City): { at: Vec; reach: number } {
  const [w, s, e, n] = zoneBox(c), lng = (w + e) / 2, lat = (s + n) / 2, at = unit(lng, lat);
  const edge = [w, lng, e].flatMap(x => [s, lat, n].map(y => km(at, unit(x, y))));
  return { at, reach: Math.max(...edge) };
}

/** Fills `picture` from the pin outward, yielding every cell or so. */
function* fill({ box, areas, times, parked, pixels }: Picture, res: number, pin: Pinned, inhabited: Map<CityId, Uint32Array>): Generator<void, void> {
  const home = marketRow(cityById(pin.point.city).place);
  if (!home) return;
  const stops = pin.stops ??= yield* worldStops(pin.at, home, CITIES.flatMap(c => marketRow(c.place) ?? []), pin.square!);
  pin.own ??= yield* ownDrives(pin.drives!, pin.at, pin.target.park);
  const park = pin.target.park / CAR_SHARED_BY;
  const { W, H } = box, frame = boxFrame(box), colours = new Uint32Array(pixels.buffer);
  const start = Math.min(res, FILE_RES), pad = cellWidthM(start) / 1000, group = 8 ** (FILE_RES - start);
  const cities = zonesTouching(box.lonW, mercLat(box.y1), box.lonE, mercLat(box.y0), cellWidthM(start))
    .filter(c => isActive(c.id) && inhabited.has(c.id))
    .map(c => ({ c, far: km(pin.at, unit(...c.center)) })).sort((a, b) => a.far - b.far);
  const waysOf = (c: City) => {
    const row = marketRow(c.place), ends = row && stops.get(row.road);
    if (!ends) return undefined;
    let near = pin.ways.get(c.id);
    if (!near || near.pad < pad) {
      const mid = middle(c);
      pin.ways.set(c.id, near = { pad, ways: waysNear(row, mid.at, mid.reach + pad, ends, park) });
    }
    return near.ways;
  };
  // two cities can share a merged cell: it takes the quicker time
  const seen = new Map<number, number>();
  for (const { c } of cities) {
    yield;
    const own = c.id === pin.point.city ? pin.own : undefined, ways = own ? [] : waysOf(c);
    if (!ways) continue;
    let last = -1;
    for (const number of inhabited.get(c.id)!) {
      const first = Math.floor(number / group);
      if (first === last) continue;
      last = first;
      const todo = [{ n: first, r: start }];
      while (todo.length) {
        yield;
        const { n, r } = todo.pop()!, corners = h3Outline(cellId(n, r));
        let x = 0, y = 0, z = 0;
        for (const [lng, lat] of corners) {
          const u = unit(lng, lat);
          x += u[0];
          y += u[1];
          z += u[2];
        }
        const size = Math.hypot(x, y, z), at: Vec = [x / size, y / size, z / size];
        const [cx] = frame.at(Math.atan2(y, x) * 180 / Math.PI, Math.asin(at[2]) * 180 / Math.PI);
        const outline = frame.outline(corners, cx);
        let left = Infinity, right = -Infinity, top = Infinity, bottom = -Infinity;
        for (const [px, py] of outline) {
          left = Math.min(left, px);
          right = Math.max(right, px);
          top = Math.min(top, py);
          bottom = Math.max(bottom, py);
        }
        // children stick out of their parent a little
        const over = r < res ? (right - left) / 2 : 0;
        const turn = Math.ceil((-over - right) / frame.turn), lastTurn = Math.floor((W + over - left) / frame.turn);
        if (turn > lastTurn || bottom < -over || top > H + over) continue;
        if (r < res) {
          for (const child of children(n, r)) todo.push({ n: child, r: r + 1 });
          continue;
        }
        const drive = own && ownDrive(own, n, r, at, pin.at);
        const time = drive ?? minutesBy(ways, at);
        if (time >= (seen.get(n) ?? Infinity)) continue;
        if (group > 1) seen.set(n, time);
        parked.push(drive === undefined ? minutesBy(ways, at, park) : drive + pin.target.park);
        const area = times.push(time) - 1, rgb = travelWorldColour(time);
        const colour = (255 << 24 | (rgb & 255) << 16 | rgb & 0xff00 | rgb >> 16) >>> 0;
        // a view wider than the world shows a cell more than once
        for (let k = turn; k <= lastTurn; k++) scan(k ? outline.map(([px, py]) => [px + k * frame.turn, py]) : outline, W, H, (y, from, to) => {
          areas.fill(area, y * W + from, y * W + to + 1);
          colours.fill(colour, y * W + from, y * W + to + 1);
        });
      }
    }
  }
}

const SLICE_MS = 4;
/** between two looks at a world that is still filling */
const SHOW_MS = 250;

export function startTravelWorld(map: MlMap) {
  const raster = mapRaster(map, "travel-world", "nearest", "travel-time");
  const edge = mapRaster(map, "travel-edge", "linear");
  let pin: Pinned | undefined, running: RasterBox | undefined;
  let whole: Picture | undefined;
  // Windows wakes a timer 16 ms late, which would leave a run of short slices mostly waiting.
  const next = (slice: (() => void) | null) => laterTask("travelWorld", slice);
  const stop = () => {
    next(null);
    running = undefined;
  };
  const drop = () => {
    stop();
    pin = whole = undefined;
    raster.hide();
    edge.hide();
    travelWorld.value = null;
  };
  /** The darker line, out of the two pictures of one view: by network and on foot, and the world's. */
  const outline = async () => {
    const frame = travelPicture.peek(), world = whole, mine = pin;
    if (!world || !mine || !frame?.completeAt || frame.point !== mine.point || !sameBox(frame.drawn.box, world.box)) return;
    const { geometry: { areas }, box, cell, times } = frame.drawn, { areas: under, parked } = world;
    // without the mask the line runs along the coast too
    const water = await regionWater().catch(() => undefined);
    const wanted = () => frame === travelPicture.peek() && world === whole && styleUp(map);
    if (!wanted()) return;
    const drawn = await drawTravel("edge", { box, cell, areas, times, under, parked: new Float64Array(parked), water });
    if (drawn && wanted()) edge.draw(box, drawn.pixels);
  };
  const show = ({ box, areas, times, pixels }: Picture, point: TravelPoint) => {
    raster.draw(box, pixels);
    const frame = boxFrame(box);
    travelWorld.value = { point, minutes: p => times[areas[frame.index(...worldToLonLat(p.x, p.y))] ?? 0] };
    refreshHover();
  };
  const begin = () => {
    if (!pin || pin.point !== travelPinned.peek() || !styleUp(map)) return;
    const mine = pin;
    // (what didn't come, or failed, is asked for again at the next picture or pan)
    if (!cells || !marketRowsReady.peek() || !mine.square || !mine.drives) {
      if (mine.asking) return;
      mine.asking = true;
      prepare(mine).catch(error => console.error("The world behind the pin could not load", error)).then(all => {
        mine.asking = false;
        if (all && pin === mine) begin();
      });
      return;
    }
    const box = rasterBox(map, 0.08), had = running ?? whole?.box;
    if (had && sameBox(had, box)) return;
    stop();
    running = box;
    const metres = (box.x1 - box.x0) / box.W * 2 * Math.PI * EARTH_R * Math.cos(map.getCenter().lat * Math.PI / 180);
    const res = resolutionFor(metres);
    const picture: Picture = { box, cell: cellWidthM(res) / metres, areas: new Uint32Array(box.W * box.H), times: [NaN], parked: [NaN], pixels: new Uint8ClampedArray(4 * box.W * box.H) };
    const { point } = pin, steps = fill(picture, res, pin, cells);
    let shown = performance.now();
    const slice = () => {
      const done = timed("travelWorld.slice", () => {
        const end = performance.now() + SLICE_MS;
        do if (steps.next().done) return true;
        while (performance.now() < end);
        return false;
      });
      if (!styleUp(map)) return stop();
      if (done) {
        stop();
        whole = picture;
        timed("travelWorld.lines", () => drawContours(picture.pixels, picture.areas, picture.times, box.W, box.H, picture.cell, travelLineOpacity.world));
        show(picture, point);
        void outline();
        return;
      }
      // A later view keeps the last whole picture on the map until its own is whole.
      if (!whole && performance.now() - shown > SHOW_MS) {
        show(picture, point);
        shown = performance.now();
      }
      next(slice);
    };
    next(slice);
  };
  travelPicture.subscribe(frame => {
    if (pin && (!frame?.pinned || frame.point !== pin.point)) drop();
    if (!frame?.pinned || !frame.completeAt) return;
    if (pin) {
      void outline();
      return begin();
    }
    pin = { point: frame.point, at: unit(...worldToLonLat(frame.point.x, frame.point.y)), target: frame.pin, ways: new Map() };
    begin();
  });
  // The last pin's world stays up until the new one's times by network are there.
  travelPinned.subscribe(point => { if (pin && point !== pin.point) stop(); });
  map.on("moveend", begin);
  map.on("style.load", () => {
    stop();
    whole = undefined;
    begin();
  });
}
