// Moving the camera to a station or a line (T-569, and search's picks, T-148): the Stations and
// Lines tabs' double click and the inspectors' locate button. A jump, never a flight (T-182). It
// only moves the camera; selecting is the caller's.

import { effect, untracked } from "@preact/signals";
import { activeCity, CITIES, getWorldFrame, viewedZone, type City } from "../game/cities";
import { home } from "../game/home";
import { fitView } from "../game/loading";
import { WORLD_ZOOM } from "../game/worldTotals";
import { WORLD_HOME } from "../workers/saveFile";
import { openedZones } from "../game/openedZones";
import { display, guideFinished } from "../game/ui";
import { stationZone } from "../game/listScope";
import { stopsById, world } from "../game/world";
import { placeAt, zoneAt } from "../game/zones";
import { live } from "../map/live";
import { pinFocus } from "../map/zoneFocus";
import { STATION_BOX_ZOOM } from "../map/stationGeometry";

/** The map at a station: its zoom if that is already closer than where platform boxes show. */
export function locateStation(lng: number, lat: number) {
  const map = live.map;
  if (!map) return;
  map.jumpTo({ center: [lng, lat], zoom: Math.max(map.getZoom(), STATION_BOX_ZOOM) });
  activeCity.value = zoneAt(lng, lat);
}

/** The camera at a zone's registry view, focused on that zone (a centre just past its outline, or in a neighbour's, keeps the focus). */
export function jumpToZone(c: City) {
  activeCity.value = c.id;
  viewedZone.value = c.id;
  pinFocus(c.id, c.center[0], c.center[1]);
  live.map?.jumpTo({ center: c.center, zoom: c.zoom });
}

/** A start on the world map: the Americas, Europe and East Asia in view. */
const WORLD_VIEW = { center: [20, 30] as [number, number], zoom: 1.8 };

/** A start from the player's location (T-1132): where the camera goes, taken by the next `viewStart`. */
let startAt: { center: [number, number]; zoom: number } | null = null;
export function setStartAt(at: { center: [number, number]; zoom: number } | null) {
  startAt = at;
}
/** T-3478: the start from the player's location picked, kept for `viewStart` after a reload. */
export const startAtPicked = () => startAt;

/** Move the camera to a new game's start: the city's registry view, or the world map; a start from
 * the player's location goes to that location instead. */
export function viewStart(start?: string, hasGuide = false) {
  const at = startAt;
  startAt = null;
  const c = start ? CITIES.find((x) => x.id === start) : undefined;
  if (!at && c && viewedZone.peek() === c.id && live.map && live.map.getZoom() > 9) return; // already there
  if (c && !at) jumpToZone(c);
  else {
    if (c) {
      activeCity.value = c.id;
      viewedZone.value = c.id;
    }
    live.map?.jumpTo(at ?? WORLD_VIEW);
  }
  // T-801: a start on the map is picked from the zones' zoomed-out bubbles, so Destinations goes on (T-1441)
  if (!c) display.value = { ...display.peek(), commuters: true, commuterEnd: newGameEnd(hasGuide) };
}

/** T-2685: a new game with the tutorial opens on Homes, whose card goes on to ask for Destinations;
 * any other new game opens on Destinations (T-1441). */
export function newGameEnd(hasGuide: boolean): "home" | "work" {
  return hasGuide && !guideFinished.peek() ? "home" : "work";
}

/** Furthest in a saved game opens: a district, so a lone station is not shown at street level (T-895). */
const OPEN_MAX_ZOOM = 12;

/** T-895, T-1872: a game the player opened (start menu, saves panel, imported file) opens on the city
 * view of the zone with the most built stations (most of all stations, if none is built); with no
 * stations, the zone it was started in, else the world map. Runs when the game's first state arrives
 * (`fitView`), which is before its demand. */
export function startOpenFit() {
  // T-977: untracked, since the camera move runs the map's listeners in this effect (zoomed out, the
  // city view's tags read the bubble scheme), and anything they read would make the fit run again
  effect(() => { if (fitView.value) untracked(fitOpened); });
  // a gesture's events carry the pointer, wheel or key event; the game's own camera moves have none
  live.map?.on("movestart", (e: { originalEvent?: Event }) => { if (e.originalEvent) cameraTaken = true; });
}

/** T-2477: the player has moved the camera since the game in hand was entered, so its fits leave it be. */
let cameraTaken = false;
/** A game is being entered: its fits may move the camera until the player does. */
export function enterGame() {
  cameraTaken = false;
}
/** A jump the player asked for (a search pick, a zone picked in the Cities tab), as a gesture counts. */
export function playerMovedCamera() {
  cameraTaken = true;
}

function fitOpened() {
  const w = world.peek();
  const map = live.map;
  if (!w || !map || cameraTaken) return;
  const all = w.save.stations;
  const built = all.filter((s) => s.built);
  const at = built.length ? built : all;
  if (atHome(home.peek(), at.map((s) => s.lng), at.map((s) => s.lat))) return;
  if (!at.length) return viewStart([...(openedZones.peek() ?? [])][0]);
  openAt(at.map((s) => s.lng), at.map((s) => s.lat));
}

/** T-1539: the same fit from a loading save's built stations (`stationsAhead`, x, y in world metres), as
 * soon as they are read: the game's figures can show before its first state. `homeAt`: the save's home. */
export function fitAhead(xy: Float64Array, homeAt?: string) {
  if (cameraTaken) return;
  const f = getWorldFrame(), lng: number[] = [], lat: number[] = [];
  for (let k = 0; k + 1 < xy.length; k += 2) {
    const [x, y] = f.toLonLat(xy[k], xy[k + 1]);
    lng.push(x);
    lat.push(y);
  }
  if (atHome(homeAt ?? null, lng, lat)) return;
  if (lng.length) openAt(lng, lat);
}

export function boxOf(lng: number[], lat: number[]): [[number, number], [number, number]] {
  let west = Infinity, east = -Infinity, shiftedWest = Infinity, shiftedEast = -Infinity;
  for (const x of lng) {
    const shifted = x < 0 ? x + 360 : x;
    west = Math.min(west, x);
    east = Math.max(east, x);
    shiftedWest = Math.min(shiftedWest, shifted);
    shiftedEast = Math.max(shiftedEast, shifted);
  }
  if (shiftedEast - shiftedWest < east - west) [west, east] = [shiftedWest, shiftedEast];
  return [[west, Math.min(...lat)], [east, Math.max(...lat)]];
}

/** T-2395: the camera at the game's home, if it has one: a zone's registry view, as the Cities tab's
 * double click, or for `WORLD_HOME` the stations at `lng`, `lat` fitted zoomed out far enough that
 * the top bar names the world (the world map with none). False: no home, so the caller fits. */
function atHome(at: string | null, lng: number[], lat: number[]): boolean {
  if (at === WORLD_HOME) {
    if (!lng.length) live.map?.jumpTo(WORLD_VIEW);
    else live.map?.fitBounds(boxOf(lng, lat), { padding: 70, maxZoom: HOME_WORLD_ZOOM, duration: 0 });
    return true;
  }
  const c = at ? CITIES.find((x) => x.id === at) : undefined;
  if (!c) return false;
  jumpToZone(c);
  return true;
}

/** Closest the `WORLD_HOME` start goes: just under where the top bar turns from the world to a city. */
const HOME_WORLD_ZOOM = WORLD_ZOOM - 0.25;

/** T-2395: the all cities view's go-to: every built station (all of them if none is built) in view,
 * zoomed out as a `WORLD_HOME` start is. */
export function locateAllCities() {
  const all = world.peek()?.save.stations ?? [];
  const built = all.filter((s) => s.built);
  const at = built.length ? built : all;
  atHome(WORLD_HOME, at.map((s) => s.lng), at.map((s) => s.lat));
}

/** The same view of the places given (lng, lat): the cities there are to pick from (map/cityPicks.ts), of which some have track only. */
export function locatePlaces(at: readonly [number, number][]) {
  atHome(WORLD_HOME, at.map((p) => p[0]), at.map((p) => p[1]));
}

/** T-4631: the built stations of some regions (a country's) in view, zoomed out no further than the world view. */
export function locateCountry(ids: readonly string[]) {
  const w = world.peek();
  const at = (w?.save.stations ?? []).filter((s) => s.built && ids.includes(stationZone(s) ?? ""));
  if (!at.length) return;
  const lng = at.map((s) => s.lng), lat = at.map((s) => s.lat);
  playerMovedCamera();
  live.map?.fitBounds(boxOf(lng, lat), { padding: 70, maxZoom: HOME_WORLD_ZOOM, duration: 0 });
}

/** The city view (as the Cities tab's pick) of the zone most of the points are in; all of them in view when none is in a zone. */
function openAt(lng: number[], lat: number[]) {
  const count = new Map<string, number>();
  for (let i = 0; i < lng.length; i++) {
    const z = placeAt(lng[i], lat[i]);
    if (z) count.set(z, (count.get(z) ?? 0) + 1);
  }
  let best: string | null = null, most = 0;
  for (const [z, n] of count) if (n > most) [best, most] = [z, n];
  const c = best ? CITIES.find((x) => x.id === best) : undefined;
  if (!c) return fitAll(lng, lat);
  jumpToZone(c);
}

function fitAll(lng: number[], lat: number[]) {
  live.map?.fitBounds(boxOf(lng, lat), { padding: 70, maxZoom: OPEN_MAX_ZOOM, duration: 0 });
}

/** T-2269: the map fitted to track nodes (a blueprint stretch's ends); one node as a station. */
export function locateNodes(ids: readonly number[]) {
  const w = world.peek();
  locatePoints(ids.flatMap((id) => w?.nodes.get(id) ?? []), 15);
}

export function locatePoints(at: readonly { lng: number; lat: number }[], closest: number, furthest?: number) {
  const map = live.map;
  if (!map || !at.length) return;
  const lng = at.map((n) => n.lng), lat = at.map((n) => n.lat);
  const bounds = boxOf(lng, lat);
  if (bounds[1][0] - bounds[0][0] + bounds[1][1] - bounds[0][1] < 1e-4) {
    if (furthest === undefined) return locateStation(lng[0], lat[0]);
    map.jumpTo({ center: at[0], zoom: closest });
  } else {
    const options = { padding: 60, maxZoom: closest };
    if (furthest !== undefined && (map.cameraForBounds(bounds, options)?.zoom ?? 0) < furthest)
      map.jumpTo({ center: at[0], zoom: furthest });
    else map.fitBounds(bounds, { ...options, duration: 0 });
  }
  const c = map.getCenter();
  activeCity.value = zoneAt(c.lng, c.lat);
}

/** The map fitted to a line's stops. */
export function locateLine(stopIds: readonly string[]) {
  const map = live.map;
  const w = world.peek(), at = w ? stopsById(w) : null;
  const stops = stopIds.flatMap((id) => at?.get(id) ?? []);
  if (!map || !stops.length) return;
  if (stops.length === 1) return locateStation(stops[0].lng, stops[0].lat);
  const lng = stops.map((s) => s.lng), lat = stops.map((s) => s.lat);
  map.fitBounds(boxOf(lng, lat), { padding: 60, maxZoom: 15, duration: 0 });
  const c = map.getCenter();
  activeCity.value = zoneAt(c.lng, c.lat);
}
