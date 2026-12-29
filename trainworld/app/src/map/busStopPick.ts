// Pure route-point hit selection for Manual bus stop editing (`map/busStops.ts`).

import { t } from "../i18n";
import { BUS_XFER_M } from "../game/busLinks";
import { HAND_STATION_REACH_M, HAND_TRY_START_M, HAND_TRY_STATION_M, HAND_TRY_STOP_M } from "../game/trackSpecs";
import { metresBetween } from "../game/frame";
import type { ClockBus } from "../workers/protocol";
import { toMerc01 } from "./geo";

export const STOP_SNAP_M = 60;

/** A point of a route, in the network's plane and in longitude and latitude. */
export interface RoutePoint { x: number; y: number; lng: number; lat: number }

export interface RouteHit {
  kind: "route";
  x: number;
  y: number;
  lng: number;
  lat: number;
  mx: number;
  my: number;
  name?: string;
  /** the node of the station the stop is put at, unbuilt ones too */
  station?: number;
  unbuilt?: true;
  snapped: boolean;
  exact?: true;
}

/** A place on the route that takes no stop because of one there (decided by the sim's `bus_stop_try`). */
export type BlockedHit = { kind: "blocked"; why: "station"; name: string } | { kind: "blocked"; why: "close" };

const metres = (a: { lng: number; lat: number }, b: { lng: number; lat: number }) => metresBetween(a.lng, a.lat, b.lng, b.lat);

export type StationPass = { p: RoutePoint; node: number; unbuilt: boolean };
export interface Meeting { p: RoutePosition; stop: ClockBus["stops"][number]; name: string }

/** Segment index plus fraction distinguishes nearby stretches on a winding route. */
export interface RoutePosition extends RoutePoint { along: number }
export interface StopSpan { first: number; last: number }

const canStop = (s: StationPass) => !s.unbuilt;

/** Whether the sim's `bus_stop_try` could refuse or move this pick: station pick, near an existing stop,
 * near a removed route start, or (unless exact) near a served station pass that another pass could snap to. */
export function needsSimTry(bus: Pick<ClockBus, "stops" | "firstOff" | "routeLL">, reachOn: StationPass[], hit: RouteHit): boolean {
  if (hit.station !== undefined) return true;
  if (bus.stops.some((s) => metres(s, hit) <= HAND_TRY_STOP_M)) return true;
  if (bus.firstOff && !hit.exact && bus.routeLL.length >= 2 && metres(hit, { lng: bus.routeLL[0], lat: bus.routeLL[1] }) <= HAND_TRY_START_M) return true;
  if (!hit.exact && reachOn.some((s) => canStop(s) && metres(s.p, hit) <= HAND_TRY_STATION_M)) return true;
  return false;
}

export function pickOnRoute(
  reachOn: StationPass[],
  meetOn: Meeting[],
  names: ReadonlyMap<string, string>,
  here: RoutePosition,
  span: StopSpan,
  exact = false,
): RouteHit | null {
  const outside = (p: RoutePosition) => p.along < span.first || p.along > span.last;
  if (outside(here)) return null;
  let station: StationPass | undefined, nearM = HAND_STATION_REACH_M;
  let skipped: StationPass | undefined, skipM = HAND_STATION_REACH_M;
  if (!exact) for (const s of reachOn) {
    const d = metres(s.p, here);
    if (canStop(s)) {
      if (d <= nearM) (nearM = d), (station = s);
    } else if (d <= skipM) {
      (skipM = d), (skipped = s);
    }
  }
  let meet: Meeting | undefined, gap = STOP_SNAP_M;
  let join: Meeting | undefined, walk = BUS_XFER_M;
  if (!station && !skipped) for (const s of meetOn) {
    if (!exact && !outside(s.p)) {
      const d = metres(s.p, here);
      if (d <= gap) (gap = d), (meet = s);
    }
    // A transfer without snapping depends on the other stop itself, not its projection.
    const m = metres(s.stop, here);
    if (m <= walk) (walk = m), (join = s);
  }
  // A bus snap inside station reach would move again when the sim assigns the stop.
  const target = meet?.p;
  if (target && reachOn.some((s) => canStop(s) && metres(s.p, target) <= HAND_STATION_REACH_M)) meet = undefined;
  const p = station?.p ?? meet?.p ?? here;
  const stationName = (s: StationPass) => names.get(String(s.node)) ?? t("stopMarkers.station");

  const [mx, my] = toMerc01(p.lng, p.lat);
  const pass = station ?? skipped;
  const name = pass ? stationName(pass) : (meet ?? join)?.name;
  return { kind: "route", x: p.x, y: p.y, lng: p.lng, lat: p.lat, mx, my, ...(name ? { name } : {}), ...(pass ? { station: pass.node } : {}), ...(pass?.unbuilt ? { unbuilt: true } : {}), snapped: p !== here, ...(exact ? { exact } : {}) };
}
