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

/** What a shift click on the route does where that is not what a click does: adds a stop for one direction, or makes the one
 * way stop at that very point serve both. */
export type ShiftDoes = "one" | "both";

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
  /** the plane heading of the route under the pointer, wherever the point has snapped to */
  toward: number;
  shift?: ShiftDoes;
  /** Shift is held, and without it a click here adds no stop */
  shiftOnly?: boolean;
}

/** A place on the route that takes no stop because of one there (decided by the sim's `bus_stop_try`). */
export type BlockedHit = ({ kind: "blocked"; why: "station"; name: string } | { kind: "blocked"; why: "close"; name?: string }) & { shift?: ShiftDoes };

/** What a shift click on a placed stop does (the sim's `BusStopTurn`): what a click does, or the next direction, or nothing for
 * another stop in the way. */
export const StopTurn = { None: 0, OneWay: 1, OtherWay: 2, Both: 3, Blocked: 4 } as const;
export type StopTurn = (typeof StopTurn)[keyof typeof StopTurn];

/** A placed stop under the pointer. `stays`: a loop's only stop between its ends, which a click does not take out. `turn`: once
 * the sim has said. */
export interface StopHit { kind: "stop"; x: number; y: number; name: string | undefined; oneWay?: boolean; stays?: boolean; turn?: StopTurn }

/** Where a stop would land on the route, or why it can't. */
export type Landing = { goes: true; x: number; y: number; mx: number; my: number; both?: boolean } | { goes: false; why: "station" | "close" };
/** The sim's answer for a point of the route. `shift`: a shift click's, where the buses drive both ways; without it a shift
 * click does what a click does. */
export interface TryResult { click: Landing; shift?: Landing }

/** The landing of a click, `shift` held or not. */
export const landingOf = (res: TryResult, shift: boolean): Landing => (shift && res.shift) || res.click;

export function applyTry(hit: RouteHit, res: TryResult, shift: boolean): RouteHit | BlockedHit {
  const at = landingOf(res, shift), does = res.shift?.goes ? (res.shift.both ? "both" : "one") : undefined;
  if (at.goes) {
    // (Ctrl would not keep a one way stop from the other road)
    const moved = at === res.click && Math.hypot(at.x - hit.x, at.y - hit.y) > 0.5;
    return { ...hit, x: at.x, y: at.y, mx: at.mx, my: at.my, snapped: hit.snapped || moved, shift: does, shiftOnly: !res.click.goes };
  }
  return at.why === "station"
    ? { kind: "blocked", why: "station", name: hit.name ?? t("stopMarkers.station"), shift: does }
    : { kind: "blocked", why: "close", shift: does };
}

const TURN_ROW = {
  [StopTurn.None]: null, [StopTurn.Blocked]: null,
  [StopTurn.OneWay]: "stopMarkers.shiftOneWay", [StopTurn.OtherWay]: "stopMarkers.shiftOtherWay", [StopTurn.Both]: "stopMarkers.shiftBothWays",
} as const;

/** The tag's rows under a name; none for a stop no click changes. `shift`: held. No row names a key on a touch screen. */
export function tagRows(hit: StopHit | RouteHit | BlockedHit, shift: boolean, touch: boolean): string[] {
  if (hit.kind === "stop") {
    if (shift && hit.turn === StopTurn.Blocked) return [t("stopMarkers.tooClose")];
    const row = touch ? null : TURN_ROW[hit.turn ?? StopTurn.None];
    const does = [...(hit.stays ? [] : [t("stopMarkers.remove")]), ...(row ? [t(row)] : [])];
    return does.length && hit.oneWay ? [t("stopMarkers.oneWay"), ...does] : does;
  }
  const one = hit.shift && !touch ? [t(hit.shift === "both" ? "stopMarkers.shiftBothWays" : "stopMarkers.shiftAddOneWay")] : [];
  if (hit.kind === "blocked") return [t(hit.why === "station" ? "stopMarkers.alreadyStop" : "stopMarkers.tooClose"), ...one];
  return [...(hit.unbuilt ? [t("stopMarkers.busUnbuilt")] : []), ...(hit.shiftOnly ? [] : [t("stopMarkers.add")]), ...one, ...(hit.snapped && !touch ? [t("stopMarkers.addExact")] : [])];
}

const metres = (a: { lng: number; lat: number }, b: { lng: number; lat: number }) => metresBetween(a.lng, a.lat, b.lng, b.lat);

export type StationPass = { p: RoutePoint; node: number; unbuilt: boolean };
export interface Meeting { p: RoutePosition; stop: ClockBus["stops"][number]; name: string }

/** Segment index plus fraction distinguishes nearby stretches on a winding route. */
export interface RoutePosition extends RoutePoint { along: number; heading: number }
export interface StopSpan { first: number; last: number }

/** Whether a road driven one heading is driven against another, as the sim's `bus::along` has it. */
export const against = (a: number, b: number) => Math.cos(a - b) < -1e-9;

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
    // (never across to a road that wasn't clicked)
    if (!exact && !outside(s.p) && !against(s.p.heading, here.heading)) {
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
  return { kind: "route", x: p.x, y: p.y, lng: p.lng, lat: p.lat, mx, my, ...(name ? { name } : {}), ...(pass ? { station: pass.node } : {}), ...(pass?.unbuilt ? { unbuilt: true } : {}), snapped: p !== here, toward: here.heading, ...(exact ? { exact } : {}) };
}
