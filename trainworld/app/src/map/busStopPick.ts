// Pure route-point hit selection for Manual bus stop editing (`map/busStops.ts`).

import { t } from "../i18n";
import { BUS_XFER_M } from "../game/busLinks";
import { metresBetween } from "../game/frame";
import type { ClockBus } from "../workers/protocol";
import { toMerc01 } from "./geo";

/** `bus::STATION_REACH_M` and `HAND_GAP_M`: a stop placed this near a station is that station's, this
 * near another stop is none. */
export const STATION_REACH_M = 200;
export const HAND_GAP_M = 50;

/** A point of a route, in the network's plane and in longitude and latitude. */
export interface RoutePoint { x: number; y: number; lng: number; lat: number }

export interface RouteHit {
  kind: "route";
  x: number;
  y: number;
  mx: number;
  my: number;
  name?: string;
  why?: number;
  snapped: boolean;
}

const metres = (a: { lng: number; lat: number }, b: { lng: number; lat: number }) => metresBetween(a.lng, a.lat, b.lng, b.lat);

/** Choose what hovering/clicking a route point does: snap to a stoppable station pass (unless that pass
 * already has a stop within 1 m), else surface a skipped BRT station without snapping, else snap to
 * another bus line's stop within `BUS_XFER_M`. */
export function pickOnRoute(
  stops: ClockBus["stops"],
  reachOn: { p: RoutePoint; node: number; why: number }[],
  meetOn: { p: RoutePoint; name: string }[],
  names: ReadonlyMap<string, string>,
  here: RoutePoint,
  exact = false,
): RouteHit | null {
  // on top of a stop a click adds nothing, and near a station's stop it is that stop (exact: only the gap); T-4382: a
  // station's stop does not hold off another station's, however close; same pass = same route point (< 1 m)
  let near: { p: RoutePoint; node: number; why: number } | null = null, nearM = STATION_REACH_M;
  let skipped: { p: RoutePoint; node: number; why: number } | null = null, skipM = STATION_REACH_M;
  for (const s of reachOn) {
    const d = metres(s.p, here);
    if (s.why === 0) {
      if (d <= nearM) (nearM = d), (near = s);
    } else if (d <= skipM) {
      (skipM = d), (skipped = s);
    }
  }
  if (stops.some((s) => (s.station >= 0 && !exact && near !== null ? s.station === near.node && metres(s, near.p) < 1 : metres(s, here) < (s.station >= 0 && !exact ? STATION_REACH_M : HAND_GAP_M)))) return null;
  if (exact) {
    // demand still joins a stop within `BUS_XFER_M` of another line's, so the tag says so
    const join = meetOn.filter((s) => metres(s.p, here) <= BUS_XFER_M).sort((a, b) => metres(a.p, here) - metres(b.p, here))[0];
    return { kind: "route", x: here.x, y: here.y, mx: toMerc01(here.lng, here.lat)[0], my: toMerc01(here.lng, here.lat)[1], ...(join?.name ? { name: join.name } : {}), snapped: false };
  }
  // T-2992: else near another bus line's stop, where the route passes nearest it
  let meet: { p: RoutePoint; name: string } | null = null;
  if (!near && !skipped) {
    let gap = BUS_XFER_M;
    for (const s of meetOn) {
      const d = metres(s.p, here);
      if (d <= gap) (gap = d), (meet = s);
    }
  }
  const p = near?.p ?? meet?.p ?? here, [mx, my] = toMerc01(p.lng, p.lat);
  const station = near ?? skipped;
  const name = station ? names.get(String(station.node)) ?? t("stopMarkers.station") : meet?.name || undefined;
  return { kind: "route", x: p.x, y: p.y, mx, my, ...(name ? { name } : {}), ...(skipped && !near ? { why: skipped.why } : {}), snapped: p !== here };
}
