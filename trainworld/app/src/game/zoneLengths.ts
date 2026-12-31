// T-2365: zones' trips by length as the panels last asked for them (the city view's graph, the top
// bar's hover), and a place's corridors as trips at a distance, for the graph's far end.

import { signal } from "@preact/signals";
import { CITIES, type City, type CityId } from "./cities";
import { greatCircleM } from "./frame";
import { demandAskTurn, demandView, eachCorridor, rowsOf, zoneTripLengths, type Corridors } from "./demand";
import type { FarTrips, TripLengths } from "./tripLengths";
import { holidayShare } from "./marketRule";
import { shownDay } from "./ui";

/** Each zone's newest answer; one of an older solve or day stays until the next lands. */
export const zoneLengths = signal<ReadonlyMap<CityId, TripLengths>>(new Map());
const asked = new Map<CityId, string>();
// T-2453: each question's turn; an answer is kept unless one asked later is already in
let turn = 0;
const answered = new Map<CityId, number>();

/** Ask for `zone`'s trips by length for the solve, round and day shown, once each, and again at each
 * `demandAskTurn` (a round of figures put in without the shown round changing). */
export function wantLengths(zone: CityId) {
  const dv = demandView.peek();
  if (!dv) return;
  const key = `${dv.version}:${dv.round}:${shownDay.peek()}:${demandAskTurn.peek()}`;
  if (asked.get(zone) === key) return;
  asked.set(zone, key);
  const n = ++turn;
  void zoneTripLengths(zone).then((t) => {
    if (!t) return void (asked.get(zone) === key && asked.delete(zone));
    if ((answered.get(zone) ?? 0) > n || t.day !== shownDay.peek()) return;
    answered.set(zone, n);
    const m = new Map(zoneLengths.peek());
    m.set(zone, t);
    zoneLengths.value = m;
  });
}

/** `zone`'s answer for the day shown, or null. */
export function lengthsOf(zone: CityId): TripLengths | null {
  const t = zoneLengths.value.get(zone);
  return t && t.day === shownDay.value ? t : null;
}

let centres: Map<number, City> | null = null;
/** A place's centre: its first zone's, as the demand client's (`centresOfPlaces`). */
const placeCity = (place: number) => {
  if (!centres) {
    centres = new Map();
    for (const c of CITIES) if (!centres.has(c.place)) centres.set(c.place, c);
  }
  return centres.get(place);
};

/** Straight-line km between two [lon, lat] points. */
const km = ([lon1, lat1]: [number, number], [lon2, lat2]: [number, number]): number => greatCircleM(lon1, lat1, lon2, lat2) / 1000;

/** The trips between `place` and every other place, as the city view's To other places counts
 * them, each at the distance between the two places' centres; null while the place's rows are
 * asked of the workers (T-2136). */
export function farTrips(place: number, c: Corridors): FarTrips[] | null {
  const r = rowsOf(c, place);
  if (!r) return null;
  const out: FarTrips[] = [];
  const here = placeCity(place)?.center;
  eachCorridor(c, r, (from, to) => from !== to && (from === place || to === place), (from, to, v) => {
    const other = from === place ? to : from;
    const there = placeCity(other)?.center;
    out.push({ other, km: here && there ? km(here, there) : Infinity, trips: v.trips, commutes: v.commutes, holidays: holidayShare(place, other) * (v.trips - v.commutes), rail: v.rail, air: v.air });
  });
  return out;
}
