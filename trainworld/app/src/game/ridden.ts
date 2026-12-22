// Trips rounded to whole people (T-911), and whether anyone takes the route a trip panel draws (T-5906). Pure, types
// aside, so checks/t5906-ridden.test.mjs runs it in Node.

import type { MarketPeriod, TripMix, TripPeriod } from "./trip";

/** T-911: `n` whole people shared out by `shares` (any scale) by largest remainder, so they add up
 * to `n`; ties go to the bigger share. `pooled`: the index of a share that is many smaller ones
 * added (routes too small to list), which takes a leftover person only after every other. */
export function wholePeople(shares: number[], n: number, pooled = -1): number[] {
  const total = shares.reduce((s, x) => s + Math.max(0, x), 0);
  if (n <= 0 || total <= 0) return shares.map(() => 0);
  const raw = shares.map((x) => (Math.max(0, x) / total) * n);
  const out = raw.map(Math.floor);
  const left = n - out.reduce((s, x) => s + x, 0);
  const order = raw.map((_, i) => i).sort((a, b) => Number(a === pooled) - Number(b === pooled) || raw[b] - out[b] - (raw[a] - out[a]) || shares[b] - shares[a]);
  for (let k = 0; k < left; k++) out[order[k]]++;
  return out;
}

/** T-911: the whole number of people `n` trips a day stand for (at least one, when there are any). */
export const peopleOf = (n: number) => (n > 0 ? Math.max(1, Math.round(n)) : 0);

/** T-3641: the whole people the trip explorer's modes are shared out over: none (the model's own shares)
 * under one trip a day, where rounding to one person is all or nothing and the period rows disagree. */
export const countedPeople = (n: number) => (n >= 1 ? Math.round(n) : 0);

/** T-5906: the smallest transit share that counts as someone riding, before any rounding to whole people: a few trips a
 * day between two small areas round to 0 riders on a route many would take. */
const RIDDEN_SHARE = 0.005;
const rides = (rail: number, all: number) => all > 0 && rail / all >= RIDDEN_SHARE;

const counted = (mix: TripMix | null) => (mix ? mix.rail + mix.walk + mix.drive + mix.none : 0);

/** T-5906: whether anyone rides the route a trip between two points draws in period `t`: transit's share of the day's
 * counted trips, every shown purpose together (with none counted, of the trip's own chances), where the period has
 * riders on the route at all. */
export function tripRidden(t: Pick<TripPeriod, "pTrain" | "routes">, mix: TripMix | null): boolean {
  if (!(t.routes[0]?.share > 0)) return false;
  const all = counted(mix);
  return all > 0 ? rides(mix!.rail, all) : rides(t.pTrain, 1);
}

/** T-5906: a trip's periods with the counted riders on its route. The trips are counted for the areas around the two
 * points, so some can ride where the points themselves never do, in any period: the one route read then is theirs. */
export function withRiders<P extends Pick<TripPeriod, "routes">>(periods: (P | null)[], mix: TripMix | null): (P | null)[] {
  if (!mix || !rides(mix.rail, counted(mix)) || periods.some((p) => p && p.routes[0]?.share > 0)) return periods;
  return periods.map((p) => (p?.routes.length ? { ...p, routes: [{ ...p.routes[0], share: 1 }] } : p));
}

/** `tripRidden` between zones, in period `t`: any of the panel's three headlines (longer trips, commutes, outings), so
 * the note never denies riders one of them shows. */
export function marketRidden(t: Pick<MarketPeriod, "trips" | "rail" | "commute" | "everyday" | "routes">): boolean {
  return t.routes[0]?.share > 0 && (rides(t.rail, t.trips) || [t.commute, t.everyday].some((k) => rides(k.rail, k.legs)));
}
