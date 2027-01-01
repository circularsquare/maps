// T-2136: what the views show of the market's corridors, from the market's book and the rows the
// workers send for a place or two (game/demand.ts `rowsOf`). Each returns null while its rows are
// asked; a computed or component that calls it works out again when they land.

import { computed } from "@preact/signals";
import { CITIES, type City } from "./cities";
import { shareCode, shareOf } from "./corridorShares";
import { askEverydayPartners, demandByDay, eachCorridor, intercityDemand, INTERCITY_PLACES, marketComing, marketIn, NO_CORRIDORS, rowsLanded, rowsOf, type CorridorRows, type Corridors } from "./demand";
import { borderRatios } from "./borderTable";
import { gameReady, noTrips, zoneFailures } from "./loading";
import { loadMarketRows, longDay, marketRowsReady, placeTable, workDay } from "./marketRule";
import { marketOff, shownDay } from "./ui";
import { world } from "./world";
import type { marketKinds } from "./trip";

const PLACES = INTERCITY_PLACES.length;
/** T-789: the city view draws zones only, so it keeps the places that hold a zone (`Z` of them),
 * not every place of the market. */
const ZONE_PLACES = [...new Set(CITIES.map((c) => c.place).filter((p) => p >= 0 && p < PLACES))];
export const Z = ZONE_PLACES.length;
const zoneIndex = new Int32Array(PLACES).fill(-1);
ZONE_PLACES.forEach((p, i) => (zoneIndex[p] = i));
/** a place's index among the zone places, -1 for none */
export const zoneOf = (place: number) => (place >= 0 && place < PLACES ? zoneIndex[place] : -1);
/** each corridor endpoint that is a zone place (`zoneOf`), -1 for none; a corridor within one
 * place or with a place past the list counts nowhere */
const ends = (from: number, to: number): [number, number] =>
  from === to || from >= PLACES || to >= PLACES ? [-1, -1] : [zoneOf(from), zoneOf(to)];

/** The market's trips a day for the city view: each zone place's with every other place of the
 * market but its everyday outings (`totals`, [trips, rail, air] at `zoneOf` index * 3), all modes, by train and (T-378) by
 * plane; and a zone place's with each other zone place (`zoneRow`). `outsideTrips` adds the two up. */
export interface MarketPairs {
  c: Corridors; totals: Float64Array;
  /** T-3503: each zone place's everyday outings across its lines, `EVE` numbers at `zoneOf` index * EVE: legs, rail,
   * walking, and (T-2216) those between two lands that no rail takes, which have no way */
  everyday: Float64Array;
  rows: Map<number, Float64Array>;
  /** a selected zone place's everyday outings by partner place (`askEverydayPartners`), `undefined` once asked, null if unanswered */
  partners: Map<number, Float64Array | null | undefined>;
}
/** the width of a `zoneRowOf` row's entry for a zone place: trips, rail, air, walking, and of the trips the
 * commutes and the everyday outings */
export const ROW = 6;
const EVE = 4;
export function marketPairs(c: Corridors, everyday: number[] = []): MarketPairs {
  const b = c.book.totals, totals = new Float64Array(Z * 3), eve = new Float64Array(Z * EVE);
  for (let i = 0; i + 4 < everyday.length; i += 5) {
    const z = zoneOf(everyday[i]);
    if (z >= 0) for (let k = 0; k < EVE; k++) eve[EVE * z + k] += everyday[i + 1 + k];
  }
  if (b.length) for (let z = 0; z < Z; z++) {
    const o = 3 * ZONE_PLACES[z];
    totals[3 * z] = b[o] * c.longerScale + b[o + 1] * c.commuteScale;
    totals[3 * z + 2] = b[o + 2] * c.longerScale;
  }
  // the pairs with rail: their rail, and their longer trips by rail no longer by plane
  for (let k = 0; k < c.railAt.length; k++) {
    const r = c.longerRail[k] + c.commuteRail[k], f = c.longerRail[k] * shareOf(c.railAir[k]);
    for (const z of ends(c.railFrom[k], c.railTo[k])) if (z >= 0) { totals[3 * z + 1] += r; totals[3 * z + 2] -= f; }
  }
  return { c, totals, everyday: eve, rows: new Map(), partners: new Map() };
}
/** the shown day's, null before a result */
export const shownMarket = computed(() => {
  const r = intercityDemand.value;
  return r ? marketPairs(r.corridors, r.everyday) : null;
});
/** A city's trips a day with other places: every kind and mode (`all`), by train and by plane, and the everyday outings
 * among them as `MarketPairs.everyday` has them. `solved`: how they travel is known, from the market's result. */
export interface OutsideTrips { all: number; rail: number; air: number; everyday: ArrayLike<number>; solved: boolean }
const NO_EVERYDAY = [0, 0, 0, 0];
/**
 * `city`'s trips with other places, for the map and the city view alike, from the market's result `p` and the registry's
 * stored figures. A city nobody has opened has the same trips before and after a solve: a result holds every city's longer
 * trips and commutes, but the everyday outings of `opened` cities' packs only, so the rest keep their stored ones (no
 * rail, no walking split). A registry without the figures leaves the result's own.
 */
export function outsideTrips(city: City, p: MarketPairs | null, opened: boolean): OutsideTrips {
  const z = zoneOf(city.place), stored = marketOff() ? undefined : city.interTrips;
  const got = p && z >= 0 && p.c.book.n > 0 ? p : null;
  const everyday = stored && !(got && opened) ? [stored[1], 0, 0, 0] : got ? got.everyday.subarray(EVE * z, EVE * (z + 1)) : NO_EVERYDAY;
  const [all, rail, air] = got ? got.totals.subarray(3 * z, 3 * z + 3) : [stored?.[0] ?? 0, 0, 0];
  return { all: all + everyday[0], rail: rail + everyday[1], air, everyday, solved: !!got };
}
/** the last answer for each zone place's everyday partners, shown while a newer result's is asked */
const lastPartners = new Map<number, Float64Array>();
/**
 * Zone place `za`'s trips with each other zone place, a `ROW` entry at `zoneOf` index * ROW: the longer
 * trips and commutes between the zones, and (T-4610) the everyday outings across their lines, which the market holds
 * only as one total a place and the workers give by partner (asked with the rows, once a selection). The partners'
 * outings are scaled to the place's `everyday` total, so the kind of day and the period weights are the totals'.
 * Null while the rows, or the first partners, are asked.
 */
export function zoneRowOf(p: MarketPairs, za: number): Float64Array | null {
  const kept = p.rows.get(za);
  if (kept) return kept;
  const r = rowsOf(p.c, ZONE_PLACES[za]);
  if (!r) return null;
  if (!p.partners.has(za)) {
    p.partners.set(za, undefined);
    void askEverydayPartners(ZONE_PLACES[za]).then((v) => {
      p.partners.set(za, v);
      if (v) lastPartners.set(za, v);
      rowsLanded.value++;
    });
  }
  const asked = p.partners.get(za), partners = asked === undefined ? lastPartners.get(za) : asked;
  if (asked === undefined && !partners) return null;
  const row = new Float64Array(Z * ROW);
  eachCorridor(p.c, r, (from, to) => { const [a, b] = ends(from, to); return a >= 0 && b >= 0 && (a === za || b === za); }, (from, to, v) => {
    const [a, b] = ends(from, to), o = ROW * (a === za ? b : a);
    row[o] += v.trips; row[o + 1] += v.rail; row[o + 2] += v.air; row[o + 4] += v.commutes;
  });
  if (partners) {
    let all = 0, rail = 0, walk = 0;
    for (let i = 0; i + 3 < partners.length; i += 4) { all += partners[i + 1]; rail += partners[i + 2]; walk += partners[i + 3]; }
    const [fa, fr, fw] = [all, rail, walk].map((s, k) => (s > 0 ? p.everyday[EVE * za + k] / s : 0));
    for (let i = 0; i + 3 < partners.length; i += 4) {
      const z = zoneOf(partners[i]);
      if (z < 0 || z === za) continue;
      row[ROW * z] += partners[i + 1] * fa;
      row[ROW * z + 5] += partners[i + 1] * fa;
      row[ROW * z + 1] += partners[i + 2] * fr;
      row[ROW * z + 3] += partners[i + 3] * fw;
    }
  }
  // (the last answer stands in while a newer one is asked, and is not kept)
  if (asked !== undefined) p.rows.set(za, row);
  return row;
}
/** A row's entry for zone place index `z` as the trip explorer's kinds of trips (game/trip.ts `marketKinds`): the pair's
 * figures wherever the workers have none (`workedOut`). The rows don't carry the trips no mode takes, so `none` is 0. */
export function rowKinds(row: Float64Array, z: number): Omit<ReturnType<typeof marketKinds>, "holidays"> {
  const [total, rail, air, walk, commute, everyday] = row.subarray(ROW * z, ROW * (z + 1));
  return { long: Math.max(0, total - commute - everyday), commute, everyday, total, rail, walk, air, none: 0 };
}
/** `rowKinds` between two places on the shown day, once its rows and everyday partners are in (never the last result's
 * standing in); null where the map has no such pair. */
export async function pairKindsNow(a: number, b: number): Promise<ReturnType<typeof rowKinds> | null> {
  const p = shownMarket.peek(), za = zoneOf(a), zb = zoneOf(b);
  if (!p || za < 0 || zb < 0) return null;
  const row = await waitFor(() => (zoneRowOf(p, za), p.rows.get(za))).catch(() => null);
  return row && rowKinds(row, zb);
}
/** `zoneRowOf` for a place, from the corridors alone (checks). */
export const zoneRow = (c: Corridors, place: number): Float64Array | null => zoneRowOf(marketPairs(c), zoneOf(place));

/** A place's rows and the day's corridors they are read by. */
export interface PlaceCorridors { c: Corridors; r: CorridorRows }
/** the newest `unsolved`, kept for the views that ask again as they draw */
let kept: { place: number; day: number; borders: unknown; got: PlaceCorridors } | null = null;
/** `place`'s corridors where no market is solved, as a solve with no rail gives them (checks/t1148-market-rule.mjs). */
function unsolved(place: number, day: number): PlaceCorridors {
  const borders = borderRatios.value;
  if (kept?.place === place && kept.day === day && kept.borders === borders) return kept.got;
  const t = placeTable(place), n = t.length;
  const r: CorridorRows = {
    key: "", n, at: Uint32Array.from(t.keys()), from: new Uint32Array(n).fill(place), to: Uint32Array.from(t, (x) => x.other),
    longer: Float32Array.from(t, (x) => x.longer), commute: Float64Array.from(t, (x) => x.commute),
    air: Uint16Array.from(t, (x) => shareCode(x.air)), car: Uint16Array.from(t, (x) => shareCode(x.car)),
  };
  const got = { c: { ...NO_CORRIDORS, longerScale: longDay(day), commuteScale: workDay(day) }, r };
  kept = { place, day, borders, got };
  return got;
}
/** Nothing can carry a trip between places: the game has no station, or its load is over, no solve with a market is on its
 * way (its stations are near no city) and no city's data failed to load. */
function nothingCarries(solved: boolean): boolean {
  const s = world.value?.save;
  if (s && !s.stations.length && !s.lines.length) return true;
  return !solved && gameReady.value && !noTrips.value && !marketComing.value && !zoneFailures.value.size;
}
/** `place`'s corridors on the day shown, for every view of one city: the solve's, or the market rows' own where nothing
 * carries them. Null while they are calculated or asked. */
export function placeCorridors(place: number): PlaceCorridors | null {
  const day = shownDay.value, d = demandByDay.value[day], c = d?.intercity?.corridors ?? NO_CORRIDORS;
  const solved = marketIn(d), r = solved || marketOff() ? rowsOf(c, place) : null;
  if (r) return { c, r };
  if (!nothingCarries(solved)) return null;
  if (marketRowsReady.value) return unsolved(place, day);
  void loadMarketRows();
  return null;
}

export interface PlaceTrips { all: number; rail: number; air: number; none: number }
/** The city view's To other places: `place`'s trips with each other place, both ways, biggest first. */
export function placeFigures(place: number): [number, PlaceTrips][] | null {
  const got = placeCorridors(place);
  if (!got) return null;
  const { c, r } = got, byPlace = new Map<number, PlaceTrips>();
  eachCorridor(c, r, (from, to) => from !== to && (from === place || to === place), (from, to, v) => {
    const other = from === place ? to : from;
    const p = byPlace.get(other) ?? { all: 0, rail: 0, air: 0, none: 0 };
    p.all += v.trips;
    p.rail += v.rail;
    p.air += v.air;
    p.none += v.none;
    byPlace.set(other, p);
  });
  return [...byPlace].filter(([, p]) => p.all > 0).sort((a, b) => b[1].all - a[1].all);
}

/** T-378: the shares of the longer trips not by rail that fly and that drive on each corridor with
 * place `own`, 2 per place (`SumsCtx.modes`): NaN where the table has no row (a corridor with no
 * trips, whose bubbles carry none either, T-2122) or the shares are NaN (near places on two
 * landmasses). */
export function ownModesFrom(r: CorridorRows, own: number): Float64Array {
  const out = new Float64Array(2 * PLACES).fill(NaN);
  for (let i = 0; i < r.n; i++) {
    const p = r.from[i] === own ? r.to[i] : r.to[i] === own ? r.from[i] : -1;
    if (p >= 0 && p < PLACES) (out[2 * p] = shareOf(r.air[i])), (out[2 * p + 1] = shareOf(r.car[i]));
  }
  return out;
}

/** `f()` once it is no longer null (or undefined, with `nullDone`), asking again as rows land. */
export async function waitFor<T>(f: () => T | null | undefined, nullDone = false, ms = 30000): Promise<T> {
  const end = performance.now() + ms;
  for (;;) {
    const v = f();
    if (v !== undefined && (v !== null || nullDone)) return v as T;
    if (performance.now() > end) throw new Error("rows did not come");
    await new Promise((r) => setTimeout(r, 20));
  }
}
