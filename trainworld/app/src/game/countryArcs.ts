// T-8511: the trips between countries on the Demand window's map (ui/CountryArcs.tsx): the table a freeze makes
// (pipeline/country_arcs.py, whose head describes it), on the day shown and at the player's border multipliers.

import { signal } from "@preact/signals";
import { patientFetch } from "../workers/patientFetch";
import { acrossTrips, commuteX } from "./borderMults";
import type { City } from "./cities";
import { borderX, longDay, placeTrips } from "./marketRule";

interface Table {
  countries: [code: string, lon: number, lat: number, long: number, commuters: number][];
  pairs: [key: string, long: number, commuters: number, multiplier: number][];
  grid: { step: number; north: number; width: number; runs: number[] };
  land: { q: number; rings: number[][] };
  /** by country and zone; absent from a file made without the hotels */
  regions?: Record<string, Record<string, RegionHotels>>;
}
/** T-8563: a region's hotel rooms, then its hotel towns */
export type RegionHotels = [rooms: number, ...towns: [lon: number, lat: number, rooms: number][]];
export interface Country { code: string; lon: number; lat: number; long: number; commuters: number; /** too small for a cell of the grid */ tiny: boolean }
export interface ArcsMap {
  countries: Map<string, Country>;
  pairs: Table["pairs"];
  /** the code of the country whose land is there */
  landAt: (lon: number, lat: number) => string | undefined;
  /** the hotels of each country of two regions or more, by zone */
  regions: Record<string, Record<string, RegionHotels>>;
  /** coastlines, [lon, lat] */
  land: [number, number][][];
}

/** Null until the file is in, and in a build made before a freeze has it. */
export const arcsMap = signal<ArcsMap | null>(null);
// a glob, as the file may be missing: it comes with a freeze and never with the code
const [url] = Object.values(import.meta.glob<string>("./country-arcs.json", { query: "?url", import: "default", eager: true }));
let loading: Promise<void> | null = null;
export function loadCountryArcs() {
  if (!url) return;
  loading ??= patientFetch(url)
    .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`country arcs: ${r.status}`))))
    .then((j: Table) => { arcsMap.value = open(j); })
    .catch((err) => { console.error(err); loading = null; });
}

function open({ countries, pairs, grid, land, regions = {} }: Table): ArcsMap {
  const cells = new Uint16Array(grid.runs.reduce((s, n, i) => (i % 2 ? s + n : s), 0)), seen = new Set<number>();
  for (let i = 0, at = 0; i < grid.runs.length; i += 2) {
    seen.add(grid.runs[i]);
    cells.fill(grid.runs[i], at, (at += grid.runs[i + 1]));
  }
  return {
    pairs,
    regions,
    countries: new Map(countries.map(([code, lon, lat, long, commuters], i) => [code, { code, lon, lat, long, commuters, tiny: !seen.has(i + 1) }])),
    landAt: (lon, lat) => {
      const x = Math.floor((((lon + 180) % 360 + 360) % 360) / grid.step), y = Math.floor((grid.north - lat) / grid.step);
      const n = y < 0 ? 0 : cells[y * grid.width + x];
      return n ? countries[n - 1][0] : undefined;
    },
    land: land.rings.map((r) => {
      let x = 0, y = 0;
      return Array.from({ length: r.length / 2 }, (_, i): [number, number] => [(x += r[2 * i]) / land.q, (y += r[2 * i + 1]) / land.q]);
    }),
  };
}

export interface Arc { key: string; a: string; b: string; trips: number; multiplier: number }
export interface Arcs {
  /** every pair in the file by country, most trips first */
  of: Map<string, Arc[]>;
  /** the arcs with no country picked */
  world: Arc[];
  /** a country's trips a day to and from every other one */
  total: Map<string, number>;
}
const WORLD_FLOOR = 20000, FLOOR = 300, MOST = 40, LEAST = 8, LEAST_FLOOR = 20;

export function arcsOn(m: ArcsMap, day: number): Arcs {
  const of = new Map<string, Arc[]>([...m.countries.keys()].map((c) => [c, []]));
  const total = new Map([...m.countries.values()].map((c) => [c.code, acrossTrips(c.long, c.commuters, day)]));
  const arcs = m.pairs.map(([key, long, commuters, own]): Arc => {
    const [a, b] = key.split("|"), x = borderX(a, b);
    const trips = acrossTrips(long * x, commuters * commuteX(key), day), change = trips - acrossTrips(long, commuters, day);
    const arc = { key, a, b, trips, multiplier: own * x };
    for (const c of [a, b]) { of.get(c)!.push(arc); total.set(c, total.get(c)! + change); }
    return arc;
  });
  for (const l of of.values()) l.sort((p, q) => q.trips - p.trips);
  // (the file rounds a pair and a total apart, so a border closed in the sandbox can take a few trips too many)
  for (const [c, n] of total) total.set(c, Math.max(0, n));
  return { of, total, world: arcs.filter((p) => p.trips >= WORLD_FLOOR || (p.trips >= FLOOR && [p.a, p.b].some((c) => of.get(c)![0] === p))) };
}

/** The arcs country `code` shows when it is pointed at. */
export const arcsFrom = (arcs: Arcs, code: string) => biggest(arcs.of.get(code) ?? []);
/** T-8563: the arcs region `of` shows, to others of its country: long trips both ways, as between countries. Worked out when asked
 * for, as it is one pair a region; none before the market rows are in. */
export function regionArcs(of: City, regions: City[], day: number): Arc[] {
  const rate = 2 * longDay(day);
  return biggest(regions.filter((r) => r !== of)
    .map((r) => ({ key: `${of.id}|${r.id}`, a: of.id, b: r.id, trips: rate * placeTrips(of.place, r.place), multiplier: 1 }))
    .sort((p, q) => q.trips - p.trips));
}
/** The ones of `all`, most trips first, that are drawn together. */
function biggest(all: Arc[]): Arc[] {
  const big = all.filter((p) => p.trips >= FLOOR).slice(0, MOST);
  return big.length >= LEAST ? big : all.slice(0, LEAST).filter((p) => p.trips >= LEAST_FLOOR);
}
