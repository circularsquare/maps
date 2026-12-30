// T-3695: the transit share split by the type of line ridden (`TRANSIT_TYPES`), for the mode split bars while the setting is
// on. The demand bubbles keep their three colours.
//
// A zone's split is its stops' boardings by the type of line boarded, from the shown day's figures: a boarding is
// one leg, so a trip changing between types counts once on each (by leg count; a trip's own legs are not traced,
// DECISIONS 2026-11-20). Trips within a zone count every purpose but the longer trips between places; trips to
// other places count those alone.

import { runsOf } from "./lineRuns";
import { allLong, type DemandView } from "./demand";
import type { CityId } from "./cities";
import { stationZone } from "./listScope";
import { display } from "./ui";
import { lineTypeOf } from "./vehicle";
import { linesById, stopsById, world } from "./world";
import { metresBetween } from "./frame";
import { zonesLoaded } from "./zones";
import { LINE_TYPE_BY_ID } from "./modes";
import { t } from "../i18n";

/** In bar order: raspberry farthest from car red, then teal to blueish purple (T-3695). */
export const TRANSIT_TYPES = ["cable", "ferry", "monorail", "tram", "rubberTyred", "maglev", "metro", "train", "hsr", "intercity", "bus"] as const;
/** What lines, departures and the statistics tell lines by. */
export type LineType = typeof TRANSIT_TYPES[number];
/** What track, stations, the map's Show and owned cars go by: metro and intercity run as trains there. */
export type TransitMode = Exclude<LineType, "metro" | "intercity">;
/** The same in both themes and under every bubble scheme; train is the 3-color scheme's transit blue. Metro and
 * intercity are their icon colours, near train's and high speed's: every bar's hover names the types (Anita, 12-27).
 * Aim for 15 apart in OKLab (x100) and 17 from walking's green (notes/T-3695.md).
 * Maglev keeps its icon hue and chroma even where the gap is smaller: 11.6 from bus, 11.0 from rubber-tyred,
 * 9.7 from intercity and 7.8 from metro (notes/T-8447.md). Monorail is
 * 21 from ferries and 19 from walking but 10 from trams, as teal to purple already holds five (notes/T-8001.md). Rubber-tyred's is a guess between tram's and train's.
 * Cable is 16.5 or more from the car reds and 13.7 from bus purple, at the opposite end of the transit bar. */
export const TRANSIT_COLOURS: Record<LineType, string> = {
  metro: LINE_TYPE_BY_ID.metro.colour,
  intercity: LINE_TYPE_BY_ID.intercity.colour,
  ferry: "#0e8c96",
  monorail: "#5fd3bd",
  tram: "#72c2f2",
  rubberTyred: "#2f77c9",
  maglev: LINE_TYPE_BY_ID.maglev.colour,
  cable: "#c53998",
  train: "#1e3ce6",
  hsr: "#1d2a8c",
  bus: "#9145d2",
};
export const transitName = (m: LineType): string => t(LINE_TYPE_BY_ID[m].name);

/** Each type's share of the transit trips, 0-1, summing to 1. */
export type TransitShares = Record<LineType, number>;

/** The setting is on. */
export const transitOn = (): boolean => display.value.transitModes;

/** The type of line `id` is; high speed is the line's train type (T-817), whatever track it runs on. */
function lineType(id: string): LineType | null {
  const st = world.value?.lineStats[id];
  return st ? lineTypeOf(st) : null;
}

/** A zero per type, in `TRANSIT_TYPES` order. */
const noShares = (): number[] => TRANSIT_TYPES.map(() => 0);

type Sums = Map<CityId, number[]>;
/** per day's lines (every zone's view shares them): the world they were placed with and each zone's boardings by
 * type, within and to other places */
const memo = new WeakMap<object, { at: string; within: Sums; between: Sums }>();

function sumsOf(v: DemandView): { within: Sums; between: Sums } | null {
  const w = world.value;
  if (!w) return null;
  const at = `${w.version}|${zonesLoaded.value}`;
  const had = memo.get(v.lines);
  if (had?.at === at) return had;
  const byStop = stopsById(w), byLine = linesById(w);
  const longer = allLong(v);
  const within: Sums = new Map(), between: Sums = new Map();
  const add = (m: Sums, zone: CityId, k: number, n: number) => {
    let a = m.get(zone);
    if (!a) m.set(zone, (a = noShares()));
    a[k] += n;
  };
  for (const [id, d] of v.lines) {
    const type = lineType(id);
    if (!type) continue;
    const k = TRANSIT_TYPES.indexOf(type);
    const line = byLine.get(id);
    const stops = d.stops?.length === d.boardings.length ? d.stops : line && runsOf(line.stops, w.lineStats[id]);
    if (!stops || stops.length !== d.boardings.length) continue;
    const far = longer?.get(id)?.boardings;
    for (let j = 0; j < stops.length; j++) {
      const s = byStop.get(stops[j]);
      const zone = s ? stationZone(s) : null;
      if (!zone) continue;
      const x = far?.[j] ?? 0;
      add(within, zone, k, Math.max(0, d.boardings[j] - x));
      if (x > 0) add(between, zone, k, x);
    }
  }
  const out = { at, within, between };
  memo.set(v.lines, out);
  return out;
}

const sharesOf = (a: number[] | undefined): TransitShares | null => {
  const all = a ? a.reduce((s, x) => s + x, 0) : 0;
  if (!a || !(all > 0)) return null;
  return Object.fromEntries(TRANSIT_TYPES.map((m, k) => [m, a[k] / all])) as TransitShares;
};

/** Zone `zone`'s transit by type on view `v`'s day: its trips within it, or (`between`) its trips to other places;
 * null with the setting off, or no boardings at its stops. */
export function zoneTransit(v: DemandView | null | undefined, zone: CityId | null | undefined, between = false): TransitShares | null {
  if (!transitOn() || !v || !zone) return null;
  const s = sumsOf(v);
  return s ? sharesOf((between ? s.between : s.within).get(zone)) : null;
}

/** Several zones' transit trips together: each zone's shares weighted by its transit trips `rail`. */
export function sumTransit(parts: Iterable<{ shares: TransitShares | null; rail: number }>): TransitShares | null {
  const a = noShares();
  for (const { shares, rail } of parts) if (shares && rail > 0) TRANSIT_TYPES.forEach((m, k) => (a[k] += shares[m] * rail));
  return sharesOf(a);
}

/** A trip's transit by type of line (the trip explorer): each listed route by its share of the trip's riders, and
 * within it each ride by its length, station to station in a straight line (T-3695: a trip of several types is
 * shared by leg length). Null with the setting off or no ride. */
export function tripTransit(routes: readonly { share: number; legs: readonly { kind: "ride" | "walk"; line: string; stations: string[] }[] }[]): TransitShares | null {
  const w = world.value;
  if (!transitOn() || !w) return null;
  const byStop = stopsById(w), a = noShares();
  for (const r of routes) {
    const km = noShares();
    for (const l of r.legs) {
      const type = l.kind === "ride" ? lineType(l.line) : null;
      if (!type) continue;
      let m = 0;
      for (let j = 1; j < l.stations.length; j++) {
        const p = byStop.get(l.stations[j - 1]), q = byStop.get(l.stations[j]);
        if (p && q) m += metresBetween(p.lng, p.lat, q.lng, q.lat);
      }
      km[TRANSIT_TYPES.indexOf(type)] += m;
    }
    const all = km.reduce((s, x) => s + x, 0);
    if (all > 0) km.forEach((x, k) => (a[k] += (r.share * x) / all));
  }
  return sharesOf(a);
}

/** The trips within zones `ids` together (the world's bar, the Cities tab's first row); null with the setting off. */
export function citiesTransit(ids: Iterable<CityId>, views: ReadonlyMap<CityId, DemandView>): TransitShares | null {
  if (!transitOn()) return null;
  return sumTransit([...ids].map((id) => { const v = views.get(id); return { shares: zoneTransit(v, id), rail: v?.railTripsPerDay ?? 0 }; }));
}

/** The parts transit amount `n` shows as: one per type with any, in bar order, their amounts summing to `n`. */
export function transitParts(n: number, shares: TransitShares): { mode: LineType; name: string; n: number; colour: string }[] {
  return TRANSIT_TYPES.filter((m) => shares[m] > 0).map((m) => ({ mode: m, name: transitName(m), n: n * shares[m], colour: TRANSIT_COLOURS[m] }));
}
