// The player's fare curve (T-883, T-1112, T-1143): the fare for a trip against its length, straight
// stretches through three nodes the player places, carried on past the last at its slope. The
// first node is at 0 km (the base fare); each later one is farther and never cheaper, so a fare is
// never below the base and a longer trip never costs less.
//
// `base` and `perKm` are the first stretch as a line (the fare at 0 km and its slope). Demand's
// route search uses the average slope during stop discounts and the first stretch otherwise (`set_fare_inputs`), the sim adds the rest of the curve on each
// trip's expected length (`FareIn.curve`, `curveKnots`) and reports that extra on the lines the
// trips ride, by km (T-1516); fare income is `faresFor` plus that extra (game/money.ts), so demand and income
// charge the same trips the same fares. A new game starts at `startNodes` (game/fareDefault.ts); an
// older save's straight line becomes nodes on it at 0, 20 and 100 km.

/** [trip km, US$] */
export type FareNode = [number, number];

export const sameNodes = (a: FareNode[] | undefined, b: FareNode[]) =>
  !!a && a.length === b.length && a.every(([km, fare], i) => km === b[i][0] && fare === b[i][1]);

export interface Fares {
  base: number;
  perKm: number;
  nodes: FareNode[];
  /** T-1277: the player's fare scales by country (ISO alpha-2); the rest follow income
   * (game/income.ts) */
  scales?: Record<string, number>;
  /** T-1277: the country the curve is set for; absent in a save from before, whose curve was
   * New York's fares */
  baseline?: string;
  /** T-1521: "usd" for a curve and scales under the market-rate income rule; absent in a save
   * from before (game/income.ts `oldCurveFactor`) */
  basis?: "usd";
  /** T-2670: the income power its start key (`scales["@"]`) was set under; absent in a save from
   * before, whose key is T-1521's (0.7, game/income.ts `startFromOld`) */
  income?: number;
  /** T-1626: the fare multiplier on high-speed lines; absent for `HSR_FARE` */
  hsr?: number;
  maglev?: number;
  /** T-2194: the fare multiplier on ferry lines of Medium boats (T-3892; an older save's one multiplier
   * for every ferry); absent for the default (`FERRY_FARES`) */
  ferry?: number;
  /** T-3892: the same on ferry lines of Small and of Large boats */
  ferrySmall?: number;
  ferryLarge?: number;
  /** T-3028: the fare multiplier on bus lines; absent for `BUS_FARE` */
  bus?: number;
  /** T-3915: the fare multiplier on BRT lines in place of the bus one; absent for `BRT_FARE` */
  brt?: number;
  /** T-3567: each line's own fare multiplier, by line id, on top of the kind's above; only lines set off 1,
   * absent while none is. A line's shares carry its fare multiple (the clock worker keeps it so). */
  lines?: Record<string, number>;
  /** T-1801: the transfer fare, paid on each boarding after a trip's first, in the curve's units
   * (times a country's scale where charged); absent for 0 */
  transfer?: number;
  perStop?: number;
  /** T-2679: the reference country (ISO alpha-2), whose fares the Money tab's multiples are of: the
   * first built station's until the player picks another. It changes no fare, so demand never sees
   * it. Absent until a station is built, and in a save from before, whose own scales are then
   * rounded as they load (game/income.ts `tidyOwn`). */
  ref?: string;
  /** T-3766: true when each city charges its own multiple (`cityScales`) and no country's applies; absent for
   * country multiples (a save from before). Both lists are kept whichever applies. */
  byCity?: boolean;
  /** T-3766: the player's fare scales by city (zone id), kept as a country's are in `scales` */
  cityScales?: Record<string, number>;
  /** T-3740: the fare areas (game/fareZones.ts), absent while there are none. The stations' zones are the track
   * model's (`StationData::fare`, area id << 8 | zone). */
  zones?: FareArea[];
  /** T-3740: the id the next fare area takes, so no id is ever used twice; absent until one is made */
  zoneNext?: number;
}

/** T-3740: a fare area: its id (in its stations' codes), name and prices for 1, 2, ... zones in the curve's units
 * (the last for any more), never falling. */
/** `off`: the area is switched off, so trips pay as if it did not exist (its paint, name and prices are kept). */
export interface FareArea { id: number; name: string; prices: number[]; off?: boolean }

/** The base fare of `f` (the curve's first node), curve units. */
function baseOf(f: { base?: number; nodes?: FareNode[] }): number {
  return f.nodes?.[0]?.[1] ?? f.base ?? 0;
}
/** T-1801: the transfer fare of `f`, 0 unless set, never above its base fare (T-3689: a change never costs more
 * than a new trip; a base of 0 leaves none). Every reader takes it from here, so a lowered base or an old save's
 * larger number charges the base. */
export function transferFare(f: { transfer?: number; base?: number; nodes?: FareNode[] } | undefined): number {
  const v = f?.transfer;
  return v !== undefined && Number.isFinite(v) && v > 0 ? Math.min(v, Math.max(0, baseOf(f!))) : 0;
}
/** `f` with its transfer fare held to the base fare (dropped when 0). */
export function capTransfer<T extends { transfer?: number; base?: number; nodes?: FareNode[] }>(f: T): T {
  if (f.transfer === undefined) return f;
  const { transfer: _, ...rest } = f, v = transferFare(f);
  return (v > 0 ? { ...rest, transfer: v } : rest) as T;
}
/** A transfer fare the player set, in the curve's units: not below 0, to a hundredth of a cent
 * (as the curve's fares, so a fare typed in a country with a scale reads back as typed). */
export function tidyTransfer(v: number): number {
  return Number.isFinite(v) ? capFare(Math.round(v * 1e4) / 1e4) : 0;
}

export function tidyPerStop(v: number): number {
  return Number.isFinite(v) ? Math.sign(v) * tidyTransfer(Math.abs(v)) : 0;
}
export function meanStopDiscount(sim: typeof import("../wasm/track/sim"), nodes: FareNode[], amount: number, meanKm: number, mul: number): number {
  const rate = nodes.length > 1 ? sim.stop_discount_rate(...nodes[0], ...nodes[nodes.length - 1]) : 0;
  return sim.stop_charge(amount, rate * mul * meanKm);
}

export function perStopFare(f: { perStop?: number } | undefined): number {
  return tidyPerStop(f?.perStop ?? 0);
}

/** T-1626: a high-speed line's fares are the curve's times this unless the player sets another.
 * The base is paid once a trip; the rest of a trip's fare is times the share of its km on such
 * lines (docs: the Money section of SPEC.md). */
export const HSR_FARE = 1.25;
export const MAGLEV_FARE = 1.5; // guess
export const RAIL_FARES = { hsr: HSR_FARE, maglev: MAGLEV_FARE };
export type RailFare = keyof typeof RAIL_FARES;
export const railFareOf = (type: import("./trainTypes").TrainType | undefined): RailFare | undefined =>
  type === "highSpeed" ? "hsr" : type === "maglev" ? type : undefined;
export const HSR_FARE_MAX = 5;
export function railFare(key: RailFare, f: Partial<Record<RailFare, number>> | undefined): number {
  const v = f?.[key];
  return v !== undefined && Number.isFinite(v) && v >= 0 ? v : RAIL_FARES[key];
}
/** A multiplier the player typed or stepped to: 0 to `HSR_FARE_MAX`, in hundredths. */
export function tidyHsr(v: number): number {
  return Math.min(HSR_FARE_MAX, Math.max(0, Math.round(v * 100) / 100));
}

/** T-2194: a ferry line's fares are the curve's part above the base times its boat's multiplier
 * (notes/T-2177.md 3.7), in demand and income alike (T-2195), as the high-speed one. T-3892: one per boat
 * (`BOATS`, sim `ferry::Boat`): Small 1.50 (fast craft charge more), Medium and Large 1.00. */
export const FERRY_FARES: readonly number[] = [1.5, 1, 1];
/** A ferry line's boat, as the sim codes it: 0 Small, 1 Medium, 2 Large. */
export type Boat = 0 | 1 | 2;
export const MEDIUM: Boat = 1;
/** The `Fares` field holding each boat's multiplier. */
export const FERRY_FARE_KEYS = ["ferrySmall", "ferry", "ferryLarge"] as const;
/** The ferry multiplier of `f` for boat `boat` (Medium unless given), or the default. */
export function ferryFare(f: { ferry?: number; ferrySmall?: number; ferryLarge?: number } | undefined, boat: Boat = MEDIUM): number {
  const v = f?.[FERRY_FARE_KEYS[boat] ?? "ferry"];
  return v !== undefined && Number.isFinite(v) && v >= 0 ? v : FERRY_FARES[boat] ?? 1;
}
/** T-3028: a bus line's fares are the curve's part above the base times this; 0 to `HSR_FARE_MAX`
 * as the others, so a long bus can be made as cheap as the player likes. 0.8 since T-3856 (Anita: "a bit
 * lower"); a save that set the Bus row keeps its own. */
export const BUS_FARE = 0.8;
/** The bus multiplier of `f`, or the default. */
export function busFare(f: { bus?: number } | undefined): number {
  const v = f?.bus;
  return v !== undefined && Number.isFinite(v) && v >= 0 ? v : BUS_FARE;
}
/** T-3915: a BRT line's fares are the curve's part above the base times this instead of the bus one. */
export const BRT_FARE = 1;
/** The BRT multiplier of `f`, or the default. */
export function brtFare(f: { brt?: number } | undefined): number {
  const v = f?.brt;
  return v !== undefined && Number.isFinite(v) && v >= 0 ? v : BRT_FARE;
}
/** The `Fares` fields holding a kind of line's multiplier, each 0 to `HSR_FARE_MAX` (`tidyHsr`); every copy of
 * the fares field by field goes through this list, so a new kind is never dropped by one of them. */
export const KIND_FARE_KEYS = ["hsr", "maglev", ...FERRY_FARE_KEYS, "bus", "brt"] as const;
/** The kinds' multipliers set in `f`, tidied; a key not set (or not a number) is left out. */
export function kindFares(f: Partial<Record<(typeof KIND_FARE_KEYS)[number], unknown>>): Partial<Record<(typeof KIND_FARE_KEYS)[number], number>> {
  const out: Partial<Record<(typeof KIND_FARE_KEYS)[number], number>> = {};
  for (const k of KIND_FARE_KEYS) {
    const v = f[k];
    if (typeof v === "number" && Number.isFinite(v)) out[k] = tidyHsr(v);
  }
  return out;
}
/** T-3567, T-4253: a line's own multiplier is 0 to this, in hundredths (refused when its base fare times it is over `FARE_MAX`). */
export const LINE_FARE_MAX = 10;
/** A line's own multiplier the player typed or stepped to. */
export function tidyLineFare(v: number): number {
  return Number.isFinite(v) ? Math.min(LINE_FARE_MAX, Math.max(0, Math.round(v * 100) / 100)) : 1;
}
/** Line `id`'s own multiplier in `f`, 1 unless set. */
export function ownLineFare(f: { lines?: Record<string, number> } | undefined, id: string): number {
  const v = f?.lines?.[id];
  return v !== undefined && Number.isFinite(v) && v >= 0 ? v : 1;
}
/** The multiplier a line's rides pay on the part of the fare above the base: a ferry's, a
 * bus's (T-3915: a BRT line's own), a high-speed or maglev line's, else 1; times the line's own (T-3567). */
export function lineFareMul(line: { id: string; railFare?: RailFare; ferry?: boolean; boat?: Boat; bus?: boolean; brt?: boolean }, f: { hsr?: number; maglev?: number; ferry?: number; ferrySmall?: number; ferryLarge?: number; bus?: number; brt?: number; lines?: Record<string, number> } | undefined): number {
  const kind = line.ferry ? ferryFare(f, line.boat) : line.bus ? (line.brt ? brtFare(f) : busFare(f)) : line.railFare ? railFare(line.railFare, f) : 1;
  const own = ownLineFare(f, line.id);
  return own === 1 ? kind : kind * own;
}

/** The curve as charged in a country whose fare scale is `s`. */
export function scaleNodes(nodes: FareNode[], s: number): FareNode[] {
  return nodes.map(([k, f]) => [k, f * s]);
}
/** `curveKnots` times a country's scale. */
export function scaledKnots(f: { base: number; perKm: number; nodes?: FareNode[] }, s: number): Float32Array {
  const k = curveKnots(f);
  for (let i = 1; i < k.length; i += 2) k[i] *= s;
  return k;
}

export const NODE_KM = [0, 20, 100];
/** `START_NODES`' first stretch (T-028, T-883). */
export const START_FARE = { base: 0.0862, perKm: 0.006895 };
/** The start curve's shape (T-1670): one straight line. A new game charges it scaled up
 * (`startNodesAt`, game/fareDefault.ts: $2.50 plus 20 cents a km in the US); unscaled it is the curve
 * of a save from before T-1906 and the fallback for a save with none. */
export const START_NODES: FareNode[] = [[0, 0.0862], [20, 0.2241], [100, 0.7757]];
/** Nodes keep at least this far apart, km (so f32 keeps them in order in the sim). */
export const NODE_GAP_KM = 0.1;
export const MAX_KM = 5000;
/** T-3303: the most a node of the curve (or the transfer fare) can charge, curve US$: 400 times a US start's
 * $2.50 base. A typed 90 billion otherwise reached every money sum and the demand solve as it was. */
export const FARE_MAX = 1000;
export const FARE_LIMIT = {
  base: 500,
  perKm: 5,
};

/** `fare` with `baseMul` on the base fare and `restMul` on the part above it (where a kind of line's multiple goes). */
const multiplied = (base: number, fare: number, baseMul: number, restMul: number): number => base * baseMul + (fare - base) * restMul;

/** The share of `room` a vehicle must average, all on trips of `km`, for their fares on the curve through `nodes`, at
 * its line's multiple `mul`, to pay its `runKm` US$ a km; null with a free fare. */
export function breakEvenLoad(nodes: FareNode[], mul: number, km: number, runKm: number, room: number): number | null {
  const fare = multiplied(nodes[0]?.[1] ?? 0, fareAt(nodes, km), 1, mul);
  return fare > 0 ? runKm / ((fare / km) * room) : null;
}

// Between the points both prices are straight. Kind multiples apply only above the base.
export function passesLimit(nodes: FareNode[], baseMul: number, restMul = baseMul): boolean {
  const base = nodes[0]?.[1] ?? 0;
  const over = (km: number, fare: number) => multiplied(base, fare, baseMul, restMul) > FARE_LIMIT.base + FARE_LIMIT.perKm * km;
  return nodes.some(([k, v]) => over(k, v)) || over(MAX_KM, fareAt(nodes, MAX_KM));
}

/** A fare held between 0 and `FARE_MAX`; not a number is 0. */
const capFare = (v: number): number => (Number.isNaN(v) ? 0 : Math.min(FARE_MAX, Math.max(0, v)));

export function lineNodes(base: number, perKm: number): FareNode[] {
  return NODE_KM.map((k) => [k, base + perKm * k]);
}

/** The fare for a trip of `km` on the curve through `nodes`, US$. */
export function fareAt(nodes: FareNode[], km: number): number {
  const n = nodes.length;
  if (n === 0) return 0;
  if (n === 1) return nodes[0][1];
  let i = 1;
  while (i < n - 1 && nodes[i][0] <= km) i++;
  const [k0, f0] = nodes[i - 1], [k1, f1] = nodes[i];
  return Math.max(0, f0 + ((f1 - f0) * (km - k0)) / (k1 - k0));
}

/** T-3739: route search charges the line's rate on every ride, so a steep first stretch (a jump a
 * point 0.1 km out) would price every long ride as if the jump went on. Its rate is held to the curve's
 * average slope over this far; each pair's curve extra makes up what riders pay. */
const SEARCH_SLOPE_KM = 10;

/** The first stretch as a line: its fare at 0 km (not below 0) and its slope, no steeper than the
 * curve's average over its first `SEARCH_SLOPE_KM`. */
export function firstStretch(nodes: FareNode[]): { base: number; perKm: number } {
  if (nodes.length < 2) return { base: nodes[0]?.[1] ?? 0, perKm: 0 };
  const [[k0, f0], [k1, f1]] = nodes;
  let perKm = (f1 - f0) / (k1 - k0);
  if (k1 < SEARCH_SLOPE_KM && nodes.length > 2) {
    const avg = (fareAt(nodes, SEARCH_SLOPE_KM) - f0) / (SEARCH_SLOPE_KM - k0);
    // only when materially gentler: a straight line's own rate stays as it was to the last bit
    if (avg < perKm * (1 - 1e-6)) perKm = Math.max(0, avg);
  }
  return { base: Math.max(0, f0 - perKm * k0), perKm };
}

const cents = (v: number) => Math.round(v * 100) / 100;
/** T-1277: the curve's fares are kept finer than cents, so a fare typed in a country with a scale
 * reads back as typed */
const fine = (v: number) => Math.round(v * 1e4) / 1e4;

/** T-3739: the most points a curve has (the base fare's included). A UI limit only: saves keep the
 * list as it is and the sim takes any count (T-5335). */
export const MAX_NODES = 50;
/** Whether a curve is other than the Money tab's three points: set in the Advanced fares panel. */
export const isCustomCurve = (nodes: readonly FareNode[]): boolean => nodes.length !== NODE_KM.length;

/** `nodes` as the curve's line through its first and last node, at `NODE_KM`. */
function asLine(sorted: FareNode[]): FareNode[] {
  const [k0, f0] = sorted[0], [k1, f1] = sorted[sorted.length - 1];
  const perKm = k1 > k0 ? Math.max(0, (f1 - f0) / (k1 - k0)) : 0;
  return lineNodes(Math.max(0, f0 - perKm * k0), perKm);
}

/** 1 to `MAX_NODES` nodes, the first at 0 km: in order and apart by `NODE_GAP_KM` within range, fares
 * to a hundredth of a cent, and never falling in fare (T-3739: any count, set in the Advanced fares
 * panel). A curve not starting at 0 km, or none, becomes its line through its first and last node at
 * `NODE_KM`; past `MAX_NODES` the first ones and the last are kept. */
export function tidyNodes(nodes: FareNode[]): FareNode[] {
  if (!nodes.length) return START_NODES.map(([k, f]) => [k, f] as FareNode);
  let sorted = [...nodes].sort((a, b) => a[0] - b[0]);
  if (sorted.length > MAX_NODES) sorted = [...sorted.slice(0, MAX_NODES - 1), sorted[sorted.length - 1]];
  const out: FareNode[] = sorted[0][0] === 0 ? sorted.map(([k, f]) => [k, f] as FareNode) : asLine(sorted);
  const n = out.length;
  out[0][0] = 0;
  for (let i = 1; i < n; i++) out[i][0] = Math.min(MAX_KM - NODE_GAP_KM * (n - 1 - i), Math.max(out[i - 1][0] + NODE_GAP_KM, cents(out[i][0])));
  out[0][1] = capFare(fine(out[0][1]));
  for (let i = 1; i < n; i++) out[i][1] = Math.max(out[i - 1][1], capFare(fine(out[i][1])));
  return out;
}

/** An older save's curve (before T-3739, a two-node one before T-1143): three nodes, any other count
 * its line through its first and last node. */
export function simpleNodes(nodes: FareNode[]): FareNode[] {
  const sorted = [...nodes].sort((a, b) => a[0] - b[0]);
  return tidyNodes(sorted.length === 3 && sorted[0][0] === 0 ? sorted : sorted.length ? asLine(sorted) : sorted);
}

/** Fares from nodes the player set, or from a base and rate (an old save, a check). */
export function faresOf(f: { base?: number; perKm?: number; nodes?: FareNode[] } | undefined, fallback: { base: number; perKm: number }): Fares {
  if (f?.nodes && f.nodes.length >= 1) {
    const nodes = tidyNodes(f.nodes);
    // a base and rate given with nodes on their line stay as given, to the last digit
    if (f.base !== undefined && f.perKm !== undefined && isStraight({ base: f.base, perKm: f.perKm, nodes })) return { base: f.base, perKm: f.perKm, nodes };
    return { ...firstStretch(nodes), nodes };
  }
  const base = Math.max(0, f?.base ?? fallback.base), perKm = Math.max(0, f?.perKm ?? fallback.perKm);
  return { base, perKm, nodes: tidyNodes(lineNodes(base, perKm)) };
}

/** Whether the curve is its first stretch's straight line everywhere. */
export function isStraight(f: Fares): boolean {
  return f.nodes.every(([k, v]) => Math.abs(v - (f.base + f.perKm * k)) < 1e-6);
}

/** The knots the sim takes (`FareIn.curve`): km and US$ in pairs, none for a straight line. */
export function curveKnots(f: { base: number; perKm: number; nodes?: FareNode[] }): Float32Array {
  const full = faresOf(f, f);
  return isStraight(full) ? new Float32Array(0) : new Float32Array(full.nodes.flat());
}

/** The fare taken from `rides` trips riding `km` in all, US$, on the first stretch's line: the base
 * on each trip and the rate on the km (times `mul` on a high-speed line, T-1626), as demand charges
 * them on rides. The rest of a bent curve comes from demand itself (`LineDemand.fareX`). */
export function faresFor(f: Fares, rides: number, km: number, mul = 1): number {
  return f.base * rides + mul * f.perKm * km;
}
