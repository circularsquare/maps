// The Navigation window's figures (docs/ui-panels.md "Help"): four example trips and what every mode costs by
// distance, from the game's own rules. The rules and ride times come from effectiveTable.ts, money and the trips
// between cities from income.ts, fareDefault.ts, fareCurve.ts and marketRule.ts. Only the situations are set here:
// a home near Yonge and Eglinton in Toronto, a new game's fares, and walks and waits that depend on what is built.
// Both charts by distance are trips from center to center; the four example trips start from that home.

import { BUS_FARE, fareAt, RAIL_FARES } from "./fareCurve";
import { startNodes } from "./fareDefault";
import { BUS_MIN_PER_KM, BUS_STOP_MIN, CHOICE, COUNTS, DRIVES, FAR_DETOUR, FAR_KM, FAR_RIDE_MIN, NEAR_DRIVE_MIN, NEAR_KM, RIDES, ROAD_DETOUR, WALK_MIN_PER_KM } from "./effectiveTable";
import { carUsdPerKm, fareWeight } from "./income";
import { AIR_FARE_USD, AIR_FIXED_MIN, AIR_FROM_KM, AIR_KMH, AIR_TERMINAL_MIN, AIR_USD_PER_KM, AIR_WAIT_MIN, CAR_SHARED_BY, carCost, LONG_POWER, RULE_DRIVE, travelGroups, travelWeight } from "./marketRule";

const COUNTRY = "CA";

export type Way = "walk" | "bus" | "tram" | "metro" | "train" | "intercity" | "hsr" | "maglev" | "car" | "plane";
/** The kinds of minutes, in the key's order. */
export const KINDS = ["walk", "wait", "move", "hassle", "money"] as const;
export type Kind = (typeof KINDS)[number];
export type PartId =
  | "walk" | "walkToStop" | "walkFromStop" | "walkToStation" | "walkFromStation" | "walkBetween" | "wait" | "boarding" | "disembarking" | "changing"
  | "ride" | "fare" | "drive" | "space" | "parking" | "homeParking" | "car" | "fuel" | "toStation" | "fromStation"
  | "toAirport" | "flightWait" | "airports" | "flight" | "fromAirport";
/** One part of a trip: the effective minutes it counts as, its real minutes (0: none of its own) and its US$. */
export interface Part { id: PartId; kind: Kind; min: number; real: number; usd?: number }
export interface TripRow { way: Way; parts: Part[]; total: number; real: number; share: number }
export interface ExampleTrip {
  id: "errand" | "commute" | "friends" | "weekend";
  km: number;
  rows: TripRow[];
}

const sum = (v: readonly number[]) => v.reduce((a, b) => a + b, 0);

// ---- what each thing costs

/** The ways whose lines charge their own multiple of the distance fare. */
export const WAY_FARE: Partial<Record<Way, number>> = { bus: BUS_FARE, ...RAIL_FARES };

/** A new game's fare for `km`, US$, the part above the base times `mul`. */
function fareUsd(km: number, mul = 1): number {
  const nodes = startNodes(COUNTRY), base = nodes[0][1];
  return base + (fareAt(nodes, km) - base) * mul;
}
const walk = (id: PartId, min: number): Part => ({ id, kind: "walk", min: min * COUNTS.walk, real: min });
const wait = (min: number, id: PartId = "wait"): Part => ({ id, kind: "wait", min, real: min });
const move = (id: PartId, min: number, w = 1): Part => ({ id, kind: "move", min: min * w, real: min });
const hassle = (id: PartId, min: number, real = 0): Part => ({ id, kind: "hassle", min, real });
/** `usd` at `w` minutes a dollar. */
const money = (id: PartId, usd: number, w: number): Part => ({ id, kind: "money", min: usd * w, real: 0, usd });
const boarding = () => hassle("boarding", COUNTS.boarding), disembarking = () => hassle("disembarking", COUNTS.disembarking);

/** A bus over `km` of route with `stops` to stand at. */
const busMin = (km: number, stops: number) => km * BUS_MIN_PER_KM + Math.max(0, stops) * BUS_STOP_MIN;
const BUS_STOP_KM = 0.4;
/** The walks and waits of a bus every 6 min and a metro every 5. */
const BUS_WALKS = [3, 2], BUS_WAIT = 3, METRO_WAIT = 2.5;

type Drive = { min: number; paidMin: number; free: number; homeMin: number };
/** A car in town, `km` in a straight line. Parking where the trip ends is its mean over the drivers. */
function townCar(km: number, d: Drive): Part[] {
  return [
    move("drive", d.min, COUNTS.drive), hassle("space", COUNTS.space),
    { id: "parking", kind: "money", min: (1 - d.free) * d.paidMin, real: 0 }, { id: "homeParking", kind: "money", min: d.homeMin, real: 0 },
    money("car", COUNTS.carUsd + km * ROAD_DETOUR * COUNTS.carUsdPerKm, COUNTS.carMinPerUsd),
  ];
}
const walkWhole = (km: number) => (km <= CHOICE.walkReachKm ? km * WALK_MIN_PER_KM * COUNTS.walkWhole : Infinity);

// ---- how people choose

/** Transit's share of the trips between it and the car, from q = its effective time over the car's
 * (sim/src/demand/kernel.rs `Params::ratio_share`). */
export function ratioShare(q: number): number {
  q = Math.max(q, 0.01);
  const [lo, hi] = CHOICE.fade, held = (v: number) => Math.min(Math.max((hi - v) / (hi - lo), 0), 1);
  return 1 - (1 - held(q) / (1 + q ** 3)) * held(1 / q);
}
/** The same between cities, against the car and the plane together. */
export const longShare = (q: number): number => 1 / (1 + q ** LONG_POWER);
/** The one cost that weighs as `costs` do together between cities. */
const longTogether = (costs: number[]) => sum(costs.map((c) => c ** -LONG_POWER)) ** (-1 / LONG_POWER);

/** What several lines cost together, and each one's part of their riders, at `scale`. */
function amongLines<K extends string>(costs: Partial<Record<K, number>>, scale: number): { cost: number; part: Record<K, number> } {
  const e = Object.entries(costs) as [K, number][], least = Math.min(...e.map(([, c]) => c));
  const w = e.map(([, c]) => Math.exp(-scale * (c - least))), all = sum(w);
  return { cost: least - Math.log(all) / scale, part: Object.fromEntries(e.map(([k], i) => [k, w[i] / all])) as Record<K, number> };
}
/** `Params::band`: how sharply people pick between two lines on a trip of `km`. */
const lineScale = (km: number) => CHOICE.bands[CHOICE.bandKm.filter((k) => km >= k).length];

/** The shares of walking, transit and the car in town (`tier_choice`, `walk_no_rail`); `transit` null where there is none. */
export function townShares(km: number, transit: number | null, car: Part[], d: Pick<Drive, "paidMin" | "free">): { walk: number; transit: number; car: number } {
  const free = sum(car.filter((p) => p.id !== "parking").map((p) => p.min)), onFoot = walkWhole(km);
  const never = Number.isFinite(onFoot) && km > CHOICE.neverWalkKm ? CHOICE.neverWalk : 0;
  const scale = CHOICE.beta * Math.sqrt(Math.min(1, CHOICE.dampMin / free));
  const against = (road: number) => {
    const w = Math.exp(scale * (road - onFoot)), r = transit === null ? 0 : Math.exp(scale * (road - transit)), q = transit === null ? 0 : ratioShare(transit / road);
    const walks = w / (1 + r + w);
    return { walk: (1 - never) * walks, transit: ((1 - never) * (1 - walks) + never) * q };
  };
  const a = against(free), b = against(free + d.paidMin);
  const walks = d.free * a.walk + (1 - d.free) * b.walk, rides = d.free * a.transit + (1 - d.free) * b.transit;
  return { walk: walks, transit: rides, car: 1 - walks - rides };
}

// ---- the four trips

const row = (way: Way, parts: Part[]): TripRow => {
  const all = parts.filter((p) => p.min > 0);
  return { way, parts: all, total: sum(all.map((p) => p.min)), real: sum(all.map((p) => p.real)), share: 0 };
};
const byTime = (rows: TripRow[]) => rows.sort((a, b) => a.total - b.total);

function townTrip(id: "errand" | "commute" | "friends", lines: [Way, Part[]][], walks: boolean): ExampleTrip {
  const d = DRIVES[id], km = d.km, car = row("car", townCar(km, d)), rides = lines.map(([way, parts]) => row(way, parts));
  const { cost, part } = amongLines(Object.fromEntries(rides.map((r) => [r.way, r.total])) as Partial<Record<Way, number>>, lineScale(km));
  const s = townShares(km, cost, car.parts, d);
  // where the walk has no row, the shares are of the people who don't walk: all but 2 in 10,000
  const shown = walks ? 1 : 1 - s.walk;
  car.share = s.car / shown;
  for (const r of rides) r.share = (s.transit * part[r.way]) / shown;
  const real = km * WALK_MIN_PER_KM;
  const foot = walks ? [{ ...row("walk", [{ id: "walk", kind: "walk", min: real * COUNTS.walkWhole, real }]), share: s.walk }] : [];
  return { id, km, rows: byTime([...foot, ...rides, car]) };
}

const metroRide = () => [wait(METRO_WAIT), boarding(), move("ride", RIDES.metro.min)];
const bus = (km: number): Part[] => {
  const min = busMin(km, Math.round(km / BUS_STOP_KM) - 1);
  return [walk("walkToStop", BUS_WALKS[0]), wait(BUS_WAIT), move("ride", min, COUNTS.bus), money("fare", fareUsd(km, WAY_FARE.bus), fareWeight(COUNTRY)), walk("walkFromStop", BUS_WALKS[1])];
};
/** A change to a line, `min` of walking to its platform. */
const change = (min: number): Part[] => [hassle("changing", COUNTS.changing), { id: "walkBetween", kind: "walk", min: min * COUNTS.walkBetween, real: min }];

const errand = () => townTrip("errand", [["bus", bus(1.1)]], true);
const commute = () => {
  const km = RIDES.metro.km;
  return townTrip("commute", [
    ["metro", [walk("walkToStation", 5), ...metroRide(), disembarking(), money("fare", fareUsd(km), fareWeight(COUNTRY)), walk("walkFromStation", 4)]],
    ["bus", bus(km)],
  ], false);
};
/** The metro, then a train every 15 min. */
const friends = () => townTrip("friends", [["train", [
  walk("walkToStation", 5), ...metroRide(), ...change(3), wait(7.5), move("ride", RIDES.train.min), disembarking(),
  money("fare", fareUsd(RIDES.metro.km + RIDES.train.km), fareWeight(COUNTRY)), walk("walkFromStation", 12),
]]], false);

/** The weekend: to a city as far as Montreal. The road's time over the rule's, the parking there, and the drives to and
 * from the airports are the game's own for the two; the way from the station is 10 min that count as 17. */
const WEEKEND_KM = 506.4, WEEKEND_ROAD = { ...RULE_DRIVE, rt: 0.8964 }, WEEKEND_PAID_MIN = 2.28;
const TO_AIRPORT = 39.7, FROM_AIRPORT = 33.5, FAR_WAIT = 15, FROM_STATION = { min: 17, real: 10 };
const toStation = (): Part => {
  const parts = [walk("walkToStation", 5), ...metroRide(), ...change(3)];
  return { id: "toStation", kind: "move", min: sum(parts.map((p) => p.min)), real: sum(parts.map((p) => p.real)) };
};
const farCar = (km: number, road: typeof RULE_DRIVE, w: number, paidMin: number) => carCost(km, COUNTS.space + paidMin, [], road, w, carUsdPerKm(COUNTRY));
const flightMin = (km: number) => (km / AIR_KMH) * 60 + AIR_FIXED_MIN, flightUsd = (km: number) => AIR_FARE_USD + AIR_USD_PER_KM * km;

function weekend(): ExampleTrip {
  const km = WEEKEND_KM, base = fareUsd(0), metro = RIDES.metro.km, rail = RIDES.hsr.km;
  // the metro's km at the plain rate, the rest at high speed's
  const railUsd = base + ((fareUsd(metro + rail) - base) * (metro + rail * RAIL_FARES.hsr)) / (metro + rail);
  const rowsAt = (w: number) => {
    const c = farCar(km, WEEKEND_ROAD, w, WEEKEND_PAID_MIN);
    return [
      row("hsr", [toStation(), wait(FAR_WAIT), move("ride", RIDES.hsr.min), money("fare", railUsd, w), { id: "fromStation", kind: "move", ...FROM_STATION }]),
      row("car", [move("drive", c.driveMin), hassle("space", COUNTS.space / CAR_SHARED_BY), { id: "parking", kind: "money", min: WEEKEND_PAID_MIN / CAR_SHARED_BY, real: 0 }, money("fuel", c.runUsd, w)]),
      row("plane", [move("toAirport", TO_AIRPORT), wait(AIR_WAIT_MIN, "flightWait"), hassle("airports", AIR_TERMINAL_MIN, AIR_TERMINAL_MIN), move("flight", flightMin(km)), money("fare", flightUsd(km), w), move("fromAirport", FROM_AIRPORT)]),
    ];
  };
  const rows = rowsAt(travelWeight(COUNTRY));
  // each income group chooses alone, its dollars at their own weight
  for (const g of travelGroups(COUNTRY)) {
    const totals = rowsAt(g.w).map((r) => r.total), all = longTogether(totals);
    rows.forEach((r, i) => (r.share += g.share * (all / totals[i]) ** LONG_POWER));
  }
  return { id: "weekend", km, rows: byTime(rows) };
}

let trips: ExampleTrip[] | null = null;
export const exampleTrips = (): ExampleTrip[] => (trips ??= [errand(), commute(), friends(), weekend()]);

// ---- every mode by distance

/** A half of the plot at `km`: each way's effective minutes (null where it isn't offered) and share of the trips. */
export interface Half { km: number[]; cost: Partial<Record<Way, (number | null)[]>>; share: Partial<Record<Way, number[]>> }

/** `list`, evenly spaced on a log axis over `span`, at `km`. */
function tableAt(list: readonly number[], [from, to]: readonly [number, number], km: number): number {
  const f = Math.max(0, Math.min(1, Math.log(km / from) / Math.log(to / from))) * (list.length - 1), i = Math.min(Math.floor(f), list.length - 2);
  return list[i] + (list[i + 1] - list[i]) * (f - i);
}

/** To the city center: walks to and from the stop, waits and stops as far apart as each mode's usual, and lines 9% longer
 * than the straight way. The tram is on the street, so it has no boarding time. */
const LINE_DETOUR = 1.09, TRAIN_FROM_KM = RIDES.train.km / RIDES.train.stretches;
/** A train's walks at both ends, getting on and getting off, on both charts. */
const TRAIN_ENDS_MIN = 12 * COUNTS.walk + COUNTS.boarding + COUNTS.disembarking;
export function nearCosts(km: number): Partial<Record<Way, number>> & { car: number } {
  const line = km * LINE_DETOUR, w = fareWeight(COUNTRY), ends = COUNTS.boarding + COUNTS.disembarking;
  const ride = (k: "tram" | "metro" | "train") => (line * RIDES[k].min) / RIDES[k].km + fareUsd(line) * w;
  return {
    walk: walkWhole(km),
    bus: 6 * COUNTS.walk + BUS_WAIT + busMin(line, line / BUS_STOP_KM - 1) * COUNTS.bus + fareUsd(line, WAY_FARE.bus) * w,
    tram: 8 * COUNTS.walk + 3 + ride("tram"),
    metro: 10 * COUNTS.walk + METRO_WAIT + ends + ride("metro"),
    ...(km >= TRAIN_FROM_KM ? { train: TRAIN_ENDS_MIN + 7.5 + ride("train") } : {}),
    car: sum(cityCar(km).map((p) => p.min)),
  };
}
const cityCar = (km: number) => townCar(km, { ...DRIVES.commute, min: tableAt(NEAR_DRIVE_MIN, NEAR_KM, km) });

/** The intercity chart's train every 30 min, and what parking downtown counts as. */
const FAR_CHART_WAIT = 10, DOWNTOWN_PAID_MIN = 18;

/** T-8619: between cities, center to center like the other chart: the train's ends are that chart's, the car parks downtown, on
 * the rule's road. The airports and the drives to them are the weekend trip's. */
export function farCosts(km: number): Partial<Record<Way, number>> & { car: number; intercity: number; hsr: number; maglev: number } {
  const w = travelWeight(COUNTRY), line = km * FAR_DETOUR;
  const rail = (k: keyof typeof FAR_RIDE_MIN, mul: number) => TRAIN_ENDS_MIN + FAR_CHART_WAIT + tableAt(FAR_RIDE_MIN[k], FAR_KM, km) + fareUsd(line, mul) * w;
  return {
    car: farCar(km, RULE_DRIVE, w, DOWNTOWN_PAID_MIN).total,
    intercity: rail("intercity", 1), hsr: rail("hsr", RAIL_FARES.hsr), maglev: rail("maglev", RAIL_FARES.maglev),
    ...(km >= AIR_FROM_KM ? { plane: TO_AIRPORT + FROM_AIRPORT + AIR_TERMINAL_MIN + AIR_WAIT_MIN + flightMin(km) + flightUsd(km) * w } : {}),
  };
}

/** The shares if the player built all of it. */
function nearShares(km: number, { walk: _, car: __, ...lines }: ReturnType<typeof nearCosts>): Partial<Record<Way, number>> {
  const { cost, part } = amongLines(lines, lineScale(km)), s = townShares(km, cost, cityCar(km), DRIVES.commute);
  return { walk: s.walk, car: s.car, ...Object.fromEntries(Object.entries(part).map(([k, v]) => [k, v * s.transit])) };
}
function farShares({ car, plane, ...lines }: ReturnType<typeof farCosts>): Partial<Record<Way, number>> {
  const { cost, part } = amongLines(lines, CHOICE.longBand * Math.sqrt(Math.min(1, CHOICE.longSoftMin / car)));
  const all = longTogether([car, cost, ...(plane === undefined ? [] : [plane])]), of = (c: number) => (all / c) ** LONG_POWER;
  return { car: of(car), ...(plane === undefined ? {} : { plane: of(plane) }), ...Object.fromEntries(Object.entries(part).map(([k, v]) => [k, v * of(cost)])) };
}

const SAMPLES = 241;
function half<K extends Way>(ways: readonly K[], from: number, to: number, costs: (km: number) => Partial<Record<Way, number>>, shares: (km: number, c: never) => Partial<Record<Way, number>>): Half {
  const km = Array.from({ length: SAMPLES }, (_, i) => from * (to / from) ** (i / (SAMPLES - 1)));
  const c = km.map(costs), s = km.map((d, i) => shares(d, c[i] as never));
  return {
    km,
    cost: Object.fromEntries(ways.map((k) => [k, c.map((x) => (Number.isFinite(x[k]) ? x[k]! : null))])),
    share: Object.fromEntries(ways.map((k) => [k, s.map((x) => x[k] ?? 0)])),
  };
}
/** The ways of each half, in the order their shares are stacked. */
export const nearHalf = (from: number, to: number): Half => half(["walk", "bus", "tram", "metro", "train", "car"], from, to, nearCosts, nearShares as never);
export const farHalf = (from: number, to: number): Half => half(["plane", "maglev", "hsr", "intercity", "car"], from, to, farCosts, ((_: number, c: ReturnType<typeof farCosts>) => farShares(c)) as never);
