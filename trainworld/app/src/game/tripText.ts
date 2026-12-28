// Small text helpers shared by the trip and demand panels.

import { capitalise, price, toShown } from "./format";
import { t, tDurationMin, tNumber, type MessageKey } from "../i18n";
import { purposeWords, type PurposeFilter, type PurposeKey } from "./purposes";
import type { TripLeg } from "./trip";
import { wholePeople } from "./ridden";
import { lineVehicle } from "./world";
import type { Vehicle } from "./vehicle";

/** `v` to a fixed number of decimals in the language's digits, with no thousands separator (these are
 * minutes and weights, never counts). */
const fixed = (v: number, min: number, max: number): string => tNumber(v, { minimumFractionDigits: min, maximumFractionDigits: max, useGrouping: false });

/** To one decimal place, a trailing .0 dropped. */
export const num1 = (v: number): string => fixed(v, 0, 1);

/** To one decimal place always: "3.0". */
export const fix1 = (v: number): string => fixed(v, 1, 1);

/** A US$ figure in the shown currency, to the cent or the currency's own step (T-2798): "$2.90", "¥435". */
export const usd = (v: number): string => price(v);

/** A share of 0 to 1 as a percent to one decimal: "12.3%". */
export const pct1 = (share: number): string => tNumber(share, { style: "percent", minimumFractionDigits: 1, maximumFractionDigits: 1 });

/** A share of 0 to 1 as a whole percent: "45%". */
export const pctWhole = (share: number): string => tNumber(share, { style: "percent", maximumFractionDigits: 0 });
const underOne = (): string => "<" + pctWhole(0.01);

/** A share of 0 to 1 as a whole percent; "<1%" for one too small to round to a percent. */
export const pctShare = (v: number): string => (v > 0 && v < 0.005 ? underOne() : pctWhole(Math.round(100 * v) / 100));

/** `n` of `of` as a whole percent; "<1%" for a count too small to round to one. */
export const pctOf = (n: number, of: number): string => {
  const p = of > 0 ? (100 * n) / of : 0;
  return n >= 0.5 && p < 0.5 ? underOne() : pctWhole(Math.round(p) / 100);
};

/** Whole minutes as a duration, at least one: "6min", "2h 14min". */
export const minText = (m: number): string => tDurationMin(Math.max(1, Math.round(m)));

/** Whole minutes as a duration, zero allowed: "0min", "2h 14min". */
export const minRound = (m: number): string => tDurationMin(Math.round(m));

/** Minutes to one decimal under an hour ("3.5 min"), or a duration from an hour up ("2h 14min"). */
export const minNum1 = (m: number): string => (m >= 59.95 ? tDurationMin(m) : t("inspector.min", { n: num1(m) }));

/** Minutes to one decimal always under an hour ("3.0 min"), or a duration from an hour up ("2h 14min"). */
export const minFix1 = (m: number): string => (m >= 59.95 ? tDurationMin(m) : t("inspector.min", { n: fix1(m) }));

/** T-2215: a trip between two land parts no road joins (T-2214) has no car and no walk. */
export const noRoad = (): string => t("tripText.noRoad");

/** T-5906: under a route nobody takes; `only`: no car and no plane joins the two places, so its cost is why. */
export const nobodyRides = (only: boolean): string => t(only ? "marketTrip.cutOff" : "tripText.nobodyRides");

const weight = (v: number) => fixed(v, 0, 2);

/** The modes the trip panels name, by id. */
const MODE_KEYS = {
  train: "tripText.modeTrain", walk: "tripText.modeWalk", walking: "tripText.modeWalking", drive: "tripText.modeDrive",
  none: "tripText.modeNone", plane: "tripText.modePlane", car: "tripText.modeCar",
} as const satisfies Record<string, MessageKey>;
export type ModeId = keyof typeof MODE_KEYS;
export const modeName = (m: ModeId): string => t(MODE_KEYS[m]);

/** The words of an effective time equation, by the id the model gives a term (game/trip.ts `routeTerms`)
 * or the panels add. */
const TERM_KEYS: Record<string, MessageKey> = {
  "starting the drive": "tripText.termStartingTheDrive",
  drive: "tripText.termDrive",
  "driven by a parent": "tripText.termDrivenByParent",
  "drop-off": "tripText.termDropOff",
  "parking at the station": "tripText.termParkingAtStation",
  "parking at home": "tripText.termParkingAtHome",
  car: "tripText.termCar",
  walk: "tripText.termWalk",
  wait: "tripText.termWait",
  "waiting for a train with room": "tripText.termWaitingForRoom",
  ride: "tripText.termRide",
  crowding: "tripText.termCrowding",
  "walk between stations": "tripText.termWalkBetween",
  changes: "tripText.termChanges",
  change: "tripText.termChange",
  fare: "tripText.termFare",
  "transfer fare": "tripText.termTransferFare",
  "first to come": "tripText.termFirstToCome",
  "choice of routes": "tripText.termChoiceOfRoutes",
  parking: "tripText.termParking",
  ownership: "tripText.termOwnership",
  running: "tripText.termRunning",
  "crossing fare": "tripText.termCrossingFare",
  "crossing time": "tripText.termCrossingTime",
  "airport drives": "tripText.termAirportDrives",
  "at the airports": "tripText.termAtAirports",
  "until the flight": "tripText.termUntilFlight",
  flight: "tripText.termFlight",
  stairs: "trip.stairs",
};
export const termLabel = (id: string, vehicle: Vehicle | "ride" = "ride"): string => (TERM_KEYS[id] ? t(TERM_KEYS[id], { vehicle }) : id);

/** One term of an effective time equation: "walk 8 × 1.5", "wait 3", "fare $2.90 × 3". `label` is
 * already worded (`termLabel`). */
export interface Term {
  label: string;
  /** the real amount, already formatted ("" where the term is a count of its own minutes) */
  real: string;
  weight: number;
  perceived: number;
  /** T-2798: `real` is money, and `weight` the minutes a US$ counts as; the equation writes the weight per unit of the shown currency */
  usd?: boolean;
}

/** A term's weight as written: for money, minutes per unit of the shown currency ("¥435 × 0.021"). */
function weightOf(x: Term): [number, string] {
  const r = x.usd ? toShown(1) : 1;
  const w = x.weight / r;
  return [w, r !== 1 && w < 0.1 ? fixed(Number(w.toPrecision(2)), 0, 6) : weight(w)];
}

/** "Walk 8 + wait 3 + ride 6 = 17 min": the terms' text and the total. */
export const sumLine = (terms: string, total: number): string => t("tripText.equation", { terms: capitalise(terms), total: minRound(total) });

/** The effective time hover (T-699): only the equation, in the order of the rows, "Walk 8 × 1.5 +
 * wait 3 + ride 6 = 21 min". The total is the sum of the terms' unrounded minutes. */
export function equation(terms: Term[], total = terms.reduce((s, x) => s + x.perceived, 0)): string {
  const text = terms.map((x, i) => {
    const minus = x.perceived < 0;
    const [w, wText] = weightOf(x);
    const body = `${x.label}${x.real ? " " + x.real : " " + num1(Math.abs(x.perceived))}${x.real && Math.abs(w - 1) >= 0.005 ? ` × ${wText}` : ""}`;
    return i === 0 ? body : `${minus ? "−" : "+"} ${body}`;
  }).join(" ");
  return sumLine(text, total);
}

/** T-911: shares as whole people out of `n` (null or 0: the model's own shares). */
export const roundTo = (shares: number[], n: number | null, pooled = -1): number[] => (n ? wholePeople(shares, n, pooled).map((p) => p / n) : shares);

const kind = (f: PurposeFilter) => (f === "all" ? "all" : "purpose");

export const purposeBeforeTrips = (key: PurposeKey): string => capitalise(purposeWords(key));

/** "trips", "errands trips": the purpose before the word. */
export const tripWords = (f: PurposeFilter): string => t("tripText.tripsWords", { kind: kind(f), words: f === "all" ? "" : purposeWords(f) });

/** "312k trips", "1 errands trip": a count and the word, `amount` already written. */
export const tripsAmount = (amount: string, n: number, f: PurposeFilter): string =>
  t("tripText.tripsAmount", { kind: kind(f), words: f === "all" ? "" : purposeWords(f), amount, count: Math.round(n) });

/** The hover of a ride in a route: its wait, its ride and its stops, in minutes to one decimal. `full`
 * is the wait for a train with room (T-842), `late` the extra felt wait of trips starting when no train is due for
 * hours; both 0 where the panel gives neither. */
export function rideTip(l: TripLeg, full = 0, late = 0): string {
  const vehicle = lineVehicle(l.line), bus = vehicle === "bus" || vehicle;
  const v = { bus, wait: minFix1(l.waitMin - full), full: full >= 0.05, fullMin: minFix1(full), ride: minFix1(l.min), stops: l.stops };
  return t(l.plannedFrom ? "tripText.rideTipPlanned" : "tripText.rideTip", v) + (late >= 0.05 ? t("tripText.rideTipLate", { bus, min: minFix1(late) }) : "");
}
