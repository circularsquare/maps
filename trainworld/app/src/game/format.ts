// Number and time formatting for the UI. "−" (U+2212) for negatives, as in the mock.

import type { BusSize } from "./buses";
import { CURRENCY, roundTo, type CurrencySpec } from "./currency";
import { fleetStock, trainFleet } from "./fleets";
import { flatRate, TRACK_SPECS } from "./trackKinds";
import { BUS_TYPES, TRAIN_TYPES } from "./trackSpecs";
import type { TrainType } from "./trainTypes";
import { fifths, type Level } from "./types";
import { display, shownCurrency } from "./ui";
import { upkeepScale } from "./income";
import { language, t, tCompact, tCountry, tDuration, tDurationMin, tList, tMyriad, tNumber } from "../i18n";
import type { MoneyState } from "../workers/protocol";

// one formatter each: `toLocaleString` makes a new one per call, 5-10 µs, which a panel of a few
// thousand rows felt (T-1165)
const WHOLE = new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 });
const UP_TO_3 = new Intl.NumberFormat("en-US", { maximumFractionDigits: 3 });

/** To the whole number with thousands commas: 1234567.4 -> "1,234,567". */
export const exact = (n: number): string => WHOLE.format(Math.round(n));

/** A forecast count, rounded so it does not claim more precision than a forecast has: 12,430 -> "12,400". */
export const forecast = (n: number): string => exact(n >= 1000 ? Math.round(n / 100) * 100 : n >= 100 ? Math.round(n / 10) * 10 : n);

/** "1 car", "2 cars"; `many` is `one` and an s unless given. */
export const plural = (n: number, one: string, many = one + "s"): string => `${UP_TO_3.format(n)} ${n === 1 ? one : many}`;

/** ["a", "b", "c"] -> "a, b and c" */
export const andList = (names: string[]): string => tList(names);

export const capitalise = (s: string): string => s.charAt(0).toUpperCase() + s.slice(1);

/** A short figure: `digits` of `scale` with English's `unit` ("1.84", 1e6, "M"), or in another language
 * the same value to as many significant digits in its own form ("184万", T-2672). */
export function compactOf(digits: string, scale: number, unit: string): string {
  if (language.value === "en") return digits + unit;
  return tCompact(Number(digits) * scale, digits.replace(/\D/g, "").replace(/^0+/, "").length);
}

const UNITS: [scale: number, unit: string][] = [[1e15, "Q"], [1e12, "T"], [1e9, "B"], [1e6, "M"], [1e3, "k"]];

/** `v` to `sig` significant digits, two at least, whole from 10^sig up to 999: 1.049 -> "1.0", 1.149 -> "1.1", 12.4 -> "12",
 * 125 -> "125"; 1243.7 (in 万) -> "1240". */
export function figure(v: number, sig = 2): string {
  const r = v >= 10 ** sig && v < 1000 ? Math.round(v) : Number(v.toPrecision(sig));
  return r < 10 && Number.isInteger(r) ? r.toFixed(1) : String(r);
}

/** How many significant digits a count of `n` keeps: two to 99,999, then three (12k, 125k, 1.25M, 12.4M). */
export const sigOf = (n: number): number => (n < 1e5 ? 2 : 3);

/** The one place a number is written in k, M, B, T and Q (T-4911), or in 万/億 (萬, 만, 억, ...) in a language that
 * groups by ten thousand (T-4917): `n` in the largest unit it reaches, its figure from `fig` (given the unit's
 * scale); a figure that would round up to the next unit is written in it. Under 1,000 whole; below 10,000 in those
 * languages, `fig` of the thousands (5,200). */
export function shorten(n: number, fig: (v: number, scale: number) => string): string {
  const myriad = tMyriad();
  for (const [scale, unit] of myriad ?? UNITS) {
    if (n < scale * 0.9995) continue;
    const s = fig(n / scale, scale);
    return myriad ? s + unit : compactOf(s, scale, unit);
  }
  if (myriad && n >= 999.5) return String(Math.round(Number(fig(n / 1e3, 1e3)) * 1e3));
  return String(Math.round(n));
}

/** 1049 -> "1.0k", 12400 -> "12k", 312000 -> "312k", 1.25e6 -> "1.25M", 12.4e6 -> "12.4M"; "1.2万", "31.2万", "184万" in Japanese */
export const count = (n: number): string => shorten(n, (v) => figure(v, sigOf(n)));

// Money (T-2798). Every amount the game holds is US$; these turn one into the player's currency
// (game/currency.ts) at a fixed rate, and the two `typed` helpers turn what the
// player types or steps back. The thresholds below are in the shown currency, so "$0" under $500 is
// "¥0" under ¥500, and the red for a loss (`moneyNegative`) follows the same line as the text.
const cu = (): CurrencySpec => CURRENCY[shownCurrency.value];
/** The shown currency's rate, symbol and steps (game/currency.ts). */
export const currencySpec = cu;
/** US$ in the shown currency. */
export const toShown = (usd: number): number => usd * cu().rate;
/** What the player typed or stepped to in the shown currency, in US$. */
export const fromShown = (v: number): number => v / cu().rate;
/** Whether money is shown in US$, as the game counts it. */
export const usingUsd = (): boolean => cu().rate === 1;
/** A formatted amount with a plain "$" told apart ("A$96.4B"), where the player might not notice it isn't US$. */
export const withFullSymbol = (s: string): string => { const c = cu(); return c.full ? s.replace(c.symbol, c.full) : s; };
/** A price the player typed or dragged to, in the shown currency, kept to the currency's smallest
 * step (a cent, a yen, ten won) and given back in US$. */
export const typedPrice = (shown: number): number => roundTo(shown, cu().grain) / cu().rate;
/** A price as its typing box starts: "2.90", "435". */
export const priceTyped = (usd: number): string => roundTo(usd * cu().rate, cu().grain).toFixed(cu().dp);

/** Three significant figures from a million up (T-722): 22430000 -> "$22.4M", 1.153e9 -> "$1.15B",
 * 233e6 -> "$233M"; thousands to the k; under $500 "$0". */
export function money(n: number): string {
  if (Math.abs(n) * cu().rate < 500) return cu().symbol + "0";
  return moneyShort(n);
}

/** Four significant figures, for the cash (T-722): "$11.36B", "$893.6M", trailing zeros dropped ("$6B");
 * to the dollar under a million. */
export function moneyCash(n: number): string {
  const a = Math.abs(n) * cu().rate, s = (n < 0 ? "−" : "") + cu().symbol;
  const make = (p: number): string => {
    const sig = (v: number) => String(Number(v.toPrecision(p)));
    if (a < 999.95e3) return p === 4 ? moneyExact(n) : s + compactOf(sig(a / 1e3), 1e3, "k");
    if (a >= 999.95e12) return s + compactOf(sig(a / 1e15), 1e15, "Q");
    if (a >= 999.95e9) return s + compactOf(sig(a / 1e12), 1e12, "T");
    return a >= 999.95e6 ? s + compactOf(sig(a / 1e9), 1e9, "B") : s + compactOf(sig(a / 1e6), 1e6, "M");
  };
  // T-2860: a long symbol ("−CHF 714.9M", "−AED 45,677") would not fit the top bar's box: one figure fewer, then thousands
  const out = make(4);
  return out.length > 10 ? make(3) : out;
}

/** A price in millions of US$, to a tenth, as the Build tab quotes it: 90 -> "$90M", 1.5 -> "$1.5M"; "$150万" in
 * Japanese. In a currency worth less, three significant figures, and billions from 1000M: "¥13.5B". */
export function millions(v: number): string {
  const R = cu().rate, d = v * R, y = cu().symbol;
  const dec = R === 1 ? 1 : d < 10 ? 2 : d < 100 ? 1 : 0;
  if (d >= 999.5) {
    const b = String(Number((d / 1000).toPrecision(3)));
    return y + (language.value === "en" ? tNumber(Number(b), { maximumFractionDigits: 2 }) + "B" : compactOf(b, 1e9, "B"));
  }
  return y + (language.value === "en" ? tNumber(d, { maximumFractionDigits: dec }) + "M" : compactOf(String(Number(d.toFixed(dec))), 1e6, "M"));
}

/** A range of whole millions of US$: 10, 55 -> "$10-55M"; "$1000万-5500万" in Japanese. */
export function millionsRange(lo: number, hi: number): string {
  const R = cu().rate, y = cu().symbol, big = hi * R >= 999.5, u = big ? 1e3 : 1;
  const f = (x: number) => String(Number(((x * R) / u).toPrecision(3)));
  if (language.value === "en") return `${y}${f(lo)}-${f(hi)}${big ? "B" : "M"}`;
  return `${y}${compactOf(f(lo), u * 1e6, big ? "B" : "M")}-${compactOf(f(hi), u * 1e6, big ? "B" : "M")}`;
}

/** Whether `money(n)` shows more than zero (T-2798: $500 in dollars, 500 of the shown currency). */
export const moneyShows = (n: number): boolean => Math.abs(n) * cu().rate >= 500;
/** Whether `money(n)` shows a minus, for the panels' red (T-722). */
export const moneyNegative = (n: number): boolean => n < 0 && moneyShows(n);

/** To the dollar, for the cash (T-284: it moves as fares land): 5834215320 -> "$5,834,215,320". */
export function moneyExact(n: number): string {
  return (n < 0 ? "−" : "") + cu().symbol + exact(Math.abs(n) * cu().rate);
}

/** A whole amount with no compact unit, for a round figure in a rule: 150 -> "$150", "¥22,500". */
export const moneyWhole = (usd: number): string => cu().symbol + exact(usd * cu().rate);

/** A price to the currency's own decimals (none for yen and won, ten won at a time): 2.9 -> "$2.90", "¥435". */
export function price(usd: number): string {
  const c = cu(), v = usd * c.rate;
  return c.symbol + tNumber(roundTo(v, c.grain), { minimumFractionDigits: c.dp, maximumFractionDigits: c.dp });
}

/** A small amount, for rates per km and the like: 0.15 -> "$0.15", "¥22"; a whole figure drops its decimals ("$9"). */
export function smallMoney(usd: number): string {
  const c = cu(), v = usd * c.rate;
  if (c.dp === 0) return c.symbol + (v >= 10 ? exact(v) : String(Number(v.toFixed(1))));
  const r = +v.toFixed(2);
  return c.symbol + (Number.isInteger(r) ? r : r.toFixed(2));
}

/** What a minutes-per-US$ weight is for one whole unit of the shown currency, or for the smallest round amount
 * (10, 100, ...) worth a minute or more where one unit is tiny: 4.65 a US$ in S$ -> "S$1" and 3.6, in yen ->
 * "¥100" and 3.1. T-3627 */
export function unitWeight(perUsd: number): { amount: string; w: number } {
  const rate = cu().rate;
  let n = 1;
  while ((perUsd * n) / rate < 1 && n < 1e6) n *= 10;
  return { amount: smallMoney(n / rate), w: (perUsd * n) / rate };
}

/** Three significant figures: 25.5, 133, 1.33. */
export const sig3 = (v: number): string => {
  const r = Number(v.toPrecision(3));
  return r >= 100 ? String(r) : r >= 10 ? r.toFixed(1) : r.toFixed(2);
};

/** Three significant figures, for the drawing tag (T-085): "$25.5M", "$133M", "$1.33B". */
export function moneyShort(n: number): string {
  const a = Math.abs(n) * cu().rate, s = (n < 0 ? "−" : "") + cu().symbol;
  return s + shorten(a, a < 999.5e3 ? (v) => figure(v, sigOf(a)) : sig3);
}

// Distances, lengths and speeds shown to the player (T-381). Every figure in the game is metric;
// these are the only places that turn one into miles, feet or mph, by the US units setting. Read
// while rendering, so a component that calls one redraws when the setting changes.

const M_PER_MILE = 1609.344;
const FT_PER_M = 3.280839895;

const us = () => display.value.usUnits;
const trim = (v: number, dp: number) => String(Number(v.toFixed(dp)));

/** 1520 -> "1.5 km" or "0.94 mi", 350 -> "0.35 km" or "0.22 mi" */
export function distance(m: number): string {
  if (us()) {
    const mi = m / M_PER_MILE;
    return (mi >= 1 ? mi.toFixed(1) : mi.toFixed(2)) + " mi";
  }
  return (m >= 1000 ? (m / 1000).toFixed(1) : (m / 1000).toFixed(2)) + " km";
}

/** A long length with thousands separators, whole above 100: "4,499 km", "62.4 km". */
export function bigDistance(m: number): string {
  const v = m / (us() ? M_PER_MILE : 1000);
  return `${tNumber(v, { maximumFractionDigits: v >= 100 ? 0 : 1 })} ${us() ? "mi" : "km"}`;
}

/** A limit in a rule: 1000 -> "1 km" or "0.62 mi". */
export function roughDistance(m: number): string {
  return us() ? `${trim(m / M_PER_MILE, 2)} mi` : `${trim(m / 1000, 1)} km`;
}

/** Whole units, at least one, for "3 km north-east of" place names. */
export function wholeDistance(m: number): string {
  return us() ? `${Math.max(1, Math.round(m / M_PER_MILE))} mi` : `${Math.max(1, Math.round(m / 1000))} km`;
}

/** Short lengths to the unit: platforms, curve radii, a walk. 1250 -> "1,250 m" or "4,100 ft"; feet to the nearest 10. */
export function length(m: number): string {
  const v = us() ? Math.round((m * FT_PER_M) / 10) * 10 : Math.round(m);
  return `${tNumber(v)} ${us() ? "ft" : "m"}`;
}

/** A floor's area, three significant figures: 90700 -> "90,700 m²" or "976,000 sq ft" (T-2218). */
export function area(m2: number): string {
  const v = us() ? m2 * FT_PER_M * FT_PER_M : m2;
  return `${exact(Number(v.toPrecision(3)))} ${us() ? "sq ft" : "m²"}`;
}

/** A price per area, US$ a m²: 2000 -> "$2,000 per m²" or "$186 per sq ft". */
export function perArea(usdPerM2: number, small = false): string {
  // T-3922: `small` for an amount a few dollars a m² or under (an upkeep), to the cent
  const f = small ? smallMoney : moneyWhole;
  return us() ? t("format.perSqFt", { amount: f(usdPerM2 / (FT_PER_M * FT_PER_M)) }) : t("format.perM2", { amount: f(usdPerM2) });
}

/** A distance from here: metres to the nearest 10, then kilometres; feet, then miles. */
export function shortDistance(m: number): string {
  if (us()) {
    const ft = m * FT_PER_M, mi = m / M_PER_MILE;
    if (ft < 528) return `${Math.round(ft / 10) * 10} ft`;
    return mi < 1 ? `${mi.toFixed(2)} mi` : mi < 10 ? `${mi.toFixed(1)} mi` : `${exact(mi)} mi`;
  }
  return m < 1000 ? `${Math.round(m / 10) * 10} m` : m < 10_000 ? `${(m / 1000).toFixed(1)} km` : `${exact(m / 1000)} km`;
}

/** 160 -> "160 km/h" or "99 mph"; `nearest` rounds in the shown unit (the speed key uses 5). */
export function speed(kmh: number, nearest = 1): string {
  const [v, unit] = speedParts(kmh, nearest);
  return `${v} ${unit}`;
}

/** `speed`'s figure and unit apart, for the train panel's dial (T-4243): 160 -> ["160", "km/h"] or ["99", "mph"]. */
export function speedParts(kmh: number, nearest = 1): [string, string] {
  const v = us() ? kmh / M_PER_MILE * 1000 : kmh;
  return [String(Math.round(v / nearest) * nearest), us() ? "mph" : "km/h"];
}

/** Round lengths a scale bar can show, shortest first, in metres with their labels. */
export function scaleBars(): [number, string][] {
  if (us()) return [50, 100, 200, 500, 1000, 2000, 5280].map((ft) => [ft / FT_PER_M, ft === 5280 ? `${tNumber(1)} mi` : `${tNumber(ft)} ft`]);
  return [10, 20, 50, 100, 200, 500, 1000].map((m) => [m, m >= 1000 ? `${m / 1000} km` : `${m} m`]);
}

/** The unit a per-distance price is quoted in. */
/** T-2885: a distance as the number typed for it in the shown unit, and back, m. */
export const metresToShown = (m: number): number => (us() ? m / M_PER_MILE : m / 1000);
export const metresFromShown = (v: number): number => (us() ? v * M_PER_MILE : v * 1000);
/** T-3121: a speed as the number typed for it in the shown unit, and back, km/h. */
export const kmhToShown = (kmh: number): number => (us() ? kmh / M_PER_MILE * 1000 : kmh);
export const kmhFromShown = (v: number): number => (us() ? v * M_PER_MILE / 1000 : v);
/** T-4865: a short length (track spacing) as the number typed for it in the shown unit (m or ft), and back, m. */
export const shortToShown = (m: number): number => (us() ? m * FT_PER_M : m);
export const shortFromShown = (v: number): number => (us() ? v / FT_PER_M : v);
export const shortLength = (m: number): string => (us() ? `${tNumber(Math.round(m * FT_PER_M))} ft` : `${tNumber(Math.round(m * 10) / 10)} m`);

export function distUnit(): string {
  return t("format.distUnit", { us: us() });
}

/** A price or quantity per km, per shown unit. */
export function perDistance(perKm: number): number {
  return us() ? perKm * (M_PER_MILE / 1000) : perKm;
}

export const perUnitText = (perKm: number) => smallMoney(perDistance(perKm));
/** T-807: "$9 per train-km plus $2 per car-km", in the shown unit. */
export function runCostRule(m: { runCostTrainKm: number; runCostCarKm: number }): string {
  return t("format.runCostRule", { train: perUnitText(m.runCostTrainKm), car: perUnitText(m.runCostCarKm), unit: distUnit() });
}
type UpkeepRates = { upkeepTrackKm: number; upkeepViaductKm: number; upkeepCutKm: number; upkeepBoredKm: number; upkeepStation: number; upkeepStationUnder: number; economy: number };
/** T-2676: an upkeep rate over a viaduct's, "0.7x" (the level whose cost multiple is 1.0x too). */
const upkeepMult = (v: number, m: UpkeepRates) => tNumber(m.upkeepViaductKm > 0 ? v / m.upkeepViaductKm : 1, { minimumFractionDigits: 1, maximumFractionDigits: 1 }) + "x"; // i18n-ignore
/** A km of track's upkeep a day, US$ at `rate` a km, in the shown unit to three figures: "$15k", "$32.5k". */
export const trackRate = (rate: number, m: { economy: number }): string => {
  const v = perDistance(rate * m.economy);
  return cu().symbol + shorten(v * cu().rate, (x) => String(Number(x.toPrecision(3))));
};
/** What a train (or tram) pays towards the track's upkeep per km it runs, in the shown unit: "$50"; "" where it pays none. */
export const wearRate = (type: TrainType, m: { economy: number }): string => {
  const wear: number = TRAIN_TYPES[type].wearTrainKm;
  const v = perDistance(wear * m.economy);
  // cents for the Modes window's amounts before the economy's multiple ("$0.50")
  return wear > 0 ? (v * cu().rate < 10 ? smallMoney(v) : moneyWhole(v)) : "";
};
/** T-1838, T-1931, T-2619, T-2676: the Upkeep row's hover, eight lines: "$30k per km of viaduct per day", "Ground 0.5x", "Cut and cover 2.7x", "Bored tunnel 3.7x", "$10k per station per day, $10 per rider boarding or disembarking", "$40k underground", high-speed track's own price ("$55k per km of viaduct per day") and a last line of what trains pay. */
export function upkeepLines(m: UpkeepRates & { upkeepRider: number }): string {
  const flat = (rate: number) => flatRate(TRACK_SPECS.regular, rate);
  const own = { ...m, upkeepViaductKm: flat(m.upkeepViaductKm) }, mult = (rate: number) => upkeepMult(flat(rate), own);
  return t("format.upkeepLinesRiders", { unit: distUnit(), station: money(m.upkeepStation * m.economy), under: money(m.upkeepStationUnder * m.economy), viaduct: trackRate(own.upkeepViaductKm, m), ground: mult(m.upkeepTrackKm), cut: mult(m.upkeepCutKm), bored: mult(m.upkeepBoredKm), rider: smallMoney(m.upkeepRider * m.economy), hsr: trackRate(flatRate(TRACK_SPECS.highSpeed, m.upkeepViaductKm), m), train: wearRate("train", m), tram: wearRate("tram", m) });
}
/** T-2006, T-2676: the elevation hovers' line, "0.7x upkeep"; `mult` is the level's upkeep over a viaduct's, written (`ui/trackPrice.ts` `upkeepAt`). */
export function levelUpkeepLine(mult: string): string {
  return t("format.levelUpkeepLine", { mult });
}
/** T-7983: under a list of upkeep prices, "Upkeep in Mexico: 0.53x" for each of `countries` whose upkeep is not at them. */
export function upkeepHereLines(countries: Iterable<string | null>): string[] {
  return [...new Set(countries)].flatMap((c) => (c && upkeepScale(c) !== 1 ? [t("format.upkeepHere", { name: tCountry(c), factor: factorText(upkeepScale(c)) })] : []));
}
/** T-1838: the Running trains row's hover: "Trains cost $4 per km, plus $2 per train car". */
export function runCostLine(m: { runCostTrainKm: number; runCostCarKm: number }): string {
  return t("format.runCostLine", { train: perUnitText(m.runCostTrainKm), unit: distUnit(), car: perUnitText(m.runCostCarKm) });
}
/** T-1893: the train length's hover line: "Running a train costs $4 per km, plus $2 per car". */
export function trainCostLine(m: { runCostTrainKm: number; runCostCarKm: number }): string {
  return t("format.trainCostLine", { train: perUnitText(m.runCostTrainKm), unit: distUnit(), car: perUnitText(m.runCostCarKm) });
}
/** A multiple to a hundredth, "0.39x" (T-2669). */
export const factorText = (f: number) => tNumber(f, { minimumFractionDigits: 2, maximumFractionDigits: 2 }) + "x"; // i18n-ignore
/** T-2669: the running cost rule's line for a country priced off the world list, "Running costs in Mexico: 0.39x". */
export const runCostHere = (name: string, f: number) => t("format.runCostHere", { name, factor: factorText(f) });
/** T-2669: a line's running costs over the world list, "Running costs on this line: 0.39x". */
export const runCostLineFactor = (f: number) => t("format.runCostLineFactor", { factor: factorText(f) });
/** One type of train's car price, running costs and spare cars. */
export function trainKind(m: MoneyState, type: TrainType): { carPrice: number; runCostTrainKm: number; runCostCarKm: number; spare: number } {
  const { carPrice, runTrainKm, runCarKm } = TRAIN_TYPES[type], { owned, needed } = fleetStock(m, trainFleet(type));
  return { carPrice, runCostTrainKm: runTrainKm, runCostCarKm: runCarKm, spare: Math.max(0, owned - needed) };
}

export const busesText = (n: number) => t("format.buses", { n });
/** T-1464: "$3 per bus-km", in the shown unit. */
export const busRunRule = (size: BusSize) => t("format.busRunRule", { amount: perUnitText(BUS_TYPES[size].runKm), unit: distUnit() });
/** T-1464: a route's price on Construct, "$1M per km of route". */
export const busRouteRule = (m: { busRouteKm: number }) => t("format.busRouteRule", { amount: money(perDistance(m.busRouteKm * 1e6)), unit: distUnit() });
export const boatsText = (n: number) => t("format.boats", { n });
/** T-2194: "$40 per boat-km", in the shown unit. */
export const boatRunRule = (m: { runCostBoatKm: number }) => t("format.boatRunRule", { amount: perUnitText(m.runCostBoatKm), unit: distUnit() });

/** Mile, and the metres a ruler marking it stands for (the placing rings). */
export const unitMetres = () => (us() ? M_PER_MILE : 1000);
export const unitShort = () => (us() ? "mi" : "km");

/** A headway of `m` minutes: under a minute a duration ("30s"), else minutes written by `n`. */
const headwayWords = (m: number, n: (m: number) => string): string =>
  m * 60 < 59.5 ? duration(Math.max(1, m * 60)) : t("inspector.min", { n: n(m) });

/** headway from trains per hour: "5.5 min", "5.5分", "30s" */
export function headway(tph: number): string {
  if (!tph) return t("format.headwayNone");
  return headwayWords(60 / tph, (m) => (Number.isInteger(m) ? String(m) : m.toFixed(1)));
}

/** A headway as set, in seconds: "2.25 min", "30s" */
export const headwaySet = (s: number): string => headwayWords(s / 60, (m) => tNumber(m, { maximumFractionDigits: 2 }));

/** Whole minutes as a duration, at least one: "7min", "2h 14min", "7分". */
export const minutesText = (m: number): string => tDurationMin(Math.max(1, Math.round(m)));

/** trains needed to run `tph` on a round trip of `rtS` seconds */
export function trainsNeeded(rtS: number, tph: number): number {
  return Math.ceil((rtS * tph) / 3600);
}

/** 83 -> "1min 23s", 4330 -> "1h 12min"; "1分23秒", "1時間12分" in Japanese */
export const duration = (s: number): string => tDuration(s);

export function clockTime(minute: number): string {
  const m = minute % 1440;
  return `${String(Math.floor(m / 60)).padStart(2, "0")}:${String(m % 60).padStart(2, "0")}`;
}

export function dayOf(minute: number): number {
  return Math.floor(minute / 1440);
}

export function levelLabel(l: number): string {
  const f = fifths(l), s = Number.isInteger(f) ? String(Math.abs(f)) : Math.abs(f).toFixed(1);
  return f > 0 ? "+" + s : f < 0 ? "−" + s : "0";
}

/** What a level is: a high viaduct from +3 up, a viaduct at +1 and +2, the ground, cut and cover at -1, a bored tunnel
 * at -2 and a deep one from -3 down; a height between levels (T-4754) goes by the nearest. */
export const levelName = (height: Level): string => {
  const l = Math.round(height);
  return t(l >= 3 ? "format.levelHighViaduct" : l > 0 ? "format.levelViaduct" : l === 0 ? "format.levelGround" : l === -1 ? "format.levelCutCover" : l === -2 ? "format.levelTunnel" : "format.levelDeepTunnel");
};

/** Local clock text for an exact train departure (`H:MM` or `H:MM:SS` when not on a whole minute). */
export function exactTimeText(at: number, shift: number): string {
  const s = ((Math.round(at + shift) % 86400) + 86400) % 86400;
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
  return sec ? `${h}:${String(m).padStart(2, "0")}:${String(sec).padStart(2, "0")}` : `${h}:${String(m).padStart(2, "0")}`;
}
