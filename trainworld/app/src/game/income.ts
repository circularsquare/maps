// T-1277 (with T-1166, T-1521): fares by national income, in US dollars at market rates. A fare
// dollar costs a rider `FARE_W_REF` x (GDP per head / `FARE_Y_REF`)^-`FARE_E` perceived minutes, by
// the country the trip starts in (the plane's fare by the departing country; the local layers' car
// money stays at 3 minutes a dollar, the market's longer trips weigh it by income group, T-1431,
// below). Each country charges the player's fare curve times its fare scale: the player's own figure
// (`Fares.scales`), else the default (`defaultScale`): its income scale, (its income over
// `FARE_BASELINE`'s, a lower-middle-income country, to the same power, in tenths), over the start
// country's in a new game (T-1906), whose curve is its start country's fares. GDP per head at market rates: countryIncome.json `usd`
// (notes/T-1521/money_table.py, World Bank NY.GDP.PCAP.CD). T-1521 had the exponent 0.7 (T-1277's 0.5 at PPP);
// T-2670 (Anita, 2026-11-06, T-2668 option N) makes it 0.5 at market rates for both the fare scale and the
// minutes a dollar, so a default fare still weighs the same with riders everywhere and fares scale more
// gently with income (notes/T-2668.md). The income scale is anchored on the US's T-1521 figure, 11.6, so
// every saved curve charges the US what it did.

import { TRAIN_TYPES } from "./trackSpecs";
import type { TrainType } from "./trainTypes";
import table from "./countryIncome.json";
import fareBits from "./fareBits.json";

export const FARE_W_REF = 4.4;
export const FARE_Y_REF = 90000;
export const FARE_E = 0.5;
/** T-2670: the power a save's fares were set under when it carries none (`Fares.income`): T-1521's. */
export const OLD_FARE_E = 0.7;
/** T-2670: the US's income scale, T-1521's, which every other country's is set from. */
export const US_SCALE = 11.6;
/** India, the largest lower-middle-income country (GDP per head about $2,700): its weight is the
 * regional market's (`curveWeight`), and a country without a figure takes its income. */
export const FARE_BASELINE = "IN";
/** Fare scales, as stored, go from this to `SCALE_MAX`. */
export const SCALE_MIN = 0.1;
export const SCALE_MAX = 19.9;
/** The panel's step, in its own units. */
export const SHOWN_STEP = 0.05;

const T = table as { usd: Record<string, number>; gdp: Record<string, number>; car?: Record<string, number>; quint?: Record<string, number[]> };
const GDP = T.usd;
const gdpOf = (country: string | undefined): number => (country && GDP[country]) || GDP[FARE_BASELINE];
const tenth = (v: number) => Math.min(SCALE_MAX, Math.max(SCALE_MIN, Math.round(v * 10) / 10));
const hundredth = (v: number) => Math.min(SCALE_MAX, Math.max(SCALE_MIN, Math.round(v * 100) / 100));

/** T-2669 (T-2668 option N): a country's train running costs over the world price list (the US's),
 * (its GDP per head over the US's)^`RUN_E`, to a hundredth; 1 outside every zone or for a country
 * without a figure. Mostly wages, so they follow income, as upkeep does (`upkeepScale`), all but a type's `runFixed`
 * share (half of maglev's); construction and trains stay at world prices. */
export const RUN_E = 0.5;
export const runScale = (country: string | null | undefined): number => {
  const g = country ? GDP[country] : undefined;
  return g ? Math.max(0.01, Math.round((g / GDP.US) ** RUN_E * 100) / 100) : 1;
};
/** T-7983: a country's upkeep over the world price list, which is France's: its running costs over
 * France's; 1 outside every country and for one without an income figure. */
export const upkeepScale = (country: string | null | undefined): number =>
  country && GDP[country] ? runScale(country) / runScale("FR") : 1;
/** T-2669: a line's running cost factor, its running km split between regions (`[zone, share]`,
 * game/regionMoney.ts `lineShares`'s `run`) each at its country's `runScale` (or another `scale`); 1 with none. */
export function runFactorOf(shares: readonly [string, number][] | undefined, countryOf: (zone: string) => string | null | undefined, scale = runScale): number {
  if (!shares?.length) return 1;
  let f = 0, t = 0;
  for (const [z, s] of shares) { f += s * scale(z ? countryOf(z) : null); t += s; }
  return t > 0 ? f / t : 1;
}

/** A line's running cost over the world price list: its type's `runFixed` share at that price, the rest at
 * its countries' (`runFactorOf`). */
export function lineRunFactorOf(type: TrainType | undefined, shares: Parameters<typeof runFactorOf>[0], countryOf: Parameters<typeof runFactorOf>[1]): number {
  const fixed = type ? TRAIN_TYPES[type].runFixed : 0;
  return fixed + (1 - fixed) * runFactorOf(shares, countryOf);
}

// T-4199: JS `**` gives other last bits in other engines (Chrome and Node differ on a few hundred market rows),
// and the market's corridor file is keyed by the fare figures `marketWorld` gives the demand workers. So the
// figures below that use it are fareBits.json's (worked out in Chrome by tools/fare_bits.mjs) wherever that is
// within rounding of this engine's own, the same bits in every engine; else (its inputs changed since) the engine's.
const BITS = fareBits as { eps: number; fw: Record<string, number>; fg: Record<string, number[]> };
const kept = (bits: number | undefined, own: number): number => (bits !== undefined && Math.abs(bits - own) <= 1e-12 * Math.abs(own) ? bits : own);
const gdpKey = (country: string | undefined): string => (country && GDP[country] ? country : FARE_BASELINE);
const fareWeightOwn = (country: string): number => FARE_W_REF * (GDP[country] / FARE_Y_REF) ** -FARE_E;
/** Perceived minutes a fare dollar costs a rider from `country`. */
export const fareWeight = (country: string | undefined): number => {
  const k = gdpKey(country);
  return kept(BITS.fw[k], fareWeightOwn(k));
};
/** The fare scale a country's income gives: a save from before T-1906 charges it where the player
 * set none. T-2670: the US's 11.6 times (its income over the US's)^`FARE_E`, in tenths (India 2.0,
 * Mexico 4.6, Japan 7.3). */
export const incomeScale = (country: string | undefined): number => tenth(US_SCALE * (gdpOf(country) / GDP.US) ** FARE_E);
/** T-2670: perceived minutes a dollar of the curve as set, the regional market's weight: every country
 * at its default scale weighs the curve about this (a country's scale times its minutes a dollar is
 * the same everywhere but for the scales' tenths). */
export const curveWeight = (): number => fareWeight(FARE_BASELINE) * incomeScale(FARE_BASELINE);
/** T-2670: a start key (`START`) saved under T-1521's rule, its start country's income scale then, as
 * that country's income scale now. */
export const startFromOld = (s: number): number => tenth(US_SCALE * ((s ** (1 / OLD_FARE_E) * GDP[FARE_BASELINE]) / GDP.US) ** FARE_E);
/** T-1906: the key in `Fares.scales` holding the income scale of the country a new game started in,
 * whose fares the curve is: every other country charges it times its income scale over that one. A
 * save from before has none, its curve in `FARE_BASELINE`'s units and each country at its income
 * scale. */
export const START = "@";
/** T-1906's first form, in a few saves of 2026-11-02: every country at this one scale. */
export const EVERY = "*";
/** With either key, the player's own scales are kept as multiples of each country's default. */
const relative = (scales: Record<string, number> | undefined) => scales?.[START] !== undefined || scales?.[EVERY] !== undefined;
/** The scale `country` charges unless the player sets one. */
export function defaultScale(country: string | undefined, scales: Record<string, number> | undefined): number {
  const start = scales?.[START], all = scales?.[EVERY];
  if (start !== undefined && Number.isFinite(start) && start > 0) return incomeScale(country) / start;
  return all !== undefined && Number.isFinite(all) ? hundredth(all) : incomeScale(country);
}
/** The fare scale in `country`: the player's, else the default. A player's scale is kept as a
 * multiple of the country's default with either key, else as the scale itself. */
export function fareScale(country: string | undefined, scales: Record<string, number> | undefined): number {
  const own = country && country !== START && country !== EVERY ? scales?.[country] : undefined;
  if (own === undefined || !Number.isFinite(own)) return defaultScale(country, scales);
  return relative(scales) ? own * defaultScale(country, scales) : own;
}
/** T-2021: a player's scale in a save without a reference country (`Fares.ref`), as it loads: its
 * multiple of the country's default to the nearest 0.01x. */
export function tidyOwn(country: string, v: number, scales: Record<string, number> | undefined): number {
  return relative(scales) ? hundredth(v) : Math.min(SCALE_MAX, Math.max(0.01, Math.round((v / defaultScale(country, scales)) * 100) / 100)) * defaultScale(country, scales);
}
/** T-2679: a player's scale as the worker keeps it: as set, so a multiple of the reference country
 * (`storedScale`) holds exactly. */
export const keepOwn = (v: number): number => Math.min(1000, Math.max(0.001, v));
/** T-3239: what a curve dollar is in `FARE_BASELINE`'s units: a game from T-1906 on keeps its curve in
 * its start country's dollars, every country charging its income scale over the start's (`START`). */
const curveUnit = (scales: Record<string, number> | undefined): number => {
  const start = scales?.[START];
  return start !== undefined && Number.isFinite(start) && start > 0 ? start : 1;
};
/** T-3239: perceived minutes a dollar of the curve as set costs a local trip's riders, as every country
 * at its default scale weighs it. */
export const marketCurveWeight = (scales: Record<string, number> | undefined): number => curveWeight() / curveUnit(scales);
/** T-3239 (Anita's option A): the regional market's own weight, which its route search charges fares
 * at: a longer trip's, `LONG_TRIP_MONEY` of a local one's (every country's three income groups average
 * 0.40 by their trips). Commutes and outings between zones share that route search. */
export const marketFareWeight = (scales: Record<string, number> | undefined): number => marketCurveWeight(scales) * LONG_TRIP_MONEY;
/** T-1286, T-6525: per country, the factor over `marketFareWeight / own` that the regional market's
 * commutes weigh charged dollars from there at: their country's minutes a dollar over that weight
 * (`(own * curveUnit) / incomeScale(c) / LONG_TRIP_MONEY`, preserving exact 2.5 on single-country
 * defaults). Every country with an income figure, which every market row's country is
 * (checks/t3239-hsr-market-route.mjs). */
export function fareFactors(scales: Record<string, number> | undefined, own = 1): Record<string, number> {
  const out: Record<string, number> = {};
  for (const c of new Set([...Object.keys(GDP), ...Object.keys(scales ?? {})])) {
    if (c === START || c === EVERY) continue;
    out[c] = fareFactor(c, scales, own);
  }
  return out;
}
/** One country's `fareFactors`. */
export const fareFactor = (c: string, scales: Record<string, number> | undefined, own = 1): number => (own * curveUnit(scales)) / incomeScale(c) / LONG_TRIP_MONEY;
/** T-2679: a country's scale in the panel's terms, a multiple of the reference country's (`refScale`),
 * to 0.01x, and back to what is stored: the multiple to 0.01x, so it charges exactly that many times
 * the reference's scale. */
export const shownScale = (scale: number, refScale: number): number => Math.round((scale / refScale) * 100) / 100;
export function storedScale(shown: number, country: string, scales: Record<string, number> | undefined, refScale: number): number {
  const s = hundredth(shown) * refScale;
  return keepOwn(relative(scales) ? s / defaultScale(country, scales) : s);
}

// T-1521: a save from before kept its curve and scales under T-1277's rule (GDP per head at PPP, to
// the 0.5). It loads with its home country's fares weighing exactly as they did (others within the
// scales' rounding): the curve times `oldCurveFactor`, and a scale the player set keeping its factor
// over the income's.
const OLD = { w: 5, y: 60000, e: 0.5 };
const oldGdp = (c: string | undefined) => (c && T.gdp[c]) || T.gdp[FARE_BASELINE];
/** A country's default scale under the old rule. */
export const oldIncomeScale = (c: string | undefined): number =>
  Math.min(9.9, Math.max(0.1, Math.round((oldGdp(c) / T.gdp[FARE_BASELINE]) ** OLD.e * 10) / 10));
/** A curve dollar's perceived minutes in `home` at its default scale, the old rule's over the new one's. */
export const oldCurveFactor = (home: string | undefined): number =>
  (OLD.w * (oldGdp(home) / OLD.y) ** -OLD.e * oldIncomeScale(home)) / (fareWeight(home) * incomeScale(home));
/** A player's scale for `country` from a save under the old rule. */
export const scaleFromOld = (country: string, s: number): number => tenth((s / oldIncomeScale(country)) * incomeScale(country));

/** T-1521: what a car costs to run a km in `country`, US$ (fuel and distance tolls,
 * countryIncome.json `car`); the US's where a country has none. */
export const carUsdPerKm = (country: string | undefined): number => (country && T.car?.[country]) || T.car?.US || 0.15;

// T-1431: the regional market's longer trips come from a country's people in `INCOME_GROUPS` equal
// groups by income (the World Bank's income shares by quintile, countryIncome.json `quint`). A
// group's riders weigh every mode's money at the country's minutes a dollar times (its income over
// the mean)^-`GROUP_E` times `LONG_TRIP_MONEY`, and it makes longer trips in proportion to (its
// income over the mean)^`eps`, the market rule's trip rate by income.
export const INCOME_GROUPS = 3;
/** Within a country prices are the same, so T-1277's exponent at PPP. */
export const GROUP_E = 0.5;
/** T-1521: a longer trip's money weighs 0.4 of a local trip's, every mode alike: about US DOT's
 * value of an hour of intercity travel over a local one (all purposes $14.10 local, $20.40 by road
 * and $47.20 by air or high-speed rail, 2016 guidance). */
export const LONG_TRIP_MONEY = 0.4;
const QUINT = T.quint ?? {};
/** One income group: its share of the longer trips and the factor on `fareWeight` it weighs money at. */
export interface IncomeGroup {
  share: number;
  factor: number;
}
const quintKey = (country: string | undefined): string => (country && QUINT[country] ? country : FARE_BASELINE);
/** `country`'s income groups, each one's income over the mean from the quintiles' Lorenz curve
 * (income even within a quintile); `eps` the market rule's. One group with no table. */
export function incomeGroups(country: string | undefined, eps: number): IncomeGroup[] {
  const k = quintKey(country), own = incomeGroupsOwn(k, eps);
  const bits = eps === BITS.eps ? BITS.fg[k] : undefined;
  return bits?.length === 2 * own.length ? own.map((g, i) => ({ share: kept(bits[2 * i], g.share), factor: kept(bits[2 * i + 1], g.factor) })) : own;
}
function incomeGroupsOwn(country: string, eps: number): IncomeGroup[] {
  const q = QUINT[country];
  if (!q || q.length !== 5) return [{ share: 1, factor: LONG_TRIP_MONEY }];
  const sum = q.reduce((a, b) => a + b, 0);
  const lorenz = (p: number) => {
    const i = Math.min(4, Math.floor(p * 5));
    let below = 0;
    for (let k = 0; k < i; k++) below += q[k] / sum;
    return below + (p * 5 - i) * (q[i] / sum);
  };
  const n = INCOME_GROUPS;
  const rel = Array.from({ length: n }, (_, k) => (lorenz((k + 1) / n) - lorenz(k / n)) * n);
  const trips = rel.map((y) => y ** eps);
  const total = trips.reduce((a, b) => a + b, 0);
  return rel.map((y, k) => ({ share: trips[k] / total, factor: LONG_TRIP_MONEY * y ** -GROUP_E }));
}

/** T-4199: fareBits.json as this engine works it out (tools/fare_bits.mjs runs it in Chrome); `eps` the market rule's. */
export function fareBitsOwn(eps: number): { eps: number; fw: Record<string, number>; fg: Record<string, number[]> } {
  const fw: Record<string, number> = {}, fg: Record<string, number[]> = {};
  for (const k of Object.keys(GDP).sort()) if (GDP[k]) fw[k] = fareWeightOwn(k);
  for (const k of Object.keys(QUINT).sort()) fg[k] = incomeGroupsOwn(k, eps).flatMap((g) => [g.share, g.factor]);
  return { eps, fw, fg };
}
/** T-4199: the countries whose fare figures here are this engine's own, not fareBits.json's (its inputs changed since
 * it was made, or it lacks them): the corridor file made from them is only for this engine. */
export function fareBitsStale(eps: number): string[] {
  const own = fareBitsOwn(eps), out = new Set<string>();
  if (eps !== BITS.eps) return ["eps"];
  for (const [k, v] of Object.entries(own.fw)) if (kept(BITS.fw[k], v) !== BITS.fw[k]) out.add(k);
  for (const [k, v] of Object.entries(own.fg)) if (BITS.fg[k]?.length !== v.length || v.some((x, i) => kept(BITS.fg[k][i], x) !== BITS.fg[k][i])) out.add(k);
  return [...out].sort();
}
