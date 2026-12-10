// T-4617: a sandbox's border multipliers (docs/ui-inspectors.md "The country view"). The player sets a country pair's
// long-trip factor, 0 to 1 (1: no border at all); the clock worker keeps the values (`SaveHeader.borders`, set through
// game/fareUndo.ts `changeBorder`) and this turns them into the demand workers' table (game/borderTable.ts): the long
// trips' factor times her value over the pair's own, and the commutes' and everyday outings' times the same ratio, held
// where their factor reaches 1. Also the country view's list of countries and their figures.

import { batch, computed, effect } from "@preact/signals";
import { moneyState } from "./money";
import { borderRatios, bordersPending, type BorderRatio, type BorderRatios } from "./borderTable";
import { borderLong, borderShare, borderX, countrySums, longerShare, namedAcross, pairSums, type BorderSums } from "./marketRule";
import { CITIES, CLOSED_BORDERS, REGISTRY, zoneCountry } from "./cities";
import { PERIODS } from "./periods";
import { AVERAGE_DAY, AWAY_DAY, BACK_DAY, OUT_DAY } from "./days";
import { allPackedOutlines } from "../map/coarseOutlines";
import { nearCountries, type NearAsk, type NearCountries } from "./countryNear";
import { tNumber } from "../i18n";

/** A pair's key, as `SaveHeader.borders` and the table have it: the two codes in order */
export const pairKey = (a: string, b: string) => (a < b ? `${a}|${b}` : `${b}|${a}`);
const NONE: Readonly<Record<string, number>> = Object.freeze({});
const CLOSED = new Set(CLOSED_BORDERS);

/** The multipliers the player set, by pair; none outside a sandbox */
export const borderValues = computed(() => { const m = moneyState.value; return m?.mode === "sandbox" ? m.borders ?? NONE : NONE; });

/** A pair's own long-trip factor: 0 across a closed border, else the rule's (`borderShare`); NaN with no trips */
export const ownFactor = (key: string, s: BorderSums | null | undefined): number => (CLOSED.has(key) ? 0 : s ? borderShare(s) : NaN);

/** The steps of the stepper, with the pair's own factor among them */
export const BORDER_STEPS = [0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1];
export function stepBorder(v: number, own: number, d: number): number {
  const steps = [...new Set([...BORDER_STEPS, ...(Number.isFinite(own) ? [own] : [])])].sort((x, y) => x - y);
  return d > 0 ? steps.find((s) => s > v + 1e-9) ?? 1 : [...steps].reverse().find((s) => s < v - 1e-9) ?? 0;
}
/** A factor as the panel shows it: as fare multiples are, two significant figures under 0.1 */
export const borderText = (v: number) => (!Number.isFinite(v) ? "–" : `${v >= 0.1 || v === 0 ? tNumber(v, { minimumFractionDigits: 2, maximumFractionDigits: 2 }) : tNumber(v, { maximumSignificantDigits: 2 })}x`);

/** The long trips' ratio for a factor of 1: every place's factor held at 1 (the poorest place's own is above 1e-6) */
const NO_BORDER = 1e6;
/** The commutes' factor across a border today (pipeline/borders.json) */
const commuteFactor = (key: string) => REGISTRY.market.national?.pairs[key] ?? REGISTRY.market.national?.default ?? 0.05;
/** The table's two ratios for value `v` on pair `key`: over the pair's own factor as if open (a closed border's
 * value scales the rule's), and for the commutes the same, held where their factor reaches 1. A hand-listed pair of
 * zones across the border (border_pairs.json) was made at a factor of its own, which the sim holds its commutes at 1 over. */
function ratioOf(key: string, v: number, s: BorderSums): BorderRatio {
  const own = borderShare(s);
  const k = v >= 1 ? NO_BORDER : own > 0 ? v / own : v > 0 ? NO_BORDER : 0;
  const c = commuteFactor(key), kc = c > 0 ? Math.min(k, 1 / c) : k, [a, b] = key.split("|"), named = namedAcross(a, b);
  return Object.keys(named).length ? [k, kc, named] : [k, kc];
}
async function ratiosOf(values: Readonly<Record<string, number>>): Promise<BorderRatios> {
  const out: BorderRatios = {};
  for (const [key, v] of Object.entries(values)) {
    const [a, b] = key.split("|");
    const s = await pairSums(a, b);
    if (s) out[key] = ratioOf(key, v, s);
    else console.warn("Border multiplier left out (no market rows):", key);
  }
  return out;
}

/** The table follows the game's values from now on (a load's arrive with its money, before its network as a rule; a
 * table arriving after it solves that network again, game/borderTable.ts). */
export function startBorderMults() {
  let asked = "";
  effect(() => {
    const v = borderValues.value, text = JSON.stringify(Object.entries(v).sort(([a], [b]) => (a < b ? -1 : 1)));
    if (text === asked) return;
    asked = text;
    if (!Object.keys(v).length) { batch(() => { borderRatios.value = {}; bordersPending.value = false; }); return; }
    bordersPending.value = true;
    void ratiosOf(v).then((r) => { if (asked === text) batch(() => { borderRatios.value = r; bordersPending.value = false; }); }, (err) => { console.error("Border multipliers:", err); if (asked === text) bordersPending.value = false; });
  });
}

/** Longer trips (days.rs `day_rate` of the longer trips) and commutes (of work) on demand day `day` per weekday's */
const longDay = (day: number) => PERIODS.reduce((s, _, q) => s + longerShare(day, q), 0);
/** sim purpose.rs `WORK_ROW.day_rate`: a Saturday's and a Sunday's per weekday's */
const WORK_RATE = [0.37, 0.24];
const workDay = (day: number) => (day === 0 || day === OUT_DAY ? 1 : day === AVERAGE_DAY ? 5 / 7 + (WORK_RATE[0] + WORK_RATE[1]) / 7 : day === AWAY_DAY || day === BACK_DAY ? WORK_RATE[1] : WORK_RATE[day - 1]);
/** Trips a day both ways between the pair's two countries on demand day `day`, as the rows hold them: the long trips at
 * the factor now (the table's) and two a commuter, at the table's commute ratio. Everyday outings across are not in
 * the rows. */
export function borderTrips(key: string, s: BorderSums, day: number): number {
  const [a, b] = key.split("|"), r = borderRatios.value[key], kc = r ? r[1] : CLOSED.has(key) ? 0 : 1;
  // (the commuters of a hand-listed pair of zones are held at 1 over its own factor, as the sim holds them)
  let held = s.commuters * kc;
  for (const [f, c] of s.named) held += c * ((r ? Math.min(r[0], 1 / f) : kc) - kc);
  return borderLong(s, borderX(a, b)) * longDay(day) + 2 * held * workDay(day);
}

const nearOf = new Map<string, Promise<NearCountries>>();
/** Country `cc`'s touching and nearest countries, once each */
export function countriesNear(cc: string): Promise<NearCountries> {
  let p = nearOf.get(cc);
  if (!p) {
    nearOf.set(cc, (p = allPackedOutlines().then((packed) => (packed ? askNear({ packed, countries: packed.ids.map((id) => zoneCountry(id) ?? ""), cc }) : { touching: [], gaps: {} }))));
    p.catch(() => nearOf.delete(cc));
  }
  return p;
}
function askNear(ask: NearAsk): Promise<NearCountries> {
  return new Promise((done, fail) => {
    let w: Worker;
    try {
      w = new Worker(new URL("../workers/countryNear.worker.ts", import.meta.url), { type: "module" });
    } catch {
      return done(nearCountries(ask));
    }
    w.onmessage = (e: MessageEvent<NearCountries>) => { w.terminate(); done(e.data); };
    w.onerror = (e) => { w.terminate(); fail(new Error(e.message)); };
    w.postMessage(ask);
  });
}

/** Every country with zones */
const COUNTRIES = [...new Set(CITIES.flatMap((c) => (c.country ? [c.country] : [])))];
/** The countries the country view lists for `cc`, in order: touching ones by trips between them, then the rest by
 * gap, then every other country with zones by trips; trips as the rule has them (a weekday, no table), so a change
 * keeps the order. The first ten show at once. */
export function borderOrder(cc: string, near: NearCountries, sums: Map<string, BorderSums>): string[] {
  const weight = (o: string) => { const s = sums.get(o); return s ? borderLong(s, 1) + 2 * s.commuters : 0; };
  const byTrips = (a: string, b: string) => weight(b) - weight(a);
  const touching = near.touching.filter((o) => o !== cc).sort(byTrips);
  const listed = new Set(touching);
  const gapped = Object.entries(near.gaps).filter(([o]) => o !== cc && !listed.has(o)).sort((a, b) => a[1] - b[1]).map(([o]) => o);
  for (const o of gapped) listed.add(o);
  return [...touching, ...gapped, ...COUNTRIES.filter((o) => o !== cc && !listed.has(o)).sort(byTrips)];
}
export { countrySums };
