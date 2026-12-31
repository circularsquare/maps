// T-8511: the Demand window's rows (ui/DemandSheet.tsx): a city's trips a day by type and length, with the trips to
// other places told apart by near or far and by border, and each type's hours.

import { t } from "../i18n";
import { AVERAGE_DAY, PLAIN_KIND, type DemandDay } from "./days";
import { farawayShare, marketRow } from "./marketRule";
import { purposeColour, purposeName, type PurposeKey } from "./purposes";
import { PURPOSE_DAYS } from "./purposeTable";
import { binOf, emptyLayers, nonnegativeLayers, type FarTrips, type LengthLayers, type TripLengths } from "./tripLengths";
import worldCurves from "./worldCurves.json";

/** The types within the city's reach, nearest first; work holds the commutes to other places too. */
const LOCAL = ["school", "errands", "social", "medical", "work", "attractions", "airport"] as const satisfies readonly PurposeKey[];
/** The trips to other places by kind; the holidays are a part of the other four. */
const LONG = ["near", "nearAbroad", "far", "farAbroad", "holidays"] as const;
export type SheetRow = (typeof LOCAL)[number] | (typeof LONG)[number];
const ALL_ROWS: readonly SheetRow[] = [...LOCAL, ...LONG];
export const sheetRows = (long: boolean): readonly SheetRow[] => (long ? ALL_ROWS : LOCAL);

const GREEN = {
  near: { get name() { return t("demandSheet.near"); }, colour: "#93b93a" },
  nearAbroad: { get name() { return t("demandSheet.nearAbroad"); }, colour: "#63c596" },
  far: { get name() { return t("demandSheet.far"); }, colour: purposeColour("longer") },
  farAbroad: { get name() { return t("demandSheet.farAbroad"); }, colour: "#0f8f6b" },
};
const isGreen = (key: SheetRow): key is keyof typeof GREEN => key in GREEN;
export const rowName = (key: SheetRow): string => (isGreen(key) ? GREEN[key].name : purposeName(key));
export const rowColour = (key: SheetRow): string => (isGreen(key) ? GREEN[key].colour : purposeColour(key));

/** The axis's two ends, km. */
export const AXIS_KM = [0.4, 18000] as const;
/** Bin edges past the kernel's last (300 km), fine enough for a curve out to the axis's end; the hover's bands
 * (`BAND_EDGES_KM`) are among them. */
const FAR_EDGES = [350, 400, 450, 500, 600, 700, 800, 900, 1000, 1200, 1400, 1700, 2000, 2400, 2800, 3300, 3900, 4600, 5500, 6500, 7700, 9100, 10800, 12800, 15200, AXIS_KM[1]];

/** The trips a day of a city of place `place` by length: its own (`local`) and those with other places (`far`), which
 * add up to the city view's graph by purpose. */
export function sheetLayers(place: number, local: TripLengths, far: FarTrips[]): LengthLayers<SheetRow> {
  const L = emptyLayers(ALL_ROWS, local, FAR_EDGES);
  for (const key of LOCAL) local.purposes[key]?.forEach((v, i) => { L.n[key][i] += v; });
  const country = marketRow(place)?.country;
  for (const f of far) {
    if (!(f.trips > 0)) continue;
    const b = binOf(L.edges, f.km), long = f.trips - f.commutes, away = long * farawayShare(place, f.other);
    const abroad = marketRow(f.other)?.country !== country;
    L.n.work[b] += f.commutes;
    L.n[abroad ? "nearAbroad" : "near"][b] += long - away;
    L.n[abroad ? "farAbroad" : "far"][b] += away;
    L.n.holidays[b] += f.holidays;
    L.far[b] += f.trips;
  }
  return nonnegativeLayers(L);
}

/** A stand-in for any city's layers until its own are in. Shapes only, each row's biggest bin at 1000: the layers of
 * 20 cities on an average day added up (notes/T-8560.md). */
export function worldLayers(): LengthLayers<SheetRow> {
  const L = emptyLayers(ALL_ROWS, null, FAR_EDGES), rows: Record<SheetRow, number[]> = worldCurves;
  for (const key of ALL_ROWS) L.n[key].set(rows[key]);
  return L;
}

/** Trips a day per row, and of all rows together (the holidays are in the four greens already). */
export function rowTotals(L: LengthLayers<SheetRow>): Record<SheetRow, number> & { all: number } {
  const n = Object.fromEntries(ALL_ROWS.map((k) => [k, L.n[k].reduce((a, b) => a + b, 0)])) as Record<SheetRow, number>;
  return { ...n, all: ALL_ROWS.reduce((s, k) => s + (k === "holidays" ? 0 : n[k]), 0) };
}

type Shares = readonly number[];
interface Timing { out: Shares; ret: Shares; dayRate: readonly [number, number]; dayOut: readonly (Shares | null)[]; dayRet: readonly (Shares | null)[] }

/** A row's trips by period on `day`, out and home, each way adding to 1 (sim days.rs `share`). A longer trip's two ways
 * share one set of hours. */
export function hourShares(key: SheetRow, day: DemandDay): { outward: number[]; returning: number[] } {
  const long = (LONG as readonly SheetRow[]).includes(key);
  const p: Timing = PURPOSE_DAYS[long ? "longer" : (key as (typeof LOCAL)[number])];
  const [sat, sun] = p.dayRate;
  const on = (week: Shares, days: Timing["dayOut"]): number[] => {
    const [onSat, onSun] = days.map((d) => d ?? week);
    if (day === AVERAGE_DAY) return week.map((v, q) => (5 * v + sat * onSat[q] + sun * onSun[q]) / (5 + sat + sun));
    return [...[week, onSat, onSun][PLAIN_KIND[day]]];
  };
  const outward = on(p.out, p.dayOut);
  return { outward, returning: long ? outward : on(p.ret, p.dayRet) };
}
