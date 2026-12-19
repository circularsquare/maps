// One owner for every day and hour money ledger (the network's and each region's), and the keyed changes posted to
// the main thread so hourly and edit posts only send the entries written, folded or dropped since the last post.

import { foldLedger } from "./ledgerFold";
import { addEntry, newDay, newHour, type DayLedger, type HourLedger, type SaveHeader } from "./saveFile";
import type { MoneyBody, MoneyState } from "./protocolState";

/** Hours kept in each hourly ledger (T-447). */
export const LEDGER_HOURS = 48;

export interface ListChanges<T> {
  put?: T[];
  drop?: number[];
}

export interface RegionLedgerChanges {
  days?: ListChanges<DayLedger>;
  hours?: ListChanges<HourLedger>;
}

export interface LedgerSet {
  ledger: DayLedger[];
  hours: HourLedger[];
  regions: Record<string, { ledger: DayLedger[]; hours: HourLedger[] }>;
}

export type LedgerChanges =
  | { whole: LedgerSet }
  | { days?: ListChanges<DayLedger>; hours?: ListChanges<HourLedger>; regions?: Record<string, RegionLedgerChanges> };

let netDays: DayLedger[] = [];
let netHours: HourLedger[] = [];
/** Each region's ledgers, keyed by zone id ("" outside every zone or not yet placed, so the regions add up to the network). */
let regions = new Map<string, { days: DayLedger[]; hours: HourLedger[] }>();

let dirtyWhole = true;
const dirtyDays = new Set<number>();
const dirtyHours = new Set<number>();
const dirtyRegions = new Map<string, { days: Set<number>; hours: Set<number> }>();

function markWhole() {
  dirtyWhole = true;
  dirtyDays.clear();
  dirtyHours.clear();
  dirtyRegions.clear();
}

function dirtyRegion(zone: string) {
  let d = dirtyRegions.get(zone);
  if (!d) dirtyRegions.set(zone, (d = { days: new Set(), hours: new Set() }));
  return d;
}

/** The entry for `key` in a ledger kept in order of `at`, made if missing (in its place, so a day or hour is never
 * listed twice); the ledger keeps the newest `cap`. Unmarked: callers writing to the store go through `dayEntry`,
 * `hourEntry`, or `regionEntries`; `unsettleAfter` uses this directly on its local trimmed lists before `replaceLedgers`. */
export function entryIn<T extends { fares: number; running: number; trains: number; build: number; rides?: number }>(
  list: T[],
  at: (e: T) => number,
  key: number,
  make: () => T,
  cap = Infinity,
  onDrop?: (k: number) => void,
): T {
  let i = list.length;
  while (i > 0 && at(list[i - 1]) > key) i--;
  if (i > 0 && at(list[i - 1]) === key) return list[i - 1];
  const e = make();
  list.splice(i, 0, e);
  if (list.length > cap) {
    const extra = list.length - cap;
    if (onDrop) for (let j = 0; j < extra; j++) onDrop(at(list[j]));
    list.splice(0, extra);
  }
  return e;
}

function dayIn(list: DayLedger[], day: number, mark: Set<number> | null): DayLedger {
  const n = list.length;
  const e = entryIn(list, (d) => d.day, day, () => newDay(day));
  mark?.add(day);
  if (list.length > n) {
    const f = foldLedger(list, day);
    if (f && mark) {
      for (const k of f.grown) mark.add(k);
      for (const k of f.removed) mark.add(k);
    }
  }
  return e;
}

function hourIn(list: HourLedger[], hour: number, mark: Set<number> | null): HourLedger {
  const e = entryIn(list, (d) => d.hour, hour, () => newHour(hour), LEDGER_HOURS, mark ? (k) => mark.add(k) : undefined);
  mark?.add(hour);
  return e;
}

/** Game day `day`'s ledger entry, marked changed for the next post. */
export function dayEntry(day: number): DayLedger {
  return dayIn(netDays, day, dirtyWhole ? null : dirtyDays);
}

/** Game hour `hour`'s ledger entry (capped at `LEDGER_HOURS`), marked changed for the next post. */
export function hourEntry(hour: number): HourLedger {
  return hourIn(netHours, hour, dirtyWhole ? null : dirtyHours);
}

/** A region's entries for game day `day` and hour `hour`, made if missing and marked changed for the next post. */
export function regionEntries(zone: string, day: number, hour: number): [DayLedger, HourLedger] {
  let r = regions.get(zone);
  if (!r) regions.set(zone, (r = { days: [], hours: [] }));
  const d = dirtyWhole ? null : dirtyRegion(zone);
  return [dayIn(r.days, day, d ? d.days : null), hourIn(r.hours, hour, d ? d.hours : null)];
}

/** A saved ledger in order with one entry per day or hour: saves written before T-488 can list a
 * day twice, the second time empty, which merging adds back where it belongs. */
export function mergeLedger<T extends { fares: number; running: number; trains: number; build: number; upkeep?: number; loan?: number; interest?: number; rides?: number; points?: number }>(list: T[] | undefined, at: (e: T) => number): T[] {
  const by = new Map<number, T>();
  for (const old of list ?? []) {
    // T-2022: a save's interest is its loan payments
    const { interest, ...e } = old as T;
    if (interest) (e as T).loan = (e.loan ?? 0) + interest;
    const k = at(e as T), d = by.get(k);
    if (!d) by.set(k, { ...e, rides: e.rides ?? 0, points: e.points ?? 0 } as T);
    else { addEntry(d, e); if (e.loan) d.loan = (d.loan ?? 0) + e.loan; d.trains += e.trains; d.build += e.build; }
  }
  return [...by.values()].sort((a, b) => at(a) - at(b));
}

/** Load a save's ledgers, merging duplicate days/hours and folding old days as of `today`. */
export function loadLedgers(saved: Pick<SaveHeader, "ledger" | "hours" | "regions">, today: number) {
  netDays = mergeLedger(saved.ledger, (d) => d.day);
  netHours = mergeLedger(saved.hours, (d) => d.hour);
  regions = new Map(Object.entries(saved.regions ?? {}).map(([k, r]) => [k, { days: mergeLedger(r.ledger, (d) => d.day), hours: mergeLedger(r.hours, (d) => d.hour) }]));
  foldLedger(netDays, today);
  for (const r of regions.values()) foldLedger(r.days, today);
  markWhole();
}

/** Clear all ledgers for a new game. */
export function clearLedgers() {
  netDays = [];
  netHours = [];
  regions = new Map();
  markWhole();
}

/** Replace all ledgers (e.g. after `unsettleAfter` trims future entries on load). */
export function replaceLedgers(days: DayLedger[], hours: HourLedger[], nextRegions: Map<string, { days: DayLedger[]; hours: HourLedger[] }>) {
  netDays = days;
  netHours = hours;
  regions = nextRegions;
  markWhole();
}

export function ledgerDays(): DayLedger[] { return netDays; }
export function ledgerHours(): HourLedger[] { return netHours; }
export function ledgerRegions(): ReadonlyMap<string, { readonly days: readonly DayLedger[]; readonly hours: readonly HourLedger[] }> { return regions; }

export function savedRegions(copy: <T extends object>(e: T) => T = (e) => ({ ...e })): NonNullable<SaveHeader["regions"]> {
  return Object.fromEntries([...regions].map(([k, r]) => [k, { ledger: r.days.map(copy), hours: r.hours.map(copy) }]));
}

/** A fresh shallow copy of every ledger in the store, without changing dirty marks. */
export function snapshotLedgers(): LedgerSet {
  return { ledger: netDays.map((e) => ({ ...e })), hours: netHours.map((e) => ({ ...e })), regions: savedRegions() };
}

function findByKey<T>(list: readonly T[], at: (e: T) => number, key: number): T | undefined {
  const n = list.length;
  if (!n) return undefined;
  if (at(list[n - 1]) === key) return list[n - 1];
  let lo = 0, hi = n - 2;
  while (lo <= hi) {
    const mid = (lo + hi) >>> 1;
    const k = at(list[mid]);
    if (k === key) return list[mid];
    if (k < key) lo = mid + 1;
    else hi = mid - 1;
  }
  return undefined;
}

function takeListChanges<T extends object>(list: readonly T[], dirty: ReadonlySet<number>, at: (e: T) => number): ListChanges<T> | undefined {
  if (!dirty.size) return undefined;
  let put: T[] | undefined, drop: number[] | undefined;
  for (const k of dirty) {
    const e = findByKey(list, at, k);
    if (e) (put ??= []).push({ ...e });
    else (drop ??= []).push(k);
  }
  if (!put && !drop) return undefined;
  return { ...(put ? { put } : {}), ...(drop ? { drop } : {}) };
}

/** Drain all marks since the last post. Returns whole lists when `whole` or the store was reloaded/replaced, keyed
 * changes when entries were written/folded/dropped, or null when nothing changed. */
export function takeLedgerChanges(whole: true): { whole: LedgerSet };
export function takeLedgerChanges(whole?: false): LedgerChanges | null;
export function takeLedgerChanges(whole = false): LedgerChanges | null {
  if (whole || dirtyWhole) {
    dirtyWhole = false;
    dirtyDays.clear();
    dirtyHours.clear();
    dirtyRegions.clear();
    return { whole: snapshotLedgers() };
  }
  const days = takeListChanges(netDays, dirtyDays, (d) => d.day);
  const hours = takeListChanges(netHours, dirtyHours, (h) => h.hour);
  let regs: Record<string, RegionLedgerChanges> | undefined;
  for (const [z, dm] of dirtyRegions) {
    const r = regions.get(z);
    if (!r) continue;
    const rd = takeListChanges(r.days, dm.days, (d) => d.day);
    const rh = takeListChanges(r.hours, dm.hours, (h) => h.hour);
    if (rd || rh) (regs ??= {})[z] = { ...(rd ? { days: rd } : {}), ...(rh ? { hours: rh } : {}) };
  }
  dirtyDays.clear();
  dirtyHours.clear();
  dirtyRegions.clear();
  if (!days && !hours && !regs) return null;
  return { ...(days ? { days } : {}), ...(hours ? { hours } : {}), ...(regs ? { regions: regs } : {}) };
}

function applyList<T>(list: readonly T[], ch: ListChanges<T>, at: (e: T) => number): T[] {
  const drop = ch.drop?.length ? new Set(ch.drop) : null;
  const puts = ch.put?.length ? (ch.put.length > 1 ? [...ch.put].sort((a, b) => at(a) - at(b)) : ch.put) : null;
  if (!drop && puts && puts.length === 1) {
    const p = puts[0], pk = at(p), n = list.length;
    if (n && at(list[n - 1]) === pk) {
      const out = list.slice();
      out[n - 1] = p;
      return out;
    }
    if (!n || at(list[n - 1]) < pk) return [...list, p];
  }
  const out: T[] = [];
  let pi = 0;
  const pn = puts ? puts.length : 0;
  for (let i = 0; i < list.length; i++) {
    const e = list[i], k = at(e);
    if (drop?.has(k)) continue;
    while (pi < pn && at(puts![pi]) < k) out.push(puts![pi++]);
    if (pi < pn && at(puts![pi]) === k) out.push(puts![pi++]);
    else out.push(e);
  }
  while (pi < pn) out.push(puts![pi++]);
  return out;
}

/** Page side: apply `changes` onto `prev`'s ledgers, returning a new array per changed ledger. */
export function applyLedgerChanges(prev: LedgerSet, changes: LedgerChanges | undefined | null): LedgerSet {
  if (!changes) return { ledger: prev.ledger, hours: prev.hours, regions: prev.regions };
  if ("whole" in changes) return changes.whole;
  const ledger = changes.days ? applyList(prev.ledger, changes.days, (d) => d.day) : prev.ledger;
  const hours = changes.hours ? applyList(prev.hours, changes.hours, (h) => h.hour) : prev.hours;
  let regs = prev.regions;
  if (changes.regions) {
    regs = { ...prev.regions };
    for (const [z, rc] of Object.entries(changes.regions)) {
      const cur = prev.regions[z] ?? { ledger: [], hours: [] };
      regs[z] = {
        ledger: rc.days ? applyList(cur.ledger, rc.days, (d) => d.day) : cur.ledger,
        hours: rc.hours ? applyList(cur.hours, rc.hours, (h) => h.hour) : cur.hours,
      };
    }
  }
  return { ledger, hours, regions: regs };
}

/** Attach `ledger`, `hours` and `regions` to a money record in one fixed key order (used by both worker and page so
 * `?patch=check`'s JSON compare lines up). */
export function withLedgers(body: MoneyBody | MoneyState, ledgers: LedgerSet): MoneyState {
  const out: Record<string, unknown> = {};
  for (const k of Object.keys(body)) {
    if (k !== "ledger" && k !== "hours" && k !== "regions") out[k] = (body as Record<string, unknown>)[k];
  }
  out.ledger = ledgers.ledger;
  out.hours = ledgers.hours;
  out.regions = ledgers.regions;
  return out as unknown as MoneyState;
}
