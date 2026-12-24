// Pool sizing, Cores slider helpers, shared types, constants and service conversion (T-2374).

import { CITIES, getWorldFrame, type CityId } from "../game/cities";
import { stationFareCity } from "../game/moneyRules";
import { around, zoneUnsettled } from "../game/zonePlace";
import { footprintOf } from "./cityReach";
import { BACK_DAY, DEMAND_DAYS, OUT_DAY, rushRun, type DemandDay } from "../game/days";
import { display } from "../game/ui";
import { lostCalculatingBefore } from "../map/graphicsInfo";
import type { WorkPart } from "../game/demand";
import { periodsOfWorker } from "./demandPack";
import { addressLimited, deviceGB, memBudget, mobileDevice, smallDevice } from "./deviceMemory";
import { PERIODS } from "../game/periods";
import type { FromDemand, QueryKind, SplitPlan } from "./demandProtocol";
import { SPLIT } from "./exactSum";
import { PERIOD_COST } from "./demandPlan";
import type { NetworkSnapshot } from "./protocol";
import { bordersJson } from "../game/borderTable";
import type { FareArea } from "../game/fareCurve";
import { patientFetch } from "./patientFetch";
import { PACE_SOLVE_MS } from "./demandLoadModel";
import type { SolveGot } from "./solveGot";

/** T-2136: one-place corridor rows kept with a cached result, the zone in view's first (about 80 kB each) */
export const CACHED_ROWS = 16;
/** T-3373 B: each zone's place in the registry, the order a worker adds zones in (`addParts`) */
let cityOrder: Map<CityId, number> | null = null;
export const cityAt = () => (cityOrder ??= new Map(CITIES.map((c, i) => [c.id, i])));

/**
 * T-1607: the periods whose market each of `n` solving workers solves in a solve with the barrier
 * (a load, a zone opened), the cities staying with `periodsOfWorker`. Periods differ in work and
 * five do not deal evenly, so a market may go to a worker with less to do; the two sides trade
 * loads every round. Chosen to make the busiest worker's round shortest, by each period's time a
 * round on all of Japan with its market 4/5 of it (notes/T-1607.md), then the fewest moved, and
 * only where that round is at least 11% shorter (in effect 3 workers: 2 measured no gain).
 */
const MARKET_SHARE = 0.8, SHARE_GAIN = 0.11;
export function marketsOfWorkers(n: number): number[][] {
  const cities = Array.from({ length: n }, (_, i) => periodsOfWorker(i, n));
  const ownerOf = PERIODS.map((_, q) => cities.findIndex((qs) => qs.includes(q)));
  let best = ownerOf.slice(), bestCost = Infinity, bestMoved = 0;
  if (n > 1 && n < PERIODS.length) {
    const at = PERIODS.map(() => 0);
    for (let k = 0; k < n ** PERIODS.length; k++) {
      for (let q = 0, r = k; q < PERIODS.length; q++, r = Math.floor(r / n)) at[q] = r % n;
      const load = new Array(n).fill(0);
      let moved = 0;
      PERIODS.forEach((_, q) => {
        load[ownerOf[q]] += PERIOD_COST[q] * (1 - MARKET_SHARE);
        load[at[q]] += PERIOD_COST[q] * MARKET_SHARE;
        if (at[q] !== ownerOf[q]) moved++;
      });
      const cost = Math.max(...load);
      if (cost < bestCost - 1e-9 || (cost < bestCost + 1e-9 && moved < bestMoved)) { best = at.slice(); bestCost = cost; bestMoved = moved; }
    }
    const whole = Math.max(...cities.map((qs) => qs.reduce((s, q) => s + PERIOD_COST[q], 0)));
    if (bestCost > whole * (1 - SHARE_GAIN)) best = ownerOf.slice();
  }
  return cities.map((_, i) => PERIODS.map((_, q) => q).filter((q) => best[q] === i));
}
/** T-3932: of `n` solving workers, the busiest one's share of a solve's work by `PERIOD_COST`: its periods' cities, and
 * in a solve with the barrier (`barrier`) the markets `marketsOfWorkers` deals it, else its own periods' */
export function busiestShare(n: number, barrier: boolean): number {
  if (n <= 1) return 1;
  const markets = barrier ? marketsOfWorkers(n) : null, all = PERIOD_COST.reduce((a, b) => a + b, 0);
  const load = (i: number) => {
    const own = periodsOfWorker(i, n);
    const cost = (qs: number[], share: number) => qs.reduce((a, q) => a + PERIOD_COST[q] * share, 0);
    return cost(own, 1 - MARKET_SHARE) + cost(markets?.[i] ?? own, MARKET_SHARE);
  };
  return Math.max(...Array.from({ length: n }, (_, i) => load(i))) / all;
}

/**
 * Workers in the pool (T-361, T-381). By threads: 12 or more get 3, 6 to 11 get 2, fewer 1; then
 * by memory (each worker's WASM is a few hundred MB, notes/T-361.md): a phone or tablet, or 4 GB or less
 * (`smallDevice`), gets 1, and where memory is not reported (desktop Firefox, Safari) at most 2 (`coresByRule`).
 * T-3932: a count picked on Settings' Cores slider (`picked`, `coresPicked`) is the count instead.
 * `?demandWorkers=N` (1-5) overrides everything. The pool is built once, so the setting counts at
 * the next load. T-2867: a 32-bit browser gets 1 whatever the setting (in 32-bit Firefox New York
 * reaches its final with 1 and runs out of memory with 2, notes/T-2867.md). T-3072: a pool that lost workers
 * to running out of memory stays that size for the tab's session (`rememberedPoolCap`).
 */
export function poolSize(picked = coresPicked()): number {
  const q = workersAsked();
  if (q !== null) return q;
  if (addressLimited()) return 1;
  return Math.min(picked ?? coresByRule(), rememberedPoolCap());
}
/** T-3373: the solving workers a game whose workers each need `perWorker` bytes (WASM and JS) runs here: the
 * pool, less any past `SOLVING_SHARE` of the budget (`capPool`'s rule) */
export function workersFor(perWorker: number, picked = coresPicked()): number {
  const n = poolSize(picked);
  if (!shareCapped(picked)) return n;
  return poolIn(perWorker, n, solvingShare() * memBudget());
}
/** the most solving workers, 1 to `max`, whose WASM and JS together (`poolBytes`) fit `room` */
export function poolIn(perWorker: number, max: number, room: number): number {
  let n = 1;
  while (n < max && poolBytes(perWorker, n + 1) <= room) n++;
  return n;
}
/** what `n` solving workers take together when one alone takes `perWorker` (WASM and JS): each holds everything, or
 * under `?split=1` (T-3373 B) each zone and the market have one holder, so a further worker adds only SPLIT_EXTRA */
export function poolBytes(perWorker: number, n: number): number {
  return SPLIT === "plan" ? perWorker + (n - 1) * SPLIT_EXTRA : n * perWorker;
}
export const solvingShare = () => (SPLIT === "plan" ? SPLIT_SHARE : SOLVING_SHARE);

/** stage A's share of the budget applies (T-3373): not once the player has picked a count (T-3932) */
export const shareCapped = (picked: number | null) => workersAsked() === null && picked === null;

export function workersAsked(): number | null {
  const q = Number(new URLSearchParams(location.search).get("demandWorkers"));
  return Number.isInteger(q) && q >= 1 && q <= PERIODS.length ? q : null;
}
/** the solving workers Auto starts here, before a big game's cut */
export function coresByRule(): number {
  const hc = navigator.hardwareConcurrency || 4;
  if (smallDevice()) return 1;
  const byThreads = hc >= 12 ? 3 : hc >= 6 ? 2 : 1;
  return deviceGB() === undefined ? Math.min(byThreads, 2) : byThreads;
}
/** T-3932: the Cores slider's most: one solving worker a core (browsers count each core's two threads), at most one a
 * period; 1 in a 32-bit browser (`poolSize`), where the slider is not shown. Auto's rule is always within it. */
export function coresMax(): number {
  if (addressLimited()) return 1;
  return Math.max(1, Math.min(PERIODS.length, Math.floor((navigator.hardwareConcurrency || 4) / 2)));
}
/** T-3932: the count picked on the Cores slider (`display.cores`), within `coresMax`; null for Auto. Shared with
 * `CoresRow` so corrupted/out-of-range stored values always match what the pool runs. T-7628: Auto too on a phone that
 * lost the map's graphics while calculating trips: more workers take memory its graphics share. */
export function coresPicked(raw: unknown = display.peek().cores, phone = mobileDevice()): number | null {
  if (phone && lostCalculatingBefore) return null;
  return typeof raw === "number" && Number.isInteger(raw) && raw >= 1 ? Math.min(raw, coresMax()) : null;
}

/** T-3932: a game's last full WASM memory reading (largest solving worker + aux worker, with stop count), kept per
 * slot like `lastWait` so after a reload the Cores slider's memory line does not start low and creep up as zones open. */
const LAST_CORES_MEM = "anitabuilder-cores-mem";
export interface CoresMemRecord { worker: number; aux: number; stops: number }
export function lastCoresMem(key: string): CoresMemRecord | null {
  if (!key || key === "pending" || key === "new") return null;
  try {
    const r = JSON.parse(localStorage.getItem(LAST_CORES_MEM) || "null")?.[key];
    return r && r.worker > 0 && r.aux >= 0 && r.stops >= 0 ? r : null;
  } catch { return null; }
}
export function rememberCoresMem(key: string, rec: CoresMemRecord) {
  if (!key || key === "pending" || key === "new") return;
  try {
    const all: Record<string, CoresMemRecord> = JSON.parse(localStorage.getItem(LAST_CORES_MEM) || "null") ?? {};
    delete all[key];
    const keep = Object.entries(all).slice(-11);
    localStorage.setItem(LAST_CORES_MEM, JSON.stringify(Object.fromEntries([...keep, [key, rec]])));
  } catch { /* storage unavailable */ }
}

/** T-3072: the solving workers a worker's running out of memory left this tab with. Kept for the tab's
 * session (it survives the reload that "Play without intercity trips" does) and not for the browser:
 * what memory is free depends on what else is open, and a stale low count would slow the game for good. */
const POOL_CAP_KEY = "anitabuilder-pool-cap";
function rememberedPoolCap(): number {
  try { const n = Number(sessionStorage.getItem(POOL_CAP_KEY)); return Number.isInteger(n) && n >= 1 ? n : Infinity; } catch { return Infinity; }
}
/** (T-3933: also a load that took the tab down with it, game/oomRetry.ts) */
export function rememberPoolCap(n: number) {
  forgetCapAtLeave = false;
  try { sessionStorage.setItem(POOL_CAP_KEY, String(Math.min(n, rememberedPoolCap()))); } catch { /* storage blocked */ }
}
/** T-3932: the player moved the Cores slider: the next load runs their pick, and a load that runs out of memory on it
 * is opened again with fewer (T-3933) */
export function forgetPoolCap() {
  forgetCapAtLeave = false;
  try { sessionStorage.removeItem(POOL_CAP_KEY); } catch { /* storage blocked */ }
}
/** The slider moved while a game runs, whose pool still reads the cap: forget it when the page goes (a refresh or
 * another slot), unless a load that ran out of memory has set a cap since. */
let forgetCapAtLeave = false;
export function forgetPoolCapAtLeave() {
  if (!forgetCapAtLeave) addEventListener("pagehide", () => { if (forgetCapAtLeave) forgetPoolCap(); });
  forgetCapAtLeave = true;
}

/** T-3932: the Cores slider's estimates for `n` solving workers in the game in hand (`DemandClient.coresEstimate`):
 * `bytes` the whole game's memory, and its cold load's and last edit's waits, ms, null before it has had one */
export interface CoresEstimate { bytes: number; loadMs: number | null; editMs: number | null }

/** The service demand reads, with the UI's ids. */
export interface Service {
  fare: { base: number; perKm: number; nodes?: [number, number][]; scales?: Record<string, number>; byCity?: boolean; cityScales?: Record<string, number>; hsr?: number; ferry?: number; ferrySmall?: number; ferryLarge?: number; bus?: number; brt?: number; transfer?: number; lines?: Record<string, number>; zones?: FareArea[] };
  /** `complex`: the station's complex (T-161); absent = a complex of its own; `fare`: its fare zone's code (T-3740) */
  /** `level`: T-3888, the station's level where not at grade (0); `street`: T-4041, a tram stop on the street;
   * `zone`: T-6525, the city whose fares the stop charges (its own zone, else nearest city), settled once boundaries load */
  stations: { id: string; x: number; y: number; level?: number; complex?: number; upgrades?: number; fare?: number; street?: boolean; zone?: CityId }[];
  /** `runsOn` / `onS`: per run (0, 1), the run trains carry on into at its last stop or -1, and the
   * stand there, s (T-6632); `back`: run 1's stations where a stop's way back is at a platform beside it
   * (T-3348, `SnapshotLine.backStops`); `backRun`: T-4897 asymmetric exact line's return run in travel order,
   * packed as a second one-way line */
  lines: { id: string; stops: string[]; back?: string[]; backRun?: { stops: string[]; hopS: number[][]; dwellS: number[][]; hopKm: number[]; passFares?: number[][]; span?: number[]; gaps?: number[]; islands?: number[] }; tph: number[]; runCost: number[]; hopS: number[][][]; hopKm?: number[][]; fast?: boolean; ferry?: boolean; boat?: 0 | 2; brt?: boolean; tram?: boolean; fareDist?: boolean; passFares?: number[][][]; dwellS: number[][][]; runsOn?: [number, number]; onS?: number; cars: number; span?: number[]; gaps?: number[]; islands?: number[]; catches?: number[][] }[];
  /** station pairs joined by a passage (T-1281) */
  passages?: [string, string][];
  /** T-4048: station pairs the player separated */
  apart?: [string, string][];
  /** T-2410: stations no line stops at, left out of `stations`: their positions only reach zones
   * (opened ahead of a line on them); never in the key */
  alone?: [number, number][];
  /** T-4632: the border table (`DemandNetwork.borders`), in the key, so a change solves again as a fare change does */
  borders?: string;
  /** T-6525: true when any station's zone was resolved on a stand-in (missing, failed, or pending boundary): never written to the saved cache */
  standInZone?: true;
}

/** A network's stations as lon, lat pairs, the zones whose boxes they come near (T-404), and the
 * zones whose market riders reach any (T-396, T-377); `key`: the positions they follow from */
export interface Near { key: string; ll: Float64Array; near: CityId[]; markets: CityId[] }

/** A service's key: what demand reads of it (not `alone`, `standInZone` or a line's `runCost`). */
export const keyOf = (svc: Service) => JSON.stringify({ ...svc, alone: undefined, standInZone: undefined, lines: svc.lines.map((l) => ({ ...l, runCost: undefined })) });

/** `corridorDay`: a kind of day's factors for the corridors' longer trips and commutes (`dayResult`) */
export type Result = Extract<FromDemand, { kind: "result" }> & { corridorDay?: [number, number] };
export type Reply = Extract<FromDemand, { kind: QueryKind }>;
/** T-3512, dev `?localShare=a,b`: each solving worker's share for skipping an edit's local solve (`ToDemand` `localShare`) */
export const LOCAL_SHARE = import.meta.env.DEV ? new URLSearchParams(location.search).get("localShare")?.split(",").map(Number).filter((x) => x >= 0) : undefined;
/** T-2624: a local result's steps shown before all its periods were in: the views shown before the first (each
 * step starts from them), and when each step was asked and shown */
export interface Step { base: import("../game/demand").DayDemand[] | null; asked: number[]; shown: number[] }

/** One solve's bookkeeping, and its timings (window.twDemand.log with ?debug=1). */
export interface Solve {
  version: number;
  /** its network; once the solve is replaced only while something else holds it (`replaceSolve`) */
  svc: Service;
  /** the lines' and stations' ids in the order the workers number them (`packService`) */
  ids: { lines: string[]; stations: string[] };
  /** per line, the first route node and stop count; `back`: run 1's stations where they differ (T-3348); `backOf`: parent line id of an asymmetric exact line's return one-way line (T-4897) */
  layout: { id: string; o: number; n: number; stops: string[]; back?: string[]; backOf?: string }[];
  got: SolveGot;
  published: number;
  /** performance.now(): the network arrived, was sent to the workers, the free-flow estimate and
   * the refined result were published */
  arrivedAt: number;
  sentAt: number;
  firstAt?: number;
  refinedAt?: number;
  /** T-793: when each round was published (the loading bar's pace) */
  roundAt?: number[];
  /** T-324: when new or changed lines got the first estimate's figures early, and which */
  earlyAt?: number;
  earlyLines?: string[];
  periodMs: number[][];
  setupMs: number[];
  /** WASM linear memory per worker after its last stage, bytes */
  memBytes: number[];
  /** the cities open in every worker when it was sent: the solve covers at least these (T-149) */
  cities: CityId[];
  /** T-396, T-377: the zones whose market packs were open in every worker when it was sent: the
   * solve covers them */
  markets: CityId[];
  /** T-1223: of `cities`, those open coarse when it was sent */
  coarse?: CityId[];
  /** T-2579: `cities` and `markets` as sent, which the cache keys its result by; a close afterwards
   * (`closeFull`) trims the two above, but the figures still hold what was closed */
  sent?: { cities: CityId[]; markets: CityId[] };
  /** T-232: its estimates before the final round are shown (startup, a game load, a city with no
   * figures yet); otherwise the last final result stays shown until this one's final round */
  showEstimates: boolean;
  /** T-2793: a final result is shown and this solve covers zones with no figures: it goes with the barrier, and its
   * rounds give those zones their figures alone (`fillNewZones`), the lines staying as shown */
  newZones?: boolean;
  /** T-2793, T-4614: the zones `fillNewZones` has given this solve's figures */
  filled?: Set<CityId>;
  /** T-1533: a rough solve of the zone in view alone, sent while a whole solve waits for packs; never final */
  rough?: boolean;
  /** T-7606: its network's figures came with a hole before, so this one keeps nothing (`solve.fresh`); and `refused`:
   * its own had one too, so none of it is taken and the figures shown stay; or `holed`: there were none to keep, so
   * they show as they are and are never cached (`DemandClientSolve.refuse`) */
  fresh?: boolean;
  refused?: boolean;
  holed?: boolean;
  /** T-3373 B: the solving worker whose `plan` names what is solved (a rough solve's holder under `?split=1`), else 0 */
  lead?: number;
  /** T-3373 B: the holding plan it was sent with (`?split=1`), which its questions go by */
  plan?: Omit<SplitPlan, "me">;
  /** T-3373 B stage 8: measured pass ms per period per unit merged across solving workers' `done` messages */
  unitMs?: Map<string, number[]>;
  /** T-326: the last worker's clusters kept and solved */
  clusters?: [number, number];
  /** T-124: per solving worker, its periods kept and solved in the clusters it solved */
  periods?: [number, number][];
  /** T-1609: the zones the last worker solved alone against their clusters' frozen loads */
  local?: CityId[];
  /** T-1733: per solving worker, how many clusters it solves locally first (`plan.local`), and
   * whether `whole` went */
  localPlans?: number[];
  /** T-2729: per solving worker, an edit's solve's last `work` */
  work?: WorkPart[];
  /** T-3599, ?debug=1: every `work` as it came, by worker */
  workLog?: (WorkPart & { i: number })[];
  /** T-3599: when the last unit of an edit's solve ended, on any worker; its local stage's last unit
   * ended; its whole solve's first unit began */
  lastUnitAt?: number;
  localEndAt?: number;
  wholeAt?: number;
  wholeSent?: boolean;
  /** T-2188: per solving worker, whether its local stage is a city edit's (`plan.final`); whether `endLocal` went, so
   * the local results end the solve; per worker, whether it holds a local result no whole solve has replaced since
   * (`done.localHeld`) */
  ends?: boolean[];
  endLocal?: boolean;
  localHeld?: boolean[];
  /** T-2188: the idle refresh, a whole solve of the network shown: quiet (no status, no clock cap) until an edit
   * waits on it (`shown`); the zones its lead worker solves (`plan.solving`), for the status once shown */
  refresh?: { shown: boolean; solving?: CityId[] };
  /** T-4265: the zones its lead worker's plan solves: no worker holds their figures on screen past their clusters' set-up */
  solving?: Set<CityId>;
  /** T-1790: local cluster results shown so far, and (T-1734) when the first was */
  localShown?: number;
  localShownAt?: number;
  /** solved with the round barrier (estimates by round); else after an edit, counted by stage */
  barrier?: boolean;
  /** T-4220: its solving workers were asked for the figures on screen (`snap`), which a side job is planned against */
  snap?: boolean;
  /** T-1734: networks held back while it ran, and when the first came */
  heldFrom?: number;
  /** T-3616: when the first of the edits' solves this one follows on from without a whole solve started between
   * was sent (its own `sentAt` if none); and whether a check at the end of `LOCAL_CHAIN_MS` is set */
  chainFrom?: number;
  chainTimer?: boolean;
  /** T-3925: when the first of the edits' solves this one follows on from without a final between was sent (its own
   * `sentAt` if none); and, on a solve a newer network stopped (`restarts`), how long it had run, ms */
  restartFrom?: number;
  cutAfter?: number;
  /** T-402: the cluster in view, stepped through its rounds alone ahead of the rest (a solve with
   * the barrier, `plan.ahead`): its cities and key in `got.clusterRes` */
  ahead?: { cities: CityId[]; key: string };
  /** T-2459: sent while the focus pool solved the zone in view, so the city view's zone's cluster
   * goes ahead of the zone in view's, whose focus figures then hold the clock's release */
  focused?: boolean;
  /** T-2045: a focus solve's lines with figures (`result.onlyLines`) */
  onlyLines?: Uint32Array;
}

/** When one item (a city or the market) was asked for, downloaded and open in every worker:
 * performance.now() (window.twDemand.start.loads with ?debug=1). */
export interface LoadLog { item: string; requestedAt: number; downloadedAt?: number; openedAt?: number; bare?: boolean; closedAt?: number }
/** One file being downloaded, for the loading percentage (T-149). */
export interface Download { got: number; total: number; at: number; end?: number }
/** T-484: the waits before each new try of a failed pack download, and, once those are spent, before
 * the zone is tried again (the last repeating) */
export const RETRY_MS = [500, 1500, 4000];
export const BROKEN_RETRY_MS = [10000, 30000, 60000];
/** T-1174: workers replaced after a panic in one page, before a further panic stops the pool */
export const MAX_RESPAWNS = 4;
/** T-4583: the longest the packs wait for the clock worker's first state (a game that never posts one) */
export const STATE_HOLD_MS = 20_000;
/** T-2704: the waits before each new try of a worker whose code did not download (as wasmInit.ts's) */
export const SCRIPT_WAITS_MS = [1_000, 4_000];
/** T-1205 (measured, notes/T-1205.md): a fresh worker's WASM after a solve, as its heap at rest or that
 * solve's heap peak times these, plus MEM_BASE (T-3604, notes/T-3604.md: all-China within 3%, New York set by
 * its peak) */
export const MEM_NEED: [number, number] = [1.12, 1.07];
export const MEM_BASE = 64 * 2 ** 20;
/** T-3604: pack downloads a pool's replacement workers have under way at once, all of them together */
export const REOPEN_FETCHES = 6;
/** an idle worker restarts when its WASM is this many times its need and this much above it */
export const MEM_OVER = 1.15;
export const MEM_FREE = (Number(new URLSearchParams(location.search).get("memFree")) || 192) * 2 ** 20; // ?memFree=MB: checks
/** and the network has been still this long; a pool busy then is looked at again after MEM_RETRY_MS */
export const MEM_QUIET_MS = 20_000;
export const MEM_RETRY_MS = 5_000;
/** where the browser cannot measure the page: Chrome outside the demand workers, and each demand
 * worker outside its WASM (its JS heap; about 0.7 GB a worker on the all-China save) */
export const MEM_OTHER = 0.6 * 2 ** 30;
export const MEM_WORKER = 0.15 * 2 ** 30; // (T-3472: 110-150 MB a solving worker on all-China)
/** T-3373: the share of the game's budget (`memBudget`) the solving workers may take together. Each holds
 * every open zone and the market, so a big save runs fewer: on a reported 8 GB, New York 2, all of China 1.
 * Not once the player has picked a count on the Cores slider (`shareCapped`): the player chose speed */
export const SOLVING_SHARE = 0.175;
/** T-3932: the share of a wait more solving workers do not shorten, the rest going as the busiest worker's share of
 * the work (`busiestShare`), fitted on measured loads to the final (New York and all-China on 1 to 3 workers,
 * notes/T-3373.md) and on one edit's whole solve (North America, 296 s on 1 worker and 188 on 2, T-3868); notes/T-3932.md */
export const LOAD_SERIAL = 0.4, EDIT_SERIAL = 0.17;
const solveRates = new Map<number, number>();
/** a load's solve stage on `workers` solving workers as a share of its time on one (EDIT_SERIAL, not LOAD_SERIAL:
 * the data stage is timed apart; T-4211) */
export const solveRate = (workers: number) => {
  let v = solveRates.get(workers);
  if (v === undefined) solveRates.set(workers, v = EDIT_SERIAL + (1 - EDIT_SERIAL) * busiestShare(workers, true));
  return v;
};
/** T-3932, T-6184: a wait of `ms` timed on `from` solving workers, on `to`: times r(to) / r(from), r(k) = f + (1 - f) x the
 * busiest of k workers' share of the work (f: LOAD_SERIAL for a load, EDIT_SERIAL for an edit); one under PACE_SOLVE_MS
 * stays as it was, being mostly what workers do not share. The one rule for Settings' "a load takes about" and the load card. */
export function waitOn(ms: number, from: number, to: number, f: number, barrier: boolean): number {
  const r = (k: number) => f + (1 - f) * busiestShare(k, barrier);
  return ms < PACE_SOLVE_MS ? ms : (ms * r(to)) / r(from);
}
/** T-4103: what a phone's one solving worker saves by being the aux worker too, which a second one ends */
export const SHARED_AUX_BYTES = 80 * 2 ** 20;
/** T-3373 B (`?split=1`): the solving workers' share once each zone and the market have one holder (Anita, 11-21: the
 * limit rises with B; 2 GB on a reported 8 GB), and what a further solving worker then adds: its WASM floor and room
 * grown ahead (all-China: 33 MB more WASM at 2 workers than at 1, notes/T-3373-B-plan.md stage 4), and its JS (`MEM_WORKER`) */
export const SPLIT_SHARE = 0.25;
export const SPLIT_EXTRA = 0.2 * 2 ** 30;
/** T-1366: the pool grows back (`growTo`) only to a count whose workers fit GROW_ROOM of `capPool`'s limits, and
 * no sooner than GROW_GAP_MS after its last change (doubled by each cut after a growth), so zones opening and
 * closing near the line never start and stop workers in turn */
export const GROW_ROOM = 0.95;
export const GROW_GAP_MS = 120_000;
/** T-4343: a period may run this many times the longest one timed on the page before the card counts it stuck (a
 * load's periods differ: one at twice the others' time on that laptop), and this long when none has ended yet */
export const UNIT_QUIET_SLACK = 4;
export const UNIT_QUIET_FIRST_MS = 30 * 60_000;
export const mb = (bytes: number) => Math.round(bytes / 2 ** 20);
/** T-776: the world market's rows, beside the registry index the app bundles (a hashed file in a build) */
export const MARKET_ROWS = new URL("../game/market-rows.json", import.meta.url).href;
/** T-4199: the market's corridors and corridor book, worked out once (tools/corridor_file.mjs); a build without it works them out */
export const MARKET_CORRIDORS = new URL("../game/market-corridors.bin", import.meta.url).href;
/** the corridor file's bytes, null where there is none (any other answer is the worker's to refuse) */
const CORRIDOR_RETRY_MS = [500, 1500, 4000];
export const fetchCorridorFile = async (): Promise<Uint8Array | null> => {
  for (let attempt = 0; ; attempt++) {
    try {
      const r = await patientFetch(MARKET_CORRIDORS);
      if (r.status === 404) return null;
      if (!r.ok) throw new Error(`corridor file: ${r.status}`);
      return new Uint8Array(await r.arrayBuffer());
    } catch {
      // (a file that never comes is no failure: the corridors are worked out, as without one)
      if (attempt >= CORRIDOR_RETRY_MS.length) return null;
      await new Promise((res) => setTimeout(res, CORRIDOR_RETRY_MS[attempt]));
    }
  }
};
/**
 * T-301: a pack no longer needed (not viewed, beside the view, reached by a station, or part of the
 * load in hand; a market pack: its zone not so, and no station in its reach) closes in every worker
 * once it has gone unneeded for CLOSE_MS, or at once if more than KEEP_SPARE unneeded zones are open
 * (the least recently needed close first). It reopens when needed, as on first opening.
 */
export const CLOSE_MS = 60_000;
export const KEEP_SPARE = 2;

/** T-6525: zone boundaries around `s`'s used stations that are not loaded yet. */
export function missingStationFootprints(s: NetworkSnapshot): CityId[] {
  const used = new Set(s.lines.flatMap((l) => [...l.stops, ...(l.backStops ?? []), ...(l.backRun?.stops ?? [])].map(String)));
  const frame = getWorldFrame();
  const need = new Set<CityId>();
  for (const st of s.stations) {
    if (!used.has(String(st.id))) continue;
    const [lng, lat] = frame.toLonLat(st.x, st.y);
    for (const id of around(lng, lat)) if (footprintOf(id) === undefined) need.add(id);
  }
  return [...need];
}

/** T-2410: a station no line stops at changes no figure, so building stations ahead of their line
 * starts no solve (it would set every population on its network, and the line after it could not be
 * solved locally) */
export function serviceFromSnapshot(s: NetworkSnapshot): Service {
  const used = new Set(s.lines.flatMap((l) => [...l.stops, ...(l.backStops ?? []), ...(l.backRun?.stops ?? [])].map(String)));
  const frame = getWorldFrame();
  const alone = s.stations.filter((st) => !used.has(String(st.id))).map((st): [number, number] => [st.x, st.y]);
  const passages = (s.passages ?? []).filter(([a, b]) => used.has(String(a)) && used.has(String(b)));
  const apart = (s.apart ?? []).filter(([a, b]) => used.has(String(a)) && used.has(String(b)));
  const borders = bordersJson();
  let standInZone = false;
  const stations = s.stations.filter((st) => used.has(String(st.id))).map((st) => {
    const [lng, lat] = frame.toLonLat(st.x, st.y);
    if (zoneUnsettled(lng, lat)) standInZone = true;
    const zone = stationFareCity({ id: String(st.id), lng, lat });
    return { id: String(st.id), x: st.x, y: st.y, complex: st.complex, zone, ...(st.level ? { level: st.level } : {}), ...(st.upgrades ? { upgrades: st.upgrades } : {}), ...(st.fare ? { fare: st.fare } : {}), ...(st.street ? { street: true } : {}) };
  });
  return {
    fare: s.fare ?? { base: 2, perKm: 0 }, // legacy fixed 6 perceived minutes
    stations,
    lines: s.lines.map((l) => ({ id: String(l.id), stops: l.stops.map(String), ...(l.backStops?.length === l.stops.length ? { back: l.backStops.map(String) } : {}), ...(l.backRun ? { backRun: { ...l.backRun, stops: l.backRun.stops.map(String) } } : {}), tph: l.tph, runCost: l.runCost, hopS: l.hopS, hopKm: l.hopKm, ...(l.fast ? { fast: true } : {}), ...(l.ferry ? { ferry: true } : {}), ...(l.boat !== undefined ? { boat: l.boat } : {}), ...(l.brt ? { brt: true } : {}), ...(l.tram ? { tram: true } : {}), ...(l.fareDist ? { fareDist: true } : {}), ...(l.passFares ? { passFares: l.passFares } : {}), dwellS: l.dwellS, ...(l.runsOn ? { runsOn: l.runsOn, onS: l.onS } : {}), cars: l.cars, ...(l.span ? { span: l.span } : {}), ...(l.gaps ? { gaps: l.gaps } : {}), ...(l.islands ? { islands: l.islands } : {}), ...(l.catches ? { catches: l.catches } : {}) })),
    ...(passages.length ? { passages: passages.map(([a, b]) => [String(a), String(b)] as [string, string]) } : {}),
    ...(apart.length ? { apart: apart.map(([a, b]) => [String(a), String(b)] as [string, string]) } : {}),
    ...(alone.length ? { alone } : {}),
    ...(borders ? { borders } : {}),
    ...(standInZone ? { standInZone: true as const } : {}),
  };
}

/** T-1733: after an edit's local results are shown, how long the whole solve waits for the next edit
 * (stations built, then the line, a few seconds apart): until it starts, the next edit is solved locally too */
export const EDIT_SETTLE_MS = 8000;
/** T-2188: a city edit's solve ends at its local result, so figures drift a little edit by edit (the untouched cities
 * and the market keep their loads): this long after the last edit or level change, with a local result shown and no whole solve
 * of it since, the network is solved whole again, quietly (`refresh`). Its whole solve takes 3-5 minutes on a big
 * connected save, and an edit made during it waits as for any whole solve (T-3925), so it waits for a real pause in
 * building rather than the next few seconds (notes/T-2188.md) */
export const REFRESH_IDLE_MS = 120_000;
/** T-3616: an edit made during an edit's local solve goes as soon as that local result shows, while the first
 * edit since a whole solve last started was sent at most this long before; after that it waits for the whole
 * solve's final (T-1734), so a local solve slower than this (all of Japan's, about 2 minutes) never restarts */
export const LOCAL_CHAIN_MS = 60000;
/** T-3616: for this long after an edit's solve is sent, a network held behind its local solve is taken to go at
 * the local result: no zone is solved aside (T-2605) and the time left counts no second solve (T-3599); a slow
 * local solve gets both after it, so all of Japan's aside starts at most this much later */
export const HOLD_QUIET_MS = 10000;
/** T-3925: a newer network stops an edit's whole solve and starts again while under this share of it has run (by
 * the time left, `unitsLeft`), and the edits solved one after another without a final began less than one such solve
 * ago, so building steadily still lands a final within about two solves of the first edit (T-1734). Past about 40%
 * the held edit's local result on top of the running final shows its lines sooner than a restarted whole solve,
 * which has no local stage (on the NA save, notes/T-3925.md) */
export const RESTART_SHARE = 0.4;

/** The days the demand views are made for (T-1373): every day, the going-out and coming-back days
 * only while one is near. */
export function madeDays(): DemandDay[] {
  return DEMAND_DAYS.filter((k) => (k !== OUT_DAY && k !== BACK_DAY) || rushRun.peek() !== null);
}
