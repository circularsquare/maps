// The demand pool's questions from the views (T-078, T-4650): what a panel or the map asks of the workers about the figures shown, and the
// sums worker that works them out.

import { ownModesFrom } from "../game/corridorFigures";
import { activeCity, CITIES, worldToCity, worldToMarket, cityToMarket, type CityId } from "../game/cities";
import type { DemandDay } from "../game/days";
import { shownDay } from "../game/ui";
import { demandUpdating, demandView, type CellModes, type CellRiders, type CityCells, type ComplexTransfers, type TransferPair, type Flows, type IntercitySelection, type IntercityStation, INTERCITY_PLACES, type StationRiders, type ZoneRiders, type CorridorBook, type CorridorRows, NO_CORRIDORS, rowsNow } from "../game/demand";
import { PERIODS } from "../game/periods";
import { AIRPORT_KIND, EVERYDAY_KEYS, membersOf, type PurposeFilter } from "../game/purposes";
import { ALL_PERIODS, isKeptSelection, MARKET_POP, MARKET_QUERIES, ZONE_QUERIES, type Answer, type SelSquares, type FromDemand, type QueryKind, type ToDemand } from "./demandProtocol";
import { flowsBody, selectionFlows, signature, stationFlows, sumParts, type FlowsAnswer, type FromSums, type PurposePart, type SumsAsk, type SumsCtx, type ToSums } from "./demandSums";
import { SUM_FLAGS } from "./exactSum";
import { MARKET_UNIT } from "./demandPlan";
import { primeDealt } from "../game/farChunks";
import { tripLengthsOf, type TripLengths } from "../game/tripLengths";
import { readMarketPeriod, readTripPeriod, tripKey, type MarketPeriod, type RouteNodes, type Trip } from "../game/trip";
import { CACHE_VERSION } from "./demandCache";
import { ROUNDS } from "./demandLoadModel";
import type { DemandClient, Reply, Solve } from "./demandClient";

const FLOWS_FIRST_MS = 1000;
/** T-2746: the same wait with no solve running, a guard only: the far end's `flows` is posted within ~100 ms */
const FLOWS_IDLE_MS = 5000;
/** T-2136: a corridor rows question no solving worker has answered by then counts as none holding them
 * (a worker replaced meanwhile never answers); asked again with the next result */
const ROWS_WAIT_MS = 20000;

/** The first registry zone of each market place (a scan per place was 45 ms a query in China, T-1165). */
let placeCities: Map<number, (typeof CITIES)[number]> | null = null;
function cityOfPlace(place: number) {
  if (!placeCities) {
    placeCities = new Map();
    for (const c of CITIES) if (!placeCities.has(c.place)) placeCities.set(c.place, c);
  }
  return placeCities.get(place);
}

type QueryMessage = Extract<ToDemand, { kind: QueryKind }>;
type WithoutCity<T> = T extends unknown ? Omit<T, "city" | "round"> : never;
export type Query = WithoutCity<QueryMessage>;
/** T-327: where a view's question goes: the solve and round the workers are asked about, the shown
 * result's version the answer is given for, and whether a worker short of the round waits for it.
 * `shown` (T-402): the round published of the rounds `round` counts (the cluster's solved ahead, or
 * the solve's), when not the shown view's */
export interface Target { version: number; round: number; view: number; wait: boolean; solve?: Solve; shown?: number; late?: Late }
/** how many replies to a question were out of date (a worker's `stale`) */
type Late = { n: number };
/** A question about a round in hand, answered for the view `view` */
const shownTarget = (version: number, round: number, view = version): Target => ({ version, round, view, wait: false });

/** T-4265: bubble sums' parts holding every period exactly once */
export function everyPeriodOnce(parts: { mask: number }[]): boolean {
  let m = 0;
  for (const p of parts) {
    if (m & p.mask) return false;
    m |= p.mask;
  }
  return m === ALL_PERIODS;
}
/** T-4265: bubble sums' parts added into one, as `cellModes` adds them (in period order, so the bubbles are the same to
 * the bit) */
export function mergeSums(parts: readonly { mask: number; sums: Float32Array; everyday: Float32Array | null }[]): { mask: number; sums: Float32Array; everyday: Float32Array | null } {
  let mask = 0, sums: Float32Array | null = null, everyday: Float32Array | null = null;
  for (const p of [...parts].sort((a, b) => a.mask - b.mask)) {
    mask |= p.mask;
    if (!sums) sums = p.sums.slice();
    else addInto(sums, p.sums);
    if (p.everyday) { if (!everyday) everyday = p.everyday.slice(); else addInto(everyday, p.everyday); }
  }
  return { mask, sums: sums!, everyday };
}
/** `into[k] += from[k]` for every k of `into` */
function addInto(into: Float32Array | Float64Array, from: ArrayLike<number>) {
  for (let k = 0; k < into.length; k++) into[k] += from[k];
}
/** A view's answer about `city` (the zone in view, unless `other`, a nearby one) still goes with the
 * solve and the kind of day shown. */
function stillShown(other: CityId | undefined, city: CityId, version: number, day: DemandDay): boolean {
  return (other !== undefined || activeCity.peek() === city) && demandView.peek()?.version === version && shownDay.peek() === day;
}
/** T-378: the shares of the longer trips not by rail that fly and that drive on each corridor with
 * place `own`, 2 per place (`SumsCtx.modes`, game/corridorFigures.ts `ownModesFrom`); null with no
 * place, before any are known, or with no worker holding the book's market (all by car). */
const ownModesMade = new WeakMap<CorridorBook, Map<number, Float64Array>>();
async function ownModes(b: CorridorBook | null, own: number): Promise<Float64Array | null> {
  if (!b || own < 0) return null;
  const made = ownModesMade.get(b) ?? ownModesMade.set(b, new Map()).get(b)!;
  const had = made.get(own);
  if (had) return had;
  const r = await rowsNow({ ...NO_CORRIDORS, book: b }, own);
  if (!r) return null;
  const out = ownModesFrom(r, own);
  made.set(own, out);
  return out;
}
let placeCentres: Float64Array | null = null;
/** Each market place's first registry zone's centre, lon, lat (NaN: none); `SumsCtx.centres`. */
function centresOfPlaces(): Float64Array {
  if (!placeCentres) {
    placeCentres = new Float64Array(2 * INTERCITY_PLACES.length).fill(NaN);
    for (let p = 0; p < INTERCITY_PLACES.length; p++) {
      const c = cityOfPlace(p);
      if (c) (placeCentres[2 * p] = c.center[0]), (placeCentres[2 * p + 1] = c.center[1]);
    }
  }
  return placeCentres;
}

/** What a `bare` question asks for one shown purpose (demandProtocol): every purpose at once (-1), the commutes (-2),
 * or the model's everyday kinds it counts (school and university, T-192) */
const bareKinds = (purpose: PurposeFilter): number[] =>
  purpose === "all" ? [-1] : purpose === "work" ? [-2] : membersOf(purpose).map((m) => EVERYDAY_KEYS.indexOf(m)).filter((k) => k >= 0);

/** Workers' replies in the order of the periods they own (each worker's set is fixed), so sums and
 * fingerprints do not depend on which worker answered first. */
function byMask(parts: Reply[]): Reply[] {
  const m = (r: Reply) => ("mask" in r ? r.mask : 0);
  return [...parts].sort((a, b) => m(a) - m(b));
}
/** T-3373 B: the answers about a split solve when between them they cover every population of `need` over every
 * period, none twice, in the order of the populations they cover (so `byMask`, all masks alike, keeps one order
 * whichever worker answered first); else none, which every asker reads as not answered. So a panel never shows
 * one worker's part of a figure. `need` null (transfers): every population of the clusters holding a route node asked
 * about (`of`), so a station's transfers wait for its own cluster alone (T-392: a cluster solved ahead). */
function covered(replies: Reply[], need: string[] | null): Reply[] {
  const got = new Map<string, number>();
  need ??= [...new Set((replies as Answer[]).flatMap((r) => r.of ?? []))];
  for (const r of replies as Answer[]) {
    const m = "mask" in r ? r.mask : ALL_PERIODS;
    const pm = r.popMasks;
    for (const p of r.pops ?? []) {
      const mp = pm?.[p] ?? m;
      const had = got.get(p) ?? 0;
      if (had & mp) return [];
      got.set(p, had | mp);
    }
  }
  if (!need.every((p) => got.get(p) === ALL_PERIODS)) return [];
  const key = (r: Reply) => ((r as Answer).pops ?? []).join(",");
  const mask = (r: Reply) => ("mask" in r ? r.mask : ALL_PERIODS);
  return [...replies].sort((a, b) => (key(a) < key(b) ? -1 : key(a) > key(b) ? 1 : mask(a) - mask(b)));
}
/** `CellModes` from the workers' eight blocks a cell (demand.worker.ts `withNone`): rail, walk and
 * drive at the home end, the same at the activity end, then No route at each (T-2215). `copy`
 * slices, else the arrays view `data`. */
function cellModesOf(version: number, day: DemandDay, data: Float32Array, copy = false): CellModes {
  const n = data.length / 8, b = (k: number) => (copy ? data.slice(k * n, (k + 1) * n) : data.subarray(k * n, (k + 1) * n));
  return { version, day, homeRail: b(0), homeWalk: b(1), homeDrive: b(2), workRail: b(3), workWalk: b(4), workDrive: b(5), homeNone: b(6), workNone: b(7) };
}
/** `modes` (eight blocks of `n`) with `v` added at index `i` of a destination-end block: with `flip` (the bubbles) the `visitors`
 * share of it at the same cell's home end instead, as an airport's terminal is one. T-4658: `visitors` is the share of an
 * airport trip across a zone line whose zone end is a visitor's (a hotel, not a home), counted at the destination end like
 * the local trips' (`airport_visitors()`, sim/src/demand/everyday.rs, which also gives each cell's own). */
function addAir(modes: Float32Array, n: number, i: number, v: number, flip: boolean, visitors: number) {
  if (!flip || i < 3 * n) { modes[i] += v; return; }
  modes[i] += (1 - visitors) * v;
  modes[i - 3 * n] += visitors * v;
}

/** T-3503: what the last regional answers may hold (a zone's answer is 48 bytes a square: New York about 2 MB,
 * and a zone asks for about ten kinds and days) */
const LAST_REG_BYTES = 48e6;
/** T-4277: the zones whose airports' trips across their line `lastAir` keeps (a few terminal cells each) */
const LAST_AIR_ZONES = 256;
/** T-3503: `regLegs`' kinds: longer trips (bit 0), commutes (bit 1), each everyday kind (bit 2 + k) */
const REG_COMMUTES = 2;
const REG_ALL = 3 | EVERYDAY_KEYS.reduce((b, _, k) => b | (1 << (2 + k)), 0);
/** T-3503: a zone's 600 m squares (market metres), each cell's square and its share of it at each end */
interface ZoneSq { xy: Float32Array; sq: Uint32Array; share: Float32Array }
/** A bare zone's everyday legs per solving worker's periods (T-325), in `byMask`'s order. */
function bareParts(r: Extract<FromDemand, { kind: "bare" }>): Float32Array[] {
  return r.parts.map((p, i) => [r.masks[i], p] as const).sort((a, b) => a[0] - b[0]).map(([, p]) => p);
}

export function concat(parts: Float32Array[]): Float32Array {
  const out = new Float32Array(parts.reduce((n, p) => n + p.length, 0));
  let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}

/** Sort parallel arrays by value, most first, keeping at most `top`. */
function topOf(keys: ArrayLike<number>, vals: ArrayLike<number>, top = Infinity): { keys: Uint32Array; vals: Float32Array } {
  const idx: number[] = [];
  for (let i = 0; i < vals.length; i++) if (vals[i] > 0) idx.push(i);
  idx.sort((a, b) => vals[b] - vals[a]);
  if (idx.length > top) idx.length = top;
  return { keys: Uint32Array.from(idx, (i) => keys[i]), vals: Float32Array.from(idx, (i) => vals[i]) };
}

/** An asymmetric return row already runs in travel order. Its second half is disabled. */
function routeNodes(layout: Solve["layout"]): RouteNodes {
  const at: RouteNodes = [];
  for (const { id, o, n, stops, back, backOf } of layout) for (let k = 0; k < n; k++) {
    at[o + k] = { station: stops[k], line: backOf ?? id, k, run: backOf ? 1 : 0, stop: k, n };
    if (backOf) continue;
    const stop = n - 1 - k;
    at[o + n + stop] = { station: back?.[k] ?? stops[k], line: id, k, run: 1, stop, n };
  }
  return at;
}
/** `members`' indices in the solve's station list, those it has */
const stationIndices = (solve: Solve, members: string[]) => members.map((m) => solve.ids.stations.indexOf(m)).filter((i) => i >= 0);

/** one worker's bubble sums of a round: its periods' mask, the sums, the everyday purposes' */
export type SumsParts = { mask: number; sums: Float32Array; everyday: Float32Array | null };

/** The views' questions (T-078): each asked of the workers holding the figures, of the solve and round the view shows
 * (`target`, `viaRound`), and the sums worker that works out what comes back. */
export class DemandQueries {
  nextQuery = 1;
  pendingQueries = new Map<number, { left: number; replies: Reply[]; done: (r: Reply[]) => void; focus?: boolean }>();
  /** T-285: the last queries' timings (epoch ms): sent, and per reply its worker, when the worker
   * took it up, how long it took, when it landed here (window.twDemand.client.queries.qlog, ?debug=1) */
  qlog: { id: number; kind: string; sent: number; replies: { w: number; start: number; ms: number; at: number }[] }[] = [];
  focusEpoch = 0;
  focusCity = activeCity.peek();

  constructor(private h: DemandClient) {}

  /**
   * A change of focus ends the old city's cached answers and rejects its late replies. Checked by
   * every query as well as by the effect on `activeCity`: effects run in no useful order, so a view
   * that reacts to the same change could otherwise read the old city's cached cells (T-118: the
   * commuter bubbles showed New York's cells for a Philadelphia selection).
   */
  syncFocus() {
    const c = activeCity.peek();
    if (c === this.focusCity) return;
    // T-1533: the zone now in view, if its pack waits to open in a worker, opens next there
    if ((this.h.packs.fetching.has(c) && !this.h.packs.opened.has(c)) || (this.h.packs.fetchingBare.has(c) && !this.h.packs.bareOpen.has(c))) for (const w of this.h.workers) w.postMessage({ kind: "first", id: c } satisfies ToDemand);
    this.focusCity = c;
    this.focusEpoch++;
    this.h.asides.wakeFocusAsks();
    this.cellsP = null;
    this.modesP = null;
    this.purposeP.clear();
  }
  /** Questions waiting on a worker's answer end empty, as at a failure; the views ask again. */
  endQueries() {
    for (const q of this.pendingQueries.values()) q.done([]);
    this.pendingQueries.clear();
    this.endRows();
    this.modesP = null;
    this.purposeP.clear();
    this.aheadP.clear();
  }

  /** T-378: the corridor book last sent, whose rows hold the shares of the longer trips not by rail
   * by plane and by car (`ownModes`) */
  modesBook: CorridorBook | null = null;
  /** T-2136: the rows asked of the solving workers (`corridorRows`), by question */
  private rowsAsked = new Map<number, { left: number; done: (r: CorridorRows | null) => void }>();
  private rowsNext = 1;
  /** T-1208, T-1210: the sums worker (`inSums`), started on first use, and its questions waiting */
  private sumsWorker: Worker | null = null;
  private sumsNext = 1;
  private sumsWaiting = new Map<number, (v: unknown) => void>();
  private sumsBroken = false;
  /** sums worker: the cells it holds the curve ranks of (`flowsAt`), oldest first */
  private sumsCells = new Set<string>();
  /** T-1165: a bubble selection's far end being worked out; its longer trips wait for it, so the
   * market's selection sum (1-3 s on New York's real save at 2 cores) does not hold it up */
  private flowsPending: Promise<unknown> | null = null;
  /** T-2746: settles once that far end's `flows` question is posted to worker 0 (or it ends without
   * one): a longer-trips question posted before it would hold it up in the worker's queue */
  private flowsPosted: Promise<void> | null = null;
  cellsP: Promise<CityCells | null> | null = null;
  modesP: { version: number; round: number; day: DemandDay; src?: number; bare: boolean; p: Promise<CellModes | null> } | null = null;
  /** `purposeModes` answers: `version:round:purpose` (and `t` for the terminals' orientation) */
  readonly purposeP = new Map<string, Promise<CellModes | null>>();
  /** T-327: view answers asked of the running solve by round, `question|version|round` */
  readonly aheadP = new Map<string, { version: number; round: number; p: Promise<unknown>; late: Late }>();

  /** Send `make(id)` to the given workers (all solving workers by default) and collect their replies. */
  private ask(make: (id: number) => Query, only?: number[], transfer: Transferable[] = [], zone?: CityId, t?: Target): Promise<Reply[]> {
    let which = only ?? this.h.workers.slice(0, this.h.computeN).map((_, i) => i);
    this.syncFocus();
    const id = this.nextQuery++;
    // `zone`: a nearby zone's question (T-276), about that zone whatever the focus does meanwhile
    const city = zone ?? activeCity.peek(), epoch = this.focusEpoch;
    const q = make(id);
    // T-2045: a question about a focus solve goes to the focus pool, the same worker index (the aux's
    // to its aux, any other to its solving workers)
    const fp = this.h.asides.fpool, version = (q as { version?: number }).version;
    const pool = fp?.alive && version !== undefined && this.h.asides.fversions.has(version) ? fp : null;
    // (one solving worker asked by name stays one: `flows`, its sums transferred, went to both of two focus
    // workers, the second post threw on the detached buffer and the far end never came, T-2531)
    if (pool) which = which.includes(this.h.computeN) ? [0] : only?.length === 1 ? [Math.min(only[0], pool.n - 1)] : pool.workers.map((_, i) => i);
    // T-3373 B: about a split solve, to the workers holding what it asks about
    const route = pool ? null : this.splitRoute(q, city, only, t);
    if (route) {
      if (!route.to.length) return Promise.resolve([]);
      which = route.to;
    }
    const workers = pool?.workers ?? this.h.workers;
    return new Promise((done) => {
      this.pendingQueries.set(id, { left: which.length, replies: [], done: replies => {
        const result = route ? covered(replies, route.need) : replies;
        // Even nonempty replies can leave a period uncovered when the holders change.
        if (t?.late) t.late.n += route && !result.length && isKeptSelection(q) ? 1 : replies.filter((r) => (r as { stale?: boolean }).stale).length;
        done(zone !== undefined || epoch === this.focusEpoch ? result : []);
      }, focus: !!pool });
      this.qlog.push({ id, kind: q.kind, sent: performance.timeOrigin + performance.now(), replies: [] });
      if (this.qlog.length > 200) this.qlog.shift();
      // T-260: the kind of day shown; each answer weighs its periods by it
      const round = t?.round ?? demandView.peek()?.round ?? -1;
      for (const i of which) workers[i].postMessage({...q, city, round, day: shownDay.peek(), ...(t?.wait ? { wait: true } : {})}, transfer);
    });
  }

  /**
   * T-3373 B (`?split=1`): the workers a question about a split solve goes to, by its plan (demandProtocol
   * `ZONE_QUERIES`), and the populations their answers must cover between them; null as without the split (no
   * split, the aux worker named, or a question of another kind). Each zone and the market have one solving holder.
   */
  private splitRoute(q: Query, city: CityId, only: number[] | undefined, t?: Target): { to: number[]; need: string[] | null } | null {
    if (!this.h.holding || only?.includes(this.h.computeN)) return null;
    const zoneQ = ZONE_QUERIES.has(q.kind), marketQ = MARKET_QUERIES.has(q.kind);
    if (!zoneQ && !marketQ && q.kind !== "transfers") return null;
    const version = (q as { version?: number }).version;
    const plan = (t?.solve?.version === version ? t?.solve : this.h.log.find((x) => x.version === version))?.plan;
    // (a question about a solve with no plan here, a cached result's, goes nowhere and is not answered)
    if (!plan) return { to: [], need: [] };
    const n = this.h.computeN;
    const one = (w: number | null | undefined) => (w !== null && w !== undefined && w < n ? [w] : []);
    const all = (sv: number[] | undefined, primary: number | null | undefined) =>
      sv ? [...new Set(sv)].filter((w) => w < n).sort((a, b) => a - b) : one(primary);
    // static / single-holder questions (`flows` transfers `sums`, `bareSquares` needs one zone holder, `icZone` is geometric): primary holder only
    if (q.kind === "flows" || q.kind === "bareSquares") return { to: one(plan.cities.find((c) => c.id === city)?.by), need: [city] };
    if (q.kind === "icZone") return { to: one(plan.market), need: [MARKET_POP] };
    if (zoneQ) { const c = plan.cities.find((x) => x.id === city); return { to: all(c?.solver, c?.by), need: [city] }; }
    if (marketQ) return { to: all(plan.marketSolver, plan.market), need: [MARKET_POP] };
    return { to: plan.active.filter((w) => w < n), need: null };
  }

  /**
   * T-327: where a view's question goes. While the running solve's estimates are shown (startup, a
   * zone just opened), or a cached result of the same network is, the workers are asked about the
   * newest round any of them is in, and each answers on reaching it: one round ahead of the shown
   * figures at most. Otherwise the shown result's version and round, as a worker holds them only
   * when idle. Not after an edit: the workers then hold a network the map does not show yet.
   */
  private target(zone: CityId = activeCity.peek(), anyShown = false): Target | null {
    const dv = demandView.peek();
    // T-2045: a zone shown from the focus pool is asked about there, as a solve stepping through rounds
    const f = this.h.asides.shownFocus(zone);
    if (f) {
      const view = dv?.version ?? f.s.version;
      return f.round >= ROUNDS ? { version: f.s.version, round: ROUNDS, view, wait: false, solve: f.s } : { version: f.s.version, round: f.round + 1, view, wait: true, solve: f.s, shown: f.round };
    }
    // T-2533: with a cached result shown, the zone in view solved alone in the focus pool, which holds its round 0
    // (or the round it was in when the cache showed: no further `go`)
    const fa = this.h.asides.focusAsked(zone);
    if (fa) return { version: fa.version, round: Math.max(0, fa.published), view: dv?.version ?? CACHE_VERSION, wait: true, solve: fa, shown: fa.published };
    const s = this.h.cur;
    // T-402: the zone in view's cluster solved ahead counts its own rounds (the workers tell which
    // rounds a question means by its zone)
    const ahead = s?.ahead?.cities.includes(zone) ? s.got.clusterRes?.get(s.ahead.key)?.published ?? -1 : null;
    const published = ahead ?? s?.published ?? -1;
    // nothing shown yet (startup, no cache): asked of round 0, whose answer is in hand when it shows
    if (!dv) return s && published < 0 ? { version: s.version, round: 0, view: s.version, wait: true, solve: s, shown: -1 } : null;
    const cv = this.h.pub.cityVersion.get(zone);
    if (s && cv === s.version) return { version: cv, round: ROUNDS, view: dv.version, wait: false, solve: s };
    // T-1205: after a worker change the shown result is not in every worker: asked of the new final
    if (s && this.h.memCtrl.refreshing && dv.version !== s.version && published < ROUNDS) return { version: s.version, round: ROUNDS, view: dv.version, wait: true, solve: s, shown: -1 };
    const cached = dv.version === CACHE_VERSION && this.h.log[0]?.version === CACHE_VERSION && this.h.log[0].svc === s?.svc;
    // T-2453 (`anyShown`): or a solve with the barrier, for a zone it covers that shows no settled
    // figures, whatever the view is of (during a game load, the game before's final with the load's
    // estimates and the focus pool's figures put in)
    const unsettled = anyShown && !!s?.barrier && !s.rough && s.cities.includes(zone) && this.h.pub.unsettledZone(zone);
    if (s && published < ROUNDS && (dv.version === s.version || cached || unsettled)) {
      // no worker starts a round before every worker has the one before (`go`), so every worker
      // has the round after the published one, or will
      return { version: s.version, round: published + 1, view: dv.version, wait: true, solve: s, shown: published };
    }
    // T-392: a zone shown from a cluster solved ahead of its solve's final is asked about there
    if (cv !== undefined) return { version: cv, round: ROUNDS, view: dv.version, wait: false, solve: this.h.log.find((x) => x.version === cv) };
    return { version: dv.version, round: dv.round, view: dv.version, wait: false, solve: this.h.log.find((x) => x.version === dv.version) };
  }

  /** The answer asked for at `t` still goes with what is shown. */
  private still(t: Target): boolean {
    const v = demandView.peek()?.version;
    if (this.h.asides.fversions.has(t.version)) return (this.h.asides.focusSource(activeCity.peek())?.s ?? this.h.asides.focusAsked(activeCity.peek()))?.version === t.version;
    return t.wait ? this.h.cur?.version === t.version && (v === undefined || v === t.view || v === t.version) : v === t.view;
  }

  /**
   * T-327: a view's question (`key`, with the zone and day added) at the target. While the workers
   * are ahead of the shown round, an answer already asked for the shown round is given (the view
   * asks again at each publish, and that answer came in just before it), and the next round's is
   * asked for at once, so each publish finds its answer waiting. A worker already past the round
   * asked about answers nothing; the question then goes to the newer round.
   */
  private viaRound<T>(key: string, run: (t: Target) => Promise<T | null>, tries = 2): Promise<T | null> {
    return this.tracked((late) => this.roundAnswer(key, run, tries, late));
  }
  /** A view's question, its asks counting their out-of-date replies in `late`: the one rule for every view (`viaRound`'s
   * and the travel modes') of when an empty answer is asked again (`askedStale`). A cached answer is cached as
   * this promise, so each caller sharing it sees the same rule. */
  private tracked<T>(run: (late: Late) => Promise<T | null>): Promise<T | null> {
    const late: Late = { n: 0 };
    this.flying++;
    const out: Promise<T | null> = run(late).finally(() => this.flying--).then((v) => {
      if (!v && late.n) {
        this.staleEmpty = true;
        this.stalePs.add(out);
      }
      return v;
    });
    return out;
  }
  /** an answer came back empty out of date since the last solve was done */
  private staleEmpty = false;
  private stalePs = new WeakSet<Promise<unknown>>();
  /** `p` (a `tracked` answer) came back empty out of date, not for having nothing to give */
  askedStale(p: Promise<unknown>): boolean { return this.stalePs.has(p); }
  private flying = 0;
  /** Every solving worker is done with the solve: the views whose answer came back out of date ask again. A question
   * still on its way counts: a worker posts `done` before it answers what reached it late, so that reply may yet be one. */
  staleDone() {
    if (!this.staleEmpty && !this.flying) return;
    this.staleEmpty = false;
    this.h.pub.askTurn();
  }
  private roundAnswer<T>(key: string, run: (t: Target) => Promise<T | null>, tries: number, late: Late): Promise<T | null> {
    // T-2533: the zone in view of a cached result, which the focus pool is about to solve: asked of that solve
    if (this.h.asides.focusComing()) return new Promise<void>((r) => this.h.asides.fsent.push(r)).then(() => this.roundAnswer(key, run, tries, late));
    const t = this.target();
    // T-3492: a worker being replaced holds nothing yet: asked once the pool's solve again is out (`target` then
    // waits for its final); not a question for the focus pool, whose workers were not replaced
    if (this.h.memCtrl.reopening() && !(t && this.h.asides.fversions.has(t.version))) return new Promise<void>((r) => this.h.memCtrl.respawnWaits.push(r)).then(() => this.roundAnswer(key, run, tries, late));
    if (!t) return Promise.resolve(null);
    if (!t.wait) return run({ ...t, late });
    const dv = demandView.peek();
    const shown = t.shown ?? (dv?.version === t.version ? dv.round : -1);
    // (T-402: rounds are counted per zone while the zone in view's cluster is solved ahead)
    const zone = `${activeCity.peek()}|`;
    for (const [k, e] of this.aheadP) if (e.version !== t.version || (k.startsWith(zone) && e.round < shown)) this.aheadP.delete(k);
    const base = `${zone}${shownDay.peek()}|${key}|${t.version}|`;
    const at = (round: number) => {
      let e = this.aheadP.get(base + round);
      if (!e) {
        const own: Late = { n: 0 };
        const p = run({ ...t, round, late: own });
        this.aheadP.set(base + round, (e = { version: t.version, round, p, late: own }));
        p.then((v) => { if (!v && this.aheadP.get(base + round)?.p === p) this.aheadP.delete(base + round); });
      }
      const got = e;
      return (got.p as Promise<T | null>).then((v) => { late.n += got.late.n; return v; });
    };
    const next = at(t.round);
    const p = shown >= 0 && this.aheadP.has(base + shown) ? at(shown) : next;
    return p.then((v) => {
      if (v || tries <= 0) return v;
      const t2 = this.target();
      return t2?.wait && t2.version === t.version && t2.round > t.round ? this.roundAnswer(key, run, tries - 1, late) : null;
    });
  }

  cityCells(zone?: CityId): Promise<CityCells | null> {
    this.syncFocus();
    const other = zone !== undefined && zone !== activeCity.peek() ? zone : undefined;
    // from the aux worker alone: the first drawing of a zone's bubbles needs them (T-7552)
    // (T-4265, T-5382: when `!auxShared`, `whenAuxOpen` resolves immediately while releveling since aux keeps its copy,
    // and fetches the zone into aux on demand if it was not yet open there)
    const load = (id: CityId) => this.h.packs.whenAuxOpen(id, true).then(async (ok): Promise<CityCells | null> => {
      if (!ok) return null;
      const [r] = await this.ask((q) => ({ kind: "cells", id: q }), [this.h.auxAt], [], other);
      if (r?.kind !== "cells" || r.xy.length === 0) return null;
      return { n: r.xy.length / 2, xy: r.xy, h3: r.h3, zone: r.zone, zoneM: r.zoneXY[0], zoneXY: r.zoneXY.subarray(1) };
    });
    if (other !== undefined) {
      // a nearby zone's (T-276): kept per zone; callers share the arrays and only read them
      let p = this.otherCells.get(other);
      if (!p) {
        this.dropCells(other);
        this.otherCells.set(other, (p = load(other)));
        p.then((v) => { if (!v && this.otherCells.get(other) === p) this.otherCells.delete(other); });
      }
      return p;
    }
    // T-2756: a zone's cells from an earlier visit (they change only with its pack), so a return needs
    // no worker: after a memory restart the workers answer only once the whole game is solved again
    const focus = activeCity.peek();
    const kept = this.otherCells.get(focus);
    if (kept) return kept;
    // waits for the viewed city to open (T-149: it may be loading after a pan); a failed answer is
    // not kept, so the bubbles' next ask tries again (T-1493)
    if (!this.cellsP) {
      const p = (this.cellsP = load(focus));
      p.then((v) => {
        if (!v) { if (this.cellsP === p) this.cellsP = null; }
        else if (this.h.packs.opened.has(focus)) { this.dropCells(focus); this.otherCells.set(focus, p); }
      });
    }
    return this.cellsP;
  }
  /** Nearby zones' cells (T-276) and the focus's from earlier visits (T-2756). */
  private otherCells = new Map<string, Promise<CityCells | null>>();
  dropCells(id: string) {
    this.otherCells.delete(id);
    this.zsq.delete(id as CityId);
  }

  /** One purpose's local trip legs per cell (T-158's filter): work from the commute sums alone,
   * an everyday purpose from the workers' everyday layers, longer trips none. Cached per solve,
   * round and purpose, like `cellModes`. T-4658: an airport's visitors' cells count at the destination end (a terminal is
   * one of its homes too); `terminals` asks for the airport as it was, its terminals alone at the destination end (the
   * plane marks, and what spreads the trips across a zone line). */
  purposeModes(purpose: PurposeFilter, zone?: CityId, terminals = false): Promise<CellModes | null> {
    // `zone`: a nearby zone's legs (T-276), not cached here (map/commuterView.ts keeps its build)
    const other = zone !== undefined && zone !== activeCity.peek() ? zone : undefined;
    if (purpose === "all") return this.cellModes(true, other);
    this.syncFocus();
    const version = demandView.peek()?.version;
    if (version === undefined) return Promise.resolve(null);
    const round = demandView.peek()?.round ?? 0;
    const day = shownDay.peek();
    const src = this.h.pub.cityVersion.get(other ?? activeCity.peek()); // T-392, as in cellModes
    const shown = src !== undefined ? shownTarget(src, ROUNDS, version) : shownTarget(version, round);
    // (T-4501: and by whether the zone's bare copy answers, which can open while the first ask waits on a busy worker)
    const city = other ?? activeCity.peek(), bare = this.h.packs.isBare(city);
    const key = `${version}:${round}:${day}:${purpose}:${src ?? ''}:${bare ? "b" : ""}${terminals ? "t" : ""}`;
    const cached = other === undefined ? this.purposeP.get(key) : undefined;
    if (cached) return cached;
    const p = purpose === "work" ? this.cellModes(false, other) : this.tracked(async (late): Promise<CellModes | null> => {
      const at: Target = { ...shown, late };
      const cells = await this.cityCells(other);
      if (!cells) return null;
      const kinds = bareKinds(purpose);
      const air = kinds.includes(AIRPORT_KIND);
      // the workers' legs of these kinds, the airport's with its terminals alone at the destination end when `ends` (T-4658)
      const gather = async (ends: boolean): Promise<Float32Array | null> => {
        if (bare) return this.bareLegs(city, kinds, cells.n, ends);
        const modes = new Float32Array(8 * cells.n);
        for (const kind of kinds) {
          const terminals = ends && kind === AIRPORT_KIND ? { terminals: true } : {};
          let mask = 0;
          for (const r of byMask(await this.ask((id) => ({ kind: "purposeModes", id, version: at.version, purpose: kind, ...terminals }), undefined, [], other, other === undefined ? this.liveAt(at) : at))) {
            if (r.kind !== "purposeModes" || !r.modes) return null;
            mask |= r.mask;
            if (r.modes.length === modes.length) addInto(modes, r.modes);
          }
          if (mask !== ALL_PERIODS) return null;
        }
        return modes;
      };
      const modes = await gather(terminals);
      if (!modes) return null;
      // T-3503: the purpose's trips with other places (airports' at their terminals, by the local legs, which find the
      // terminals in the old orientation: T-4658)
      const flip = air && !terminals, tg = other === undefined ? this.liveAt(at) : at;
      const local = !air ? null : flip ? (this.lastLegs(city, at.version) ? null : await gather(true)) : modes.slice();
      await this.regionalInto(modes, city, at.version, other, tg, kinds.reduce((b, k) => b | (1 << (2 + k)), 0), flip);
      if (air && this.lastLegs(city, at.version)) this.addLastAir(modes, city, flip);
      else if (local) await this.airportAcross(modes, local, cells, city, at.version, other, tg, undefined, flip);
      if (!stillShown(other, city, version, day)) return null;
      return { ...cellModesOf(version, day, modes), ...(bare ? this.shareless(city) : {}) };
    });
    if (other !== undefined) return p;
    // one solve's purposes at a time; a failed answer or a first drawing is not kept
    for (const k of this.purposeP.keys()) if (!k.startsWith(`${version}:${round}:`)) this.purposeP.delete(k);
    this.purposeP.set(key, p);
    p.then((v) => { if ((!v || v.first) && this.purposeP.get(key) === p) this.purposeP.delete(key); });
    return p;
  }

  /** T-3500: the airport trips from across the zone line added to `modes` (eight blocks) at a zone's
   * airports: each 6 km zone's spread over its terminal cells by their airport legs in `weights`
   * (eight blocks; T-3503: the residents' end comes with the other trips, `regionalInto`). As they
   * were when the workers cannot say. */
  private async airportAcross(modes: Float32Array, weights: Float32Array, cells: CityCells, city: CityId, version: number, other: CityId | undefined, t: Target, keep?: string, flip = false): Promise<void> {
    const n = cells.n;
    if (modes.length !== 8 * n || weights.length !== 8 * n) return;
    const ends = [[], [3, 4, 5, 7]].map((blocks) => {
      const at: number[] = [], w: number[] = [];
      for (let c = 0; c < n && blocks.length; c++) {
        let v = 0;
        for (const b of blocks) v += weights[b * n + c];
        if (v > 0) at.push(c), w.push(v);
      }
      const xy = new Float32Array(2 * at.length);
      at.forEach((c, i) => {
        // the zone's sites in the market sit in its pack's frame, or the market's (cities.ts `cityToMarket`)
        const q = worldToCity(cells.xy[2 * c], cells.xy[2 * c + 1], city), p = cityToMarket(q.x, q.y, city);
        xy[2 * i] = p.x;
        xy[2 * i + 1] = p.y;
      });
      return { at, xy, w: Float32Array.from(w) };
    });
    if (!ends[0].at.length && !ends[1].at.length) return;
    const [h, a] = ends;
    const replies = await this.ask((id) => ({ kind: "airLegs", id, version, xy0: h.xy, w0: h.w, xy1: a.xy, w1: a.w }), undefined, [], other, t);
    const sums = ends.map((e) => new Float64Array(3 * e.at.length));
    let mask = 0;
    for (const r of byMask(replies)) {
      if (r.kind !== "airLegs" || !r.legs0 || !r.legs1) return;
      mask |= r.mask;
      [r.legs0, r.legs1].forEach((v, e) => { if (v.length === sums[e].length) addInto(sums[e], v); });
    }
    if (mask !== ALL_PERIODS) return;
    const put: number[] = [], add: number[] = [];
    ends.forEach(({ at }, e) => {
      const s = sums[e], o = 3 * e;
      at.forEach((c, i) => {
        const rail = Math.max(0, s[3 * i + 1]), walk = Math.max(0, s[3 * i + 2]);
        const v = [rail, walk, Math.max(0, s[3 * i] - rail - walk)];
        for (let b = 0; b < 3; b++) { addAir(modes, n, (o + b) * n + c, v[b], flip, this.h.solver.airportVisitors); put.push((o + b) * n + c); add.push(v[b]); }
      });
    });
    if (keep === undefined) return;
    this.lastAir.delete(keep);
    this.lastAir.set(keep, { n: modes.length, at: Int32Array.from(put), add: Float64Array.from(add) });
    for (const k of this.lastAir.keys()) { if (this.lastAir.size <= LAST_AIR_ZONES) break; this.lastAir.delete(k); }
  }
  /** T-4277: what `airportAcross` last added to a zone's bubbles, by zone and day (`city:day`), for while the workers
   * solve the zone again, as `lastReg` is for the rest of its trips with other places */
  lastAir = new Map<string, { n: number; at: Int32Array; add: Float64Array }>();
  private addLastAir(modes: Float32Array, city: CityId, flip: boolean) {
    const last = this.lastAir.get(`${city}:${shownDay.peek()}`);
    if (last && last.n === modes.length) for (let i = 0; i < last.at.length; i++) addAir(modes, modes.length / 8, last.at[i], last.add[i], flip, this.h.solver.airportVisitors);
  }

  /** T-3503: the trips with other places added to a zone's legs of every purpose (`everydayToo`) or
   * of work alone: under every purpose the airports' from across the zone line too, at their
   * terminals by the Airport purpose's legs. */
  private async withRegional(modes: Float32Array, city: CityId, version: number, other: CityId | undefined, t: Target, everydayToo: boolean): Promise<void> {
    await this.regionalInto(modes, city, version, other, t, everydayToo ? REG_ALL : REG_COMMUTES, everydayToo);
    if (!everydayToo || AIRPORT_KIND < 0) return;
    // (T-4265: while the workers solve the zone again, the last answer alone: their airport legs would come back empty
    // after a pass)
    if (this.lastLegs(city, version)) return this.addLastAir(modes, city, true);
    const key = `${city}:${shownDay.peek()}`;
    const [air, cells] = await Promise.all([this.purposeModes("airport", other, true), this.cityCells(other)]);
    if (!air || !cells) return;
    const w = concat([air.homeRail, air.homeWalk, air.homeDrive, air.workRail, air.workWalk, air.workDrive, air.homeNone, air.workNone]);
    await this.airportAcross(modes, w, cells, city, version, other, t, key, true);
  }

  /** T-3503: each zone's 600 m squares and its cells' shares of them (static for a pack's cells). */
  zsq = new Map<CityId, Promise<ZoneSq | null>>();
  private zoneSq(city: CityId, version: number, other: CityId | undefined, auxFirst = false): Promise<ZoneSq | null> {
    let p = this.zsq.get(city);
    if (!p) {
      const ask = async (w: number) => {
        const [r] = await this.ask((id) => ({ kind: "zoneSquares", id, version }), [w], [], other);
        return r?.kind === "zoneSquares" && r.xy && r.sq && r.share ? { xy: r.xy, sq: r.sq, share: r.share } : null;
      };
      // (`auxFirst`, T-4265: the aux worker, never busy, while the solving workers solve the zone again)
      // Read `placedHolders` instead of `solvingHolders` so bare/unsolved zones never get placed as phantom units.
      const bare = this.h.packs.isBare(city);
      const holder = bare ? undefined : this.h.placedHolders(city)[0];
      const aux = bare || auxFirst || (!this.h.auxShared && this.h.packs.auxOpen.has(city)) || holder === undefined;
      const first = aux ? this.h.auxAt : holder;
      const second = aux ? holder : this.h.auxAt;
      const q: Promise<ZoneSq | null> = (async () => (await ask(first)) ?? (second !== undefined && second !== first ? await ask(second) : null))();
      this.zsq.set(city, (p = q));
      q.then((v) => { if (!v && this.zsq.get(city) === q) this.zsq.delete(city); });
    }
    return p;
  }
  /** T-3503: the last whole answer per zone, kinds and day, so the bubbles keep their size while a
   * round's is out */
  lastReg = new Map<string, Float64Array>();
  /**
   * T-3503: the regional layer's trips with other places added to a zone's legs `modes` (eight
   * blocks), at the end of each that is in the zone: longer trips leaving, the residents' commutes
   * and outings at the homes; longer trips arriving, the workers' commutes and the outings coming
   * here at the destinations (airports' instead by `airportAcross`). Each 600 m square takes its 6 km
   * zone's share by people, attraction or jobs (`IntercityApi.zone_legs_day`, as a selection counts
   * them), and its cells their share of it. `kinds` as `regLegs`. Rail is rail, walking walking, no way
   * (T-3987) No route, the rest (car and plane) driving.
   */
  private async regionalInto(modes: Float32Array, city: CityId, version: number, other: CityId | undefined, t: Target | undefined, kinds: number, flipAir = false): Promise<void> {
    // T-4658: with `flipAir` the airport's own part is asked for apart, its visitors' share counted at the destination end
    const air = AIRPORT_KIND >= 0 ? 1 << (2 + AIRPORT_KIND) : 0;
    if (!flipAir || !(kinds & air)) return this.regionalPart(modes, city, version, other, t, kinds, false);
    if (kinds & ~air) await this.regionalPart(modes, city, version, other, t, kinds & ~air, false);
    await this.regionalPart(modes, city, version, other, t, air, true);
  }
  private async regionalPart(modes: Float32Array, city: CityId, version: number, other: CityId | undefined, t: Target | undefined, kinds: number, visitors: boolean): Promise<void> {
    const n = modes.length / 8;
    // T-4265, T-4501 (`lastLegs`): the last answer alone (none for a zone not asked about before), while the workers' answer
    // would wait behind their pass for figures they no longer hold, or of the network before the line that reached the zone
    const last = this.lastLegs(city, version);
    if (last && !this.lastReg.has(`${city}:${kinds}:${shownDay.peek()}`)) return;
    let z = await this.zoneSq(city, version, other, last);
    if (z && z.sq.length !== n) {
      // the zone was opened again with another set of cells (demandLod.ts)
      this.zsq.delete(city);
      z = await this.zoneSq(city, version, other, last);
    }
    if (!z || z.sq.length !== n) return;
    const m = z.xy.length / 2, xy = z.xy;
    const replies = last ? [] : await this.ask((id) => ({ kind: "regLegs", id, version, xy, kinds }), undefined, [], other, t);
    const key = `${city}:${kinds}:${shownDay.peek()}`;
    let sum: Float64Array | undefined = new Float64Array(8 * m), mask = 0;
    for (const r of byMask(replies)) {
      if (r.kind !== "regLegs" || !r.legs) { sum = undefined; break; }
      // an empty answer: no regional market in this worker (a game with no line yet), or none at
      // this moment: the last answer stands, and `lodReset` drops them when a game is loaded
      if (!r.legs.length) { sum = undefined; break; }
      mask |= r.mask;
      if (r.legs.length === sum.length) addInto(sum, r.legs);
    }
    if (sum && mask === ALL_PERIODS) {
      this.lastReg.delete(key);
      this.lastReg.set(key, sum);
      let bytes = 0;
      for (const v of this.lastReg.values()) bytes += v.byteLength;
      for (const k of this.lastReg.keys()) {
        if (bytes <= LAST_REG_BYTES || this.lastReg.size < 2) break;
        bytes -= this.lastReg.get(k)!.byteLength;
        this.lastReg.delete(k);
      }
    } else if ((sum = this.lastReg.get(key))) { this.lastReg.delete(key); this.lastReg.set(key, sum); }
    if (!sum || sum.length !== 8 * m) return;
    for (let c = 0; c < n; c++) {
      const i = z.sq[c];
      for (let end = 0; end < 2; end++) {
        const f = z.share[end * n + c];
        if (!(f > 0)) continue;
        const o = 8 * i + 4 * end, b = 3 * end;
        const legs = sum[o], rail = Math.max(0, sum[o + 1]), walk = Math.max(0, sum[o + 2]), none = Math.max(0, sum[o + 3]);
        if (!(legs > 0)) continue;
        // (T-3987: what has no way, no car between two landmasses, is the eighth block, not driving)
        const v = [f * rail, f * walk, f * Math.max(0, legs - rail - walk - none), f * none], moved = visitors && end === 0 ? this.h.solver.airportVisitors : 0;
        for (let m = 0; m < 4; m++) {
          const at = m < 3 ? b + m : 6 + end, to = m < 3 ? b + 3 + m : 7;
          modes[at * n + c] += (1 - moved) * v[m];
          if (moved) modes[to * n + c] += moved * v[m];
        }
      }
    }
  }

  /** T-2365: a zone's trips a day by length on the day shown (game/tripLengths.ts), from every
   * solving worker's periods, or for a zone open bare the aux worker's; cached per zone, solve,
   * round and day; null while not known. */
  tripLengths(zone?: CityId, ahead?: Target): Promise<TripLengths | null> {
    this.syncFocus();
    if (!ahead && this.h.memCtrl.reopening()) return new Promise<void>((r) => this.h.memCtrl.respawnWaits.push(r)).then(() => this.tripLengths(zone)); // (T-3492, as `viaRound`)
    const dv = demandView.peek();
    if (!dv && !ahead) return Promise.resolve(null);
    const city = zone ?? activeCity.peek(), day = shownDay.peek(), version = dv?.version ?? ahead!.version, round = dv?.round ?? -1;
    // T-2453: as the views' questions are (T-327): while a solve steps through its rounds, of the round
    // after the one shown, answered on reaching it; a zone shown from the focus pool, there
    const at = ahead ?? this.target(city, true) ?? shownTarget(version, round);
    // (a question that waits for a round kept apart from one of a round in hand: a cluster's last
    // round asked ahead comes back empty at the solve's final, and the graph then asks again;
    // T-2476: one that waits is keyed by its solve and round alone, since the view shown moves on
    // meanwhile wherever that solve's own rounds are the view: the focus pool's alone, its round 0 asked
    // as the solve was sent came a round late, 9-20 s)
    // (T-2453: a zone open bare whose figures shown are of no solve, while a solve with it runs: that solve's; T-4501: keyed
    // by it, as the bare copy can open while the first ask waits on a busy worker)
    const bare = this.h.packs.isBare(city) && !at.solve?.cities.includes(city), b = bare ? "b" : "";
    const keyAt = (r: number, wait: boolean) => (wait ? `${city}:${day}:${at.version}:${r}:w${b}` : `${city}:${version}:${round}:${day}:${at.version}:${r}:${b}`);
    const key = keyAt(at.round, at.wait);
    const had = this.lengthsP.get(key);
    // T-2453: as `viaRound`: the round shown's answer, when it was asked for in time (`lengthsAhead`),
    // with the next round's asked for at once
    const shown = at.wait && at.shown !== undefined && at.shown >= 0 ? this.lengthsP.get(keyAt(at.shown, true)) : undefined;
    if (had) return shown ?? had;
    const p = this.lengthsRun(city, day, version, at, bare);
    this.lengthsP.set(key, p);
    if (this.lengthsP.size > 12) this.lengthsP.delete(this.lengthsP.keys().next().value!);
    p.then((v) => { if (!v && this.lengthsP.get(key) === p) this.lengthsP.delete(key); });
    return shown ?? p;
  }
  private lengthsP = new Map<string, Promise<TripLengths | null>>();

  /** One trip-lengths question at `at`, its answers added up (`version`: the view it is given for). */
  private lengthsRun(city: CityId, day: DemandDay, version: number, at: Target, bare: boolean): Promise<TripLengths | null> {
    return (async (): Promise<TripLengths | null> => {
      const replies = bare
        ? await this.ask((id) => ({ kind: "tripLengths", id, version: 0, bare: true }), [this.h.auxAt], [], city)
        : byMask(await this.ask((id) => ({ kind: "tripLengths", id, version: at.version }), undefined, [], city, at));
      let mask = 0, sum: Float64Array | null = null, edges: Float32Array | null = null, work: Float64Array | null = null, kinds: Float64Array | null = null;
      for (const r of replies) {
        if (r?.kind !== "tripLengths" || !r.commute) return null;
        mask |= r.mask;
        edges = r.edges;
        sum ??= new Float64Array(r.commute.length);
        for (const v of [r.commute, r.everyday]) if (v?.length === sum.length) addInto(sum, v);
        // T-2790: the commutes' trips are the commute answer's first block
        work ??= new Float64Array(edges.length + 1);
        addInto(work, r.commute);
        if (r.kinds) {
          kinds ??= new Float64Array(r.kinds.length);
          if (r.kinds.length === kinds.length) addInto(kinds, r.kinds);
        }
      }
      if (mask !== ALL_PERIODS || !sum || !edges || !work || shownDay.peek() !== day) return null;
      return tripLengthsOf(version, day, edges, sum, work, kinds ?? new Float64Array(0));
    })();
  }

  /** T-2453: the city view's zone has its trip lengths asked for each round as the round starts, so
   * its graph finds the round shown answered when it opens on it (a worker past a round answers
   * nothing of it) */
  /** T-1533: while a solve's estimates step through the rounds every worker is soon past the round
   * shown, and a question about it comes back empty (a weekend's sums are never pushed): it is asked
   * of the next round instead, which each worker answers on reaching it (T-327). */
  private liveAt(at: Target): Target {
    const t = this.target();
    return t?.wait && t.version === at.version && t.round > at.round ? { ...t, late: at.late } : at;
  }

  /** Zone `id`'s trips with other places come from the last answer (`lastReg`, `lastAir`; none for a zone not asked
   * about before): `gone`, or (T-4501) a zone open in every worker answered from its bare copy, which the next solve
   * covers: the workers' answer is of the network before the line that reached it, and waits behind their pass */
  private lastLegs(id: CityId, version: number): boolean {
    return this.h.pub.gone(id, version) || (this.h.packs.isBare(id) && this.h.packs.fetching.has(id));
  }


  cellModes(everydayToo = true, zone?: CityId): Promise<CellModes | null> {
    this.syncFocus();
    // `zone`: a nearby zone's legs (T-276), not cached here
    const other = zone !== undefined && zone !== activeCity.peek() ? zone : undefined;
    const version = demandView.peek()?.version;
    if (version === undefined) return Promise.resolve(null);
    // cached per solve and crowding round (T-084: the dot map asks again for the refined result)
    const day = shownDay.peek();
    // T-2045: a zone shown from the focus pool is asked about there, at the round shown
    const f = this.h.asides.focusSource(other ?? activeCity.peek());
    const round = f ? f.round : demandView.peek()?.round ?? 0;
    // T-392: a zone shown from a cluster solved ahead of its solve's final is asked about there
    const src = f ? f.s.version : this.h.pub.cityVersion.get(other ?? activeCity.peek());
    const shown = f ? shownTarget(f.s.version, f.round, version) : src !== undefined ? shownTarget(src, ROUNDS, version) : shownTarget(version, round);
    // (T-4501: and by whether the zone's bare copy answers, which can open while the first ask waits on a busy worker)
    const bare = this.h.packs.isBare(other ?? activeCity.peek());
    if (everydayToo && other === undefined && this.modesP?.version === version && this.modesP.round === round && this.modesP.day === day && this.modesP.src === src && this.modesP.bare === bare) return this.modesP.p;
    // T-328: the cached result's bubbles, when it kept this zone's for this day
    const kept = this.h.cache.cachedModes;
    if (version === CACHE_VERSION && everydayToo && other === undefined && day === (kept?.day ?? 0) && kept?.city === activeCity.peek()) {
      return Promise.resolve(cellModesOf(version, day, kept.data, true));
    }
    const p = this.tracked(async (late): Promise<CellModes | null> => {
      const at: Target = { ...shown, late };
      const city = other ?? activeCity.peek();
      const tg = other === undefined ? this.liveAt(at) : at;
      if (bare) return this.bareModes(city, everydayToo, version, round, day, other, at.version, tg);
      let mask = 0;
      let sums: Float32Array | null = null;
      let extra: Float32Array | null = null;
      // every worker sent its sums with the round (no question to a worker busy with the next
      // round); asked for only when one is missing. Another day than a weekday's only for the
      // zones on screen when the round was solved (T-1904)
      // (T-2532: an edit's local result's, until its whole solve's are all in)
      // (T-3373 B: under the split, the zone's solving holders alone send theirs)
      // (T-4265: whole when they hold every period once: a final's kept since may be of a pool of another size)
      const full = (k: string) => { const l = (f ? this.h.asides.fpushed : this.h.pub.pushed).get(k); return l && everyPeriodOnce(l) ? l : undefined; };
      const sent = full(`${at.version}:${at.round}:${city}:${day}`) ?? full(`${at.version}:${at.round}:${city}:${day}:local`);
      const parts: { mask: number; sums: Float32Array | null; everyday: Float32Array | null }[] = sent ? sent : (await this.ask((id) => ({ kind: "subSums", id, version: at.version }), undefined, [], other, other === undefined ? this.liveAt(at) : at)).map((r) => (r.kind === "subSums" ? r : { mask: 0, sums: null, everyday: null }));
      // (T-3493: a zone's final asked for is kept for the next whole solve, whose figures it shows until its own final: the
      // workers send only the zones on screen's sums, not every zone's, so a zone first shown after the final has none; during a
      // whole solve that question comes back empty, and `firstModes` draws the zone meanwhile)
      if (!sent && !f && at.round >= ROUNDS && parts.every((r) => r.sums) && everyPeriodOnce(parts)) this.h.pub.pushed.set(`${at.version}:${at.round}:${city}:${day}`, [mergeSums(parts as SumsParts[])]);
      // in worker (period) order, not arrival order, so the same result gives the same bubbles to
      // the bit (T-328: the cached bubbles are compared with the fresh ones)
      for (const r of [...parts].sort((a, b) => a.mask - b.mask)) {
        if (!r.sums) return null;
        mask |= r.mask;
        if (!sums) sums = r.sums.slice();
        else addInto(sums, r.sums);
        if (r.everyday) {
          if (!extra) extra = r.everyday.slice();
          else addInto(extra, r.everyday);
        }
      }
      if (!sums || mask !== ALL_PERIODS) return null;
      if (!f && !this.h.auxShared && !this.h.packs.auxOpen.has(city)) {
        if (!(await this.h.packs.whenAuxOpen(city))) return null;
        if (!stillShown(other, city, version, day)) return null;
      }
      const [r] = await this.ask((id) => ({ kind: "cellModes", id, version: at.version, sums: sums! }), [this.h.auxAt], [sums.buffer], other, at);
      if (r?.kind !== "cellModes" || !r.modes) return null;
      // (T-1533: a later round of the same solve published meanwhile still takes these: its bubbles ask
      // again, and an older round's beat none while a slow answer chases the rounds)
      if (!stillShown(other, city, version, day)) return null;
      // Bubbles now count trip legs at each home/activity pair, both directions.
      // Old commuter queries count one person; convert before adding everyday travel.
      // (work alone for the purpose filter, T-158: `everydayToo` false)
      for (let k = 0; k < r.modes.length; k++) r.modes[k] = 2 * r.modes[k] + (everydayToo ? extra?.[k] ?? 0 : 0);
      await this.withRegional(r.modes, city, at.version, other, tg, everydayToo);
      if (!stillShown(other, city, version, day)) return null;
      return cellModesOf(version, day, r.modes);
    });
    if (!everydayToo || other !== undefined) return p; // cached by purposeModes, or a nearby zone's
    this.modesP = { version, round, day, src, bare, p };
    p.then((v) => {
      if ((!v || v.first) && this.modesP?.p === p) this.modesP = null; // not cached when it failed, or is a first drawing
    });
    return p;
  }

  /** T-325: `cellModes` of a zone open bare, from the aux worker's no-rail pass: the commuters by
   * mode (no rail) and each solving worker's periods' everyday legs, added up as `cellModes` adds
   * the workers' answers for a solved city. */
  private async bareModes(city: CityId, everydayToo: boolean, version: number, round: number, day: DemandDay, other: CityId | undefined, solve: number, t: Target): Promise<CellModes | null> {
    const m = await this.bareLegs(city, bareKinds(everydayToo ? "all" : "work"));
    if (!m || !stillShown(other, city, version, day) || demandView.peek()?.round !== round) return null;
    await this.withRegional(m, city, solve, other, t, everydayToo);
    if (!stillShown(other, city, version, day)) return null;
    return { ...cellModesOf(version, day, m), ...this.shareless(city) };
  }

  /** A zone's trip legs with no train in them (eight blocks a cell, `cellModesOf`), from its bare copy in the aux worker,
   * the only worker asked. `n`: its cells, for kinds the zone may have none of. */
  private async bareLegs(city: CityId, kinds: number[], n?: number, terminals = false): Promise<Float32Array | null> {
    let commute: Float32Array | null = null;
    let extra: Float32Array | null = n === undefined ? null : new Float32Array(8 * n);
    for (const kind of kinds) {
      // (version 0: no solve's, so never the focus pool's)
      const [r] = await this.ask((id) => ({ kind: "bare", id, version: 0, purpose: kind, ...(terminals && kind === AIRPORT_KIND ? { terminals: true } : {}) }), [this.h.auxAt], [], city);
      if (r?.kind !== "bare" || !r.commute || (kind < 0 && !r.commute.length)) return null;
      if (kind < 0) commute = r.commute;
      for (const p of bareParts(r)) {
        if (!extra) extra = p.slice();
        else if (p.length === extra.length) addInto(extra, p);
      }
    }
    if (!commute) return extra;
    // (the commute answer counts people, each two legs, as in `cellModes`)
    for (let k = 0; k < commute.length; k++) commute[k] = 2 * commute[k] + (extra?.[k] ?? 0);
    return commute;
  }
  /** How a bare answer is marked: where the newest network reaches the zone, or its reach is not known yet, the 0 train
   * trips in it are not the zone's */
  private shareless(city: CityId): Partial<CellModes> {
    const reach = this.h.packs.knownReach();
    return !reach || reach.has(city) ? { first: true, noShare: true } : {};
  }
  /**
   * T-7552: the first drawing of a zone's bubbles (game/cityBubbles.ts): its trips with no train in them, without those
   * with other places. It never waits for a solving worker, whatever they do: only the aux worker is asked. Null: ask
   * again later.
   */
  async firstModes(purpose: PurposeFilter, city: CityId): Promise<CellModes | null> {
    if (!(await this.h.packs.bubbleCopy(city))) return null;
    const cells = await this.cityCells(city);
    if (!cells) return null;
    const day = shownDay.peek();
    const m = await this.bareLegs(city, bareKinds(purpose), cells.n);
    const version = demandView.peek()?.version;
    if (!m || version === undefined || shownDay.peek() !== day) return null;
    return { ...cellModesOf(version, day, m), first: true, ...this.shareless(city) };
  }

  /** A station's riders, or a station complex's (`members`, T-146): every member is asked, and
   * members the demand model merged into one station (they answer identically) count once. */
  stationRiders(stationId: string, top = 20, members: string[] = [stationId]): Promise<StationRiders | null> {
    return this.viaRound(`station|${members.join(",")}|${top}`, (t) => this.stationRidersAt(t, stationId, top, members));
  }
  private async stationRidersAt(t: Target, stationId: string, top: number, members: string[]): Promise<StationRiders | null> {
    const solve = t.solve, version = t.view;
    if (!solve) return null;
    const indices = stationIndices(solve, members);
    if (indices.length === 0) return null;
    const answers = await Promise.all(indices.map((station) => this.ask((id) => ({ kind: "station", id, version: t.version, station }), undefined, [], undefined, t)));
    const kept: Float32Array[] = [], seen = new Set<string>();
    for (const parts of answers) {
      let mask = 0;
      const packed: Float32Array[] = [];
      for (const r of byMask(parts)) {
        if (r.kind !== "station" || !r.packed) break;
        mask |= r.mask;
        packed.push(r.packed);
      }
      if (packed.length !== parts.length) continue; // no answer for this station (none for any: null)
      if (mask !== ALL_PERIODS) return null;
      const sig = packed.map(signature).join("|");
      if (seen.has(sig)) continue;
      seen.add(sig);
      kept.push(...packed);
    }
    const home = new Map<number, number>(), work = new Map<number, number>();
    let toZone: Float32Array | null = null, fromZone: Float32Array | null = null;
    let walked = 0, rode = 0;
    for (const p of kept) {
      const nh = p[0], nw = p[1];
      walked += p[2];
      rode += p[3];
      let o = 4;
      const add = (m: Map<number, number>, n: number) => {
        for (let k = 0; k < n; k++) m.set(p[o + k], (m.get(p[o + k]) ?? 0) + p[o + n + k]);
        o += 2 * n;
      };
      add(home, nh);
      add(work, nw);
      const nz = (p.length - o) / 2;
      const tz = p.subarray(o, o + nz), fz = p.subarray(o + nz, o + 2 * nz);
      if (!toZone || !fromZone) (toZone = tz.slice()), (fromZone = fz.slice());
      else for (let z = 0; z < nz; z++) (toZone[z] += tz[z]), (fromZone[z] += fz[z]);
    }
    if (!toZone || !fromZone || !this.still(t)) return null;
    const cells = (m: Map<number, number>): CellRiders => {
      const t = topOf([...m.keys()], [...m.values()]);
      return { cells: t.keys, riders: t.vals, total: t.vals.reduce((a, b) => a + b, 0) };
    };
    const zones = (v: Float32Array): ZoneRiders => {
      const t = topOf(Uint32Array.from(v, (_, i) => i), v, top);
      return { zones: t.keys, riders: t.vals };
    };
    return { version, stationId, scope: members.join(","), home: cells(home), work: cells(work), walked, rode, homeRidersWorkIn: zones(toZone), workRidersLiveIn: zones(fromZone) };
  }

  /** A station complex's transfers a day (T-176; game/demand.ts `ComplexTransfers`): the route
   * nodes at its members are sent, every worker answers for its periods, and the pairs are added
   * up by station and line at each end (both runs of a line together). */
  transfers(members: string[]): Promise<ComplexTransfers | null> {
    return this.viaRound(`transfers|${members.join(",")}`, (t) => this.transfersAt(t, members));
  }
  private async transfersAt(t: Target, members: string[]): Promise<ComplexTransfers | null> {
    const solve = t.solve, version = t.view, round = t.round;
    if (!solve) return null;
    const inside = new Set(members);
    const nodes: number[] = [];
    const at = routeNodes(solve.layout);
    at.forEach(({ station }, r) => { if (inside.has(station)) nodes.push(r); });
    if (nodes.length === 0) return null;
    const parts = await this.transferParts(t, nodes);
    if (!parts) return null;
    const sum = new Map<string, TransferPair>();
    for (const v of parts) {
      for (let k = 0; k + 2 < v.length; k += 3) {
        const a = at[v[k]], b = at[v[k + 1]];
        if (!a || !b) continue;
        const key = `${a.station}|${a.line}|${b.station}|${b.line}`;
        const p = sum.get(key);
        if (p) p.riders += v[k + 2];
        else sum.set(key, { fromStation: a.station, fromLine: a.line, toStation: b.station, toLine: b.line, riders: v[k + 2] });
      }
    }
    if (!this.still(t)) return null;
    return { version, round, scope: members.join(","), pairs: [...sum.values()].sort((x, y) => y.riders - x.riders) };
  }

  /** Every solving worker's transfers with either end at one of `nodes` (`transfers`' answer), in
   * worker (period) order; null unless every period answered. */
  private async transferParts(t: Target, nodes: number[]): Promise<(Float32Array | Float64Array)[] | null> {
    const ids = Uint32Array.from(nodes), parts: (Float32Array | Float64Array)[] = [];
    let mask = 0;
    // T-1816: a zone the network's solve does not cover (panned away) answers nothing, and any zone it covers
    // answers for every line, so a covered one is asked then
    const c = t.solve?.cities, zone = c?.length && !c.includes(activeCity.peek()) ? c[0] : undefined;
    for (const r of byMask(await this.ask((id) => ({ kind: "transfers", id, version: t.version, nodes: ids }), undefined, [], zone, t))) {
      if (r.kind !== "transfers" || !r.pairs) return null;
      // covered() already checked each population. Their intersection can be empty on every worker.
      const masks = (r as Answer).popMasks;
      if (masks) for (const periods of Object.values(masks)) mask |= periods;
      else mask |= r.mask;
      parts.push(r.pairs);
    }
    return mask === ALL_PERIODS ? parts : null;
  }

  /** Every change between platforms a day (T-554), for the timing of platform crowds:
   * `TrackApi.set_transfers`'s packing, per pair the line, run, stop (in travel order) and station a
   * rider leaves, the same where they board, and riders. */
  platformTransfers(): Promise<Float32Array | null> {
    return this.viaRound("platformTransfers", (t) => this.platformTransfersAt(t));
  }
  private async platformTransfersAt(t: Target): Promise<Float32Array | null> {
    const solve = t.solve;
    if (!solve) return null;
    const at = routeNodes(solve.layout);
    const nodes: number[] = [];
    at.forEach((a, r) => {
      if (Number.isFinite(Number(a.line)) && Number.isFinite(Number(a.station))) nodes.push(r);
      else delete at[r];
    });
    if (!nodes.length) return null;
    const parts = await this.transferParts(t, nodes);
    if (!parts) return null;
    const sum = new Map<number, number>();
    for (const v of parts) {
      for (let k = 0; k + 2 < v.length; k += 3) {
        if (!at[v[k]] || !at[v[k + 1]]) continue;
        const key = v[k] * at.length + v[k + 1];
        sum.set(key, (sum.get(key) ?? 0) + v[k + 2]);
      }
    }
    if (!this.still(t)) return null;
    const out = new Float32Array(sum.size * 9);
    let i = 0;
    const write = ({ line, run, stop, station }: RouteNodes[number]) => {
      out[i++] = Number(line);
      out[i++] = run;
      out[i++] = stop;
      out[i++] = Number(station);
    };
    // (T-3373 B: with exact sums in the pair order, whichever worker added which pair first)
    for (const [key, riders] of SUM_FLAGS.exactSum ? [...sum].sort((x, y) => x[0] - y[0]) : sum) {
      write(at[Math.floor(key / at.length)]);
      write(at[key % at.length]);
      out[i++] = riders;
    }
    return out;
  }

  /** The trip explorer (T-195; game/trip.ts): one trip from `from` to `to` (world metres) as a
   * commute, or as everyday purpose `purpose` (T-586, an index into `EVERYDAY_KEYS`), every period
   * from the worker holding it. Null while there is no solve, or the workers have moved on to a
   * newer network or round. */
  trip(from: [number, number], to: [number, number], purpose = -1): Promise<Trip | null> {
    // T-979: a zone still opening is waited for (a bare one would otherwise be asked of workers
    // that never hold it); a zone open bare has no rounds, and only the aux worker holds it
    const city = activeCity.peek();
    if (!this.h.packs.isOpen(city)) return this.h.packs.whenOpen(city).then((ok) => (ok && activeCity.peek() === city ? this.trip(from, to, purpose) : null));
    if (this.h.packs.isBare(city)) {
      const dv = demandView.peek();
      return dv ? this.tripAt(shownTarget(dv.version, dv.round), from, to, purpose, true) : Promise.resolve(null);
    }
    return this.viaRound(`trip|${from}|${to}|${purpose}`, (t) => this.tripAt(t, from, to, purpose));
  }
  private async tripAt(t: Target, from: [number, number], to: [number, number], purpose: number, bare = false): Promise<Trip | null> {
    const solve = t.solve, version = t.view, round = t.round;
    if (!solve && !bare) return null;
    const at = routeNodes(solve?.layout ?? []);
    const periods: Trip["periods"] = PERIODS.map(() => null);
    let mask = 0, outside = false;
    for (const r of await this.ask((id) => ({ kind: "trip", id, version: t.version, from, to, ...(purpose >= 0 ? { purpose } : {}) }), bare ? [this.h.auxAt] : undefined, [], undefined, t)) {
      if (r.kind !== "trip" || !r.answers) return null;
      mask |= r.mask;
      r.periods.forEach((q, i) => {
        const v = r.answers![i];
        if (v[0] === -1) outside = true;
        periods[q] = readTripPeriod(v, at);
      });
    }
    if (mask !== ALL_PERIODS || !this.still(t)) return null;
    return { version, round, key: tripKey(from, to), purpose, periods, outside };
  }

  /** T-866: the trip explorer between zones (game/trip.ts `MarketTrip`): the longer trips of a
   * bubble selection's cells with place `far`, or its 6 km zone `farGid` (-1 the whole place). */
  marketTrip(end: "home" | "work", cells: Uint32Array, far: number, farGid: number, near?: { place: number; gid: number }): Promise<(MarketPeriod | null)[] | null> {
    if (cells.length === 0 && !near) return Promise.resolve(null);
    const key = near ? `${near.place}:${near.gid}` : cells.join(",");
    return this.viaRound(`icTrip|${end}|${key}|${far}|${farGid}`, (t) => this.marketTripAt(t, end, cells, far, farGid, near));
  }
  private async marketTripAt(t: Target, end: "home" | "work", cells: Uint32Array, far: number, farGid: number, near?: { place: number; gid: number }): Promise<(MarketPeriod | null)[] | null> {
    const solve = t.solve;
    if (!solve) return null;
    const e = end === "home" ? 0 : 1;
    const sq = near ? undefined : await this.selSquares(t, e, cells);
    if (sq === null) return null;
    const at = routeNodes(solve.layout);
    const periods: (MarketPeriod | null)[] = PERIODS.map(() => null);
    let mask = 0;
    for (const r of await this.ask((id) => ({ kind: "icTrip", id, version: t.version, end: e, cells, far, farGid, ...(sq ? { sq } : {}), ...(near ? { near } : {}) }), undefined, [], undefined, t)) {
      if (r.kind !== "icTrip" || !r.answers) return null;
      mask |= r.mask;
      // T-3632: a worker's unanswered period never replaces another's answer
      r.periods.forEach((q, i) => (periods[q] = readMarketPeriod(r.answers![i], at) ?? periods[q]));
    }
    if (mask !== ALL_PERIODS || !this.still(t)) return null;
    return periods;
  }

  /** T-4610: a zone place's everyday outings across its lines by partner place (game/demand.ts `askEverydayPartners`):
   * the weekday's legs, rail legs and walking legs over every period, four numbers a partner (place first); null when not answered. */
  everydayPartners(place: number): Promise<Float64Array | null> {
    return this.viaRound(`icEveryday|${place}`, (t) => this.everydayPartnersAt(t, place));
  }
  private async everydayPartnersAt(t: Target, place: number): Promise<Float64Array | null> {
    if (!t.solve) return null;
    const by = new Map<number, [number, number, number]>();
    let mask = 0;
    for (const r of await this.ask((id) => ({ kind: "icEveryday", id, version: t.version, place }), undefined, [], undefined, t)) {
      if (r.kind !== "icEveryday" || !r.legs) return null;
      mask |= r.mask;
      for (let i = 0; i + 3 < r.legs.length; i += 4) {
        const e = by.get(r.legs[i]) ?? by.set(r.legs[i], [0, 0, 0]).get(r.legs[i])!;
        e[0] += r.legs[i + 1]; e[1] += r.legs[i + 2]; e[2] += r.legs[i + 3];
      }
    }
    if (mask !== ALL_PERIODS || !this.still(t)) return null;
    return Float64Array.from([...by].flatMap(([p, v]) => [p, ...v]));
  }

  /** T-4753: the open 6 km zone of market place `place` nearest a point (pack metres) within `max` m (game/demand.ts
   * `askZoneNear`): its global id; -1 none within reach; null when not answered. */
  zoneNear(place: number, x: number, y: number, max: number): Promise<number | null> {
    ({ x, y } = worldToMarket(x, y)); // the zones' positions are in the market frame
    return this.viaRound(`icZone|${place}|${Math.round(x)}|${Math.round(y)}|${max}`, (t) => this.zoneNearAt(t, place, x, y, max));
  }
  private async zoneNearAt(t: Target, place: number, x: number, y: number, max: number): Promise<number | null> {
    if (!t.solve) return null;
    let mask = 0, best: Float64Array | null = null;
    for (const r of await this.ask((id) => ({ kind: "icZone", id, version: t.version, place, x, y, max }), undefined, [], undefined, t)) {
      if (r.kind !== "icZone" || !r.zone) return null;
      mask |= r.mask;
      if (r.zone.length && (!best || r.zone[1] < best[1])) best = r.zone;
    }
    if (mask !== ALL_PERIODS || !this.still(t)) return null;
    return best ? best[0] : -1;
  }

  /** Where the commuters of a set of cells go (T-098; game/demand.ts `Flows`): every worker's rail
   * part of its periods, added up, then one worker spreads all modes over the far end. */
  flows(end: "home" | "work", cells: Uint32Array): Promise<Flows | null> {
    if (cells.length === 0) return Promise.resolve(null);
    // a zone open bare has no rounds (T-325)
    if (this.h.packs.isBare(activeCity.peek())) {
      const dv = demandView.peek();
      return dv ? this.flowsAt(shownTarget(dv.version, dv.round), end, cells) : Promise.resolve(null);
    }
    let sent!: () => void;
    const posted = new Promise<void>((r) => (sent = r));
    const p = this.viaRound(`flows|${end}|${cells.join(",")}`, (t) => this.flowsAt(t, end, cells, sent));
    this.flowsPending = p;
    this.flowsPosted = posted;
    const done = () => {
      sent();
      if (this.flowsPending === p) this.flowsPending = this.flowsPosted = null;
    };
    p.then(done, done);
    return p;
  }
  private async flowsAt(t: Target, end: "home" | "work", cells: Uint32Array, sent?: () => void): Promise<Flows | null> {
    const city = activeCity.peek(), round = demandView.peek()?.round;
    const version = t.view;
    const e = end === "home" ? 0 : 1;
    // the commutes' far end, packed as `flows` answers, and each worker's `purposes` answer
    let p: Float32Array;
    let purposeParts: PurposePart[];
    if (this.h.packs.isBare(city)) {
      // T-336: a zone open bare: the aux worker's no-rail pass, one part per solving worker's periods
      const [r] = await this.ask((id) => ({ kind: "bareFlows", id, version, end: e, cells }), [this.h.auxAt]);
      if (r?.kind !== "bareFlows" || !r.packed) return null;
      p = r.packed;
      purposeParts = r.masks.map((mask, i) => ({ mask, work: r.work[i], everyday: r.everyday[i] ?? null, keys: r.keys }));
    } else {
      const [parts, purposeReplies] = await Promise.all([
        this.ask((id) => ({ kind: "flowRail", id, version: t.version, end: e, cells }), undefined, [], undefined, t),
        this.ask((id) => ({ kind: "purposes", id, version: t.version, end: e, cells }), undefined, [], undefined, t),
      ]);
      let mask = 0;
      let sums: Float32Array | null = null;
      // in worker (period) order, as everywhere the workers' answers are added up (T-336)
      for (const r of byMask(parts)) {
        if (r.kind !== "flowRail" || !r.sums) return null;
        mask |= r.mask;
        if (!sums) sums = r.sums;
        else addInto(sums, r.sums);
      }
      if (!sums || mask !== ALL_PERIODS) return null;
      const asked = this.ask((id) => ({ kind: "flows", id, version: t.version, end: e, cells, sums: sums! }), [0], [sums.buffer], undefined, t);
      sent?.();
      const [r] = await asked;
      if (r?.kind !== "flows" || !r.packed) return null;
      p = r.packed;
      purposeParts = [];
      // (none: a pool change, or T-3373 B, not every population answered)
      if (!purposeReplies.length) return null;
      for (const reply of purposeReplies) {
        if (reply.kind !== "purposes") return null;
        purposeParts.push(reply);
      }
    }
    // T-1210: added up in the sums worker, and dealt there for the display under each filter
    // (farChunks.ts) with the zone's cells, sent once
    const cc = this.cellsP ? await this.cityCells() : null;
    const key = cc ? `${city}:${cc.xy.length}` : "";
    const sendXY = !!cc && !this.sumsCells.has(key);
    const a = await this.inSums<FlowsAnswer>({ kind: "flows", packed: p, parts: purposeParts, cells: cc ? { key, ...(sendXY ? { xy: cc.xy } : {}) } : null }, [], () => null);
    if (sendXY && a) {
      this.sumsCells.add(key);
      if (this.sumsCells.size > 4) this.sumsCells.delete(this.sumsCells.values().next().value!);
    }
    const body = a ? a.body : flowsBody(p, purposeParts);
    if (!body) return null;
    const result: Flows = { version, end, ...body };
    for (const [filter, d] of a?.dealt ?? []) primeDealt(result, filter, d);
    if (activeCity.peek() !== city || !this.still(t) || (!t.wait && demandView.peek()?.round !== round)) return null;
    return result;
  }

  /** Every worker's answer to a longer-trip query (each holds some of the periods), in worker
   * (period) order, not arrival order, so the sums are the same every time (T-146 compares them);
   * null unless all five periods answered at the version asked about. */
  private async partsIntercity(kind: "icSel" | "icStation", t: Target, make: (id: number) => Query): Promise<Float64Array[] | null> {
    const replies = await this.ask(make, undefined, [], undefined, t);
    let mask = 0;
    const parts: Float64Array[] = [];
    for (const r of byMask(replies)) {
      if (r.kind !== kind || !r.packed) return null;
      mask |= r.mask;
      parts.push(r.packed);
    }
    if (!this.still(t) || mask !== ALL_PERIODS || !parts.length) return null;
    return parts;
  }

  /** T-1208, T-1210: `msg` worked out in the sums worker (demandSums.worker.ts), the arrays in
   * `transfer` handed over; `inline` does the same here once that worker has failed to start or
   * crashed, and where it fails on a message that handed nothing over. */
  inSums<T>(msg: SumsAsk, transfer: Transferable[], inline: () => T | null): Promise<T | null> {
    if (!this.sumsWorker && !this.sumsBroken) {
      try {
        const w = new Worker(new URL("./demandSums.worker.ts", import.meta.url), { type: "module" });
        w.onmessage = (e: MessageEvent<FromSums>) => {
          const done = this.sumsWaiting.get(e.data.id);
          this.sumsWaiting.delete(e.data.id);
          if (e.data.error) console.error("demand sums:", e.data.error);
          done?.(e.data.result);
        };
        w.onerror = (e) => {
          console.error("demand sums worker:", e.message);
          this.sumsBroken = true;
          this.sumsWorker = null;
          w.terminate();
          for (const done of this.sumsWaiting.values()) done(null);
          this.sumsWaiting.clear();
        };
        this.sumsWorker = w;
      } catch (err) {
        console.error("demand sums worker:", err);
        this.sumsBroken = true;
      }
    }
    if (!this.sumsWorker) return Promise.resolve(inline());
    const id = this.sumsNext++;
    return new Promise<T | null>((done) => {
      this.sumsWaiting.set(id, done as (v: unknown) => void);
      this.sumsWorker!.postMessage({ ...msg, id } as ToSums, transfer);
    }).then((r) => r ?? (transfer.length ? null : inline()));
  }

  /** The tables a longer-trip answer is read with (`SumsCtx`). */
  private async sumsCtx(own = -1): Promise<SumsCtx> {
    const modes = await ownModes(this.modesBook, own);
    return { places: INTERCITY_PLACES.length, own, modes, centres: centresOfPlaces() };
  }

  /** T-2136: the table rows of the market whose book has `key` touching `place` (game/demand.ts
   * `rowsOf`), from the first solving worker to answer with them; null when none holds that market
   * (a cached result shown before the market is open, or a newer one opened). */
  corridorRows(key: string, place: number): Promise<CorridorRows | null> {
    const n = this.h.computeN;
    if (!n || this.h.status !== "ready") return Promise.resolve(null);
    const id = this.rowsNext++;
    // (T-3373 B: under the split, the market's holder alone holds it)
    const m = this.h.holding?.placed(MARKET_UNIT);
    const to = m !== undefined && m < n ? [m] : Array.from({ length: n }, (_, i) => i);
    return new Promise((done) => {
      const t = window.setTimeout(() => this.rowsAnswered(id, null, true), ROWS_WAIT_MS);
      this.rowsAsked.set(id, { left: to.length, done: (r) => { clearTimeout(t); done(r); } });
      for (const i of to) this.h.workers[i].postMessage({ kind: "rows", id, key, place } satisfies ToDemand);
    });
  }
  /** The pool changed (a worker replaced, grown or shrunk) and what was posted to its workers may be lost: the rows
   * asked end empty at once, not after ROWS_WAIT_MS; the page asks again when a worker's book comes (`rowsCanCome`). */
  endRows() {
    for (const [id, w] of [...this.rowsAsked]) { this.rowsAsked.delete(id); w.done(null); }
  }
  rowsAnswered(id: number, rows: CorridorRows | null, timedOut = false) {
    const w = this.rowsAsked.get(id);
    if (!w) return;
    if (rows || timedOut || --w.left === 0) {
      this.rowsAsked.delete(id);
      w.done(rows);
    }
  }

  /** T-336: a selection of the zone in view, open bare, as the regional market's squares, from the
   * aux worker (the solving workers hold the market but not the zone); null when it has none. */
  private async bareSquares(version: number, end: number, cells: Uint32Array): Promise<SelSquares | null> {
    const [r] = await this.ask((id) => ({ kind: "bareSquares", id, version, end, cells }), [this.h.auxAt]);
    return r?.kind === "bareSquares" && r.xy && r.share ? { xy: r.xy, share: r.share, ...(r.air ? { air: r.air } : {}) } : null;
  }
  /** A selection of the zone in view as the regional market's squares, for a market question at `t`: a zone open
   * bare's from the aux worker; T-3373 B: under the split, from the zone's solving holder at `t`'s round (the
   * market's holder may not hold the zone); undefined: the worker asked holds the zone, null: none */
  private async selSquares(t: Target, end: number, cells: Uint32Array): Promise<SelSquares | null | undefined> {
    if (this.h.packs.isBare(activeCity.peek())) return this.bareSquares(t.view, end, cells);
    if (!this.h.holding || this.h.asides.fversions.has(t.version)) return undefined;
    const [r] = await this.ask((id) => ({ kind: "bareSquares", id, version: t.version, end, cells }), undefined, [], undefined, t);
    return r?.kind === "bareSquares" && r.xy && r.share ? { xy: r.xy, share: r.share, ...(r.air ? { air: r.air } : {}) } : null;
  }

  /** The longer trips of a bubble selection (game/demand.ts `IntercitySelection`, T-118). */
  /** `still`: whether the selection is still wanted; asked once the far end is on its way, so a
   * superseded one posts nothing (T-2746) */
  intercitySelection(end: "home" | "work", cells: Uint32Array, still?: () => boolean): Promise<IntercitySelection | null> {
    if (cells.length === 0) return Promise.resolve(null);
    return this.viaRound(`icSel|${end}|${cells.join(",")}`, (t) => this.intercitySelectionAt(t, end, cells, still));
  }
  private async intercitySelectionAt(t: Target, end: "home" | "work", cells: Uint32Array, still?: () => boolean): Promise<IntercitySelection | null> {
    const version = t.view;
    const e = end === "home" ? 0 : 1;
    const sq = await this.selSquares(t, e, cells);
    if (sq === null) return null;
    // T-2746: after the far end's `flows` is posted, never before it in worker 0's queue; while a solve
    // runs that can wait for a round, hence the shorter cap then
    const first = this.flowsPosted ?? this.flowsPending;
    if (first) await Promise.race([first, new Promise((r) => setTimeout(r, demandUpdating.peek() ? FLOWS_FIRST_MS : FLOWS_IDLE_MS))]);
    if (still && !still()) return null;
    const parts = await this.partsIntercity("icSel", t, (id) => ({ kind: "icSel", id, version: t.version, end: e, cells, ...(sq ? { sq } : {}) }));
    if (!parts) return null;
    const own = CITIES.find((c) => c.id === activeCity.peek())?.place ?? -1;
    const ctx = await this.sumsCtx(own);
    const r = await this.inSums<Omit<IntercitySelection, "version">>({ kind: "icSel", parts, ctx }, parts.map((p) => p.buffer), () => selectionFlows(sumParts("icSel", parts, ctx.places), ctx));
    return r && { version, ...r };
  }

  /** A station's longer-trip rail riders (game/demand.ts `IntercityStation`, T-118), or a station
   * complex's (`members`, T-146), each demand station once as in `stationRiders`. */
  intercityStation(stationId: string, members: string[] = [stationId]): Promise<IntercityStation | null> {
    return this.viaRound(`icStation|${members.join(",")}`, (t) => this.intercityStationAt(t, stationId, members));
  }
  private async intercityStationAt(t: Target, stationId: string, members: string[]): Promise<IntercityStation | null> {
    const solve = t.solve, version = t.view;
    if (!solve) return null;
    const indices = stationIndices(solve, members);
    if (indices.length === 0) return null;
    const answers = await Promise.all(indices.map((station) => this.partsIntercity("icStation", t, (id) => ({ kind: "icStation", id, version: t.version, station }))));
    const memberParts = answers.filter((a): a is Float64Array[] => !!a);
    if (!memberParts.length) return null;
    const ctx = await this.sumsCtx();
    const r = await this.inSums<Pick<IntercityStation, "starts" | "ends">>({ kind: "icStation", members: memberParts, ctx }, memberParts.flat().map((p) => p.buffer), () => stationFlows(memberParts.map((parts) => sumParts("icStation", parts, ctx.places)), ctx));
    return r && { version, stationId, scope: members.join(","), ...r };
  }
}
