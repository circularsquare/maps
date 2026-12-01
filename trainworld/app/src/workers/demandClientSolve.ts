// Solve scheduling, dispatch, holding plans and worker message handling (T-2374).

import { activeCity, CITIES, cityById, type CityId } from "../game/cities";
import {
  cityDemandViews,
  demandScope,
  demandSolving,
  demandStep,
  demandUpdating,
  demandView,
  demandWork,
  editHeld,
  rowsCanCome,
  solveRestarted,
  type CorridorBook,
} from "../game/demand";
import { isMemoryFailure } from "../game/loadText";
import { gameLoadArmed, markAlive, markStep, memoryResolve } from "../game/loading";
import { loadPace } from "../game/loadBar";
import { PERIODS, periodsMatch } from "../game/periods";
import { perfOff } from "../perfFlags";
import { addressLimited, smallDevice } from "./deviceMemory";
import { LOD_COARSE } from "./demandLod";
import { DEBUG_LOD, type DemandLod } from "./demandLodState";
import type { DemandAside } from "./demandAside";
import type { DemandProgress, LoadJob } from "./demandProgress";
import { everyPeriodOnce, mergeSums, type DemandQueries } from "./demandQueries";
import { SNAP_MAX_BYTES, type ShownStore, type Snapshot } from "./demandShown";
import { isQuery, type BareFigures, type FromDemand, type Heap, type OpenRejected, type SplitPlan, type ToDemand } from "./demandProtocol";
import { addParts } from "./demandSums";
import { Holding, MARKET_UNIT } from "./demandPlan";
import type { Box } from "./demandClusters";
import { MARKET } from "./demandCache";
import { packService, PERIOD_STRIDE } from "./demandPack";
import { EARLY_ROUND, isMarket, marketItem, marketZone, ROUNDS, unitsLeft } from "./demandLoadModel";
import {
  cityAt,
  HOLD_QUIET_MS,
  LOCAL_CHAIN_MS,
  LOCAL_SHARE,
  RESTART_SHARE,
  type Reply,
  type Result,
  type Service,
  type Solve,
} from "./demandClientCores";

export interface SolveHost {
  readonly workers: Worker[];
  readonly computeN: number;
  readonly auxShared: boolean;
  readonly periodsOf: number[][];
  readonly marketsOf: number[][];
  readonly holding: Holding | null;
  readonly boxes: Map<CityId, Box>;
  readonly kinds: Map<CityId, number>;
  readonly pushed: Map<string, { mask: number; sums: Float32Array; everyday: Float32Array | null }[]>;
  ready: number;
  periodTable: number[];
  dayTable: number[];
  airportVisitors: number;
  cur: Solve | null;
  waiting: { svc: Service; arrivedAt: number } | null;
  readonly log: Solve[];
  readonly pendingQueries: Map<number, { left: number; replies: Reply[]; done: (r: Reply[]) => void; focus?: boolean }>;
  readonly qlog: { id: number; kind: string; sent: number; replies: { w: number; start: number; ms: number; at: number }[] }[];
  readonly start: { workers: { wasmMs: number; openMs: number; warmMs: number; memBytes: number; maxMemBytes?: number }[] };
  status: string;
  readonly failed: boolean;
  readonly fetching: Set<string>;
  readonly opened: Set<string>;
  readonly packAcks: Map<string, number>;
  readonly isReady: Set<number>;
  readonly job: LoadJob | null;
  readonly hold: { version?: number } | null;
  readonly cacheSolve: Service | null;
  readonly doneBy: Set<number>;
  refreshing: boolean;
  freshParts: boolean;
  readonly respawn: Map<number, { left: Set<string> | null; solving: boolean; planned: boolean; held?: boolean }>;
  readonly mem: { wasm: number; heap: Heap | null; solvePeak: number }[];
  readonly restarted: ({ wasm: number; need: number } | undefined)[];
  lastStir: number;
  mktOpenMs: number;
  mktMem: number;
  readonly marketWanted: CityId[];
  readonly heard: ({ at: number; kind: string } | undefined)[];
  readonly inUnit: ({ version: number; round: number; period: number; at: number } | null | undefined)[];
  unitMsMax: number;
  unitTimedIn: number;
  readonly corridorBooks: Map<string, CorridorBook>;
  readonly tableAsked: Set<string>;
  readonly levels: DemandLod;
  readonly asides: DemandAside;
  readonly bars: DemandProgress;
  readonly queries: DemandQueries;
  readonly shownSnap: ShownStore;
  nextVersion(): number;
  idle(): boolean;
  settleIdle(): void;
  closeStrays(): void;
  solveNeed(svc: Service | null): Set<CityId> | null;
  allOpen(need: Set<CityId>): boolean;
  viewedSet(): Set<CityId>;
  firstZones(): CityId[];
  solvingHolders(item: string): number[];
  holds(i: number, item: string): boolean;
  jobNeedsSolve(job: LoadJob): boolean;
  keepShownSums(running: number | null): void;
  shownOf(id: CityId): number | undefined;
  cacheShown(): boolean;
  viewMsg(): ToDemand;
  workerDied(i: number, why: string, planned?: boolean, download?: boolean): void;
  fail(why: string, updated?: boolean): void;
  noteMem(i: number, wasm: number, heap: Heap | undefined, solved?: boolean, closed?: boolean): void;
  needOf(i: number): number | null;
  memShort(): boolean;
  memSoon(ms?: number): void;
  capPool(): void;
  solving(): boolean;
  measurePage(): Promise<void>;
  releaseWorker0(): void;
  reopen(i: number): Promise<void>;
  reopened(i: number): void;
  releaseRespawnWaits(): void;
  openRejected(r: OpenRejected, bare: boolean): void;
  bareOpened(figures: Record<CityId, BareFigures>): void;
  openedBy(item: string, i: number): void;
  closeCovered(s: Solve): void;
  checkHold(): void;
  askTurn(): void;
  showRefresh(s: Solve): void;
  clearRefreshTimer(): void;
  solveDone(s: Solve): void;
  wholeGo(s: Solve, early?: boolean): void;
  endLocal(s: Solve): void;
  publish(s: Solve, round: number): void;
  publishStep(s: Solve, e: { published: number; steps?: import("./demandClientCores").Step; byRound?: (Result | null)[][] }, res: (Result | null)[], c: { cities: CityId[]; lines: Uint32Array; market: boolean; local?: boolean }, round?: number): void;
  publishCluster(s: Solve, res: Result[], c: { cities: CityId[]; market: boolean; lines: Uint32Array; local?: boolean }, round: number): void;
}

export class DemandClientSolve {
  private rough: { svc: Service; id: CityId } | null = null;

  constructor(private readonly h: SolveHost) {}

  /** Send the waiting service when everything it needs is open; or solve again for a city opened
   * since the newest solve (the viewed city after a pan). */
  flush(force = false) {
    if (this.h.failed) return;
    if (this.h.idle()) return this.h.settleIdle();
    if (!force && this.firm()) {
      const s = this.h.cur;
      if (this.h.waiting && s) {
        s.heldFrom ??= performance.now();
        // T-3616: held only until the local result, likely: no wait for the whole solve to count, no zone solved aside
        if (this.quickHold(s)) {
          if (!s.chainTimer) {
            s.chainTimer = true;
            const end = Math.min(s.sentAt + HOLD_QUIET_MS, (s.chainFrom ?? s.sentAt) + LOCAL_CHAIN_MS);
            setTimeout(() => { if (this.h.cur === s) this.flush(); }, Math.max(0, end - performance.now()) + 50);
          }
          return;
        }
        if (s.refresh) this.h.showRefresh(s);
        else if (editHeld.peek()?.sentAt !== s.sentAt) editHeld.value = { sentAt: s.sentAt };
        this.h.asides.asideSoon(); // T-4220: held behind a whole solve
      }
      this.h.asides.refineAside();
      return;
    }
    this.h.closeStrays();
    // T-4199: nothing is sent while a game load's network is on its way: the network in hand or waiting is the last
    // game's (a solve of it with the packs opened ahead of the load ended the load's focus pool with its final)
    if (gameLoadArmed()) return;
    // T-325: a solve waits for, and covers, the cities stations reach and those opened in every
    // worker; a zone opened bare is never waited for and starts no solve
    if (this.h.waiting) {
      const need = this.h.solveNeed(this.h.waiting.svc);
      if (need && this.h.allOpen(need)) {
        const w = this.h.waiting;
        this.h.waiting = null;
        this.dispatch(w.svc, w.arrivedAt);
      } else this.roughSoon(this.h.waiting.svc, need);
      return;
    }
    const s = this.h.cur;
    const need = s && this.h.solveNeed(s.svc);
    if (!s || !need || !this.h.allOpen(need)) return;
    // a city opened since the newest solve (also one that finished loading after the view moved
    // away again: it is open, so solve it rather than leave its load unfinished)
    // (T-1223: or opened again at another level since)
    if (!this.covers(s, need)) this.dispatch(s.svc, performance.now());
  }

  /** T-4055: `s` covers every pack a solve of its network would now (`need`, the markets open and wanted), each at
   * the level it is open at, and none of them is opening (reached, wanted, or opening again at another level since
   * `s` was sent). Else a solve follows once they are open (`flush`), and `s`'s final is not its network's. */
  covers(s: Solve, need: Set<CityId>): boolean {
    const coarse = new Set(s.coarse ?? []);
    return [...need].every((id) => this.h.opened.has(id) && s.cities.includes(id) && coarse.has(id) === (this.h.levels.levelPosted.get(id) === LOD_COARSE))
      && this.h.marketWanted.every((id) => this.h.opened.has(marketItem(id)) || !this.h.fetching.has(marketItem(id)))
      && [...this.h.opened].every((item) => !isMarket(item) || s.markets.includes(marketZone(item)));
  }

  /**
   * T-1734: an edit's solve runs to its end: from when it is sent until its final lands, a newer
   * network (an edit, a zone opened or at another level) waits, and is sent the moment the final
   * is shown, solved locally on top of it. The one gap is the moment after the local result shows,
   * until `whole` goes (`EDIT_SETTLE_MS`), so an edit right after another (a line, then its trains)
   * is solved locally too. A network held back since before that goes in the gap too while the edits since
   * a whole solve last started began at most `LOCAL_CHAIN_MS` before the local result (T-3616), and waits for
   * the final after that, or edits faster than a slow local solve would never let a whole solve start.
   */
  firm(): boolean {
    const s = this.h.cur;
    if (!s || s.barrier !== false || s.rough || s.published >= ROUNDS || perfOff("firm")) return false;
    if (this.wholeRuns(s)) return !this.restarts(s);
    if (s.localShownAt === undefined) return true;
    if (s.heldFrom === undefined || s.heldFrom > s.localShownAt) return false;
    return s.localShownAt - (s.chainFrom ?? s.sentAt) > LOCAL_CHAIN_MS;
  }

  /** T-3925: `s`'s whole solve has started: `whole` went, or no worker has a local stage (it starts at once) */
  private wholeRuns(s: Solve): boolean {
    return !!s.wholeSent || Array.from({ length: this.h.computeN }, (_, k) => s.localPlans?.[k]).every((v) => v === 0);
  }

  /** T-3925: a newer network (an edit, not a zone opened or at another level) stops `s`'s whole solve now
   * (`RESTART_SHARE`); while the time left can't be told it waits. T-4617: a new border table always does. */
  private restarts(s: Solve): boolean {
    const w = this.h.waiting;
    if (!w || w.svc === s.svc || perfOff("restart")) return false;
    // T-4617: under another border table every figure of the solve in hand is out of date: it stops at once, each time
    if ((w.svc.borders ?? "") !== (s.svc.borders ?? "")) return true;
    const now = performance.now(), left = unitsLeft(s, this.h.computeN, now);
    if (left === null) return false;
    const ran = now - s.sentAt, all = ran + left;
    return ran < RESTART_SHARE * all && now - (s.restartFrom ?? s.sentAt) < all;
  }

  /** T-3616: a network held now will likely go at `s`'s local result (`firm`): its local stage runs, sent at most
   * `HOLD_QUIET_MS` ago, and within the chain's `LOCAL_CHAIN_MS` */
  quickHold(s: Solve): boolean {
    if (s.wholeSent || s.localShownAt !== undefined) return false;
    // (no worker solves locally: it is solved whole at once; the plans come within a second or so)
    const plans = Array.from({ length: this.h.computeN }, (_, k) => s.localPlans?.[k]);
    if (plans.every((v) => v === 0)) return false;
    const now = performance.now();
    return now - s.sentAt <= HOLD_QUIET_MS && now - (s.chainFrom ?? s.sentAt) <= LOCAL_CHAIN_MS;
  }

  /**
   * T-1533: while a whole solve waits for packs still downloading or opening (a big game's load, a
   * zone just reached), the zone in view, once open in every worker, is solved alone with no market
   * (`only`): its figures and bubbles show as an estimate within seconds, and the whole solve's
   * replace them. Not when the zone in view already has figures (a cached result, an earlier solve).
   */
  private roughSoon(svc: Service, need: Set<CityId> | null) {
    const id = activeCity.peek();
    // (T-2045: during a game load the focus pool solves the zone in view, to its last round)
    // (T-3373 B: under `?split=1` the zone in view's holder solves it alone; `postSolve`)
    if (this.h.asides.fpool?.alive || perfOff("rough") || !need?.has(id) || !this.h.viewedSet().has(id) || this.h.ready !== this.h.workers.length || !this.h.opened.has(id)) return;
    if (this.rough?.svc === svc && this.rough.id === id) return;
    // a zone with figures is solved rough only for lines new since them, which take its free-flow
    // round's figures as a whole solve's would (T-324); its other figures stay
    const shown = cityDemandViews.peek().has(id);
    if (shown && !this.hasNewLines(svc)) return;
    this.rough = { svc, id };
    const { net, layout, ids } = packService(svc);
    const version = this.h.nextVersion();
    this.h.keepShownSums(null);
    const now = performance.now();
    // T-2793: its figures are this zone's riders alone: over a final result they are for the zone's own view, no line's
    const onFinal = !!demandView.peek()?.final;
    this.h.cur = { version, svc, layout, results: PERIODS.map(() => null), byRound: Array.from({ length: ROUNDS + 1 }, () => PERIODS.map(() => null)), published: -1, arrivedAt: now, sentAt: now, periodMs: [], setupMs: [], memBytes: [], cities: [id], markets: [], coarse: this.h.levels.coarseOf([id]), showEstimates: !shown && !onFinal, newZones: !shown && onFinal, rough: true };
    this.h.log.push(this.h.cur);
    if (this.h.log.length > 50) this.h.log.shift();
    demandUpdating.value = true;
    demandScope.value = 0;
    const msg: ToDemand = { kind: "solve", version, net, rounds: ROUNDS, barrier: true, first: id, only: [id], ids, ...(perfOff("estimate") ? { exact0: true } : {}) };
    this.postSolve(msg);
  }

  /** `svc` has lines the shown result has no figures for (new, or their stops changed) */
  private hasNewLines(svc: Service): boolean {
    const v = demandView.peek()?.version;
    const base = this.h.log.find((x) => x.version === v);
    if (!base) return false;
    const had = new Map(base.layout.map((l) => [l.id, l.stops.join(",")]));
    return svc.lines.some((l) => had.get(l.id) !== l.stops.join(","));
  }

  dispatch(svc: Service, arrivedAt: number, refresh = false) {
    this.h.capPool();
    this.h.doneBy.clear();
    this.h.clearRefreshTimer();
    if (this.h.freshParts) this.h.refreshing = true;
    const { net, layout, ids } = packService(svc);
    const version = this.h.nextVersion();
    if (this.h.hold) this.h.hold.version = version;
    const cities = CITIES.map((c) => c.id).filter((id) => this.h.opened.has(id));
    // the load in hand ends with this solve if it covers every city of it the solves must (T-325:
    // a zone opened bare needs none)
    const need = this.h.solveNeed(svc);
    if (this.h.job && this.h.jobNeedsSolve(this.h.job) && this.h.job.cities.every((id) => cities.includes(id) || (need !== null && !need.has(id)))) this.h.job.version = version;
    this.h.keepShownSums(null);
    // T-232: a re-solve after an edit keeps the last final result shown until its own final round,
    // so the figures never step through the rounds; estimates show only where nothing final is
    // shown yet: before the first final result or after a whole-game load. T-2793: a zone just opened
    // (`newZones`) takes the rounds' figures for itself alone, and every line keeps its final figures.
    const shown = cityDemandViews.peek();
    const unshown = cities.some((id) => !shown.has(id));
    const showEstimates = !demandView.peek()?.final || (!!this.h.hold && !this.h.cacheShown());
    const newZones = !showEstimates && unshown;
    // (T-2560: a cached result's network solved again after its card went, as under the card)
    const barrier = showEstimates || newZones || !!this.h.hold || svc === this.h.cacheSolve;
    const markets = [...this.h.opened].filter(isMarket).map(marketZone);
    // T-3616: an edit's solve sent before the one in hand started its whole solve follows on from it
    const prev = this.h.cur;
    // (T-2188: an edit stopping the refresh begins its own)
    const chainFrom = !barrier && prev && prev.barrier === false && !prev.rough && !prev.refresh && !prev.wholeSent && prev.published < ROUNDS ? prev.chainFrom ?? prev.sentAt : undefined;
    // T-3925: and one sent before the one in hand's final, whose whole solve it stops (`restarts`)
    const unfinished = !barrier && prev && prev.barrier === false && !prev.rough && !prev.refresh && prev.published < ROUNDS;
    const restartFrom = unfinished ? prev.restartFrom ?? prev.chainFrom ?? prev.sentAt : undefined;
    if (unfinished && this.wholeRuns(prev)) {
      prev.cutAfter = Math.round(performance.now() - prev.sentAt);
      solveRestarted.value++;
    }
    this.h.cur = { ...(chainFrom !== undefined ? { chainFrom } : {}), ...(restartFrom !== undefined ? { restartFrom } : {}), version, svc, layout, results: PERIODS.map(() => null), byRound: Array.from({ length: ROUNDS + 1 }, () => PERIODS.map(() => null)), published: -1, arrivedAt, sentAt: performance.now(), periodMs: [], setupMs: [], memBytes: [], cities, markets, coarse: this.h.levels.coarseOf(cities), sent: { cities: [...cities], markets: [...markets] }, showEstimates, newZones, barrier, ...(refresh ? { refresh: { shown: false } } : {}) };
    this.h.log.push(this.h.cur);
    if (this.h.log.length > 50) this.h.log.shift();
    if (this.h.cacheShown()) this.h.asides.retireFocus(); // (T-2533)
    // (T-2188: the refresh shows nothing unless an edit waits for it, `showRefresh`)
    if (!refresh) {
      demandUpdating.value = true;
      // T-1790: after an edit the rounds all land at the end, so the steps are the local solve and the
      // whole one (`plan` says whether there is a local one), not rounds
      demandStep.value = { done: 0, of: barrier ? ROUNDS + 1 : 1 };
      demandWork.value = null;
      editHeld.value = null;
      demandScope.value = cities.length;
      // T-327: rounds in step only where clicks are answered by round (`target`): it costs the final
      // about 0.7 s on the real save
      demandSolving.value = null;
    }
    const next = this.h.firstZones().slice(1);
    // T-2624: after an edit the free-flow preview only gives new lines and lines with other stops their first
    // figures (`publishNewLines`); with every line as the shown figures' solve had it, its parts are work for nothing
    // (8-9 s a worker on the New York save)
    const base = this.h.log.find((x) => x.version === demandView.peek()?.version);
    const had = base && new Map(base.layout.map((l) => [l.id, l.stops.join(",")]));
    const noPreview = !barrier && !!had && !perfOff("preview") && layout.every((l) => had.get(l.id) === l.stops.join(","));
    // T-2459: the focus pool solves the zone in view to its last round, so the city view's zone's
    // cluster goes ahead of it
    const focused = barrier && next.length > 0 && !perfOff("focusAhead") && this.h.asides.focusSolves(svc, activeCity.peek());
    if (focused) this.h.cur.focused = true;
    const msg: ToDemand = { kind: "solve", version, net, ids, rounds: ROUNDS, barrier, ...(barrier ? { later: loadPace().later } : {}), first: activeCity.peek(), ...(next.length ? { next } : {}), ...(focused ? { focused } : {}), ...(perfOff("clusters") ? { whole: true } : {}), ...(perfOff("oneMarket") ? { oneMarket: true } : {}), ...(perfOff("reach") ? { wide: true } : {}), ...(perfOff("chunks") ? { exactMarket: true } : {}), ...(perfOff("farChunks") ? { nearChunks: true } : {}), ...(perfOff("periods") ? { fresh: true } : {}), ...(perfOff("estimate") ? { exact0: true } : {}), ...(this.h.freshParts ? { freshParts: true } : {}), ...(perfOff("noise") ? { exactKeep: true } : {}), ...(perfOff("steps") ? { oneSend: true } : {}), ...(perfOff("wholeSteps") ? { roundFirst: true } : {}), ...(noPreview ? { noPreview } : {}), ...(LOCAL_SHARE ? { localShare: LOCAL_SHARE } : {}), ...(refresh ? { refresh } : {}) };
    if (!barrier && this.snapOn()) msg.snap = this.h.cur.snap = true;
    this.h.freshParts = false;
    this.postSolve(msg);
    if (barrier) this.h.askTurn();
    this.h.bars.progress(); // T-243: a held game's solve shows its progress even with nothing to load
    this.h.releaseRespawnWaits();
  }

  /** A solve to every worker, each solving worker told its part of the origins (T-1543). */
  private postSolve(msg: Extract<ToDemand, { kind: "solve" }>) {
    const n = this.h.computeN;
    // T-3373 B: under `?split=1` each solving worker its holding plan (no T-1543 parts: every solve is whole)
    const plan = this.h.holding && this.splitPlan(msg.version);
    if (plan) {
      // (a rough solve: its zone's holder alone solves it, and says what it solves; the other solving workers leave
      // what they were solving and wait, never ready for it, until the whole solve supersedes it)
      const s = this.h.log.find((x) => x.version === msg.version);
      if (s) s.plan = plan;
      if (s && msg.only) s.lead = plan.active[0];
      return this.h.workers.forEach((w, i) => w.postMessage(i < n ? { ...msg, split: { ...plan, me: i } } : msg));
    }
    this.h.workers.forEach((w, i) => w.postMessage(n > 1 && i < n ? { ...msg, part: [i, n] } : msg));
  }

  /** T-3373 B: the solve's holding plan: its zones (the solve's, in the registry's order) with their boxes, holders, and per-period solvers */
  private splitPlan(version: number): Omit<SplitPlan, "me"> | null {
    const s = this.h.log.find((x) => x.version === version);
    if (!s || !this.h.holding) return null;
    const cities = s.cities.map((id) => {
      const hs = this.h.solvingHolders(id);
      const sv = this.h.holding!.solver(id);
      return { id, box: this.h.boxes.get(id) ?? null, by: hs[0], ...(sv && hs.length > 1 ? { solver: [...sv] } : {}), kinds: this.h.kinds.get(id) ?? 0 };
    });
    const mhs = s.markets.length ? this.h.solvingHolders(MARKET) : [];
    const msv = s.markets.length ? this.h.holding.solver(MARKET_UNIT) : undefined;
    const market = mhs.length ? mhs[0] : null;
    const marketSolver = msv && mhs.length > 1 ? [...msv] : undefined;
    const active = [...new Set([...cities.flatMap((c) => c.solver ?? [c.by]), ...(market === null ? [] : marketSolver ?? [market])])].sort((a, b) => a - b);
    // (a solve covering nothing still gives every period its figures: worker 0's)
    return { cities, market, ...(marketSolver ? { marketSolver } : {}), active: active.length ? active : [0] };
  }

  /** T-4220: a whole solve sends what is on screen where an edit could be solved aside: a focus pool could run here
   * and memory is not short (`?perfOff=editAside`: never) */
  private snapOn(): boolean {
    return !this.h.holding && !perfOff("editAside") && !perfOff("focus") && !smallDevice() && !addressLimited() && !this.h.memShort();
  }

  /** A question's answer (from either pool): true if `msg` is one. */
  reply(i: number, msg: FromDemand): msg is Reply {
    if (!isQuery(msg)) return false;
    const w = this.h.pendingQueries.get(msg.id);
    if (!w) return true;
    const t = msg as { qStart?: number; qMs?: number };
    this.h.qlog.find((q) => q.id === msg.id)?.replies.push({ w: i, start: t.qStart ?? 0, ms: t.qMs ?? 0, at: performance.timeOrigin + performance.now() });
    w.replies.push(msg);
    if (--w.left === 0) {
      this.h.pendingQueries.delete(msg.id);
      w.done(w.replies);
      // (T-2533: a moment for the questions that follow from this one, a far end's spread after its sums)
      if (w.focus && this.h.cacheShown()) { clearTimeout(this.h.asides.retireTimer); this.h.asides.retireTimer = window.setTimeout(() => this.h.asides.retireFocus(), 1500); }
    }
    return true;
  }

  /** T-4220: a solving worker's snapshot of the figures on screen */
  private shownIn(i: number, version: number, snap: Snapshot) {
    if (i >= this.h.computeN) return;
    const got = this.h.shownSnap.merge(version, i, snap);
    if (got === "held" && !snap.again) this.h.asides.asideBroken = false;
    // (a side job waited for the running solve's snapshot from every solving worker)
    if (this.h.shownSnap.sent(version).size >= this.h.computeN) this.h.asides.asideSoon();
    if (!import.meta.env.DEV) return;
    const mb = (b: number) => Math.round(b / 2 ** 20);
    // i18n-ignore
    if (got === "over") return console.info(`T4220 snapshot v${version}: past ${mb(SNAP_MAX_BYTES)} MB with worker ${i}'s, none held until a final`);
    // i18n-ignore
    if (got === "ignored") return console.info(`T4220 snapshot v${version}, worker ${i}: not taken (older than the final on screen, or the figures on screen are not all known)`);
    // i18n-ignore
    if (snap.again) return console.info(`T4220 snapshot v${version} again, worker ${i}: ${snap.pops.length} populations, ${mb(snap.bytes)} MB, ${Math.round(snap.ms)} ms`);
    const sent = [...this.h.shownSnap.sent(version).values()];
    if (sent.length < this.h.computeN) return;
    // i18n-ignore
    console.info(`T4220 snapshot v${version}: ${this.h.shownSnap.pops.size} populations, ${this.h.shownSnap.periods()} periods, ${mb(this.h.shownSnap.bytes())} MB, ${Math.round(Math.max(...sent.map((w) => w.ms)))} ms (by worker ${sent.map((w) => Math.round(w.ms)).join(" and ")} ms, ${sent.map((w) => mb(w.bytes)).join(" and ")} MB sent${sent.some((w) => w.shared) ? `, ${(sent.reduce((a, w) => a + w.shared, 0) / 2 ** 20).toFixed(1)} MB of views and network ids already held` : ""})`);
  }

  receive(i: number, msg: FromDemand) {
    this.h.heard[i] = { at: performance.now(), kind: msg.kind };
    if (msg.kind === "failed") return isMemoryFailure(msg.error) ? this.h.workerDied(i, msg.error) : this.h.fail(`worker ${i}: ${msg.error}`); // i18n-ignore
    // i18n-ignore
    if (msg.kind === "dead") return this.h.workerDied(i, `${msg.error}${msg.panic ? ` (${msg.panic})` : ""}, ${Math.round(msg.memBytes / 2 ** 20)} MB of WASM memory`);
    if (msg.kind === "packOpened") {
      const item = msg.market ? marketItem(msg.id) : msg.id;
      if (i < this.h.computeN && this.h.holds(i, item)) this.h.packAcks.set(item, (this.h.packAcks.get(item) ?? 0) + 1);
      markStep();
      return this.h.bars.progressSoon();
    }
    if (msg.kind === "rows") return this.h.queries.rowsAnswered(msg.id, msg.rows);
    if (this.reply(i, msg)) return;
    markAlive(); // T-950: (not a query's answer, which an idle worker gives while another is stuck)
    markStep();
    if (msg.kind === "unit") { this.h.inUnit[i] = { version: msg.version, round: msg.round, period: msg.period, at: performance.now() }; return; }
    if (msg.kind === "shown") return this.shownIn(i, msg.version, msg.snap);
    if (msg.kind === "asidePlan" || msg.kind === "asideDone") return; // (a focus pool's alone)
    if (msg.kind === "result") {
      const u = this.h.inUnit[i];
      if (u) { this.h.unitMsMax = Math.max(this.h.unitMsMax, performance.now() - u.at); this.h.unitTimedIn = u.version; }
      this.h.inUnit[i] = null;
    }
    if (msg.kind === "loads" && msg.to) {
      // T-3373 B: on to the cluster's other holders
      msg.to.forEach((j, k) => { if (j !== i && j < this.h.computeN) this.h.workers[j].postMessage(msg, k === msg.to!.length - 1 ? [msg.loads.buffer] : []); });
      return;
    }
    if (msg.kind === "zones") {
      for (let j = 0; j < this.h.computeN; j++) if (j !== i) this.h.workers[j].postMessage(msg);
      return;
    }
    if (msg.kind === "facts") {
      // T-3373 B stage 6: on to the cluster's other holders, or every other solving worker
      for (const j of msg.to ?? Array.from({ length: this.h.computeN }, (_, k) => k)) if (j !== i && j < this.h.computeN) this.h.workers[j].postMessage(msg);
      return;
    }
    if (msg.kind === "loads") {
      // T-1607: on to the worker solving the period's other side
      const to = msg.side === "cities" ? this.h.marketsOf.findIndex((qs) => qs.includes(msg.period)) : this.h.periodsOf.findIndex((qs, j) => j < this.h.computeN && qs.includes(msg.period));
      if (to >= 0 && to !== i) this.h.workers[to].postMessage(msg, [msg.loads.buffer]);
      return;
    }
    if (msg.kind === "sums") {
      // (T-2532: an edit's local result's apart, `cellModes` taking them until its whole solve's are all in)
      const key = `${msg.version}:${msg.round}:${msg.city}:${msg.day ?? 0}${msg.local ? ":local" : ""}`;
      const list = this.h.pushed.get(key);
      if (list) list.push({ mask: msg.mask, sums: msg.sums, everyday: msg.everyday });
      // (T-4265: or the final shown's, as a zone off screen's come after its results, when the next solve went at that final)
      else if (this.h.cur && (msg.version === this.h.cur.version || (msg.round >= ROUNDS && msg.version === this.h.shownOf(msg.city)))) this.h.pushed.set(key, [{ mask: msg.mask, sums: msg.sums, everyday: msg.everyday }]);
      // (T-4277: a final's, kept through the next solve, added into one as soon as it is whole: those that come after the
      // next solve went would otherwise be held a solving worker's copy each until its end)
      const kept = msg.round >= ROUNDS ? this.h.pushed.get(key) : undefined;
      if (kept && kept.length > 1 && everyPeriodOnce(kept)) this.h.pushed.set(key, [mergeSums(kept)]);
      return;
    }
    if (msg.kind === "ready") {
      this.h.start.workers[i] = { wasmMs: msg.wasmMs, openMs: msg.openMs, warmMs: msg.warmMs, memBytes: msg.memBytes, ...(msg.maxMemBytes !== undefined ? { maxMemBytes: msg.maxMemBytes } : {}) };
      this.h.noteMem(i, msg.memBytes, msg.heap);
      // T-173: worker 0 has warmed the everyday code up; the held city packs may go
      if (i === 0) this.h.releaseWorker0();
      if (!periodsMatch(msg.periods, PERIOD_STRIDE))
        console.error("demand: game/periods.ts disagrees with sim/src/track/params.rs PERIOD_HOURS / PERIOD_ROW", msg.periods);
      if (!this.h.periodTable.length && i < this.h.computeN) this.h.periodTable = msg.periods;
      if (!this.h.dayTable.length && i < this.h.computeN) this.h.dayTable = msg.days;
      if (!this.h.airportVisitors && i < this.h.computeN) this.h.airportVisitors = msg.airportVisitors;
      if (this.h.respawn.has(i)) {
        this.h.workers[i].postMessage(this.h.viewMsg()); // a replacement's (T-1904; outside any effect)
        return void this.h.reopen(i);
      }
      for (const id of Object.keys(msg.cityInfo)) this.h.openedBy(id, i);
      this.h.isReady.add(i);
      if (++this.h.ready === this.h.workers.length) {
        this.h.status = "ready";
        this.flush();
      }
      this.h.bars.progress();
      return;
    }
    if (msg.kind === "closed") {
      const w = this.h.start.workers[i];
      if (w) w.memBytes = msg.memBytes;
      this.h.noteMem(i, msg.memBytes, msg.heap, false, true);
      this.h.memSoon();
      return;
    }
    if (msg.kind === "opened") {
      const prevWasm = this.h.mem[i]?.wasm ?? 0;
      const w = this.h.start.workers[i];
      if (w) { w.openMs += msg.openMs; w.warmMs += msg.warmMs; w.memBytes = msg.memBytes; }
      this.h.noteMem(i, msg.memBytes, msg.heap);
      if (this.h.holding && i < this.h.computeN && !msg.bare) {
        const deltaMem = prevWasm > 0 ? Math.max(0, msg.memBytes - prevWasm) : 0;
        const cIds = Object.keys(msg.cityInfo);
        if (cIds.length === 1 && !msg.markets.length) {
          this.h.holding.noteMeasured(cIds[0], { open: msg.openMs, ...(deltaMem > 0 ? { mem: deltaMem } : {}) });
        } else if (msg.markets.length && !cIds.length) {
          if (i === (this.h.holding.placed(MARKET_UNIT) ?? i)) {
            this.h.mktOpenMs += msg.openMs;
            this.h.mktMem += deltaMem;
            this.h.holding.noteMeasured(MARKET_UNIT, { open: this.h.mktOpenMs, ...(this.h.mktMem > 0 ? { mem: this.h.mktMem } : {}) });
          }
        } else if (cIds.length > 1) {
          const totalT = cIds.reduce((s, id) => s + Math.max(1, cityById(id as CityId)?.localTrips ?? 1), 0);
          for (const id of cIds) {
            const share = Math.max(1, cityById(id as CityId)?.localTrips ?? 1) / totalT;
            this.h.holding.noteMeasured(id, { open: msg.openMs * share, ...(deltaMem > 0 ? { mem: deltaMem * share } : {}) });
          }
        }
      }
      for (const r of msg.rejected ?? []) this.h.openRejected(r, !!msg.bare);
      const left = this.h.respawn.get(i)?.left ?? null;
      if (left) {
        for (const id of [...Object.keys(msg.bare ?? msg.cityInfo), ...(msg.rejected ?? []).map((r) => (r.market ? marketItem(r.id) : r.id))]) left.delete(id);
        for (const id of msg.markets) left.delete(marketItem(id));
      }
      if (msg.bare) {
        this.h.bareOpened(msg.bare);
        if (left && !left.size) this.h.reopened(i);
        this.h.bars.progress();
        this.h.checkHold();
        return;
      }
      for (const [id, box] of Object.entries(msg.boxes ?? {})) this.h.boxes.set(id, box);
      for (const [id, k] of Object.entries(msg.kinds ?? {})) this.h.kinds.set(id, k);
      for (const id of Object.keys(msg.cityInfo)) this.h.openedBy(id, i);
      for (const id of msg.markets) this.h.openedBy(marketItem(id), i);
      if (left && !left.size) this.h.reopened(i);
      // T-3373: a big save's extra workers go while its zones open, before each holds them all
      if (i < this.h.computeN && !this.h.solving()) this.h.capPool();
      this.flush();
      this.h.bars.progress();
      return;
    }
    // T-1008: a worker sends each corridor book once, maybe on a result superseded here
    if (msg.kind === "result" && msg.corridorBook) {
      const t = msg.corridorBook;
      this.h.corridorBooks.delete(t.key);
      this.h.corridorBooks.set(t.key, t);
      this.h.tableAsked.delete(t.key);
      // more than one is in use only while the market changes (`dayCorridors` keeps its own newest)
      if (this.h.corridorBooks.size > 3) this.h.corridorBooks.delete(this.h.corridorBooks.keys().next().value!);
      this.h.queries.modesBook = t;
      rowsCanCome(t.key);
    } else if (msg.kind === "result" && msg.corridorKey && this.h.respawn.get(i)?.solving) {
      // T-3708: a replacement holds the market from its first result (it sends no book unless it is worker 0); rows asked
      // of the workers before then, and lost with the old one (`endRows`), are asked again
      rowsCanCome(msg.corridorKey);
    }
    const s = this.h.cur;
    if (!s || msg.version !== s.version) return; // superseded
    if (msg.kind === "done") {
      this.h.noteMem(i, msg.memBytes, msg.heap, true);
      if (i < this.h.computeN) this.h.doneBy.add(i);
      // T-1174: a replacement that has seen a solve through is trusted again
      const r = this.h.respawn.get(i);
      if (r?.solving) {
        if (r.planned) this.h.restarted[i] = { wasm: msg.memBytes, need: this.h.needOf(i) ?? 0 };
        this.h.respawn.delete(i);
      }
      this.h.memSoon();
      s.memBytes[i] = msg.memBytes;
      if (msg.clusters) s.clusters = msg.clusters; // ?debug=1's log: clusters kept and solved
      if (msg.periods) (s.periods ??= [])[i] = msg.periods;
      if (msg.local) s.local = msg.local;
      if (i < this.h.computeN) {
        if (this.h.holding && msg.unitMs) {
          const u = (s.unitMs ??= new Map());
          for (const [id, row] of Object.entries(msg.unitMs)) {
            const cur = u.get(id) ?? PERIODS.map(() => -1);
            for (let q = 0; q < row.length; q++) if (row[q] >= 0) cur[q] = row[q];
            u.set(id, cur);
          }
        }
        (s.localHeld ??= [])[i] = !!msg.localHeld;
        if (this.h.doneBy.size >= this.h.computeN) this.h.solveDone(s);
      }
      return;
    }
    if (msg.kind === "work") {
      if (i >= this.h.computeN) return;
      const w = (s.work ??= []);
      w[i] = { stage: msg.stage, busy: msg.busy, done: msg.done, of: msg.of, unitMs: msg.unitMs, at: performance.now(), left: msg.left, blind: msg.blind, cur: msg.cur, curSize: msg.curSize, sizeMs: msg.sizeMs, blindLate: msg.blindLate, viewBlindLate: msg.viewBlindLate, curLate: msg.curLate, sizeMsLate: msg.sizeMsLate, sizedLate: msg.sizedLate, ran: msg.ran, ranExp: msg.ranExp, ranN: msg.ranN, viewLeft: msg.viewLeft, viewBlind: msg.viewBlind, curView: msg.curView, leftQ: msg.leftQ, ranQ: msg.ranQ, expQ: msg.expQ, nQ: msg.nQ, curQ: msg.curQ, gapLeft: msg.gapLeft, viewGapLeft: msg.viewGapLeft };
      if (!msg.busy && msg.done[0] + msg.done[1] > 0) s.lastUnitAt = w[i].at;
      if (!msg.busy && msg.stage === 0 && msg.done[0] > 0) s.localEndAt = w[i].at;
      if (msg.busy && msg.stage === 1 && s.wholeAt === undefined) s.wholeAt = w[i].at;
      if (DEBUG_LOD) (s.workLog ??= []).push({ i, ...w[i] });
      for (let k = 0; k < this.h.computeN; k++) if (!w[k]) return;
      if (s === this.h.cur && (!s.refresh || s.refresh.shown)) demandWork.value = w.slice(0, this.h.computeN);
      // (T-4220: a side job waited for this solve's time left)
      if (this.h.asides.asideWaitsLeft) { this.h.asides.asideWaitsLeft = false; this.h.asides.asideSoon(); }
      return;
    }
    if (msg.kind === "plan") {
      if (i === (s.lead ?? 0)) {
        s.solving = new Set(msg.solving.flat());
        if (s.refresh) s.refresh.solving = msg.solving.flat();
        if (!s.refresh || s.refresh.shown) demandSolving.value = new Set(msg.solving.flat());
        if (msg.ahead) s.ahead = { cities: msg.ahead, key: msg.ahead.join(",") };
        // (T-2459: the focus pool's final of the zone in view may already hold the clock's release)
        if (msg.ahead && s.focused) { this.h.bars.progress(); this.h.checkHold(); }
      }
      // T-1733: a worker that solves nothing locally first starts its whole solve at once, so the
      // local result can never be shown whole: the others go on too
      const plans = (s.localPlans ??= []);
      plans[i] = msg.local ?? 0;
      (s.ends ??= [])[i] = !!msg.final;
      const n = this.h.computeN, all = plans.slice(0, n);
      // T-3616: a network held while the plans came in: now it is known whether it goes at the local result
      if (all.filter((v) => v !== undefined).length === n && this.h.waiting && s === this.h.cur) setTimeout(() => { if (this.h.cur === s) this.flush(); }, 0);
      // (T-4220: a solve with no local stage, its own network solved aside)
      if (all.filter((v) => v !== undefined).length === n) this.h.asides.asideSoon();
      if (all.filter((v) => v !== undefined).length === n && all.some((v) => v > 0)) {
        if (all.some((v) => !v)) this.h.wholeGo(s, true);
        else {
          // T-2188: a city edit in every worker: the local results end the solve
          if (s.ends.slice(0, n).every(Boolean) && !perfOff("localEnd")) this.h.endLocal(s);
          if (s === this.h.cur && !s.barrier) {
            demandStep.value = { done: 0, of: 2 };
            demandScope.value = 0;
          }
        }
      }
      return;
    }
    if (msg.part) {
      // T-1543: a part of a period's origins: the period goes on once every part is in, added up,
      // unless its worker's own result came first
      s.memBytes[i] = msg.memBytes;
      // (T-3373 B stage 6: a local result's parts and an edit's step's apart from the cluster's whole ones)
      const ckey = msg.cluster ? (msg.cluster.local ? "local:" : "") + msg.cluster.cities.join(",") : "";
      const key = `${ckey}${msg.cluster?.step ? ":step" : ""}:${msg.summary[0]}:${msg.period}`;
      const m = (s.partsIn ??= new Map());
      const list = m.get(key) ?? [];
      m.set(key, list);
      list[msg.part[0]] = msg;
      if (list.filter(Boolean).length < msg.part[1]) return;
      m.delete(key);
      const round = msg.summary[0];
      const had = msg.cluster ? s.clusterRes?.get(ckey)?.byRound[round]?.[msg.period] : s.byRound[round]?.[msg.period];
      if (!had) this.receive(i, addParts(list, cityAt()));
      return;
    }
    if (msg.cluster) {
      // T-392: one cluster solved ahead of the rest: a round of it is shown once every period of it
      // is in. Its rounds land in order: with the barrier (T-402) no worker starts one before every
      // worker has the one before; after an edit only the last is sent.
      // (T-1733: a local result keyed apart from its cluster's whole one)
      const key = (msg.cluster.local ? "local:" : "") + msg.cluster.cities.join(",");
      const round = msg.summary[0];
      const m = (s.clusterRes ??= new Map());
      let e = m.get(key);
      if (!e) m.set(key, (e = { byRound: Array.from({ length: ROUNDS + 1 }, () => PERIODS.map(() => null)), published: -1 }));
      const res = e.byRound[round];
      // (T-1543: a worker's own result after the parts were shown changes nothing shown)
      if (!res || round <= e.published) return;
      res[msg.period] = msg;
      if (!res.every(Boolean)) {
        if ((msg.cluster.local || msg.cluster.step) && (round >= ROUNDS || round === EARLY_ROUND)) this.h.publishStep(s, e, res, msg.cluster, round);
        return;
      }
      if (round <= e.published) return;
      e.published = round;
      (e.roundAt ??= [])[round] = performance.now();
      if (round === EARLY_ROUND) e.steps = undefined;
      if (round > 0) e.byRound[round - 1] = [];
      if (round < ROUNDS && s.ahead?.key === key) for (const w of this.h.workers.slice(0, this.h.computeN)) w.postMessage({ kind: "go", version: s.version, round: round + 1, group: 0 } satisfies ToDemand);
      if (round >= ROUNDS) e.at = performance.now();
      this.h.publishCluster(s, res as Result[], msg.cluster, round);
      if (this.h.cacheShown()) this.h.asides.retireFocus(); // (T-2533)
      this.h.bars.progress();
      this.h.checkHold(); // T-421
      return;
    }
    const results = s.byRound[msg.summary[0]];
    // (T-1543: a worker's own result after the parts were shown changes nothing shown)
    if (!results || msg.summary[0] <= s.published) return;
    results[msg.period] = msg;
    (s.roundFirstAt ??= [])[msg.summary[0]] ??= performance.now();
    (s.periodMs[msg.period] ??= [])[msg.summary[0]] = msg.ms;
    if (msg.setupMs) s.setupMs[i] = msg.setupMs;
    s.memBytes[i] = msg.memBytes;
    // Never publish a mixture of population/period rounds: fast workers may be ahead.
    for (let round = s.published + 1; round <= ROUNDS; round++) {
      if (!s.byRound[round].every(Boolean)) break;
      s.results = s.byRound[round];
      s.published = round;
      (s.roundAt ??= [])[round] = performance.now();
      // T-4433: a round shown (a load's are) covers its zones, so a bare copy of one answers nothing from now on: on a phone,
      // whose one solving worker holds it too, it goes ahead of the next round, not after the final
      if (this.h.auxShared && s.showEstimates && !s.rough && round < ROUNDS) this.h.closeCovered(s);
      // T-327: every worker has the round, so the next may start
      if (round < ROUNDS) for (const w of this.h.workers.slice(0, this.h.computeN)) w.postMessage({ kind: "go", version: s.version, round: round + 1, group: s.ahead ? 1 : 0 } satisfies ToDemand);
      this.h.publish(s, round);
      if (round === ROUNDS && !s.rough) { this.h.refreshing = false; memoryResolve.value = false; this.h.lastStir = performance.now(); this.h.memSoon(); void this.h.measurePage(); }
      if (round > 0) s.byRound[round - 1] = []; // release previous typed-array snapshots
    }
    this.h.bars.progress();
    this.h.checkHold();
  }
}
