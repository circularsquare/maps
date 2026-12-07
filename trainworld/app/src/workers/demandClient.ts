// Main-thread side of the shared-world demand pool (T-116/T-117).
//
// - Loads only the packs a game needs (T-149): the regional market, the viewed city first, and
//   every city a built station can reach (workers/cityReach.ts); a city viewed later loads then.
//   A solve waits until every city it needs is open in every worker, so no constructed city's
//   riders are ever left out of a published result. Each worker owns its copy of every
//   population; the pool budget applies to the whole world, not each city.
// - T-325: a zone no station reaches, viewed or shown beside the view, opens `bare` in the aux
//   worker alone. Its city figures and bubbles come from there (no rail: walking and driving
//   only), no solve covers it and none is started for it. A station built within reach opens it
//   in every worker, and the solves cover it from then on. T-351: at startup the viewed zone's
//   pack is fetched before the network's reach is known; it opens bare if the reach is known by
//   the time it has downloaded and leaves the zone out, else in every worker. A new
//   game (`?new=1`) has no stations, so its reach is known at once and the viewed zone opens bare.
// - T-301: packs (and the market) nobody needs any more close in every worker (`sweep`).
// - Reports what it is loading (game/loading.ts `loadProgress`) and releases a loaded game's
//   clock hold once that game's network has its final result (HOLD_ROUND, T-347), or shows its
//   cached result (T-2560).
// - The day's five periods are split over the pool by index (worker i solves periods i, i + n,
//   ...). Each worker sends the free-flow estimate of all its periods first, then the crowding
//   rounds.
// - `submitNetwork` takes the clock worker's NetworkSnapshots (already debounced there, SPEC 6.5).
// - Never blocks: a newer network supersedes a running solve at the workers' next period
//   boundary; game/demand.ts keeps the last finished result until every period of the new one
//   has landed, then swaps it in whole (free flow first, again after each crowding round).

import { batch, effect } from "@preact/signals";
import { activeCity, cityById, HOME_CITY, viewedZone, worldFrameEpoch, type CityId } from "../game/cities";
import { footprintOf, servedShare } from "./cityReach";
import type { FrameSpec } from "../game/frame";
import { rushRun } from "../game/days";
import { display, marketOff, selection, shownDay, tool } from "../game/ui";
import {
  cityDemandViews,
  demandByDay,
  figuresKept,
  intercityDemand,
  mainDemandByDay,
  type DayDemand,
  demandStep,
  demandUpdating,
  marketComing,
  networkWorld,
  finalWorld,
  demandBehindFrom,
  demandView,
  setDemandQueries,
  setRowsSource,
  setEverydaySource,
  setZoneSource,
  demandSolving,
  focusZones,
  editsSettling,
  demandHeld,
} from "../game/demand";
import { DemandAside } from "./demandAside";
import { postAttractions } from "./demandAttractions";
import { periodsOfWorker } from "./demandPack";
import { ShownStore } from "./demandShown";
import { tracing } from "../game/freezeTrace";
import { startDemandTrace } from "./demandTrace";
import { addressLimited, demandMaxMemory, heapStep, memBudget, phoneLoad } from "./deviceMemory";
import { isMemoryFailure } from "../game/loadText";
import { watchPlayer } from "../game/playerAway";
import {
  endCardFull,
  gameLoadArmed,
  gameLoadSeq,
  viewFiguresIn,
  gameWait,
  loadComplete,
  loadFailed,
  loadProgress,
  lastStep,
  memoryResolve,
  onLoadStop,
  onLoadStuck,
  setDownloadProbe,
  setUnitQuietProbe,
  startup,
  takeGameLoadHold,
  zoneLoads,
} from "../game/loading";
import { clock } from "../game/clock";
import { PERIODS } from "../game/periods";
import { perfOff } from "../perfFlags";
import { nearbyZones, zonesLoadForView } from "../game/zones";
import { COARSE_SHARE, GB_PER_MTRIPS, LOD_COARSE, VIEW_SETTLE_MS } from "./demandLod";
import { DemandLod } from "./demandLodState";
import { world } from "../game/world";
import { trackZones } from "../game/trackZones";
import type { BareFigures, FromDemand, ToDemand } from "./demandProtocol";
import { SPLIT, SUM_FLAGS } from "./exactSum";
import { Holding, MARKET_UNIT, type SavedCosts } from "./demandPlan";
import type { Box } from "./demandClusters";
import { setMarketTripQuery, setTripQuery } from "../game/trip";
import type { NetworkSnapshot } from "./protocol";
import { borderRatios, bordersJson, bordersPending } from "../game/borderTable";
import { awaitFirstState, onFirstState } from "./clockClient";
import { CACHE_VERSION } from "./demandCache";
import { DemandProgress, type LoadJob } from "./demandProgress";
import { DemandQueries } from "./demandQueries";
import { ROUNDS, HOLD_ROUND, isMarket, setSolveWaves } from "./demandLoadModel";
import {
  coresMax,
  coresPicked,
  forgetPoolCap,
  forgetPoolCapAtLeave,
  keyOf,
  marketsOfWorkers,
  MEM_BASE,
  MEM_OTHER,
  MEM_WORKER,
  poolBytes,
  poolSize,
  rememberPoolCap,
  serviceFromSnapshot,
  shareCapped,
  solvingShare,
  STATE_HOLD_MS,
  UNIT_QUIET_FIRST_MS,
  UNIT_QUIET_SLACK,
  workersFor,
  type CoresEstimate,
  type Download,
  type LoadLog,
  type Reply,
  type Result,
  type Service,
  type Solve,
} from "./demandClientCores";
import { DemandClientCache } from "./demandClientCache";
import { DemandClientMemory } from "./demandClientMemory";
import { DemandClientPacks } from "./demandClientPacks";
import { DemandClientPublish } from "./demandClientPublish";
import { DemandClientSolve } from "./demandClientSolve";

export {
  coresMax,
  coresPicked,
  forgetPoolCap,
  forgetPoolCapAtLeave,
  marketsOfWorkers,
  poolBytes,
  poolSize,
  rememberPoolCap,
  workersFor,
  type CoresEstimate,
  type Download,
  type LoadLog,
  type Reply,
  type Result,
  type Service,
  type Solve,
};

export class DemandClient {
  /** The pool's workers that solve periods, then one more with none (`aux`, demand.worker.ts), except on a phone. */
  workers: Worker[] = [];
  computeN = 0;
  /** T-3932: the Cores slider's pick when the pool started (`coresPicked`): what this pool goes by until the next load,
   * whatever the slider says meanwhile */
  readonly picked = coresPicked();
  readonly newGame = NEW_GAME;
  /** T-4103: a phone's pool of one solving worker has no aux worker: worker 0 holds the zones open bare and answers
   * the aux worker's questions between its populations (65-80 MB less; never with `?split=1`) */
  auxShared = false;
  /** the worker that holds the zones open bare and answers the aux worker's questions */
  get auxAt(): number { return this.auxShared ? 0 : this.computeN; }
  periodsOf: number[][] = [];
  /** T-1607: the periods whose market each solving worker solves in a solve with the barrier */
  marketsOf: number[][] = [];
  marketsMsg(i: number) { const m = this.marketsOf[i] ?? []; return { markets: m, share: this.marketsOf.some((qs, j) => qs.join() !== this.periodsOf[j]?.join()) }; }
  /** each worker's periods for `n` solving workers (the aux worker none). T-3373 B (`?split=1`): every solving
   * worker solves every period of what it holds, the market with its cities (no T-1607 sharing) */
  dealPeriods(n: number) {
    const all = PERIODS.map((_, q) => q);
    this.periodsOf = [...Array.from({ length: n }, (_, i) => (this.holding ? all : periodsOfWorker(i, n))), []];
    this.marketsOf = this.holding ? this.periodsOf.slice(0, n) : marketsOfWorkers(n);
  }
  /** the aux worker's groups: each solving worker's periods (T-325); under the split one group of all */
  auxGroups(): number[][] {
    return this.holding ? [PERIODS.map((_, q) => q)] : this.periodsOf.slice(0, this.computeN);
  }

  // --- T-3373 B stage 3/8: who holds what (`?split=1`; `?split=all` and off: every worker) ---
  /** each unit's solving holders and per-period solvers under `?split=1`; null otherwise */
  holding: Holding | null = SPLIT === "plan" ? new Holding(1) : null;
  /** T-3373 B stage 8: accumulated market open ms and WASM delta on one worker during a load */
  mktOpenMs = 0;
  mktMem = 0;
  /** each city pack's cells' box (from a worker's `opened`), which workers not holding it join clusters by */
  boxes = new Map<CityId, Box>();
  /** each city pack's everyday purposes (from a solving worker's `opened`; the aux worker opens none) */
  kinds = new Map<CityId, number>();
  /** estimated WASM bytes for `unit` before its open is measured */
  estUnitMem(unit: string): number {
    if (unit === MARKET_UNIT) return 0.29 * 2 ** 30;
    const trips = cityById(unit as CityId)?.localTrips ?? 1;
    const scale = this.levels.levelFor(unit as CityId) === LOD_COARSE ? COARSE_SHARE : 1;
    return GB_PER_MTRIPS * (trips / 1e6) * scale * 2 ** 30;
  }
  /** per-worker and total-pool WASM room for `planHolding` on `n` solving workers */
  planRoom(n: number): { room: number; totalRoom: number } {
    const room = 3.5 * 2 ** 30 - MEM_BASE;
    const budget = memBudget();
    this.holding!.capped =shareCapped(this.picked);
    const totalRoom = shareCapped(this.picked)
      ? Math.max(0, solvingShare() * budget - n * (MEM_WORKER + MEM_BASE))
      : Math.max(2 * 2 ** 30, budget - MEM_OTHER - n * (MEM_WORKER + MEM_BASE));
    return { room, totalRoom };
  }
  /** a zone's cost for `holding` before its passes are measured: its local trips that `svc`'s stations can serve
   * (`servedShare`; all of them while its footprint or the network is not in) */
  guessTrips(id: CityId, svc: Service | null): number {
    const trips = cityById(id)?.localTrips ?? 1, f = svc && footprintOf(id);
    return f ? trips * servedShare(f, this.packs.nearOf(svc).ll) : trips;
  }
  /** the solving workers holding `item` (a zone, or "market:<id>"), placing it if it has no holder yet */
  solvingHolders(item: string): number[] {
    if (!this.holding) return Array.from({ length: this.computeN }, (_, i) => i);
    const unit = isMarket(item) ? MARKET_UNIT : item;
    return this.holding.holders(unit, isMarket(item) ? () => 1 : () => this.guessTrips(item as CityId, this.latest()), this.estUnitMem(unit));
  }
  /** solving workers already holding `item` (read-only; never places an unplaced/bare unit in `holding`) */
  placedHolders(item: string): readonly number[] {
    if (!this.holding) return Array.from({ length: this.computeN }, (_, i) => i);
    return this.holding.placedHolders(isMarket(item) ? MARKET_UNIT : item) ?? [];
  }
  /** the workers a solving item is posted to and must be acknowledged by: its solving holders (on a phone
   * with `auxShared`, worker 0 is also `auxAt`; on desktop the dedicated aux worker opens only near-screen zones) */
  holdersOf(item: string): number[] {
    return this.solvingHolders(item);
  }
  holds(i: number, item: string): boolean {
    return this.solvingHolders(item).includes(i);
  }

  /** every worker's bubble sums for a round of the newest solve, sent unasked (T-119): `version:round:city:day`; and
   * (T-4265) each zone's of the final it shows, until a newer final of it (`keepShownSums`) */
  pushed = new Map<string, { mask: number; sums: Float32Array; everyday: Float32Array | null }[]>();
  ready = 0;
  /** demand_periods() from the first worker: PERIOD_STRIDE numbers per period */
  periodTable: number[] = [];
  version = 0;
  cur: Solve | null = null;
  /** T-392: zones whose shown figures come from a cluster published ahead of a newer solve's final
   * (the version they came from); questions about them go to that solve */
  cityVersion = new Map<CityId, number>();
  /** a service waiting for the pool to start */
  waiting: { svc: Service; arrivedAt: number } | null = null;
  lastKey = "";
  /** T-2409: the edits' networks no final has covered yet, oldest first, with the game minute each came */
  uncovered: { svc: Service; minute: number }[] = [];
  readonly log: Solve[] = [];
  nextQuery = 1;
  pendingQueries = new Map<number, { left: number; replies: Reply[]; done: (r: Reply[]) => void; focus?: boolean }>();
  /** T-285: the last queries' timings (epoch ms): sent, and per reply its worker, when the worker
   * took it up, how long it took, when it landed here (window.twDemand.client.qlog, ?debug=1) */
  qlog: { id: number; kind: string; sent: number; replies: { w: number; start: number; ms: number; at: number }[] }[] = [];

  focusEpoch = 0;
  focusCity = activeCity.peek();
  private focusFrame = worldFrameEpoch.peek();
  /** T-260 `day_factors()` from the first worker: load factor per kind of day, purpose and
   * period, then each day's trip rate per purpose (sim/src/demand/days.rs) */
  dayTable: number[] = [];
  /** `airport_visitors()` from the first worker, for the questions */
  airportVisitors = 0;
  readonly start: { packMs?: number; postMs?: number; workers: { wasmMs: number; openMs: number; warmMs: number; memBytes: number; maxMemBytes?: number }[]; loads: LoadLog[] } = { workers: [], loads: [] };
  status = "loading";
  get failed() { return this.status.startsWith("failed"); }

  // --- what is loaded (T-149) ---
  /** city packs and the market ("market") being fetched or fetched */
  fetching = new Set<string>();
  downloads = new Map<string, Download>();
  /** workers that have opened each item, and the items every worker has opened */
  acks = new Map<string, number>();
  /** T-1174: the items each worker has acknowledged (`acks` counts each worker once, since a
   * replacement reopens what its worker held) and the workers that have reported `ready` */
  ackedBy: Set<string>[] = [];
  /** T-3373 B stage 8: closes from a between-solve re-deal held until a newer solve's final is on screen,
   * so questions about the solve on screen still reach its old holders (value = version of the solve before the re-deal) */
  pendingCloses: ({ ids: Map<CityId, number>; markets: Map<CityId, number> } | undefined)[] = [];
  isReady = new Set<number>();
  /** T-1195: workers that have opened each item inside a batch still opening (`packOpened`) */
  packAcks = new Map<string, number>();
  opened = new Set<string>();
  /** T-325: cities fetched to open bare (the aux worker only), and those open so, with their figures */
  fetchingBare = new Set<CityId>();
  /** T-5382 Stage 1: solved zones fetched/open in the dedicated aux worker (on or near screen only; unused when `auxShared`) */
  auxFetching = new Set<CityId>();
  auxOpen = new Set<CityId>();
  /** T-351: cities fetched before the reach was known, decided (bare or every worker) once downloaded */
  fetchingUndecided = new Set<CityId>();
  bareOpen = new Map<CityId, BareFigures>();
  /** T-301: the figures of zones open bare and closed since, still shown (no station reaches them) */
  bareKept = new Map<CityId, BareFigures>();
  /** T-4625: per zone, the solve whose figures shown could not be drawn (the zone's stations changed under a whole
   * solve running: no worker holds that layout); the zone's bubbles come from a bare copy until the solve shown changes */
  unreadable = new Map<CityId, number>();
  /** bytes of each item, the weight of its opening in the percentage */
  bytes = new Map<string, number>();
  onOpen: { item: string; f: (ok: boolean) => void }[] = [];
  onAuxOpen: { item: CityId; bareOk?: boolean; f: (ok: boolean) => void }[] = [];
  /** the load the percentage describes (LoadJob) */
  job: LoadJob | null = null;
  /** a loaded game's clock hold: released when this version has its first estimate */
  hold: { version?: number } | null = null;
  /** T-2560: the network of a cached result whose hold went at the cache, until its solve's final or a newer
   * network: that solve keeps the hold's barrier, and the levels of detail wait for it */
  cacheSolve: Service | null = null;
  /** T-421: a game load's zones still without their final after its card went at the view's */
  unsettled: Set<CityId> | null = null;
  /** T-2658: the world version each network was last given at */
  netWorld = new WeakMap<Service, number>();
  /** a network's place in the order networks came in (`submitNetwork`), for "the side job's network or a newer one" */
  netSeq = new WeakMap<Service, number>();
  private netCount = 0;
  /** T-2188: when the player's last edit reached the pool (`submitNetwork`), performance.now() */
  editAt = 0;
  /** solving workers that have sent `done` for the solve in hand */
  doneBy = new Set<number>();
  /** a solve after a worker change has not published its final yet: questions wait
   * for it, since the new worker holds no earlier result (`target`) */
  refreshing = false;
  /** T-3313: the last worker panic or replacement, for a feedback report */
  lastTrouble = "";
  /** T-3781: each worker's last message (when, its kind), and the barrier solve period it started and has not
   * sent the result of; the status a failure replaced */
  heard: ({ at: number; kind: string } | undefined)[] = [];
  inUnit: ({ version: number; round: number; period: number; at: number } | null | undefined)[] = [];
  /** T-4343: the longest period any worker has solved on this page, start to result, ms, and the solve the last one
   * to end was of */
  unitMsMax = 0;
  unitTimedIn = -1;
  private statusBefore = "";
  /** T-4220: the figures on screen as the solving workers hold them (`shown`), until a final replaces them */
  readonly shownSnap = new ShownStore();

  // --- Sub-controllers ---
  readonly levels = new DemandLod({
    knownReach: () => this.packs.knownReach(),
    withoutBroken: (ids) => this.packs.withoutBroken(ids),
    viewedSet: () => this.packs.viewedSet(),
    waiting: () => this.failed || this.packs.inGameLoad() || !!this.cacheSolve,
    clearSums: () => { this.queries.lastReg.clear(); this.queries.lastAir.clear(); },
    isOpen: (id) => this.opened.has(id),
    relevelable: (id) => this.opened.has(id) && this.fetching.has(id),
    reopen: (id) => {
      this.opened.delete(id);
      this.packs.unack(id);
      this.packAcks.delete(id);
      // (T-4265: the aux worker keeps its copy, fine at every level, and the cells come from it: only the squares, from a
      // solving worker's, go)
      if (this.auxShared) this.queries.dropCells(id);
      else this.queries.zsq.delete(id);
      this.packs.fetchCity(id, "full");
    },
    refineAside: () => this.asides.refineAside(),
  });

  readonly bars = new DemandProgress(this);
  readonly queries = new DemandQueries(this);
  readonly asides = new DemandAside(this);
  readonly cache = new DemandClientCache(this);
  readonly memCtrl = new DemandClientMemory(this);
  readonly packs = new DemandClientPacks(this, SAVED_GAME);
  readonly pub = new DemandClientPublish(this);
  readonly solver = new DemandClientSolve(this);

  // --- Forwarding properties and methods read by checks / debug / trace ---
  get asideLog() { return this.asides.asideLog; }
  get flog() { return this.asides.flog; }
  get fdlog() { return this.asides.fdlog; }
  get fopened() { return this.asides.fopened; }
  get fretiredAt() { return this.asides.fretiredAt; }
  get frefine() { return this.asides.frefine; }
  /** (the checks leave the focus solves out of the log by this) */
  get fversions() { return this.asides.fversions; }
  asidePlan() { return this.asides.asidePlan(); }
  aside() { return this.asides.aside(); }
  /** the last bar's parts: each step's expected ms and share done (window.twDemand.client.barParts with ?debug=1) */
  get barParts() { return this.bars.barParts; }
  get cacheWrites() { return this.cache.cacheWrites; }
  set cacheWrites(v: boolean) { this.cache.cacheWrites = v; }
  get cacheLog() { return this.cache.cacheLog; }
  get cacheLogs() { return this.cache.cacheLogs; }
  get aheadLog() { return this.cache.aheadLog; }
  get respawn() { return this.memCtrl.respawn; }
  get openFails() { return this.packs.openFails; }
  /** T-1223, `?debug=1`: the fine set and levels, for checks. */
  lodState() { return this.levels.lodState(); }
  /** (the t3239 check asks it through twDemand.client) */
  marketTrip(...a: Parameters<DemandQueries["marketTrip"]>) { return this.queries.marketTrip(...a); }
  latest(): Service | null { return this.waiting?.svc ?? this.cur?.svc ?? null; }
  knownReach() { return this.packs.knownReach(); }
  isOpen(item: string) { return this.packs.isOpen(item); }
  solveNeed(svc: Service | null) { return this.packs.solveNeed(svc); }
  flush(force = false) { this.solver.flush(force); }
  stationsAhead(frame: FrameSpec, xy: Float64Array, fine: string[] | null = null, built: string[][] | null = null, costs: SavedCosts | null = null) {
    this.packs.stationsAhead(frame, xy, fine, built, costs);
  }
  netAhead(key: string, saved: boolean) {
    if (!saved) this.cache.netAhead(key);
    else if (this.lastSnap) void this.cache.netSaved(key, this.lastSnap);
  }
  retryBroken() { this.packs.retryBroken(); }
  restartStuck() { return this.memCtrl.restartStuck(); }
  restartForSave() { this.memCtrl.restartForSave(); }
  memory() { return this.memCtrl.memory(); }
  running = () => this.memCtrl.running();
  capped = () => this.memCtrl.capped();
  autoCores() { return this.memCtrl.autoCores(); }
  coresEstimate(n: number) { return this.memCtrl.coresEstimate(n); }
  legsKey(zone: CityId = activeCity.peek()) { return this.pub.legsKey(zone); }
  oldestDownload() { return this.packs.oldestDownload(); }

  endJob() {
    this.job = null;
    this.bars.stopTick();
  }

  constructor(_city: string) {
    effect(() => { activeCity.value; worldFrameEpoch.value; this.syncFocus(); });
    // T-2045: a zone newly in view during a game load is solved first, in the focus pool
    effect(() => { activeCity.value; viewedZone.value; zonesLoadForView.value; this.asides.focusSoon(); });
    const n = (this.computeN = this.memCtrl.poolN = poolSize(this.picked));
    // the memory floor is recorded by an estimate, which only runs once Settings is open: also when the page goes
    const noteMem = () => { if (this.computeN > 0) this.memCtrl.coresEstimate(this.computeN); };
    document.addEventListener("visibilitychange", () => document.visibilityState === "hidden" && noteMem());
    watchPlayer();
    // T-2757: a restart put off until the player is away goes once the tab is hidden
    document.addEventListener("visibilitychange", () => { if (document.visibilityState === "hidden" && this.memCtrl.restartWaits) this.memCtrl.memSoon(0); });
    addEventListener("pagehide", noteMem);
    setSolveWaves(Math.ceil(PERIODS.length / n));
    // i18n-ignore: a stored name or a developer diagnostic
    if (new URLSearchParams(location.search).has("debug")) console.info(`demand workers: ${n} (threads ${navigator.hardwareConcurrency}, memory ${(navigator as { deviceMemory?: number }).deviceMemory ?? "not reported"})`);
    // (phones run 1 solving worker with a shared aux worker, T-4103: no split needed there)
    this.holding = this.holding && !(n === 1 && phoneLoad()) ? new Holding(n) : null;
    this.dealPeriods(n);
    // (a pool of one stays one: `growTo` grows to `poolN` at most)
    this.auxShared = n === 1 && phoneLoad() && !this.holding;
    for (let i = 0; i < n + (this.auxShared ? 0 : 1); i++) this.workers.push(this.spawn(i, i === 0 && n > 1));
    if (this.packs.viewHeld) setTimeout(() => this.packs.releaseView(), 10_000);
    const openRest = () => { if (!this.packs.stateHold) return; this.packs.stateHold = false; this.packs.aheadHold.release(); this.packs.releaseHeld(); this.packs.postMarkets(); };
    onFirstState(openRest);
    setTimeout(openRest, STATE_HOLD_MS);
    let loadSeen = gameLoadSeq.peek();
    effect(() => {
      if (gameLoadSeq.value === loadSeen) return;
      loadSeen = gameLoadSeq.peek();
      if (this.packs.stateHold) return;
      this.packs.stateHold = true;
      this.packs.held ??= [];
      awaitFirstState();
      onFirstState(openRest);
      setTimeout(openRest, STATE_HOLD_MS);
    });
    // the viewed city loads when it changes (a pan, the city buttons)
    effect(() => { activeCity.value; viewedZone.value; zonesLoadForView.value; this.packs.ensure(); });
    // and the zones beside it with bubbles on screen (T-276), once nothing waits on them
    effect(() => { nearbyZones.value; this.packs.ensure(); });
    // T-801: a selected zone's market opens for its partner bubbles
    // T-2453: and the zone the city view shows goes first after the zone in view
    // T-4501: and during a load the focus pool takes it once the zone in view has its first figures from it
    effect(() => { selection.value; this.selectedFirst(); if (this.loadSolveAhead()) this.levels.selectedInLoad(); this.packs.ensure(); this.levels.lodSoon(); this.asides.focusSoon(); queueMicrotask(() => this.pub.lengthsAhead()); });
    // T-1223: the zone in view goes fine once it has been in view VIEW_SETTLE_MS
    effect(() => {
      const id = viewedZone.value && zonesLoadForView.value ? activeCity.value : null;
      if (id === this.levels.viewAt.id) return;
      this.levels.viewAt = { id, at: Date.now() };
      this.levels.lodShown();
      this.levels.lodSoon(VIEW_SETTLE_MS + 50);
    });
    // T-2180: the level changes held while edits settled go at once after
    effect(() => { if (!editsSettling.value) this.levels.lodSoon(); });
    // T-4117: the player's setting changed: every open zone opens again at its new level
    let coarse = display.peek().coarseDemand;
    effect(() => { if (display.value.coarseDemand !== coarse) { coarse = display.peek().coarseDemand; this.levels.lodSwitched(); } });
    // T-1047: zones built track crosses open bare for their figures
    effect(() => { trackZones.value; this.packs.ensure(); });
    // T-351: a building tool picked in a game with no station readies the viewed zone for its solve
    effect(() => { tool.value; this.packs.prefetchViewed(); });
    // T-1373: a superholiday's rush days near or gone redo the shown views with them or without
    effect(() => { rushRun.value; this.pub.refreshDays(); });
    // T-4632: a new border table solves the network in hand again (the table is in the service); a game loading
    // instead reads it with its first network
    // (a network that arrived while the table was on its way waited for it: `borderHeld`, solved even in a game's load)
    let borders = bordersJson();
    effect(() => {
      const now = bordersJson(borderRatios.value);
      if (bordersPending.value) return;
      if (now === borders && !this.borderHeld) return;
      borders = now;
      const s = this.lastSnap, held = this.borderHeld;
      this.borderHeld = false;
      if (s) queueMicrotask(() => { if (held || !gameLoadArmed()) this.submitNetwork(s); });
    });
    // T-1904: the day shown and the zones with bubbles, for the sums a solve sends unasked
    effect(() => {
      const v = this.viewMsg();
      for (const w of this.workers) w.postMessage(v);
      this.asides.fpool?.postAll(v);
      this.asides.apool?.postAll(v);
    });
    // T-1533: a game load's first figures for the zone in view show the map behind the card
    effect(() => {
      const seq = gameLoadSeq.value;
      if (seq !== this.figSeq) { this.figSeq = seq; this.figDays = demandByDay.peek(); }
      // (zoomed out, or over dead space, no zone is in view: any figures of the load)
      const inView = !!viewedZone.value && zonesLoadForView.value;
      const days = demandByDay.value;
      if (days !== this.figDays && (inView ? cityDemandViews.value.has(activeCity.value) : !!days[0]?.view)) viewFiguresIn();
    });
  }

  private figSeq = -1;
  private figDays: unknown = null;
  /** T-1904: the `view` message for the day and zones on screen now (read in an effect) */
  viewMsg(): ToDemand {
    // (none with the bubbles off: Tokyo's take a worker about 0.3 s a round)
    return { kind: "view", day: shownDay.value, zones: display.value.commuters ? [activeCity.value, ...nearbyZones.value] : [] };
  }

  /** Worker `i`, its WASM started at once; packs follow as they arrive (T-149). Messages from a
   * worker replaced (T-1174) or retired (T-1205) since are dropped; the aux worker's index moves
   * when the pool shrinks. */
  spawn(i: number, warmEveryday: boolean): Worker {
    const n = this.computeN;
    const w = new Worker(new URL("./demand.worker.ts", import.meta.url), { type: "module" });
    const at = () => this.workers.indexOf(w);
    w.onmessage = (e: MessageEvent<FromDemand>) => { const j = at(); if (j >= 0) this.solver.receive(j, e.data); };
    // an uncaught WASM trap is a panic as `dead` reports one
    // (T-2478: a worker whose script did not download has an error with no message; T-2704: such a
    // worker, which never said anything, is tried again)
    let heard = false;
    w.addEventListener("message", () => { heard = true; }, { once: true });
    w.onerror = (e) => {
      const j = at();
      if (j < 0) return;
      if (!e.message && !heard) return this.memCtrl.scriptFailed(j);
      // i18n-ignore
      if (/RuntimeError|unreachable|recursive use of an object/.test(e.message ?? "") || isMemoryFailure(e.message ?? "")) this.memCtrl.workerDied(j, e.message);
      else this.fail(`worker ${j}: ${e.message || "its code could not be downloaded"}`); // i18n-ignore
    };
    w.onmessageerror = () => { const j = at(); if (j >= 0) this.fail(`worker ${j}: a message could not be read`); }; // i18n-ignore
    // T-325: the aux worker is told every solving worker's periods, for the zones it holds bare
    const msg: ToDemand = { kind: "init", packs: [], periods: this.periodsOf[i], ...(i < n ? this.marketsMsg(i) : {}), aux: i === n, warmEveryday, ...(i === n ? { groups: this.auxGroups() } : {}), ...(this.auxShared && i === 0 ? { bareToo: true, groups: this.auxGroups() } : {}), heapStep: heapStep(), maxMemory: demandMaxMemory(i === n), attractionsFollow: true, ...SUM_FLAGS };
    w.postMessage(msg);
    postAttractions(w);
    // T-3781, dev server only: `?debugStall=i` has worker i's first solve wait forever (a replacement does not)
    if (import.meta.env.DEV && Number(new URLSearchParams(location.search).get("debugStall") ?? -1) === i && !this.stallSent) {
      this.stallSent = true;
      w.postMessage({ kind: "debugPanic", when: "stall" } satisfies ToDemand);
    }
    return w;
  }
  private stallSent = false;

  /** T-318: a network is in hand and neither the view nor any station needs a pack: nothing to
   * load or solve. The clock's hold goes, and no card or status says "Loading data". A waiting
   * network with stations is still solved, with no pack (T-845): its lines carry nobody, and
   * without that solve they never get figures. */
  idle(): boolean {
    const svc = this.latest();
    return !!svc && this.packs.needed(svc)?.size === 0 && !this.waiting?.svc.stations.length;
  }

  settleIdle() {
    demandUpdating.value = false; // a waiting network stays: it is solved when the view or a station needs a pack
    marketComing.value = false;
    finalWorld.value = networkWorld.peek(); // (T-2658: nothing in it to solve)
    this.uncovered = [];
    demandBehindFrom.value = null;
    this.endJob();
    loadProgress.value = null;
    const held = !!this.hold || startup.peek() === "loading";
    this.hold = null;
    if (held) loadComplete();
    if (held && trackZones.peek().built.size) this.packs.ensure(); // T-1047
  }

  /** T-4343: the quiet the loading card's watchdog allows while a solving worker is inside a period: a worker says
   * nothing from a period's start to its result, and on a big save solved on one worker a period runs for minutes
   * (past 8 on a 0.4.6 player's laptop), so a quiet that long is the work. UNIT_QUIET_SLACK times the longest period
   * this page has timed once one of this solve's has ended (an earlier solve's may have taken a millisecond), else
   * UNIT_QUIET_FIRST_MS; 0 when no worker is inside one of this solve's. */
  unitQuietMs(): number {
    const v = this.cur?.version;
    if (!this.inUnit.some((u, i) => u && i < this.computeN && u.version === v)) return 0;
    return this.unitTimedIn === v ? UNIT_QUIET_SLACK * this.unitMsMax : UNIT_QUIET_FIRST_MS;
  }

  /** T-3313: where the pool stands, one line for a feedback report: the newest solve's age and how far it got,
   * the last step, the oldest download in flight and what is still being fetched (seconds) */
  diagnosis(): string {
    const now = performance.now(), s = (t: number | undefined) => (t === undefined ? "-" : Math.round((now - t) / 1000) + "s");
    const c = this.cur, v = demandView.peek(), oldest = this.packs.oldestDownload();
    const open = [...this.downloads].filter(([, d]) => d.end === undefined).map(([f, d]) => `${f} ${Math.round(d.got / 1024)}k ${s(d.at)}`);
    // T-3781: while round 0 is not published, the periods of it that came; each worker's last message and the
    // period it is in (a barrier solve's `unit` not yet ended by its result)
    const r0 = c && c.published < 0 ? c.byRound[0].map((r, q) => (r ? q : -1)).filter((q) => q >= 0) : null;
    const who = this.workers.map((_, k) => {
      const h = this.heard[k], u = this.inUnit[k];
      return `w${k} ${h ? `${h.kind} ${s(h.at)}` : "silent"}${u ? ` in r${u.round} p${u.period} ${s(u.at)}` : ""}`;
    });
    const parts = [
      `status ${this.status.slice(0, 120)}`,
      this.statusBefore ? `before ${this.statusBefore.slice(0, 60)}` : "", // i18n-ignore
      c ? `solve v${c.version} came ${s(c.arrivedAt)} ago, sent ${c.sentAt ? s(c.sentAt) : "not yet"}, rounds ${c.roundAt?.length ?? 0}, final ${c.results.every((r) => r) ? "yes" : "no"}` : "no solve", // i18n-ignore
      c ? `lines ${c.svc.lines.length}` : "", // i18n-ignore
      r0 ? `round 0 periods in ${r0.join(",") || "none"} of ${c!.byRound[0].length}` : "", // i18n-ignore
      who.join(", "),
      this.pausedSnap ? `network held while paused ${s(this.pausedAt)}` : "", // i18n-ignore
      `focus ${this.asides.fpool?.alive ? "on" : "off"}`, // i18n-ignore
      this.memCtrl.stuckRestarted ? `restarted when stuck ${s(this.memCtrl.stuckRestarted)} ago` : "", // i18n-ignore
      `shown v${v?.version ?? "-"}${v?.final ? " final" : ""}`, // i18n-ignore
      this.waiting ? `network waiting ${s(this.waiting.arrivedAt)}` : "", // i18n-ignore
      `step ${s(lastStep())} ago`, // i18n-ignore
      oldest === null ? "" : `oldest download ${s(oldest)}`, // i18n-ignore
      open.length ? `downloading ${open.slice(0, 6).join(", ")}` : "",
      `workers ${this.workers.length}, replaced ${this.memCtrl.respawns}`, // i18n-ignore
      this.lastTrouble ? `last trouble ${this.lastTrouble.slice(0, 200)}` : "", // i18n-ignore
      this.packs.failWhy.size ? `zones failed ${[...this.packs.failWhy].slice(0, 4).map(([z, w]) => `${z}: ${w.slice(0, 100)}`).join(" | ")}` : "", // i18n-ignore
    ];
    return parts.filter(Boolean).join("; ");
  }

  /** T-3314: while a network waits to be solved, when the pool last made progress (it came, or the last step),
   * performance.now(); else null (game/figuresStopped.ts) */
  stuckSince(): number | null {
    return this.waiting ? Math.max(this.waiting.arrivedAt, lastStep()) : null;
  }

  /** T-325: whether a load needs a solve to finish: at startup, in a game load's hold, or when a
   * city of it must be covered by the solves (not a zone opened bare) and has no figures on the map yet. */
  jobNeedsSolve(job: LoadJob): boolean {
    // (T-2552: and a game load whose network has not arrived: the network in hand is the last game's)
    if (job.startup || this.hold || (job.wait !== null && gameLoadArmed())) return true;
    const need = this.packs.solveNeed(this.latest());
    // T-4359: a city with figures shown (its bare ones: a zone opens bare first) is loaded once its packs are open. The solve
    // that takes it in is then an edit's, which publishes nothing before its final, so waiting on it would keep "Loading
    // data" up, its bar full, for a whole re-solve; the status tag says that wait is calculating trips.
    const shown = cityDemandViews.peek();
    return !need || job.cities.some((id) => need.has(id) && !shown.has(id));
  }

  newJob(atStartup: boolean): LoadJob {
    const now = performance.now(), w = gameWait();
    const held = !!this.hold || gameLoadArmed();
    return { items: [], cities: [], startup: atStartup, best: 0, since: held && w.since > 0 ? Math.min(w.since, now) : now, wait: held ? w.seq : null };
  }

  /**
   * A held game's figures are final (T-347): its network's solve has published HOLD_ROUND and the
   * viewed zone is open, so its figures show. A zone the solve covers has them from that round; a
   * zone open bare (T-325) from its opening, since they are final as they come (no station reaches
   * it: what any solve gives it). T-351: a bare start's solve covers no zone, only the market, and
   * lands within a second; its hold ends when the viewed zone's bare figures arrive.
   */
  private holdDone(): boolean {
    const s = this.cur;
    if (!this.hold || !s || this.hold.version !== s.version || this.waiting) return false;
    return this.viewHasFinal(s) && [...this.packs.viewedSet()].every((id) => this.packs.isOpen(id));
  }

  /** T-421: the zone in view has its final: the solve's, or its cluster's solved ahead (T-402). */
  viewHasFinal(s: Solve): boolean {
    if (s.rough) return false;
    if (s.published >= HOLD_ROUND) return true;
    const a = s.ahead, c = a && s.clusterRes?.get(a.key);
    // T-2459: with the city view's zone's cluster ahead of the zone in view's, the zone in view's
    // focus figures settled
    if (this.selectedAhead(s) && [...this.packs.viewedSet()].every((id) => focusZones.peek().get(id) && this.asides.fshown.get(id)?.s.svc === s.svc)) return true;
    return !!c && c.published >= HOLD_ROUND && [...this.packs.viewedSet()].every((id) => a.cities.includes(id));
  }

  /** T-2459: `s` solves the city view's zone's cluster ahead of the zone in view's */
  selectedAhead(s: Solve): boolean {
    const a = s.ahead, v = [...this.packs.viewedSet()];
    return !!s.focused && !!a && v.length > 0 && v.some((id) => !a.cities.includes(id));
  }

  /**
   * T-2560: a held game shows the cached result of its own network (T-328) and the zone in view has
   * figures: that network, whose hold may go now. The cache is the final of exactly this network, build
   * and packs, so the fresh final equals it; T-347 held the card through that solve for its lag.
   */
  private cacheDone(): Service | null {
    if (!this.hold || this.failed || !this.cache.cacheShown() || perfOff("cacheCard")) return null;
    const c = this.log.find((s) => s.version === CACHE_VERSION)?.svc;
    if (!c || this.latest() !== c) return null;
    const shown = cityDemandViews.peek();
    return [...this.packs.viewedSet()].every((id) => this.cache.cachedCities.has(id) || (this.packs.isOpen(id) && shown.has(id))) ? c : null;
  }

  /** A held game's network has its final result (T-347), or its zone in view has (T-421), or it shows
   * its network's cached result (T-2560): the clock runs. */
  checkHold() {
    if (this.hold && this.idle()) return this.settleIdle(); // T-318
    const done = this.holdDone(), cached = !done ? this.cacheDone() : null;
    if (done || cached) {
      this.hold = null;
      const s = this.cur;
      if (cached) {
        // the load ends with the card, unremembered: its time says nothing of a load without the cache
        this.cacheSolve = cached;
        this.endJob();
        if (clock?.held.peek()) endCardFull(loadProgress.peek()); // (T-2574)
        loadProgress.value = null;
        this.bars.zoneProgress();
      } else if (s && s.published < ROUNDS) {
        if (s.published < HOLD_ROUND) {
          const solving = demandSolving.peek();
          const aheadDone = s.ahead && (s.clusterRes?.get(s.ahead.key)?.published ?? -1) >= HOLD_ROUND ? new Set(s.ahead.cities) : null;
          const rest = s.cities.filter((id) => (solving?.has(id) ?? true) && !aheadDone?.has(id));
          if (rest.length) {
            this.unsettled = new Set(rest);
            // their bars start from their own solve's share (the card's load ended without them)
            for (const id of this.unsettled) this.bars.zonePlaces.delete(id);
          }
        }
        // the load in hand ends with the card: the other zones show their own bars (`zoneProgress`)
        this.endJob();
        loadProgress.value = null;
        this.bars.zoneProgress();
      }
      loadComplete();
      // the nearby zones' packs may load now (T-276), and those track crosses (T-1047)
      if (nearbyZones.peek().length || trackZones.peek().built.size) this.packs.ensure();
      this.packs.prefetchViewed(); // a building tool picked while the card was up (T-351)
      // T-1223: levels wait for a load's card; T-1733: and the load's own time is no zone's time left
      // alone (all of Japan's 17 minutes made 44 of 45 zones coarse the moment it ended)
      const now = Date.now();
      this.levels.touchFine(now);
      this.levels.lodSoon();
    }
  }

  /**
   * A change of focus ends the old city's cached answers and rejects its late replies. Checked by
   * every query as well as by the effect on `activeCity`: effects run in no useful order, so a view
   * that reacts to the same change could otherwise read the old city's cached cells (T-118: the
   * commuter bubbles showed New York's cells for a Philadelphia selection).
   */
  syncFocus() {
    const c = activeCity.peek();
    const frame = worldFrameEpoch.peek();
    if (c === this.focusCity && frame === this.focusFrame) return;
    this.focusFrame = frame;
    // T-1533: the zone now in view, if its pack waits to open in a worker, opens next there
    if (c !== this.focusCity && ((this.fetching.has(c) && !this.opened.has(c)) || (this.fetchingBare.has(c) && !this.bareOpen.has(c)))) for (const w of this.workers) w.postMessage({ kind: "first", id: c } satisfies ToDemand);
    this.focusCity = c;
    this.focusEpoch++;
    this.asides.wakeFocusAsks();
    this.queries.cellsP = null;
    this.queries.modesP = null;
    this.queries.purposeP.clear();
  }

  /** T-2453: a zone newly shown in the city view, if its pack waits to open in a worker, opens next
   * there after the zone in view's (the workers keep earlier `first` packs ahead of it) */
  private selectedFirst() {
    const c = this.packs.selectedZone();
    if (c === this.selFirst) return;
    this.selFirst = c;
    if (c && ((this.fetching.has(c) && !this.opened.has(c)) || (this.fetchingBare.has(c) && !this.bareOpen.has(c)))) for (const w of this.workers) w.postMessage({ kind: "first", id: c } satisfies ToDemand);
  }
  private selFirst: CityId | null = null;

  /** T-2458: a loading game's solve is yet to be sent (its packs and network on the way, no cached result shown) */
  private loadSolveAhead(): boolean {
    return !this.failed && !this.cacheSolve && (!!this.packs.ahead && !this.packs.ahead.arrived || !!this.hold && !!this.waiting);
  }

  /** Stop the pool; also called for a load that cannot finish for another reason (T-950). */
  fail(why: string, updated = false) {
    if (!this.status.startsWith("failed")) this.statusBefore = this.status;
    this.status = "failed: " + why;
    demandUpdating.value = false;
    marketComing.value = false;

    this.onOpen.splice(0).forEach(w => w.f(false));
    this.onAuxOpen.splice(0).forEach(w => w.f(false));
    for (const q of this.pendingQueries.values()) q.done([]);
    this.pendingQueries.clear();
    this.memCtrl.releaseRespawnWaits();
    this.endJob();
    this.hold = null;
    this.cacheSolve = null;
    this.asides.endFocus();
    this.asides.endAside();
    this.asides.dropSide();
    this.shownSnap.clear(this.version); // (T-4220)
    this.pushed.clear();
    zoneLoads.value = new Map();
    console.error("demand:", why);
    loadFailed(why, false, updated);
  }

  /** Questions waiting on a worker's answer end empty, as at a failure; the views ask again. */
  endQueries() {
    for (const q of this.pendingQueries.values()) q.done([]);
    this.pendingQueries.clear();
    this.queries.endRows();
    this.queries.modesP = null;
    this.queries.purposeP.clear();
    this.queries.aheadP.clear();
  }

  /** T-4220 (notes/T-4220.md, "Stage 7"): the figures every publish merges into and writes, the main pool's (with T-2045's
   * and T-2605's put in). What is shown is these with a side job's over them (`sideOver`), so a side job's figures never
   * become the main pool's and go the moment they stop being wanted. */
  mainDays: DayDemand[] = demandByDay.peek();
  get days(): DayDemand[] {
    return this.mainDays;
  }
  set days(days: DayDemand[]) {
    this.mainDays = days;
    // (T-4307: what is kept, money, points, achievements, stars and the boarding account, reads the main pool's alone)
    batch(() => {
      mainDemandByDay.value = days;
      demandByDay.value = this.asides.sideOver(days);
    });
  }

  /** T-1174, dev server only (`?debug=1`, `twDemand.client.debugPanic`): make worker `i` panic. */
  debugPanic(i = 0, when: "now" | "solve" = "now", oom = false) {
    if (import.meta.env.DEV) this.workers[i]?.postMessage({ kind: "debugPanic", when, oom } satisfies ToDemand);
  }

  /** Dev server only (`?debug=1`, `twDemand.client.debugRestart`): restart workers as `memCheck` does. */
  debugRestart(...workers: number[]) {
    if (import.meta.env.DEV) for (const i of workers) this.memCtrl.workerDied(i, "a test restart", true); // i18n-ignore
  }

  /** T-2410: `svc`'s stations on no line are `alone` now; whether that changed them (its reach is
   * then worked out again) */
  private setAlone(svc: Service, alone: Service["alone"]): boolean {
    if (JSON.stringify(svc.alone ?? []) === JSON.stringify(alone ?? [])) return false;
    if (alone) svc.alone = alone;
    else delete svc.alone;
    this.packs.clearReachCache(svc);
    return true;
  }

  /** the last network from the clock worker, solved again when the border table changes (T-4632) */
  private lastSnap: NetworkSnapshot | null = null;
  /** a network waits for the border table (the table is in the service, and its cached result is kept under the save's key with the borders) */
  private borderHeld = false;
  /** A network from the clock worker (T-025). */
  submitNetwork(snap: NetworkSnapshot) {
    this.lastSnap = snap;
    if (bordersPending.peek()) { this.borderHeld = true; return; }
    this.borderHeld = false;
    this.packs.releaseView();
    let svc = serviceFromSnapshot(snap);
    const key = keyOf(svc);
    if (this.pauseHolds(snap, key)) return;
    // the first network after a whole-game load is the one the clock waits for (T-149)
    const gameLoad = takeGameLoadHold();
    if (gameLoad) { this.hold = {}; this.packs.oldGameSwept = false; }
    if (gameLoad) memoryResolve.value = false; // (T-3868: a whole game's load is no solve again)
    if (gameLoad && this.packs.ahead) this.packs.ahead.arrived = true;
    if (gameLoad) this.cacheSolve = null;
    // T-1539: the network the loaded save works out, for the cache written for it; and the one a
    // cached result shown ahead of it was for: the same network is that very service
    const early = this.cache.early;
    this.cache.early = null;
    if (gameLoad && this.cache.loadKey && !this.cache.loadKey.svcKey) Object.assign(this.cache.loadKey, { svcKey: key, snapshot: snap });
    else if (gameLoad) this.cache.loadKey = null;
    if (early) this.cache.aheadLog = { at: performance.now(), same: early.key === key, shown: !!early.shown };
    if (early?.key === key) {
      this.setAlone(early.svc, svc.alone);
      svc = early.svc;
    } else if (early?.shown) this.cache.dropEarly(early.svc);
    // T-2658: the world as it is now is in this network (a world's state comes before the snapshot made after it)
    const wv = world.peek()?.version ?? -1;
    networkWorld.value = wv;
    // T-2849: demand that failed will solve nothing, so no edit waits on it
    if (this.failed) { finalWorld.value = wv; return; }
    if (key === this.lastKey) {
      const same = this.latest();
      if (same) this.netWorld.set(same, wv);
      if (same && !this.waiting && this.cur?.svc === same && demandView.peek()?.final && demandView.peek()?.version === this.cur.version) finalWorld.value = wv;
      // nothing demand reads changed: the solve in hand (or waiting) is the loaded game's; stations
      // built or removed on no line may reach other zones (T-2410)
      const held = this.latest();
      // (a game load of the network in hand: also what opened ahead of it, which `flush` left while it was on its way)
      if ((held && held !== svc && this.setAlone(held, svc.alone)) || gameLoad) this.packs.ensure();
      if (this.hold && !this.waiting) this.hold.version = this.cur?.version;
      if (gameLoad) figuresKept.value++;
      this.checkHold();
      return;
    }
    this.lastKey = key;
    this.netWorld.set(svc, wv);
    this.netSeq.set(svc, ++this.netCount); // (T-4220)
    // T-2560: an edit after the cache's card went is an edit like any other
    this.cacheSolve = null;
    this.memCtrl.lastStir = performance.now();
    if (!gameLoad) { this.editAt = this.memCtrl.lastStir; this.cache.noteEdit(); }
    if (gameLoad) this.uncovered = [];
    else this.uncovered.push({ svc, minute: clock.minute.peek() });
    if (this.uncovered.length > 50) this.uncovered.splice(1, 1); // (the oldest's minute is what counts)
    demandBehindFrom.value = this.uncovered[0]?.minute ?? null;
    // T-2045: the focus pool is a game load's; an edit's network ends it (T-4220: the side pool stays for the edit)
    if (!gameLoad) this.asides.endFocus();
    else { this.asides.endAside(); this.asides.dropSide(); if (svc.stations.length) this.asides.startFocus(); }
    if (gameLoad) { this.shownSnap.clear(this.version); this.pushed.clear(); } // (T-4220, T-4265: another game's figures)
    demandUpdating.value = true;
    demandStep.value = { done: 0, of: 1 }; // T-1790: no count until the solve's own steps are known
    // T-1223: a game loaded with no stations ahead makes its fine set afresh; an edit marks its zones
    const prev = this.latest();
    if (gameLoad && !this.packs.ahead) this.levels.lodReset(null);
    else if (!gameLoad && prev) this.levels.noteEdits(prev, svc);
    this.levels.lodSoon();
    // T-840: the game's own load replaces what loaded before its network was known; a game loaded while
    // the last one's bar is up starts the bar over (T-884: not the pick's own wait, which goes on)
    if (gameLoad && this.job) {
      const same = this.job.wait === gameWait().seq;
      this.job = { ...this.newJob(startup.peek() === "loading"), ...(same ? { best: this.job.best, anchor: this.job.anchor, since: this.job.since, shares: this.job.shares, viaCache: this.job.viaCache, cacheReadyAt: this.job.cacheReadyAt } : {}) };
    }
    this.send(svc, performance.now());
    this.asides.focusSoon();
    // T-328: a whole game's network: its last final result may be kept beside the save (shown
    // already if it was found ahead of the network, T-1539)
    if (this.hold && this.cache.cacheOn && !(early?.shown && svc === early.svc)) void this.cache.tryCache(svc);
    else if (this.hold && this.cache.cacheShown()) this.checkHold(); // (T-2560: shown ahead of the network)
  }

  // --- T-3427: edits made while paused, solved once the game runs ---
  private pausedSnap: NetworkSnapshot | null = null;
  private pausedAt = 0;
  private pauseWatch: (() => void) | null = null;

  /** Whether `snap` waits for the game to run ("Recalculate trips while paused" off and the game paused).
   * A game's own load never waits, nor a network demand reads the same as the one in hand. */
  private pauseHolds(snap: NetworkSnapshot, key: string): boolean {
    const waits = !display.peek().recalcWhilePaused && !clock.running.peek();
    if (!waits || gameLoadArmed() || this.failed || key === this.lastKey) {
      this.pausedSnap = null;
      demandHeld.value = false;
      return false;
    }
    if (!this.pausedSnap) this.pausedAt = performance.now();
    this.pausedSnap = snap;
    demandHeld.value = true;
    this.pauseWatch ??= effect(() => {
      if (!display.value.recalcWhilePaused && !clock.running.value) return;
      const s = this.pausedSnap;
      this.pausedSnap = null;
      demandHeld.value = false;
      // (outside the effect, so the solve's own signal reads are not tracked here)
      if (s) queueMicrotask(() => { if (!gameLoadArmed()) this.submitNetwork(s); });
    });
    return true;
  }

  /** Solve the current network again under a new version (timing runs). */
  resubmit() {
    if (this.cur) this.send(this.cur.svc, performance.now());
  }

  /** Solve `svc` once every city it needs is open (T-149); until then it waits, and the last
   * published result stays. */
  private send(svc: Service, arrivedAt: number) {
    this.waiting = { svc, arrivedAt };
    this.packs.ensure();
  }
}

let client: DemandClient | null = null;
/** T-3313: the pool's state for a feedback report ("" before it starts) */
export const demandDiagnosis = () => client?.diagnosis() ?? "";
export const demandStuckSince = () => client?.stuckSince() ?? null;
/** T-3329, T-3757: MB of WASM memory each solving worker and the aux worker hold; null before the pool starts */
export function demandWorkersWasmMB(): { solving: number[]; aux: number } | null {
  if (!client) return null;
  const m = client.memory();
  return { solving: m.filter((x) => !x.aux).map((x) => x.wasm), aux: m.filter((x) => x.aux).reduce((a, x) => a + x.wasm, 0) };
}
export const coresEstimate = (n: number): CoresEstimate | null => client?.coresEstimate(n) ?? null;
/** the solving workers running now, null before the pool starts */
export const coresRunning = (): number | null => client?.running() ?? null;
/** the solving workers running when memory holds the pool below what Auto or the player's pick asked for, else null */
export const coresCapped = (): number | null => client?.capped() ?? null;
/** the solving workers Auto gives: the game in hand's (`autoCores`), before one the device's */
export const coresAuto = (): number => client?.autoCores() ?? poolSize(null);
/** the slider's pick differs from the one the pool started with: it applies from the next load */
export const coresChanged = (): boolean => !!client && client.picked !== coresPicked();

/** T-351: the page starts a new game (`?new=1`, or the start menu's New game, T-677): no stations,
 * so the viewed zone opens bare from the start. */
let NEW_GAME = false;
/** T-899: the page opens a saved game (not a new one), whose own view the camera has yet to reach */
let SAVED_GAME = false;

/** Start the pool for a city. */
export function startDemand(city = HOME_CITY, newGame = false) {
  if (client) return client;
  NEW_GAME = newGame;
  SAVED_GAME = !newGame;
  const c = (client = new DemandClient(city));
  onLoadStop((why) => c.fail(why));
  onLoadStuck(() => c.restartStuck()); // T-3781
  setDownloadProbe(() => c.oldestDownload()); // T-2756
  setUnitQuietProbe(() => c.unitQuietMs()); // T-4343
  setTripQuery((from, to, purpose) => c.queries.trip(from, to, purpose)); // T-195
  setMarketTripQuery((end, cells, far, farGid, near) => c.queries.marketTrip(end, cells, far, farGid, near)); // T-866, T-885
  setRowsSource((key, place) => c.queries.corridorRows(key, place)); // T-2136
  setEverydaySource((place) => c.queries.everydayPartners(place)); // T-4610
  setZoneSource((place, x, y, max) => c.queries.zoneNear(place, x, y, max)); // T-4753
  setDemandQueries({ transfers: (members) => c.queries.transfers(members), platformTransfers: () => c.queries.platformTransfers(), cityCells: (city) => c.queries.cityCells(city), cellModes: (purpose, city, terminals) => c.queries.purposeModes(purpose ?? "all", city, terminals), stationRiders: (id, top, members) => c.queries.stationRiders(id, top, members), flows: (end, cells) => c.queries.flows(end, cells), intercitySelection: (end, cells, still) => c.queries.intercitySelection(end, cells, still), intercityStation: (id, members) => c.queries.intercityStation(id, members), tripLengths: (zone) => c.queries.tripLengths(zone), legsKey: (zone) => c.legsKey(zone), askedStale: (p) => c.queries.askedStale(p) });
  if (tracing()) startDemandTrace(c); // T-4206
  if (new URLSearchParams(location.search).get("debug") === "1") (window as any).twDemand = { addressLimited, poolSize, marketOff, cores: { max: coresMax, auto: coresAuto, running: coresRunning, changed: coresChanged, estimate: coresEstimate }, client: c, log: c.log, days: () => demandByDay.peek(), start: c.start, resubmit: () => c.resubmit(), view: () => demandView.peek(), cities: () => cityDemandViews.peek(), nearby: () => nearbyZones.peek(), intercity: () => intercityDemand.peek(), activeCity, cellModes: () => c.queries.cellModes(), stationRiders: (id: string) => c.queries.stationRiders(id), cityCells: () => c.queries.cityCells(), flows: (end: "home" | "work", cells: Uint32Array) => c.queries.flows(end, cells), intercitySelection: (end: "home" | "work", cells: Uint32Array) => c.queries.intercitySelection(end, cells), intercityStation: (id: string) => c.queries.intercityStation(id), transfers: (members: string[]) => c.queries.transfers(members), trip: (from: [number, number], to: [number, number], purpose?: number) => c.queries.trip(from, to, purpose), tripLengths: (zone?: CityId) => c.queries.tripLengths(zone) };
  return c;
}

/** T-889: a loading save's built stations (clockClient's onStationsAhead). */
export function stationsAhead(frame: FrameSpec, xy: Float64Array, fine: string[] | null = null, built: string[][] | null = null, costs: SavedCosts | null = null) {
  client?.stationsAhead(frame, xy, fine, built, costs);
}

/** T-1539: a loading save's network key (clockClient's onNetAhead); T-5453: `saved`, the game just written's. */
export function netAhead(key: string, saved = false) {
  client?.netAhead(key, saved);
}

/** Hand the clock worker's NetworkSnapshot to the pool (from clockClient's onNetworkSnapshot). */
export function submitNetwork(snap: NetworkSnapshot) {
  client?.submitNetwork(snap);
}

/** T-3869: a save that found no memory has the workers replaced (clockClient's onSaveRoom). */
export function saveRoom() {
  client?.restartForSave();
}

/** T-3628: try the packs that failed to download again now (the tab came back, the browser went online). */
export function retryPackDownloads() {
  client?.retryBroken();
}
