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

import { effect, untracked } from "@preact/signals";
import { inactiveCities, isInactive } from "../game/inactiveCities";
import { activeCity, HOME_CITY, viewedZone, type CityId } from "../game/cities";
import { rushRun } from "../game/days";
import { display, marketOff, selection, shownDay, tool } from "../game/ui";
import {
  cityDemandViews,
  demandByDay,
  intercityDemand,
  demandStep,
  demandUpdating,
  sentNetwork,
  submittedNetwork,
  networkSent,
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
  editsSettling,
  demandCovered,
  demandHeld,
} from "../game/demand";
import { DemandAside } from "./demandAside";
import { tracing } from "../game/freezeTrace";
import { startDemandTrace } from "./demandTrace";
import { addressLimited, phoneLoad } from "./deviceMemory";
import { watchPlayer } from "../game/playerAway";
import {
  endCardFull,
  gameLoadArmed,
  gameLoadSeq,
  gameWait,
  loadComplete,
  convertedAt,
  endConverting,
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
import { nearbyZones, zonesLoadForView } from "../game/zones";
import { VIEW_SETTLE_MS } from "./demandLod";
import { DemandLod } from "./demandLodState";
import { world } from "../game/world";
import { trackZones } from "../game/trackZones";
import type { ToDemand } from "./demandProtocol";
import { Holding, MARKET_UNIT, type SavedCosts } from "./demandPlan";
import { setMarketTripQuery, setTripQuery } from "../game/trip";
import type { NetworkSnapshot } from "./protocol";
import { borderRatios, bordersJson, bordersPending } from "../game/borderTable";
import { awaitFirstState, gameStamp, onFirstState } from "./clockClient";
import { CACHE_VERSION } from "./demandCache";
import { DemandProgress, type LoadJob } from "./demandProgress";
import { DemandQueries } from "./demandQueries";
import { ROUNDS, HOLD_ROUND, isMarket } from "./demandLoadModel";
import { loadFootprints } from "./cityReach";
import { flushZonesIn, onZonesIn } from "../game/zonePlace";
import {
  coresMax,
  coresPicked,
  keyOf,
  missingStationFootprints,
  poolBytes,
  poolSize,
  serviceFromSnapshot,
  STATE_HOLD_MS,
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
import { replaceSolve } from "./solveGot";

export {
  coresMax,
  coresPicked,
  poolBytes,
  poolSize,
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
  readonly newGame = NEW_GAME;
  /** T-4103: a phone's pool of one solving worker has no aux worker: worker 0 holds the zones open bare and answers
   * the aux worker's questions between its populations (65-80 MB less) */
  get auxShared(): boolean { return this.holding === null; }
  /** the worker that holds the zones open bare and answers the aux worker's questions */
  get auxAt(): number { return this.auxShared ? 0 : this.computeN; }

  /** Null only when the phone's single solver also answers auxiliary queries. */
  readonly holding: Holding | null;
  /** the solving workers holding `item` (a zone, or "market:<id>"), placing it if it has no holder yet */
  solvingHolders(item: string): number[] {
    if (!this.holding) return [0];
    const unit = isMarket(item) ? MARKET_UNIT : item;
    return this.holding.holders(unit, isMarket(item) ? () => 1 : () => this.packs.guessTrips(item as CityId, this.latest()), this.packs.estUnitMem(unit));
  }
  /** solving workers already holding `item` (read-only; never places an unplaced/bare unit in `holding`) */
  placedHolders(item: string): readonly number[] {
    if (!this.holding) return [0];
    return this.holding.placedHolders(isMarket(item) ? MARKET_UNIT : item) ?? [];
  }
  holds(i: number, item: string): boolean {
    return this.solvingHolders(item).includes(i);
  }

  version = 0;
  /** A previous game's final can stay on screen after the new game's load hold ends. */
  versionBeforeGame = 0;
  /** A whole calculation of this game has ended (`receive`): its final shows a little later (`daysOf`), so the view on
   * screen can't tell. False from the moment a game's network comes in. */
  gameSolved = false;
  private inHand: Solve | null = null;
  /** the newest solve sent, the only one of the main pool's that holds what its workers sent (`replaceSolve`) */
  get cur(): Solve | null { return this.inHand; }
  set cur(s: Solve | null) { this.inHand = replaceSolve(this.inHand, s); }
  /** a service waiting for the pool to start */
  waiting: { svc: Service; arrivedAt: number } | null = null;
  lastKey = "";
  readonly log: Solve[] = [];

  readonly start: { packMs?: number; postMs?: number; workers: { wasmMs: number; openMs: number; warmMs: number; memBytes: number; maxMemBytes?: number }[]; loads: LoadLog[] } = { workers: [], loads: [] };
  status = "loading";
  get failed() { return this.status.startsWith("failed"); }

  hold: { version?: number } | null = null;
  /** T-2560: the network of a cached result whose hold went at the cache, until its solve's final or a newer
   * network: that solve keeps the hold's barrier, and the levels of detail wait for it */
  cacheSolve: Service | null = null;
  private statusBefore = "";

  // --- Sub-controllers ---
  readonly levels = new DemandLod({
    knownReach: () => this.packs.knownReach(),
    withoutBroken: (ids) => this.packs.withoutBroken(ids),
    viewedSet: () => this.packs.viewedSet(),
    waiting: () => this.failed || this.packs.inGameLoad() || !!this.cacheSolve,
    refreshComes: () => this.pub.refreshComes(),
    flush: () => this.solver.flush(),
    isOpen: (id) => this.packs.opened.has(id),
    relevelable: (id) => this.packs.opened.has(id) && this.packs.fetching.has(id),
    reopen: (id) => {
      this.packs.opened.delete(id);
      this.packs.unack(id);
      this.packs.packAcks.delete(id);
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
  get frefine() { return this.asides.frefine; }
  /** (the checks leave the focus solves out of the log by this) */
  get fversions() { return this.asides.fversions; }
  get cacheWrites() { return this.cache.cacheWrites; }
  set cacheWrites(v: boolean) { this.cache.cacheWrites = v; }
  get cacheLog() { return this.cache.cacheLog; }
  get cacheLogs() { return this.cache.cacheLogs; }
  get respawn() { return this.memCtrl.respawn; }
  /** T-1223, `?debug=1`: the fine set and levels, for checks. */
  lodState() { return this.levels.lodState(); }
  latest(): Service | null { return this.waiting?.svc ?? this.cur?.svc ?? null; }
  netAhead(key: string, saved: boolean) {
    if (!saved) this.cache.netAhead(key);
    else if (this.lastSnap) void this.cache.netSaved(key, this.lastSnap);
  }
  /** A game's kept result shown before its lines were numbered is in the new numbers already. */
  linesNumbered(repair: boolean) { if (!this.cache.numbered(repair)) this.pub.putAway(); }
  memory() { return this.memCtrl.memory(); }
  running = () => this.memCtrl.running();
  capped = () => this.memCtrl.capped();

  constructor(_city: string) {
    effect(() => { activeCity.value; this.queries.syncFocus(); });
    effect(() => { activeCity.value; viewedZone.value; zonesLoadForView.value; this.asides.focusSoon(); });
    const n = (this.computeN = this.memCtrl.poolN = poolSize(this.memCtrl.picked));
    this.holding = n === 1 && phoneLoad() ? null : new Holding(n);
    // the memory floor is recorded by an estimate, which only runs once Settings is open: also when the page goes
    const noteMem = () => { if (this.computeN > 0) this.memCtrl.coresEstimate(this.computeN); };
    document.addEventListener("visibilitychange", () => document.visibilityState === "hidden" && noteMem());
    watchPlayer();
    // T-2757: a restart put off until the player is away goes once the tab is hidden
    document.addEventListener("visibilitychange", () => { if (document.visibilityState === "hidden" && this.memCtrl.restartWaits) this.memCtrl.memSoon(0); });
    addEventListener("pagehide", noteMem);
    // i18n-ignore: a stored name or a developer diagnostic
    if (new URLSearchParams(location.search).has("debug")) console.info(`demand workers: ${n} (threads ${navigator.hardwareConcurrency}, memory ${(navigator as { deviceMemory?: number }).deviceMemory ?? "not reported"})`);
    this.memCtrl.dealPeriods(n);
    // (a pool of one stays one: `growTo` grows to `poolN` at most)
    for (let i = 0; i < n + (this.auxShared ? 0 : 1); i++) this.workers.push(this.memCtrl.spawn(i, i === 0 && n > 1));
    if (this.packs.viewHeld) setTimeout(() => this.packs.releaseView(), 10_000);
    const openRest = () => { if (!this.packs.stateHold) return; this.packs.stateHold = false; this.packs.aheadHold.release(); this.packs.releaseHeld(); this.packs.postMarkets(); };
    onFirstState(openRest);
    setTimeout(openRest, STATE_HOLD_MS);
    let loadSeen = gameLoadSeq.peek();
    effect(() => {
      if (gameLoadSeq.value === loadSeen) return;
      loadSeen = gameLoadSeq.peek();
      this.asides.endFocus();
      this.packs.endKeeping(); // A game without stations sends no stationsAhead.
      untracked(() => this.packs.forgetFailures()); // another save asks for its own
      if (this.packs.stateHold) return;
      this.packs.stateHold = true;
      this.packs.held ??= [];
      awaitFirstState();
      onFirstState(openRest);
      setTimeout(openRest, STATE_HOLD_MS);
    });
    // (the list of inactive cities arrives after the load has begun)
    effect(() => { inactiveCities(); untracked(() => this.packs.forgetFailures(isInactive)); });
    // the viewed city loads when it changes (a pan, the city buttons)
    effect(() => { activeCity.value; viewedZone.value; zonesLoadForView.value; this.packs.ensure(); });
    // and the zones beside it with bubbles on screen (T-276), once nothing waits on them
    effect(() => { nearbyZones.value; this.packs.ensure(); });
    // T-801: a selected zone's market opens for its partner bubbles
    // T-2453: and the zone the city view shows goes first after the zone in view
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
    effect(() => { demandByDay.value; gameStamp.value; this.packs.noteMissing(); });
    // T-351: a building tool picked in a game with no station readies the viewed zone for its solve
    effect(() => { tool.value; this.packs.prefetchViewed(); });
    effect(() => {
      gameStamp.value;
      this.packs.clearAuxRetries();
      // A failed pool skips the load hold and never takes the new game's network.
      if (this.failed && this.pub.settled) this.pub.settled.day = null;
      this.pub.showSettled();
    });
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
      if (s) queueMicrotask(() => { if (this.lastSnap === s && (held || !gameLoadArmed())) this.submitNetwork(s); });
    });
    // T-6525: when zone boundaries arrive or recover, re-submit the last network so station zones settle
    onZonesIn(() => {
      const s = this.lastSnap;
      if (s && !gameLoadArmed()) queueMicrotask(() => { if (this.lastSnap === s && !gameLoadArmed()) this.submitNetwork(s); });
    });
    // T-1904: the day shown and the zones with bubbles, for the sums a solve sends unasked
    effect(() => {
      const v = this.viewMsg();
      for (const w of this.workers) w.postMessage(v);
      this.asides.fpool?.send(v);
    });
  }

  /** T-1904: the `view` message for the day and zones on screen now (read in an effect) */
  viewMsg(): ToDemand {
    // (none with the bubbles off: Tokyo's take a worker about 0.3 s a round)
    return { kind: "view", day: shownDay.value, zones: display.value.commuters ? [activeCity.value, ...nearbyZones.value] : [] };
  }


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
    const svc = this.latest()!;
    finalWorld.value = this.pub.netWorld.get(svc) ?? -1;
    if (sentNetwork.peek()?.svc !== svc) networkSent(svc, -1);
    this.pub.uncovered = [];
    demandBehindFrom.value = null;
    this.bars.endJob();
    this.bars.endTrips();
    loadProgress.value = null;
    const held = !!this.hold || startup.peek() === "loading";
    this.hold = null;
    if (held) loadComplete();
    if (held && trackZones.peek().built.size) this.packs.ensure(); // T-1047
  }


  /** T-3313: where the pool stands, one line for a feedback report: the newest solve's age and how far it got,
   * the last step, the oldest download in flight and what is still being fetched (seconds) */
  diagnosis(): string {
    const now = performance.now(), s = (t: number | undefined) => (t === undefined ? "-" : Math.round((now - t) / 1000) + "s");
    const c = this.cur, v = demandView.peek(), oldest = this.packs.oldestDownload();
    const open = [...this.packs.downloads].filter(([, d]) => d.end === undefined).map(([f, d]) => `${f} ${Math.round(d.got / 1024)}k ${s(d.at)}`);
    // T-3781: while round 0 is not published, the periods of it that came; each worker's last message and the
    // period it is in (a barrier solve's `unit` not yet ended by its result)
    const r0 = c && c.published < 0 ? c.got.byRound[0].map((r, q) => (r ? q : -1)).filter((q) => q >= 0) : null;
    const who = this.workers.map((_, k) => {
      const h = this.solver.heard[k], u = this.solver.inUnit[k];
      return `w${k} ${h ? `${h.kind} ${s(h.at)}` : "silent"}${u ? ` in r${u.round} p${u.period} ${s(u.at)}` : ""}`;
    });
    const parts = [
      `status ${this.status.slice(0, 120)}`,
      this.statusBefore ? `before ${this.statusBefore.slice(0, 60)}` : "", // i18n-ignore
      c ? `solve v${c.version} came ${s(c.arrivedAt)} ago, sent ${c.sentAt ? s(c.sentAt) : "not yet"}, rounds ${c.roundAt?.length ?? 0}, final ${c.got.results.every((r) => r) ? "yes" : "no"}` : "no solve", // i18n-ignore
      c ? `lines ${c.svc.lines.length}` : "", // i18n-ignore
      r0 ? `round 0 periods in ${r0.join(",") || "none"} of ${c!.got.byRound[0].length}` : "", // i18n-ignore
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
      this.memCtrl.lastTrouble ? `last trouble ${this.memCtrl.lastTrouble.slice(0, 200)}` : "", // i18n-ignore
      this.packs.failWhy.size ? `zones failed ${[...this.packs.failWhy].slice(0, 4).map(([z, w]) => `${z}: ${w.slice(0, 100)}`).join(" | ")}` : "", // i18n-ignore
    ];
    return parts.filter(Boolean).join("; ");
  }

  /** T-3314: while a network waits to be solved, when the pool last made progress (it came, or the last step),
   * performance.now(); else null (game/figuresStopped.ts) */
  stuckSince(): number | null {
    return this.waiting ? Math.max(this.waiting.arrivedAt, lastStep()) : null;
  }

  /** T-7172: fixed-word English description of what the demand pool is waiting on (game/figuresStopped.ts) */
  quietWhat(): string {
    if (this.packs.oldestDownload() !== null) return "waiting on a download"; // i18n-ignore
    let solving = false;
    let newest: { at: number; kind: string } | undefined;
    for (let k = 0; k < this.workers.length; k++) {
      if (this.solver.inUnit[k]) solving = true;
      const h = this.solver.heard[k];
      if (h && (!newest || h.at > newest.at)) newest = h;
    }
    if (solving) return newest ? `worker in a solve, last message ${newest.kind}` : "worker in a solve"; // i18n-ignore
    if (newest) return `workers idle, last message ${newest.kind}`; // i18n-ignore
    return "workers silent"; // i18n-ignore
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
    return !need || job.cities.some((id) => need.has(id) && this.pub.unsettledZone(id));
  }

  newJob(atStartup: boolean): LoadJob {
    const now = performance.now(), w = gameWait();
    const held = !!this.hold || gameLoadArmed();
    return { items: [], cities: [], startup: atStartup, best: 0, since: held && w.since > 0 ? Math.min(Math.max(w.since, convertedAt()), now) : now, wait: held ? w.seq : null };
  }

  /**
   * A held game's figures are final (T-347): its network's solve has published HOLD_ROUND (an edit waiting behind it
   * or not) and the viewed zone is open, so its figures show. A zone the solve covers has them from that round; a
   * zone open bare (T-325) from its opening, since they are final as they come (no station reaches
   * it: what any solve gives it). T-351: a bare start's solve covers no zone, only the market, and
   * lands within a second; its hold ends when the viewed zone's bare figures arrive.
   */
  private holdDone(): boolean {
    const s = this.cur;
    if (!this.hold || !(this.gameSolved || (s && this.hold.version === s.version && this.viewHasFinal(s)))) return false;
    return [...this.packs.viewedSet()].every((id) => this.packs.isOpen(id));
  }

  /** Only an estimate filling a gap in a shown cache can help dismiss the card. */
  canEstimateZone(pool: "main" | "focus"): boolean {
    return !this.hold || (pool === "main" && this.cache.cacheShown());
  }

  /** T-421: the zone in view has its final: the solve's, or its cluster's solved ahead (T-402). */
  viewHasFinal(s: Solve): boolean {
    if (s.rough) return false;
    if (s.published >= HOLD_ROUND) return true;
    const a = s.ahead, c = a && s.got.clusterRes?.get(a.key);
    // T-2459: with the city view's zone's cluster ahead of the zone in view's, the zone in view's
    // focus figures settled
    if (this.selectedAhead(s) && [...this.packs.viewedSet()].every((id) => this.asides.focusFinal(id, s.svc))) return true;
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
    if (!this.hold || this.failed || !this.cache.cacheShown()) return null;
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
        this.bars.endJob();
        if (clock?.held.peek()) endCardFull(loadProgress.peek()); // (T-2574)
        loadProgress.value = null;
        this.bars.zoneProgress();
      } else if (s && s.published < ROUNDS) {
        if (!this.gameSolved && s.published < HOLD_ROUND) {
          const solving = demandSolving.peek();
          const aheadDone = s.ahead && (s.got.clusterRes?.get(s.ahead.key)?.published ?? -1) >= HOLD_ROUND ? new Set(s.ahead.cities) : null;
          const rest = s.cities.filter((id) => (solving?.has(id) ?? true) && !aheadDone?.has(id));
          if (rest.length) this.pub.unsettled = new Set(rest);
        }
        // the load in hand ends with the card: the other zones show their own bars (`zoneProgress`)
        this.bars.rememberLoad();
        this.bars.endJob();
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


  /** T-2453: a zone newly shown in the city view, if its pack waits to open in a worker, opens next
   * there after the zone in view's (the workers keep earlier `first` packs ahead of it) */
  private selectedFirst() {
    const c = this.packs.selectedZone();
    if (c === this.selFirst) return;
    this.selFirst = c;
    if (c && ((this.packs.fetching.has(c) && !this.packs.opened.has(c)) || (this.packs.fetchingBare.has(c) && !this.packs.bareOpen.has(c)))) for (const w of this.workers) w.postMessage({ kind: "first", id: c } satisfies ToDemand);
  }
  private selFirst: CityId | null = null;

  /** T-2458: a loading game's solve is yet to be sent (its packs and network on the way, no cached result shown) */
  private loadSolveAhead(): boolean {
    return !this.failed && !this.cacheSolve && (!!this.packs.ahead && !this.packs.ahead.arrived || !!this.hold && this.hold.version === undefined);
  }

  /** Stop the pool; also called for a load that cannot finish for another reason (T-950). */
  fail(why: string, updated = false, report?: string) {
    this.packs.clearAuxRetries();
    this.packs.endKeeping();
    if (!this.status.startsWith("failed")) this.statusBefore = this.status;
    this.status = "failed: " + why;
    demandUpdating.value = false;
    marketComing.value = false;

    this.packs.onOpen.splice(0).forEach(w => w.f(false));
    this.packs.onAuxOpen.splice(0).forEach(w => w.f(false));
    this.packs.onBareOpen.splice(0).forEach(w => w.f(false));
    for (const q of this.queries.pendingQueries.values()) q.done([]);
    this.queries.pendingQueries.clear();
    this.memCtrl.releaseRespawnWaits();
    this.bars.endJob();
    this.bars.endTrips();
    this.hold = null;
    this.cacheSolve = null;
    this.asides.endFocus();
    this.pub.pushed.clear();
    zoneLoads.value = new Map();
    console.error("demand:", why);
    loadFailed(why, false, updated, report);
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
    // A retry after borders or zones arrive can see a newer world than the one that sent this snapshot.
    if (snap !== this.lastSnap) networkWorld.value = world.peek()?.version ?? -1;
    this.lastSnap = snap;
    if (bordersPending.peek()) { this.borderHeld = true; return; }
    this.borderHeld = false;
    // T-6525: settle each station's zone before packing its fare scales into the service
    const missing = missingStationFootprints(snap);
    if (missing.length) {
      const stamp = gameStamp.peek(), seq = gameLoadSeq.peek(), armed = gameLoadArmed();
      void loadFootprints(missing).then(() => {
        flushZonesIn();
        if (this.lastSnap === snap && gameStamp.peek() === stamp && gameLoadSeq.peek() === seq && (armed || !gameLoadArmed())) this.submitNetwork(snap);
      });
      return;
    }
    this.packs.releaseView();
    let svc = serviceFromSnapshot(snap);
    const key = keyOf(svc);
    const changed = key !== this.lastKey;
    const paused = this.pauseHolds(snap, changed);
    // A fare edit can keep the world version. Its old final must never look settled between signals.
    if (changed && !paused && !this.failed) demandUpdating.value = true;
    if (snap.upTo !== undefined) demandCovered(snap.upTo);
    if (paused) return;
    // the first network after a whole-game load is the one the clock waits for (T-149)
    const gameLoad = takeGameLoadHold();
    if (gameLoad) endConverting();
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
    const wv = networkWorld.peek();
    const shownAhead = early?.key === key && !!early.shown;
    // (never emptied for the network they are of: it starts no solve, so nothing would replace them)
    this.pub.judgeAway(!changed);
    // T-2849: demand that failed will solve nothing, so no edit waits on it
    if (this.failed) { finalWorld.value = wv; return; }
    this.bars.network(gameLoad, changed);
    const game = gameStamp.peek();
    if (!changed) {
      const same = this.latest();
      if (same) this.pub.netWorld.set(same, wv);
      if (same && submittedNetwork.peek()?.game !== game) {
        submittedNetwork.value = { game, svc: same };
        const sent = sentNetwork.peek();
        if (sent?.svc === same) networkSent(same, sent.version);
      }
      if (this.idle() || (same && !this.waiting && this.cur?.svc === same && demandView.peek()?.final && (this.cur.refused || demandView.peek()?.version === this.cur.version))) finalWorld.value = wv;
      // nothing demand reads changed: the solve in hand (or waiting) is the loaded game's; stations
      // built or removed on no line may reach other zones (T-2410)
      const held = this.latest();
      // (a game load of the network in hand: also what opened ahead of it, which `flush` left while it was on its way)
      if ((held && held !== svc && this.setAlone(held, svc.alone)) || gameLoad) this.packs.ensure();
      if (this.hold && !this.waiting) this.hold.version = this.cur?.version;
      this.pub.showSettled();
      this.checkHold();
      return;
    }
    this.lastKey = key;
    submittedNetwork.value = { game, svc };
    this.pub.netWorld.set(svc, wv);
    // T-2560: an edit after the cache's card went is an edit like any other
    this.cacheSolve = null;
    this.memCtrl.lastStir = performance.now();
    if (!gameLoad) { this.pub.editAt = this.memCtrl.lastStir; this.cache.noteEdit(); }
    if (gameLoad) this.pub.uncovered = [];
    else this.pub.uncovered.push({ svc: new WeakRef(svc), minute: clock.minute.peek() });
    if (this.pub.uncovered.length > 50) this.pub.uncovered.splice(1, 1); // (the oldest's minute is what counts)
    demandBehindFrom.value = this.pub.uncovered[0]?.minute ?? null;
    if (gameLoad) {
      this.versionBeforeGame = this.version;
      sentNetwork.value = null;
      this.gameSolved = false;
      this.pub.pushed.clear();
    } else this.asides.endFocus();
    demandStep.value = { done: 0, of: 1 }; // T-1790: no count until the solve's own steps are known
    // T-1223: a game loaded with no stations ahead makes its fine set afresh; an edit marks its zones
    const prev = this.latest();
    if (gameLoad && !this.packs.ahead) this.levels.lodReset(null);
    else if (!gameLoad && prev) this.levels.noteEdits(prev, svc);
    this.levels.lodSoon();
    // T-840: the game's own load replaces what loaded before its network was known; a game loaded while
    // the last one's bar is up starts the bar over (T-884: not the pick's own wait, which goes on)
    const job = this.bars.job;
    if (gameLoad && job) {
      // (a conversion's own bar ended with the network: the normal card starts fresh, `newJob`)
      const same = job.wait === gameWait().seq && !convertedAt();
      this.bars.job = { ...this.newJob(startup.peek() === "loading"), ...(same ? { best: job.best, anchor: job.anchor, since: job.since } : {}) };
    }
    this.send(svc, performance.now());
    this.pub.showSettled();
    this.asides.focusSoon();
    // T-328: a whole game's network: its last final result may be kept beside the save (shown
    // already if it was found ahead of the network, T-1539)
    if (this.hold && this.cache.cacheOn && !shownAhead) void this.cache.tryCache(svc);
    else if (this.hold && this.cache.cacheShown()) this.checkHold(); // (T-2560: shown ahead of the network)
  }

  // --- T-3427: edits made while paused, solved once the game runs ---
  private pausedSnap: NetworkSnapshot | null = null;
  private pausedAt = 0;
  private pauseWatch: (() => void) | null = null;

  /** Whether `snap` waits for the game to run ("Recalculate trips while paused" off and the game paused).
   * A game's own load never waits, nor a network demand reads the same as the one in hand. */
  private pauseHolds(snap: NetworkSnapshot, changed: boolean): boolean {
    const waits = !display.peek().recalcWhilePaused && !clock.running.peek();
    if (!waits || gameLoadArmed() || this.failed || !changed) {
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
      if (s) queueMicrotask(() => { if (this.lastSnap === s && !gameLoadArmed()) this.submitNetwork(s); });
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
export const travelQueries = () => client?.queries;
/** T-3313: the pool's state for a feedback report ("" before it starts) */
export const demandDiagnosis = () => client?.diagnosis() ?? "";
export const demandStuckSince = () => client?.stuckSince() ?? null;
export const demandQuietWhat = () => client?.quietWhat() ?? "pool not started"; // i18n-ignore
/** T-3329, T-3757: MB of WASM memory each solving worker and the aux worker hold; null before the pool starts */
export function demandWorkersWasmMB(): { solving: number[]; aux: number } | null {
  if (!client) return null;
  const m = client.memory();
  return { solving: m.filter((x) => !x.aux).map((x) => x.wasm), aux: m.filter((x) => x.aux).reduce((a, x) => a + x.wasm, 0) };
}
export const coresEstimate = (n: number): CoresEstimate | null => client?.memCtrl.coresEstimate(n) ?? null;
/** the solving workers running now, null before the pool starts */
export const coresRunning = (): number | null => client?.running() ?? null;
/** the solving workers running when memory holds the pool below what Auto or the player's pick asked for, else null */
export const coresCapped = (): number | null => client?.capped() ?? null;
/** the solving workers Auto gives: the game in hand's (`autoCores`), before one the device's */
export const coresAuto = (): number => client?.memCtrl.autoCores() ?? poolSize(null);
/** the slider's pick differs from the one the pool started with: it applies from the next load */
export const coresChanged = (): boolean => !!client && client.memCtrl.picked !== coresPicked();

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
  onLoadStop((why, report) => c.fail(why, false, report));
  onLoadStuck(() => c.memCtrl.restartStuck()); // T-3781
  setDownloadProbe(() => c.packs.oldestDownload()); // T-2756
  setUnitQuietProbe(() => c.solver.unitQuietMs()); // T-4343
  setTripQuery((from, to, purpose, known) => c.queries.trip(from, to, purpose, known)); // T-195
  setMarketTripQuery((end, cells, far, farGid, near) => c.queries.marketTrip(end, cells, far, farGid, near)); // T-866, T-885
  setRowsSource((key, place) => c.queries.corridorRows(key, place)); // T-2136
  setEverydaySource((place) => c.queries.everydayPartners(place)); // T-4610
  setZoneSource((place, x, y, max) => c.queries.zoneNear(place, x, y, max)); // T-4753
  setDemandQueries({ transfers: (members) => c.queries.transfers(members), platformTransfers: () => c.queries.platformTransfers(), cityCells: (city) => c.queries.cityCells(city), cellModes: (purpose, city, terminals) => c.queries.purposeModes(purpose ?? "all", city, terminals), firstModes: (purpose, city) => c.queries.firstModes(purpose, city), bubblesDone: (city) => c.packs.bubbleCopyDone(city), stationRiders: (id, top, members) => c.queries.stationRiders(id, top, members), flows: (end, cells) => c.queries.flows(end, cells), intercitySelection: (end, cells, still) => c.queries.intercitySelection(end, cells, still), intercityStation: (id, members) => c.queries.intercityStation(id, members), tripLengths: (zone) => c.queries.tripLengths(zone), legsKey: (zone) => c.pub.legsKey(zone), askedStale: (p) => c.queries.askedStale(p), solving: () => !c.failed && c.memCtrl.solving() });
  if (tracing()) startDemandTrace(c); // T-4206
  if (new URLSearchParams(location.search).get("debug") === "1") (window as any).twDemand = { addressLimited, poolSize, marketOff, cores: { max: coresMax, auto: coresAuto, running: coresRunning, changed: coresChanged, estimate: coresEstimate }, client: c, log: c.log, days: () => demandByDay.peek(), start: c.start, resubmit: () => c.resubmit(), view: () => demandView.peek(), cities: () => cityDemandViews.peek(), nearby: () => nearbyZones.peek(), intercity: () => intercityDemand.peek(), activeCity, cellModes: () => c.queries.cellModes(), stationRiders: (id: string) => c.queries.stationRiders(id), cityCells: () => c.queries.cityCells(), flows: (end: "home" | "work", cells: Uint32Array) => c.queries.flows(end, cells), intercitySelection: (end: "home" | "work", cells: Uint32Array) => c.queries.intercitySelection(end, cells), intercityStation: (id: string) => c.queries.intercityStation(id), transfers: (members: string[]) => c.queries.transfers(members), trip: (from: [number, number], to: [number, number], purpose?: number) => c.queries.trip(from, to, purpose), tripLengths: (zone?: CityId) => c.queries.tripLengths(zone) };
  return c;
}

/** T-889: a loading save's built stations and its lines' stops (clockClient's onStationsAhead). */
export function stationsAhead(xy: Float64Array, lines: number[][], fine: string[] | null = null, built: string[][] | null = null, costs: SavedCosts | null = null) {
  client?.packs.stationsAhead(xy, lines, fine, built, costs);
}

/** T-1539: a loading save's network key (clockClient's onNetAhead); T-5453: `saved`, the game just written's. */
export function netAhead(key: string, saved = false) {
  client?.netAhead(key, saved);
}

/** The game's lines are about to be numbered again (clockClient's onLinesNumbered). */
export function linesNumbered(repair: boolean) {
  client?.linesNumbered(repair);
}

/** Hand the clock worker's NetworkSnapshot to the pool (from clockClient's onNetworkSnapshot). */
export function submitNetwork(snap: NetworkSnapshot) {
  client?.submitNetwork(snap);
}

/** T-3869: a save that found no memory has the workers replaced (clockClient's onSaveRoom). */
export function saveRoom() {
  client?.memCtrl.restartForSave();
}

/** T-3628: try the packs that failed to download again now (the tab came back, the browser went online). */
export function retryPackDownloads() {
  client?.packs.retryBroken();
}
