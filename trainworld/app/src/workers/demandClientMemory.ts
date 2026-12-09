// Worker recovery, memory management, pool resize/redeal and Cores slider estimates (T-2374).

import type { CityId } from "../game/cities";
import { buildChanged } from "../game/staleBuild";
import { demandView } from "../game/demand";
import { demandNote } from "./demandTrace";
import { postAttractions } from "./demandAttractions";
import { demandMaxMemory, heapStep, memBudget } from "./deviceMemory";
import { SUM_FLAGS } from "./exactSum";
import { liveBytes, outsideWasmBytes } from "./liveMemory";
import { isMemoryFailure } from "../game/loadText";
import { AWAY_MAX_WAIT_MS, AWAY_PAST_BUDGET, AWAY_SMALL_BUDGET, awayIn } from "../game/playerAway";
import { gameLoadArmed, gameWait, memoryResolve, noteLoadWorkers } from "../game/loading";
import { lastWait, sameSize } from "../game/loadBar";
import { PERIODS } from "../game/periods";
import { perfOff } from "../perfFlags";
import { LOD_FINE } from "./demandLod";
import type { FromDemand, Heap, ToDemand } from "./demandProtocol";
import { MARKET_UNIT, type RedealChange } from "./demandPlan";
import type { DemandClient } from "./demandClient";
import { fetchMarketDrives } from "../game/marketRule";
import { bordersJson } from "../game/borderTable";
import { periodsOfWorker } from "./demandPack";
import { isMarket, marketItem, marketZone, PACE_SOLVE_MS, ROUNDS, setSolveWaves, stopCount } from "./demandLoadModel";
import {
  busiestShare,
  coresByRule,
  coresPicked,
  EDIT_SERIAL,
  GROW_GAP_MS,
  GROW_ROOM,
  lastCoresMem,
  LOAD_SERIAL,
  MARKET_ROWS,
  marketsOfWorkers,
  MAX_RESPAWNS,
  mb,
  MEM_BASE,
  MEM_FREE,
  MEM_NEED,
  MEM_OTHER,
  MEM_OVER,
  MEM_QUIET_MS,
  MEM_RETRY_MS,
  MEM_WORKER,
  poolIn,
  poolSize,
  rememberCoresMem,
  rememberPoolCap,
  REOPEN_FETCHES,
  SCRIPT_WAITS_MS,
  shareCapped,
  SHARED_AUX_BYTES,
  solvingShare,
  SPLIT_EXTRA,
  workersAsked,
  workersFor,
  type CoresEstimate,
} from "./demandClientCores";

export class DemandClientMemory {
  /** The workers being replaced: `left`, the items a replacement has still to reopen (null before
   * they are sent); `solving`, reopened and sent the solve again; `planned`, restarted to give back
   * memory (T-1205), not after a panic. Each is cleared by its replacement's first `done`. */
  respawn = new Map<number, { left: Set<string> | null; solving: boolean; planned: boolean; held?: boolean }>();
  respawns = 0;
  /** T-3492: questions waiting for the solve that follows a replacement to be sent (`reopening`) */
  respawnWaits: (() => void)[] = [];
  private scriptTries: number[] = [];
  private reopenBusy = 0;
  private reopenQueue: (() => void)[] = [];
  stuckRestarted = 0;

  // --- T-1205: memory. An idle worker well above its need restarts; big games run fewer workers ---
  /** each worker's WASM memory and heap as last reported; `solvePeak`, its heap's most in its last solve */
  mem: { wasm: number; heap: Heap | null; solvePeak: number }[] = [];
  /** each worker's WASM and need after its last restart's solve (`overNeed`'s guard against restarting
   * again for nothing) */
  restarted: ({ wasm: number; need: number } | undefined)[] = [];
  /** the pool's size at the start: the demand cache's key (a shrink changes no figure) */
  poolN = 0;
  /** when the newest network arrived or a solve's final was published, performance.now() */
  lastStir = 0;
  private memTimer = 0;
  /** `memCheck` put a restart or growth off until the player is away (T-2757) */
  restartWaits = false;
  /** when it first did, performance.now(); null while nothing waits */
  private waitSince: number | null = null;
  /** the page's memory outside the workers' WASM, from `measureUserAgentSpecificMemory` (null where
   * that is not available: not a cross-origin isolated page) */
  private pageOther: number | null = null;
  /** T-1366: when the pool last grew or was cut (performance.now()), and the wait after it before it may grow */
  private poolChangedAt = 0;
  private growGap = GROW_GAP_MS;
  private grew = false;
  /** `growTo`'s last count of a solving worker, for the console */
  private growPer = 0;
  /** the last edit's wait to its final, ms, and the solving workers it ran on */
  editTimed: { ms: number; workers: number } | null = null;

  /** T-3932: the Cores slider's pick when the pool started (`coresPicked`): what this pool goes by until the next load,
   * whatever the slider says meanwhile */
  readonly picked = coresPicked();
  periodsOf: number[][] = [];
  /** T-1607: the periods whose market each solving worker solves in a solve with the barrier */
  marketsOf: number[][] = [];
  /** T-3373 B stage 8: closes from a between-solve re-deal held until a newer solve's final is on screen,
   * so questions about the solve on screen still reach its old holders (value = version of the solve before the re-deal) */
  pendingCloses: ({ ids: Map<CityId, number>; markets: Map<CityId, number> } | undefined)[] = [];
  /** the workers that have reported `ready` */
  isReady = new Set<number>();
  /** a solve after a worker change has not published its final yet: questions wait
   * for it, since the new worker holds no earlier result (`target`) */
  refreshing = false;
  /** T-3313: the last worker panic or replacement, for a feedback report */
  lastTrouble = "";
  private stallSent = false;

  constructor(private readonly h: DemandClient) {}

  marketsMsg(i: number) { const m = this.marketsOf[i] ?? []; return { markets: m, share: this.marketsOf.some((qs, j) => qs.join() !== this.periodsOf[j]?.join()) }; }
  /** each worker's periods for `n` solving workers (the aux worker none). T-3373 B (`?split=1`): every solving
   * worker solves every period of what it holds, the market with its cities (no T-1607 sharing) */
  dealPeriods(n: number) {
    const all = PERIODS.map((_, q) => q);
    this.periodsOf = [...Array.from({ length: n }, (_, i) => (this.h.holding ? all : periodsOfWorker(i, n))), []];
    this.marketsOf = this.h.holding ? this.periodsOf.slice(0, n) : marketsOfWorkers(n);
  }
  /** the aux worker's groups: each solving worker's periods (T-325); under the split one group of all */
  auxGroups(): number[][] {
    return this.h.holding ? [PERIODS.map((_, q) => q)] : this.periodsOf.slice(0, this.h.computeN);
  }
  /** per-worker and total-pool WASM room for `planHolding` on `n` solving workers */
  planRoom(n: number): { room: number; totalRoom: number } {
    const room = 3.5 * 2 ** 30 - MEM_BASE;
    const budget = memBudget();
    this.h.holding!.capped =shareCapped(this.picked);
    const totalRoom = shareCapped(this.picked)
      ? Math.max(0, solvingShare() * budget - n * (MEM_WORKER + MEM_BASE))
      : Math.max(2 * 2 ** 30, budget - MEM_OTHER - n * (MEM_WORKER + MEM_BASE));
    return { room, totalRoom };
  }
  /** Worker `i`, its WASM started at once; packs follow as they arrive (T-149). Messages from a
   * worker replaced (T-1174) or retired (T-1205) since are dropped; the aux worker's index moves
   * when the pool shrinks. */
  spawn(i: number, warmEveryday: boolean): Worker {
    const n = this.h.computeN;
    const w = new Worker(new URL("./demand.worker.ts", import.meta.url), { type: "module" });
    const at = () => this.h.workers.indexOf(w);
    w.onmessage = (e: MessageEvent<FromDemand>) => { const j = at(); if (j >= 0) this.h.solver.receive(j, e.data); };
    // an uncaught WASM trap is a panic as `dead` reports one
    // (T-2478: a worker whose script did not download has an error with no message; T-2704: such a
    // worker, which never said anything, is tried again)
    let heard = false;
    w.addEventListener("message", () => { heard = true; }, { once: true });
    w.onerror = (e) => {
      const j = at();
      if (j < 0) return;
      if (!e.message && !heard) return this.scriptFailed(j);
      // i18n-ignore
      if (/RuntimeError|unreachable|recursive use of an object/.test(e.message ?? "") || isMemoryFailure(e.message ?? "")) this.workerDied(j, e.message);
      else this.h.fail(`worker ${j}: ${e.message || "its code could not be downloaded"}`); // i18n-ignore
    };
    w.onmessageerror = () => { const j = at(); if (j >= 0) this.h.fail(`worker ${j}: a message could not be read`); }; // i18n-ignore
    // T-325: the aux worker is told every solving worker's periods, for the zones it holds bare
    const msg: ToDemand = { kind: "init", packs: [], periods: this.periodsOf[i], ...(i < n ? this.marketsMsg(i) : {}), aux: i === n, warmEveryday, ...(i === n ? { groups: this.auxGroups() } : {}), ...(this.h.auxShared && i === 0 ? { bareToo: true, groups: this.auxGroups() } : {}), heapStep: heapStep(), maxMemory: demandMaxMemory(i === n), attractionsFollow: true, ...SUM_FLAGS };
    w.postMessage(msg);
    postAttractions(w);
    // T-3781, dev server only: `?debugStall=i` has worker i's first solve wait forever (a replacement does not)
    if (import.meta.env.DEV && Number(new URLSearchParams(location.search).get("debugStall") ?? -1) === i && !this.stallSent) {
      this.stallSent = true;
      w.postMessage({ kind: "debugPanic", when: "stall" } satisfies ToDemand);
    }
    return w;
  }

  /** a replacement whose solve waits for a game load's network (`held`) is no sign that a fresh worker fails */
  respawnTrusted(r: { held?: boolean }) { return !!r.held && gameLoadArmed(); }

  /** a replacement is still opening what its worker held: the pool can answer nothing yet */
  reopening(): boolean {
    return !this.h.failed && [...this.respawn.values()].some((r) => !r.solving);
  }
  releaseRespawnWaits() {
    if (this.reopening()) return;
    for (const r of this.respawnWaits.splice(0)) r();
  }

  /** Worker `i`'s WASM panicked (or ran out of memory), leaving its objects unusable: a new worker
   * takes its place, reopens what it held and the solve is sent again. A second panic before a
   * replacement has seen a solve through, or more than MAX_RESPAWNS, stops the pool: the
   * cause is then one a fresh worker does not cure (most likely memory, T-1169). `planned`
   * (T-1205): an idle worker restarted to give back its memory, which counts toward neither. */
  workerDied(i: number, why: string, planned = false, download = false) {
    if (this.h.failed) return;
    demandNote("worker-restart", { worker: i, planned, download, why }); // T-4206
    if (!planned) this.lastTrouble = `worker ${i}${download ? " download" : ""}: ${why}`; // i18n-ignore
    if (!planned && !download && this.h.computeN > 1 && isMemoryFailure(why)) return this.memoryShort(i, why);
    const panicked = [...this.respawn.values()].some((r) => !r.planned && !this.respawnTrusted(r));
    if (!planned && !download && (panicked || this.respawns >= MAX_RESPAWNS)) return this.h.fail(`worker ${i}: ${why}`); // i18n-ignore
    if (download) console.warn(`demand: worker ${i}'s code did not download; trying again`); // i18n-ignore
    else if (planned) { console.info(`demand: worker ${i} restarted to give back memory: ${why}`); memoryResolve.value = true; }
    else { console.warn(`demand: worker ${i} panicked, replaced: ${why}`); this.respawns++; }
    // (a download's replacement counts as planned: it neither stops the pool at a panic nor counts as one)
    this.respawn.set(i, { left: null, solving: false, planned: planned || download });
    this.pendingCloses[i] = undefined;
    if (!this.h.auxShared && i === this.h.computeN) this.h.auxOpen.clear();
    this.h.workers[i].terminate();
    if (this.isReady.delete(i)) this.h.ready--;
    this.h.queries.endQueries();
    this.h.workers[i] = this.spawn(i, false);
  }

  /** T-2867: worker `i` could not get memory, however much the machine has (a 32-bit browser's address space, a
   * full page file): half the solving workers go, the focus pool with them, and the rest solve again;
   * no figure changes. Workers being replaced start again at their place in the smaller pool. With one
   * solving worker left, `workerDied` treats it as any panic, and a second stops the pool. */
  private memoryShort(i: number, why: string) {
    const aux = this.h.computeN, n = Math.max(1, Math.floor(aux / 2));
    console.warn(`demand: worker ${i} ran out of memory, ${aux} solving workers to ${n}: ${why}`); // i18n-ignore
    this.h.asides.endFocus();
    this.h.asides.endAside();
    this.poolN = Math.min(this.poolN, n);
    rememberPoolCap(n);
    const again = new Set([...this.respawn.keys(), i]);
    this.respawn.clear();
    const resp = new Set([...again].filter((k) => k < n));
    this.shrink(n, why, resp);
    for (const k of again) {
      if (k >= n && k !== aux) continue; // (stopped with the shrink)
      const j = k === aux ? n : k;
      this.respawn.set(j, { left: null, solving: false, planned: false });
      this.pendingCloses[j] = undefined;
      if (!this.h.auxShared && j === n) this.h.auxOpen.clear();
      this.h.workers[j].terminate();
      if (this.isReady.delete(j)) this.h.ready--;
      this.h.workers[j] = this.spawn(j, false);
    }
    if (!this.respawn.size) this.solveAgain();
  }

  /** T-2704: worker `i`'s code did not download (a dropped fetch): a new worker takes its place after a
   * wait, as `workerDied` replaces one, reopening what it should hold (anything posted to it was lost);
   * after SCRIPT_WAITS_MS's tries for that worker the pool stops. */
  scriptFailed(i: number) {
    if (this.h.failed) return;
    const k = this.scriptTries[i] ?? 0;
    if (k >= SCRIPT_WAITS_MS.length) {
      // T-4618: a file gone from the server because the game was published again says so, instead of a download error
      const why = `worker ${i}: its code could not be downloaded`; // i18n-ignore
      void buildChanged().then((updated) => { if (!this.h.failed) this.h.fail(why, updated); });
      return;
    }
    this.scriptTries[i] = k + 1;
    const dead = this.h.workers[i];
    setTimeout(() => { if (this.h.workers[i] === dead) this.workerDied(i, "its code did not download", false, true); }, SCRIPT_WAITS_MS[k]); // i18n-ignore
  }

  /** Run one of a replacement's downloads when one of REOPEN_FETCHES places is free; `stale` (the replacement
   * itself was replaced, or the pool stopped) ends the wait with an error the caller ignores. */
  private async reopenSlot<T>(stale: () => boolean, run: () => Promise<T>): Promise<T> {
    if (this.reopenBusy >= REOPEN_FETCHES) await new Promise<void>((go) => this.reopenQueue.push(go)); // (the place is handed on, not freed)
    else this.reopenBusy++;
    try {
      if (stale()) throw new Error("replaced");
      return await run();
    } finally {
      const next = this.reopenQueue.shift();
      if (next) next(); else this.reopenBusy--;
    }
  }

  /** The replacement for worker `i` is ready: download again what the worker held (the page keeps no
   * copy; the browser's cache has them) and open it there. */
  async reopen(i: number) {
    const r = this.respawn.get(i)!, aux = i === this.h.computeN;
    const items = aux ? [...this.h.auxFetching] : [...this.h.fetching].filter((x) => this.h.holds(i, x));
    const bare = i === this.h.auxAt ? [...this.h.packs.fetchingBare] : [];
    // the downloads of every replacement share REOPEN_FETCHES places (T-3604: all of them at once, in three
    // workers, ran the browser out of connections: ERR_INSUFFICIENT_RESOURCES, and the replacements never opened)
    const stale = () => this.respawn.get(i) !== r || this.h.failed;
    const city = (id: CityId) => this.reopenSlot(stale, async () => {
      const [header, bin] = await this.h.packs.downloadPack(id);
      return { id, header: new TextDecoder().decode(header), bin: bin.slice().buffer as ArrayBuffer, level: this.h.levels.levelPosted.get(id) ?? LOD_FINE };
    });
    try {
      const markets = items.filter(isMarket).map(marketZone);
      const [packs, barePacks, intercity, rows, drives] = await Promise.all([
        Promise.all(items.filter((x) => !isMarket(x)).map((id) => city(id as CityId))),
        Promise.all(bare.map(city)),
        Promise.all(markets.map((id) => this.reopenSlot(stale, async () => ({ id, pack: await this.h.packs.download(`${id}.market.json`) })))),
        markets.length ? this.h.packs.download(MARKET_ROWS) : Promise.resolve(undefined),
        markets.length ? fetchMarketDrives().then((d) => d ?? undefined) : Promise.resolve(undefined),
      ]);
      if (this.respawn.get(i) !== r || this.h.failed) return;
      // closed meanwhile: left out
      const full = packs.filter((p) => (aux ? this.h.auxFetching.has(p.id) : this.h.fetching.has(p.id))), mk = intercity.filter((m) => this.h.fetching.has(marketItem(m.id)));
      const bares = barePacks.filter((p) => this.h.packs.fetchingBare.has(p.id));
      r.left = new Set([...full.map((p) => p.id as string), ...mk.map((m) => marketItem(m.id)), ...bares.map((p) => p.id as string)]);
      const w = this.h.workers[i];
      const corridors = mk.length && this.h.packs.corridorFile ? this.h.packs.corridorFile.slice() : undefined;
      if (full.length || mk.length) w.postMessage({ kind: "open", packs: full, ...(mk.length ? { intercity: mk, rows, borders: bordersJson(), ...(drives ? { drives } : {}), ...(corridors ? { corridors } : {}) } : {}) } satisfies ToDemand, [...full.map((p) => p.bin), ...mk.map((m) => m.pack.buffer as ArrayBuffer), ...(mk.length && rows ? [rows.buffer as ArrayBuffer] : []), ...(mk.length && drives ? [drives.buffer as ArrayBuffer] : []), ...(corridors ? [corridors.buffer as ArrayBuffer] : [])]);
      if (bares.length) w.postMessage({ kind: "open", packs: bares, bare: true } satisfies ToDemand, bares.map((p) => p.bin));
      if (!r.left.size) this.reopened(i);
    } catch (err) {
      if (this.respawn.get(i) === r) this.h.fail(`worker ${i}: its replacement could not reopen its packs: ${String(err)}`); // i18n-ignore
    }
  }

  /** The replacement holds what worker `i` held: once every replacement does, the pool is whole again
   * and the newest network is solved again under a new version (the shown figures stay until its final). */
  reopened(i: number) {
    const r = this.respawn.get(i)!;
    r.left = null;
    r.solving = true;
    if (!this.isReady.has(i)) { this.isReady.add(i); this.h.ready++; }
    this.solveAgain();
  }

  /** The pool changed under a solve (`reopened`, `memoryShort`): once every worker is ready, the newest
   * network is solved again. */
  solveAgain() {
    if (this.h.ready < this.h.workers.length) return;
    this.h.status = "ready";
    this.h.packs.settleWaiters();
    this.refreshing = true;
    if (this.h.waiting) this.h.solver.flush(true);
    // (T-4199: a game load's network on its way is solved when it comes, as `flush` sends nothing until then)
    else if (gameLoadArmed()) { for (const r of this.respawn.values()) r.held = true; this.releaseRespawnWaits(); }
    // (T-3373 B: a shrink moves packs, which open again before the solve can cover them)
    else if (this.h.cur && this.h.holding) { this.h.waiting = { svc: this.h.cur.svc, arrivedAt: performance.now() }; this.h.solver.flush(true); }
    else if (this.h.cur) this.h.solver.dispatch(this.h.cur.svc, performance.now());
    else { this.respawn.clear(); this.releaseRespawnWaits(); }
  }

  /** T-3781: the loading card's watchdog found nothing moving. Once per page, every worker is replaced (as a
   * planned restart: not counted as a panic), reopens what it held and the newest network is solved again; the
   * focus pool stops (its figures stay shown). False when there is
   * nothing to restart, or it was done already: the failure screen then goes up. */
  restartStuck(): boolean {
    if (this.stuckRestarted || this.h.failed || !this.h.workers.length || [...this.respawn.values()].some((r) => !this.respawnTrusted(r))) return false;
    this.stuckRestarted = performance.now();
    const quiet = this.h.diagnosis();
    this.lastTrouble = `stuck, workers restarted: ${quiet}`.slice(0, 600); // i18n-ignore
    console.warn("demand: nothing moved while loading, restarting the workers:", quiet); // i18n-ignore
    this.h.asides.endFocus();
    this.h.asides.endAside();
    this.h.queries.endQueries();
    this.pendingCloses.length = 0;
    for (let i = 0; i < this.h.workers.length; i++) {
      this.respawn.set(i, { left: null, solving: false, planned: true });
      this.h.workers[i].terminate();
      if (this.isReady.delete(i)) this.h.ready--;
      this.h.solver.heard[i] = undefined;
      this.h.solver.inUnit[i] = null;
      this.h.workers[i] = this.spawn(i, false);
    }
    return true;
  }

  /** T-3869: a save found no memory. Every worker is replaced at once (`restartStuck`'s path: the focus pool stops,
   * the replacements reopen what the workers held and the newest network is solved again; the figures shown stay),
   * which gives back all they held while the replacements start, the moment the save is tried again. Half the
   * solving workers go for the tab's session, as when a worker itself runs out (T-2867). */
  restartForSave() {
    if (this.h.failed || !this.h.workers.length) return;
    console.warn("demand: a save found no memory; the workers are replaced"); // i18n-ignore
    this.h.asides.endFocus();
    this.h.asides.endAside();
    this.h.queries.endQueries();
    if (this.h.computeN > 1 && !this.respawn.size) {
      const n = Math.floor(this.h.computeN / 2);
      this.poolN = Math.min(this.poolN, n);
      rememberPoolCap(n);
      this.shrink(n, "a save found no memory", new Set(Array.from({ length: n }, (_, j) => j))); // i18n-ignore
    }
    if (this.h.holding) {
      const { room, totalRoom } = this.planRoom(this.h.computeN);
      this.applyRedeal(this.h.holding.redealPlan(this.h.computeN, room, totalRoom, (w) => periodsOfWorker(w, this.h.computeN)), new Set(Array.from({ length: this.h.computeN }, (_, j) => j)));
    }
    this.pendingCloses.length = 0;
    for (let i = 0; i < this.h.workers.length; i++) {
      this.respawn.set(i, { left: null, solving: false, planned: true });
      this.h.workers[i].terminate();
      if (this.isReady.delete(i)) this.h.ready--;
      this.h.solver.heard[i] = undefined;
      this.h.solver.inUnit[i] = null;
      this.h.workers[i] = this.spawn(i, false);
    }
    if (demandView.peek()?.final) memoryResolve.value = true;
  }

  /** T-3757: the page outside the demand workers' WASM where it cannot be measured, which grows with the network: on a
   * 7,000-station save about 5 GB, far over MEM_OTHER, so a pool of more cores ran past the budget */
  private otherGuess(): number {
    let first = 0;
    for (let i = 0; i < this.h.computeN; i++) first = Math.max(first, this.mem[i]?.wasm ?? 0);
    return Math.max(MEM_OTHER, outsideWasmBytes(first, this.mem[this.h.computeN]?.wasm ?? 0));
  }

  /** `solved`: after a solve, whose heap peak stands until something closes (it held what closed) */
  noteMem(i: number, wasm: number, heap: Heap | undefined, solved = false, closed = false) {
    const m = (this.mem[i] ??= { wasm: 0, heap: null, solvePeak: 0 });
    m.wasm = wasm;
    if (closed) m.solvePeak = 0;
    if (heap) { m.heap = heap; if (solved) m.solvePeak = heap[1]; }
  }

  /** About the WASM worker `i` needs for what it holds open and a solve, as a worker started afresh
   * reaches: its heap at rest with what a solve adds, or its last solve's heap peak, whichever is
   * more, with the allocator's slack. Null before it has said. */
  needOf(i: number): number | null {
    const m = this.mem[i];
    return m?.heap ? Math.max(m.heap[0] * MEM_NEED[0], m.solvePeak * MEM_NEED[1]) + MEM_BASE : null;
  }

  /** each solving worker's working memory in its last solve, as the WASM it grows: its heap's peak over the heap the
   * solve left */
  solveWork(): number[] {
    return Array.from({ length: this.h.computeN }, (_, i) => Math.max(0, (this.mem[i]?.heap?.[1] ?? 0) - (this.mem[i]?.heap?.[0] ?? 0)) * MEM_NEED[1]);
  }

  /** The workers above their need by MEM_OVER and MEM_FREE; not one restarted since when neither its
   * memory nor its need has moved by MEM_FREE (a restart would give nothing back). */
  private overNeed(): { i: number; wasm: number; need: number }[] {
    const out: { i: number; wasm: number; need: number }[] = [];
    for (let i = 0; i < this.h.workers.length; i++) {
      const m = this.mem[i], need = this.needOf(i), last = this.restarted[i];
      if (!m || need === null || m.wasm < need * MEM_OVER || m.wasm - need < MEM_FREE) continue;
      if (last && m.wasm < last.wasm + MEM_FREE && need > last.need - MEM_FREE) continue;
      out.push({ i, wasm: m.wasm, need });
    }
    return out;
  }

  /** T-4204: what the workers hold now (their WASM, not their need) with the rest of the page passes GROW_ROOM of the
   * budget, the line the pool grows to. The share of the solving workers (`SOLVING_SHARE`) is not asked: it sizes the
   * pool by need, which a restart does not change. */
  memShort(): boolean {
    return this.memHeld() > GROW_ROOM * memBudget();
  }
  /** what `memShort` counts the page as holding: the rest of the page, and each worker's WASM and JS */
  memHeld(): number {
    const js = this.pageOther === null ? MEM_WORKER : 0;
    // (the rest of the page grows with the network, which a worker's need stands for: its WASM over that is the
    // allocator's high water, which `otherGuess` would count again outside)
    const size = (i: number) => Math.min(this.mem[i]?.wasm ?? 0, this.needOf(i) ?? Infinity);
    let first = 0;
    for (let i = 0; i < this.h.computeN; i++) first = Math.max(first, size(i));
    let held = this.pageOther ?? Math.max(MEM_OTHER, outsideWasmBytes(first, size(this.h.computeN)));
    for (let i = 0; i < this.h.workers.length; i++) held += (this.mem[i]?.wasm ?? 0) + js;
    return held;
  }

  /** a solve's rounds are still out with the solving workers */
  solving(): boolean {
    const s = this.h.cur;
    return !!s && (s.published < ROUNDS || this.h.solver.doneBy.size < this.h.computeN);
  }

  /** ms until nothing is in flight and the network has been still for MEM_QUIET_MS (0: now). Never
   * during a solve, a load, an open or a question, nor while a worker is being replaced. */
  private quietIn(): number {
    const s = this.h.cur;
    if (this.h.status !== "ready" || this.respawn.size || this.h.waiting || this.h.job || this.h.hold || this.h.ready < this.h.workers.length || this.h.queries.pendingQueries.size) return MEM_RETRY_MS;
    if (s && (s.published < ROUNDS || this.h.solver.doneBy.size < this.h.computeN || (!s.rough && s.refinedAt === undefined))) return MEM_RETRY_MS;
    if (this.h.packs.fetchingUndecided.size || [...this.h.fetching].some((x) => !this.h.opened.has(x)) || [...this.h.packs.fetchingBare].some((x) => !this.h.packs.bareOpen.has(x)) || [...this.h.auxFetching].some((x) => !this.h.auxOpen.has(x))) return MEM_RETRY_MS;
    return Math.max(0, this.lastStir + MEM_QUIET_MS - performance.now());
  }

  memSoon(ms = MEM_QUIET_MS) {
    clearTimeout(this.memTimer);
    this.memTimer = window.setTimeout(() => this.memCheck(), ms);
  }

  /** Restart the workers well above their need, together, once the pool is quiet, and add back the solving
   * workers that now fit (T-1366, `growTo`). The replacements and new workers open what the pool holds and the
   * network is solved again once (`workerDied`'s path); the figures shown stay until that solve's final, the
   * same to the trip. T-4204: a restart alone (no growth) waits until the pool is short of memory (`memShort`).
   * T-2757: then, like a growth, until the player is away (`awayIn`). */
  private memCheck() {
    this.memTimer = 0;
    this.restartWaits = false;
    if (this.h.failed) return;
    // T-3757: the budget's cut once quiet after a final too, so a big save opened on a picked count does not hold
    // every worker until the next solve; the workers left hold periods they never solved, so the network is solved
    // again as after a growth
    if (this.h.computeN > 1) {
      const wait = this.quietIn();
      if (wait > 0) return this.memSoon(wait);
      const n0 = this.h.computeN;
      this.capPool();
      if (this.h.computeN < n0) return this.solveAgain();
    }
    const over = this.overNeed();
    const n0 = this.h.computeN, n = this.growTo(new Set(over.map((o) => o.i)));
    if (!over.length && n <= n0) return void (this.waitSince = null);
    const wait = this.quietIn();
    if (wait > 0) return this.memSoon(wait);
    const gap = this.poolChangedAt + this.growGap - performance.now();
    // T-4204: a replacement holds nothing solved, so the whole network is solved again (4-5 minutes of "calculating
    // trips" on a 140-zone Asia save, for figures that do not change): a worker's slack above its need stays until the
    // pool is short of memory, or a growth solves everything again anyway
    if (!(n > n0 && gap <= 0) && !this.memShort() && !perfOff("keepSlack")) {
      if (over.length) console.info(`demand: workers kept over their need, the pool not short of memory: ${over.map((o) => `${o.i} ${mb(o.wasm)} MB of WASM, about ${mb(o.need)} MB needed`).join("; ")}`); // i18n-ignore
      if (n > n0) this.memSoon(gap);
      return void (this.waitSince = null);
    }
    // T-2757: what is left (a restart, a growth) makes the whole network solve again with every question waiting, so it
    // waits for the player to be away: the tab hidden, or no click, key or pan for AWAY_MS. A cut of the pool (above) is
    // the budget's line and does not wait. A player who never stops keeps the workers' slack, which a solve does not grow.
    const away = this.awayWait();
    if (away > 0) {
      if (!this.restartWaits) console.info(`demand: restart waits for the player to be away: ${over.length} workers over their need, ${n - n0} to add`); // i18n-ignore
      this.restartWaits = true;
      return this.memSoon(away);
    }
    this.waitSince = null;
    const restarting = new Set(over.filter((o) => o.i < n0).map((o) => o.i));
    if (n > n0 && gap > 0) this.memSoon(gap);
    else if (n > n0) this.grow(n, `about ${mb(this.growPer)} MB a solving worker, room for ${n} in ${mb(GROW_ROOM * this.solvingRoom())} MB`, restarting); // i18n-ignore
    else if (this.h.holding && n0 > 1 && restarting.size === n0) {
      const { room, totalRoom } = this.planRoom(n0);
      this.applyRedeal(this.h.holding.redealPlan(n0, room, totalRoom, (w) => periodsOfWorker(w, n0)), restarting);
    }
    // (the aux worker has moved to the end of the grown pool)
    for (const o of over) this.workerDied(o.i === n0 ? this.h.computeN : o.i, `${mb(o.wasm)} MB of WASM, about ${mb(o.need)} MB needed`, true); // i18n-ignore
  }

  /** T-2757: ms a restart or growth still waits for the player to be away (0: go now). Not past AWAY_MAX_WAIT_MS of
   * waiting, nor with the page past its budget (AWAY_PAST_BUDGET), nor on a device of one solving worker with a budget
   * under AWAY_SMALL_BUDGET: there the memory is the risk, not the wait. */
  private awayWait(): number {
    const now = performance.now();
    this.waitSince ??= now;
    const left = this.waitSince + AWAY_MAX_WAIT_MS - now;
    if (left <= 0 || this.memHeld() > AWAY_PAST_BUDGET * memBudget() || (this.h.computeN === 1 && memBudget() < AWAY_SMALL_BUDGET)) return 0;
    return Math.min(awayIn(), left);
  }

  /** what the solving workers may take together: `SOLVING_SHARE` of the budget, or all of it with the share off */
  private solvingRoom(): number {
    return shareCapped(this.picked) ? solvingShare() * memBudget() : memBudget();
  }

  /** T-1366: the solving workers the pool may have now, `computeN` or more, up to its size at the start
   * (`poolN`; T-3072's remembered cap, `poolSize`). Each counts as the most any of them holds now (its WASM)
   * or needs, a new worker opening all they hold; `restarting`, about to restart, as its need. Room: GROW_ROOM
   * of `capPool`'s two limits, so a pool grown is a step away from being cut again. */
  private growTo(restarting: Set<number>): number {
    const n0 = this.h.computeN, max = Math.min(this.poolN, poolSize(this.picked));
    if (n0 >= max || this.respawn.size || perfOff("cap") || perfOff("grow") || !shareCapped(this.picked)) return n0;
    const held = (i: number) => { const need = this.needOf(i); return need === null ? null : restarting.has(i) ? need : Math.max(need, this.mem[i]?.wasm ?? 0); };
    let per = 0, sum = 0;
    for (let i = 0; i < n0; i++) { const h = held(i); if (h === null) return n0; per = Math.max(per, h); sum += h; }
    this.growPer = per;
    const js = this.pageOther === null ? MEM_WORKER : 0, other = this.pageOther ?? this.otherGuess();
    const aux = (held(n0) ?? 0) + js, budget = memBudget();
    const share = shareCapped(this.picked) ? solvingShare() * budget : Infinity;
    // (T-3373 B, `?split=1`: existing workers hold `sum` of WASM; each new worker adds its WASM floor and JS)
    const pool = (k: number, perJs: number) => (this.h.holding ? sum + (k - n0) * (SPLIT_EXTRA - MEM_WORKER) + k * perJs : k * (per + perJs));
    let n = n0;
    while (n < max && other + pool(n + 1, js) + aux <= GROW_ROOM * budget && pool(n + 1, MEM_WORKER) <= GROW_ROOM * share) n++;
    return n;
  }

  /** T-1366: `shrink` in reverse: solving workers `computeN` to `n` - 1 start, open what the pool holds as a
   * replacement does (`reopen`), and the periods are dealt again among all; the aux worker moves up to index `n`.
   * Under `?split=1` (T-3373 B), units are dealt afresh across all `n` workers so each new worker opens only its
   * share. Once every new worker holds its share, the network is solved again (`solveAgain`). */
  private grow(n: number, why: string, restarting: ReadonlySet<number> = new Set()) {
    const old = this.h.computeN, add = n - old;
    console.info(`demand: ${old} solving workers to ${n}: ${why}`);
    for (const list of [this.h.workers, this.h.packs.ackedBy, this.pendingCloses, this.h.start.workers, this.mem, this.restarted] as unknown[][]) {
      while (list.length < old + 1) list.push(undefined);
      list.splice(old, 0, ...new Array(add).fill(undefined));
    }
    if (this.isReady.delete(old)) this.isReady.add(n);
    this.h.computeN = n;
    this.dealPeriods(n);
    setSolveWaves(Math.ceil(PERIODS.length / n));
    this.periodsOf.forEach((periods, i) => { if (i < old || i === n) this.h.workers[i].postMessage({ kind: "periods", periods, ...(i < n ? this.marketsMsg(i) : {}), ...(i === n ? { groups: this.auxGroups() } : {}) } satisfies ToDemand); });
    for (let i = old; i < n; i++) {
      this.respawn.set(i, { left: null, solving: false, planned: true });
      this.h.workers[i] = this.spawn(i, false);
    }
    if (this.h.holding) {
      const respawning = new Set([...restarting, ...Array.from({ length: add }, (_, k) => old + k)]);
      const { room, totalRoom } = this.planRoom(n);
      this.applyRedeal(this.h.holding.redealPlan(n, room, totalRoom, (w) => periodsOfWorker(w, n)), respawning);
    }
    this.h.queries.endQueries();
    this.refreshing = true;
    this.poolChangedAt = performance.now();
    this.grew = true;
  }

  /** Before a solve, and as zones open while none runs: fewer solving workers when together they would
   * pass `SOLVING_SHARE` of the budget (`memBudget`), or with the rest of the page the budget itself. Each
   * holds every open zone and the market, so a worker less saves its whole need, at a slower solve; no
   * figure changes. T-1366: `memCheck` grows it back (`growTo`). */
  capPool() {
    if (this.h.computeN <= 1 || this.respawn.size || perfOff("cap") || !shareCapped(this.picked)) return;
    let per = 0, sum = 0;
    for (let i = 0; i < this.h.computeN; i++) { per = Math.max(per, this.needOf(i) ?? 0); sum += this.needOf(i) ?? 0; }
    if (!per) return;
    // (a measured page counts each worker's JS heap in `pageOther`)
    const js = this.pageOther === null ? MEM_WORKER : 0, other = this.pageOther ?? this.otherGuess();
    const aux = (this.needOf(this.h.computeN) ?? 0) + js, budget = memBudget();
    let n = this.h.computeN;
    const share = shareCapped(this.picked) ? solvingShare() * budget : Infinity;
    // (T-3373 B, `?split=1`: a cut moves the stopped workers' units to the rest, which then hold what all held: a
    // worker less saves only its JS heap)
    const pool = (k: number, perJs: number) => (this.h.holding ? sum + k * perJs : k * (per + perJs));
    while (n > 1 && (other + pool(n, js) + aux > budget || pool(n, MEM_WORKER) > share)) n--;
    // i18n-ignore
    if (n < this.h.computeN) { this.shrink(n, `about ${mb(per + js)} MB a solving worker, ${mb(aux)} MB the aux worker, ${mb(other)} MB the rest of the page, against ${mb(budget)} MB`); noteLoadWorkers(n); }
  }

  /** T-3373: a loading save's pool cut to what workers of `perWorker` bytes may be (`workersFor`), before
   * its packs open; `capPool` judges again by what they then hold. T-3757: by the budget too, the rest of the page
   * guessed as `capPool` does (a 7,000-station save otherwise loaded on 5 workers, 13 GB). T-4263: `capPool`'s own
   * test, the aux worker (`auxWasm` bytes of WASM) counted as it counts it: a pool it would cut after the load's
   * first final is solved again whole on the rest, every question waiting for that (minutes on a big save). */
  capAhead(perWorker: number, auxWasm: number) {
    if (this.h.computeN <= 1 || this.respawn.size || perfOff("cap") || !shareCapped(this.picked) || this.solving()) return;
    const aux = auxWasm * MEM_NEED[0] + MEM_BASE + MEM_WORKER;
    const byBudget = poolIn(perWorker, this.h.computeN, memBudget() - Math.max(MEM_OTHER, outsideWasmBytes(perWorker - MEM_WORKER, auxWasm)) - aux);
    const n = Math.min(this.h.computeN, byBudget, shareCapped(this.picked) ? workersFor(perWorker, this.picked) : Infinity);
    if (n < this.h.computeN) { this.shrink(n, `about ${mb(perWorker)} MB a solving worker by the save's zones`); noteLoadWorkers(n); } // i18n-ignore (T-3933: a planned cut is what the load runs)
  }

  private recountAcks() {
    this.h.packs.acks.clear();
    for (let i = 0; i < this.h.packs.ackedBy.length; i++) {
      for (const item of this.h.packs.ackedBy[i] ?? []) {
        if (this.h.holds(i, item)) this.h.packs.acks.set(item, (this.h.packs.acks.get(item) ?? 0) + 1);
      }
    }
  }

  /** T-3373 B: apply a holding change (`shrink`, `grow`, memory restart, between-solve re-deal): close removed units
   * on surviving old holders (or defer closes past `deferAfter`, the solve still on screen, until a newer solve's
   * final replaces it), clear open state for newly added holders, and fetch them for surviving new holders
   * (`respawning` workers open their own share in `reopen`). */
  applyRedeal(changes: readonly RedealChange[], respawning: ReadonlySet<number>, deferAfter?: number) {
    if (!changes.length) return;
    const closeIds = new Map<number, CityId[]>(), closeMarkets = new Map<number, CityId[]>();
    const fetchUnits: string[] = [];
    for (const { unit, remove, add } of changes) {
      const items = unit === MARKET_UNIT ? [...this.h.fetching].filter(isMarket) : this.h.fetching.has(unit) ? [unit] : [];
      if (!items.length) continue;
      for (const from of remove) {
        if (from >= this.h.computeN || respawning.has(from)) continue;
        for (const item of items) this.h.packs.ackedBy[from]?.delete(item);
        if (unit === MARKET_UNIT) (closeMarkets.get(from) ?? closeMarkets.set(from, []).get(from)!).push(...items.map(marketZone));
        else (closeIds.get(from) ?? closeIds.set(from, []).get(from)!).push(unit as CityId);
      }
      let needFetch = false;
      for (const to of add) {
        const pend = this.pendingCloses[to];
        if (pend) {
          if (unit === MARKET_UNIT) for (const item of items) pend.markets.delete(marketZone(item));
          else pend.ids.delete(unit as CityId);
        }
        for (const item of items) {
          this.h.opened.delete(item);
          this.h.packs.packAcks.delete(item);
          this.h.packs.ackedBy[to]?.delete(item);
        }
        if (!respawning.has(to)) needFetch = true;
      }
      if (needFetch) fetchUnits.push(unit);
    }
    for (const w of new Set([...closeIds.keys(), ...closeMarkets.keys()])) {
      const ids = closeIds.get(w) ?? [], markets = closeMarkets.get(w) ?? [];
      if (deferAfter !== undefined) {
        const p = (this.pendingCloses[w] ??= { ids: new Map(), markets: new Map() });
        for (const id of ids) p.ids.set(id, deferAfter);
        for (const id of markets) p.markets.set(id, deferAfter);
      } else {
        this.h.workers[w]?.postMessage({ kind: "close", ids, ...(markets.length ? { markets } : {}) } satisfies ToDemand);
      }
    }
    if (deferAfter === undefined) this.flushPendingCloses(Infinity, respawning);
    this.recountAcks();
    for (const [item, count] of this.h.packs.acks) if (count >= this.h.solvingHolders(item).length && !this.h.opened.has(item) && !this.h.packs.broken.has(item)) this.h.packs.openEverywhere(item);
    for (const unit of fetchUnits) {
      if (unit !== MARKET_UNIT) { this.h.packs.fetchCity(unit as CityId, "full"); continue; }
      const items = [...this.h.fetching].filter(isMarket);
      this.h.packs.resetMarketRows();
      for (const item of items) { this.h.fetching.delete(item); this.h.packs.fetchMarket(marketZone(item)); }
    }
  }

  /** T-3373 B stage 8: send deferred re-deal closes queued before `beforeVersion`, once a newer solve is on screen. */
  flushPendingCloses(beforeVersion = Infinity, skip?: ReadonlySet<number>) {
    for (let w = 0; w < this.pendingCloses.length; w++) {
      const p = this.pendingCloses[w];
      if (!p) continue;
      if (skip?.has(w) || w >= this.h.computeN) { this.pendingCloses[w] = undefined; continue; }
      const ids: CityId[] = [], markets: CityId[] = [];
      for (const [id, v] of p.ids) if (v < beforeVersion) { p.ids.delete(id); if (!this.h.holds(w, id)) ids.push(id); }
      for (const [id, v] of p.markets) if (v < beforeVersion) { p.markets.delete(id); if (!this.h.holds(w, marketItem(id))) markets.push(id); }
      if (!p.ids.size && !p.markets.size) this.pendingCloses[w] = undefined;
      if (ids.length || markets.length) {
        this.h.workers[w]?.postMessage({ kind: "close", ids, ...(markets.length ? { markets } : {}) } satisfies ToDemand);
      }
    }
  }

  /** The pool's last solving workers stop and the periods are dealt again among the rest (between
   * solves in each worker); the aux worker moves down to index `n`. */
  private shrink(n: number, why: string, respawning: ReadonlySet<number> = new Set()) {
    const old = this.h.computeN, cut = old - n;
    console.info(`demand: ${old} solving workers to ${n}: ${why}`);
    this.poolChangedAt = performance.now();
    if (this.grew) this.growGap *= 2; // (T-1366: grown too soon)
    for (let k = n; k < old; k++) this.h.workers[k].terminate();
    for (const list of [this.h.workers, this.h.packs.ackedBy, this.pendingCloses, this.h.start.workers, this.mem, this.restarted] as unknown[][]) list.splice(n, cut);
    const auxReady = this.isReady.has(old);
    this.isReady = new Set([...this.isReady].filter((i) => i < n));
    if (auxReady) this.isReady.add(n);
    this.h.ready = this.isReady.size;
    this.h.computeN = n;
    this.recountAcks();
    // (T-2867: in a load, what only the stopped workers were still opening is now open everywhere)
    for (const [item, count] of this.h.packs.acks) if (count >= this.h.solvingHolders(item).length && !this.h.opened.has(item) && !this.h.packs.broken.has(item)) this.h.packs.openEverywhere(item);
    this.dealPeriods(n);
    setSolveWaves(Math.ceil(PERIODS.length / n));
    this.periodsOf.forEach((periods, i) => this.h.workers[i].postMessage({ kind: "periods", periods, ...(i < n ? this.marketsMsg(i) : {}), ...(i === n ? { groups: this.auxGroups() } : {}) } satisfies ToDemand));
    this.h.queries.endQueries();
    this.refreshing = true;
    // T-3373 B: what only the stopped workers held goes to a survivor, downloaded again (unless respawning); the next solve waits for it
    if (this.h.holding) this.applyRedeal(this.h.holding.shrinkPlan(n), respawning);
    // T-3868: only a game already solved is solved again; a load's cut (`capAhead` on every big save) frees nothing
    if (!this.h.hold && !gameLoadArmed() && !this.h.cache.cacheShown() && demandView.peek()?.final) memoryResolve.value = true;
  }

  /** T-1205: the page's memory outside the workers' WASM, where the browser can say (a cross-origin
   * isolated page); asked after a final, as it may take until the next garbage collection. */
  async measurePage() {
    const p = performance as { measureUserAgentSpecificMemory?: () => Promise<{ bytes: number }> };
    if (!p.measureUserAgentSpecificMemory || !(globalThis as { crossOriginIsolated?: boolean }).crossOriginIsolated) return;
    try {
      const { bytes } = await p.measureUserAgentSpecificMemory();
      this.pageOther = Math.max(0, bytes - this.mem.reduce((a, m) => a + (m?.wasm ?? 0), 0));
    } catch { /* not allowed here */ }
  }

  /** Each worker's memory as last reported, MB (`twDemand.client.memory()`, checks). */
  memory() {
    return this.mem.map((m, i) => ({ worker: i, aux: i === this.h.computeN, wasm: mb(m?.wasm ?? 0), heap: mb(m?.heap?.[0] ?? 0), peakNow: mb(m?.heap?.[1] ?? 0), solvePeak: mb(m?.solvePeak ?? 0), need: mb(this.needOf(i) ?? 0) }));
  }

  // --- T-3932: Settings' Cores slider ---
  running = () => this.h.computeN;
  /** T-3932: the solving workers running when memory (Auto's limit or a real out-of-memory) holds the pool below
   * what Auto or the player's pick asked for; null otherwise */
  capped = (): number | null => (workersAsked() === null && this.h.computeN < (this.picked ?? coresByRule()) ? this.h.computeN : null);

  /** What Auto gives this game: the pool's own count while it started on Auto, else stage A's rule for solving
   * workers the size of its own (`workersFor`, as a load's `capAhead` judges them). */
  autoCores(): number {
    if (this.picked === null) return this.h.computeN;
    let per = 0, sum = 0;
    for (let i = 0; i < this.h.computeN; i++) { const n = this.needOf(i) ?? 0; per = Math.max(per, n); sum += n; }
    const one = this.h.holding ? Math.max(per, sum - (this.h.computeN - 1) * MEM_BASE) : per;
    return one ? workersFor(one + MEM_WORKER, null) : poolSize(null);
  }

  /** The game's memory and waits on `n` solving workers, from its own on the workers it runs (null before they have
   * said their memory and nothing is remembered). Memory: the Memory row's reading (`liveBytes`) with `n` solving
   * workers (under the split pool each extra worker adds `SPLIT_EXTRA`; unsplit, the largest stands in for any added),
   * floored at this game's last full reading (`lastCoresMem`) until the live reading passes it so numbers never start
   * low and creep up after a reload. A wait: this game's last cold load (`lastWait`, the network no more than a fifth
   * bigger or smaller since) and this page's last edit, each times r(n) / r(the workers it ran on), r(k) = f + (1 - f)
   * x the busiest of k workers' share of the work (f: LOAD_SERIAL, EDIT_SERIAL); a wait under PACE_SOLVE_MS as it was,
   * being mostly what workers do not share. */
  coresEstimate(n: number): CoresEstimate | null {
    const n0 = this.h.computeN;
    const solving = this.mem.slice(0, n0).map((m) => m?.wasm ?? 0).sort((a, b) => b - a);
    const hasLive = solving.length >= n0 && solving[n0 - 1] > 0;
    const key = gameWait().key, svc = this.h.latest(), stops = svc ? stopCount(svc) : null;
    const saved = lastCoresMem(key);
    const savedValid = saved && (stops === null || Math.abs(stops - saved.stops) <= 0.2 * Math.max(stops, saved.stops) + 50) ? saved : null;
    if (!hasLive && !savedValid) return null;
    const memFor = (workers: readonly number[], aux: number) => this.h.auxShared
      ? liveBytes(workers, 0) + (n > 1 ? SHARED_AUX_BYTES : 0)
      : liveBytes(workers, aux);
    const liveAux = this.h.auxShared ? 0 : (this.mem[n0]?.wasm ?? 0);
    const sum = solving.reduce((a, b) => a + b, 0);
    const one = this.h.holding ? Math.max(solving[0] ?? 0, sum - (n0 - 1) * MEM_BASE) : (solving[0] ?? 0);
    const live = hasLive
      ? (this.h.holding
        ? Math.max(0, liveBytes(solving, liveAux) + (n - n0) * SPLIT_EXTRA)
        : memFor(Array.from({ length: n }, (_, k) => solving[k < n0 ? k : 0]), liveAux))
      : 0;
    const kept = savedValid
      ? (this.h.holding
        ? liveBytes([savedValid.worker], savedValid.aux) + (n - 1) * SPLIT_EXTRA
        : memFor(Array.from({ length: n }, () => savedValid.worker), savedValid.aux))
      : 0;
    if (hasLive && stops !== null) {
      const liveOne = liveBytes([one], liveAux);
      const savedOne = savedValid ? liveBytes([savedValid.worker], savedValid.aux) : 0;
      if (liveOne >= savedOne && (!saved || savedValid || demandView.peek()?.final)) {
        rememberCoresMem(key, { worker: one, aux: liveAux, stops });
      }
    }
    const bytes = Math.max(live, kept);
    const r = (k: number, f: number, barrier: boolean) => f + (1 - f) * busiestShare(k, barrier);
    const scale = (ms: number, k: number, f: number, barrier: boolean) => (ms < PACE_SOLVE_MS ? ms : (ms * r(n, f, barrier)) / r(k, f, barrier));
    const rec = lastWait(key);
    const load = rec && svc && sameSize(rec, stops) ? rec : null;
    return {
      bytes,
      loadMs: load ? scale(load.ms, load.workers ?? n0, LOAD_SERIAL, true) : null,
      editMs: this.editTimed ? scale(this.editTimed.ms, this.editTimed.workers, EDIT_SERIAL, false) : null,
    };
  }
}
