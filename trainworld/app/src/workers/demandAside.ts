// The side job (T-4220: an edit solved aside while a whole solve runs) and the focus pool (T-2045, T-2605: the zone in view
// solved alone during a game load, or refined aside), with the figures each puts on screen (T-4650, split from
// demandClient.ts). The pool is read through `AsideHost`.

import { activeCity, CITIES, viewedZone, type CityId } from "../game/cities";
import {
  cityDemandViews,
  type DayDemand,
  type DemandView,
  demandView,
  INTERCITY_PLACES,
  focusZones,
} from "../game/demand";
import { FOCUS_WORKERS, FocusPool } from "./demandFocus";
import { ASIDE_MAX_ZONES, ShownStore, type AsideAnswer, type AsideShown } from "./demandShown";
import { addressLimited, smallDevice } from "./deviceMemory";
import { gameLoadArmed, gameLoadSeq, markStep } from "../game/loading";
import { linesSettled } from "../game/lineFigures";
import { PERIODS } from "../game/periods";
import { perfOff } from "../perfFlags";
import { cityReach } from "./demandClusters";
import { zonesLoadForView } from "../game/zones";
import { LOD_COARSE, LOD_FINE, zoneGB } from "./demandLod";
import { DemandLod } from "./demandLodState";
import type { FromDemand, ToDemand } from "./demandProtocol";
import { addParts, dayResultOf, dayViews } from "./demandSums";
import { Holding } from "./demandPlan";
import { takesMarketless } from "../game/fareInEffect";
import { CACHE_VERSION } from "./demandCache";
import { ROUNDS, OPEN_MS_PER_MB, unitsLeft, OPEN_CITY_MS, GUESS_BYTES } from "./demandLoadModel";
import { packService, periodsOfWorker, PERIOD_STRIDE } from "./demandPack";
import type { QueriesHost } from "./demandQueries";
import type { Reply, Result, Service, Solve } from "./demandClient";

/** T-4220 (?debug=1, `twDemand.client.asideLog`): a side job decided. `version` its own, `on` the running whole solve's,
 * `held` whether its network was held behind that solve (else that solve's own); `at` and `endAt` performance.now() */
export interface AsideLog {
  version: number; on: number; gen: number; held: boolean; at: number; endAt?: number;
  refused?: string; why?: string; superseded?: boolean; stale?: boolean; done?: boolean;
  fresh?: CityId[]; periods?: number[]; results?: number; sums?: CityId[];
  /** stage 7: its clusters put on screen, or why none was */
  shown?: number; notShown?: string;
  /** expected, ms: the plan's solve, its zones' opening, the main pool's to the edit's lines; then as they took */
  expMs?: number | null; openExp?: number; mainMs?: number | null; planMs?: number; openMs?: number; workerMs?: number;
}
/** T-4220: one cluster of a side job's figures on screen (`sideOver`): its zones, the fresh ones, its lines, those a fresh
 * zone's population reaches (`seen`, as its view on the network takes them), and its views of every kind of day */
interface SideCluster { zones: CityId[]; fresh: CityId[]; all: Solve["layout"]; seen: Set<string>; ests: DayDemand[] }

/** T-4220 (notes/T-4220.md, "The pick" 5): an edit made during a whole solve is solved aside this long after the last
 * edit, so edits arriving together share one side job */
const ASIDE_QUIET_MS = 1000;
/** T-4220: a side job starts only where its expected time is under this share of the main pool's to the edit's lines
 * (first guess) */
const ASIDE_GAIN = 0.7;
/** T-4220: the side pool's start, before its plan can be asked for (0.5 s on New York, stage 3; a guess for slower machines) */
const ASIDE_START_MS = 1500;
/** T-4220: the side pool's failures in one game after which no side job starts until another game */
const ASIDE_FAILS = 2;

/** What the side job and the focus pool read of the pool and the figures on screen. */
export interface AsideHost {
  readonly cur: Solve | null;
  readonly hold: { version?: number } | null;
  readonly waiting: { svc: Service; arrivedAt: number } | null;
  readonly computeN: number;
  readonly holding: Holding | null;
  readonly failed: boolean;
  readonly editAt: number;
  readonly opened: Set<string>;
  readonly shownSnap: ShownStore;
  readonly log: Solve[];
  readonly levels: DemandLod;
  readonly netSeq: WeakMap<Service, number>;
  readonly netWorld: WeakMap<Service, number>;
  lastTrouble: string;
  readonly bytes: Map<string, number>;
  readonly periodsOf: number[][];
  readonly dayTable: number[];
  readonly periodTable: number[];
  readonly pendingQueries: QueriesHost["pendingQueries"];
  readonly ahead: { svc: Service; markets: Set<CityId>; arrived?: boolean } | null;
  readonly cityVersion: Map<CityId, number>;
  /** the figures the publishes merge into; `days` is what `demandByDay` is made from (the side job's over them) */
  readonly mainDays: DayDemand[];
  days: DayDemand[];
  readonly memWorker: number;
  readonly memBase: number;
  /** the page's memory with `add` more fits the budget as the pool's growth counts it */
  memFits(add: number): boolean;
  nextVersion(): number;
  progress(): void;
  firm(): boolean;
  quickHold(s: Solve): boolean;
  solveNeed(svc: Service | null): Set<CityId> | null;
  reachedSet(svc: Service | null): Set<CityId> | null;
  latest(): Service | null;
  inOrder(work: () => Promise<void> | void): void;
  daysOf(s: Pick<Solve, "version" | "svc">, layout: Solve["layout"], round: number, final: boolean, res: Result[], noCorridors?: boolean): Promise<DayDemand[]>;
  viewMsg(): ToDemand;
  downloadPack(id: CityId): Promise<[Uint8Array, Uint8Array]>;
  cacheShown(): boolean;
  selectedZone(): CityId | null;
  selectedAhead(s: Solve): boolean;
  lengthsAhead(): void;
  reply(i: number, msg: FromDemand): msg is Reply;
  askTurn(): void;
  checkHold(): void;
}

export class DemandAside {
  constructor(private h: AsideHost) {}

  /**
   * T-4220 (notes/T-4220.md, "The pick" 5): the side job's pool, one worker holding up to `ASIDE_MAX_ZONES` zones. Never
   * alive beside `fpool` (T-2045's and T-2605's): it ends a refine aside as it starts; a refine wanted while no side job
   * is in hand or about to be decided ends it in turn (`refineAside`, T-4307).
   * An edit does not end it: its zones and its copy of the snapshot stay for the next edit made during the same whole
   * solve. A side job ending, or a final shown, with no whole solve running or no zone held there ends it (`asideIdle`),
   * as does the main pool showing the last side job's network or a newer one, or that of the side job in hand, whose
   * figures could then never be shown (`sideCovered`). It answers no question: a side job leaves its zones' populations
   * there on its own network (T-4297).
   */
  apool: FocusPool | null = null;
  /** the level each zone was posted to it at, and those opening there */
  private alevel = new Map<CityId, number>();
  private aopening = new Map<CityId, () => void>();
  /** the exchange in hand with it: each of its messages goes here until it answers (null: the pool ended) */
  private atake: ((msg: FromDemand | null) => void) | null = null;
  /** the side job in hand, or a dev call's: one at a time */
  private asideJob: { svc: Service; gen: number } | null = null;
  /** the snapshot generation each network's side job was decided on (started or refused): once a generation */
  private asideDecided = new WeakMap<Service, number>();
  /** the pool failed: none starts again until a whole snapshot comes after; `ASIDE_FAILS` failures in a game, none until
   * another game (a worker that runs out of memory on its zones would otherwise start, and fail, at every whole solve) */
  asideBroken = false;
  private asideFails = 0;
  /** T-4307: networks whose side job was decided and shows nothing (`asideNothing`): T-2605's refine of an edit may run */
  private asideNone = new WeakSet<Service>();
  /** a side job waits for the running solve's time left (`unitsLeft`), looked at again at its next `work` */
  asideWaitsLeft = false;
  private asideTimer = 0;
  /** ?debug=1: each side job decided, oldest first */
  asideLog: AsideLog[] = [];

  /** T-4220: the network a side job is wanted for and the running whole solve it would beat: (a) a network held behind
   * that solve (`firm`; not one taken to go at its local result, `quickHold`), or (b) that solve's own network when it
   * shows no local result (started again after T-3925's cut, or an edit solved whole at once): every solving worker's
   * plan is in and one has no local stage, which sends them all to the whole solve at once (T-1733; stage 8: with
   * several workers one whose populations outlived the cut, or with a smaller share of the edit, can still have one) */
  private asideWanted(): { svc: Service; s: Solve; held: boolean } | null {
    const s = this.h.cur;
    if (!s || s.barrier !== false || s.rough || s.published >= ROUNDS || this.h.hold || gameLoadArmed()) return null;
    const w = this.h.waiting;
    if (w) return w.svc !== s.svc && this.h.firm() && !this.h.quickHold(s) ? { svc: w.svc, s, held: true } : null;
    if (s.refresh) return null;
    const plans = Array.from({ length: this.h.computeN }, (_, k) => s.localPlans?.[k]);
    return plans.every((v) => v !== undefined) && plans.some((v) => v === 0) ? { svc: s.svc, s, held: false } : null;
  }

  /** T-4220: why no side job may run here now, or null */
  private asideOff(): string | null {
    if (perfOff("editAside") || perfOff("focus")) return "off";
    if (smallDevice() || addressLimited()) return "device";
    // (`?split=1`: T-3373 B's solves are all whole, round by round, with no snapshot)
    if (this.h.holding) return "split";
    if (this.h.failed || this.asideBroken || this.asideFails >= ASIDE_FAILS) return "pool";
    return null;
  }

  /** T-4220: look for a side job once the edits have been quiet `ASIDE_QUIET_MS` */
  asideSoon() {
    clearTimeout(this.asideTimer);
    this.asideTimer = 0;
    if (this.asideJob || !this.asideWanted()) return;
    const wait = this.h.editAt + ASIDE_QUIET_MS - performance.now();
    if (wait > 0) this.asideTimer = window.setTimeout(() => this.asideSoon(), wait + 5);
    else this.asideGo();
  }

  /** T-4220: the zones the main pool's solve of `svc` would cover, in the registry's order: those open and those it
   * needs (one not open yet is refused by the plan, as one opened since the snapshot); null while its reach is not known */
  private asideCities(svc: Service): CityId[] | null {
    const need = this.h.solveNeed(svc);
    return need && CITIES.map((c) => c.id).filter((id) => this.h.opened.has(id) || need.has(id));
  }

  /**
   * T-4220: a side job for the network wanted now, decided once per network and snapshot generation: once the running
   * solve's snapshot is in from every solving worker and whole on the page, and that solve's time left is known. Refused
   * on the page (`asideOff`, the fares changed since the figures on screen, the side pool's memory, too little left to
   * gain), else planned in the side pool; solved there if the plan has fresh zones held at the main pool's levels now,
   * they fit in memory too, and the side job's expected time is under `ASIDE_GAIN` of the main pool's (`asideRun`).
   * With no side job in hand after it, T-2605's refine may run (`refineAside`).
   */
  private asideGo() {
    try { this.asideDecide(); } finally { if (!this.asideJob) this.refineAside(); }
  }
  private asideDecide() {
    const want = this.asideWanted();
    if (!want || this.asideJob) return;
    const { svc, s, held } = want;
    // (`shownIn` looks again once the running solve's snapshot is in, the next `work` once its time left is known; a
    // solve whose workers were not asked for it has none coming)
    if (this.h.shownSnap.sent(s.version).size < this.h.computeN) {
      if (!s.snap) this.asideNothing(svc);
      return;
    }
    const shown = this.h.shownSnap.forAside(), gen = shown?.gen ?? -1;
    if (this.asideDecided.get(svc) === gen) return;
    const left = unitsLeft(s, this.h.computeN, performance.now());
    if (left === null) { this.asideWaitsLeft = true; return; }
    this.asideDecided.set(svc, gen);
    const ent: AsideLog = { version: this.h.nextVersion(), on: s.version, gen, held, at: performance.now(), mainMs: left };
    this.asideLog.push(ent);
    if (this.asideLog.length > 50) this.asideLog.shift();
    const no = (refused: string, why: string) => { this.asideEnd(ent, { refused, why }); this.asideNothing(svc); };
    const off = this.asideOff(), cities = this.asideCities(svc);
    // i18n-ignore (the dev log's)
    if (off) return no(off, off === "off" ? "?perfOff=editAside or focus" : off === "device" ? "a small or address-limited device" : off === "split" ? "?split=1" : this.asideFails >= ASIDE_FAILS ? `the side pool failed ${this.asideFails} times; none until another game` : "the side pool failed; none until the next snapshot");
    if (!shown) return no("snapshot", "no whole snapshot held"); // i18n-ignore
    if (!cities) return no("zones", "the network's reach is not known yet"); // i18n-ignore
    // (the fare test the plan makes, on the page: a fare edit never starts the pool to be refused there)
    const shownSvc = this.h.log.find((x) => x.version === demandView.peek()?.version)?.svc;
    if (shownSvc && JSON.stringify(shownSvc.fare) !== JSON.stringify(svc.fare)) return no("fares", "the fares changed since the figures on screen"); // i18n-ignore
    if (!this.asideFits([])) return no("memory", "the side pool and the snapshot would pass the memory budget"); // i18n-ignore
    if (ASIDE_GAIN * left <= (this.apool?.alive ? 0 : ASIDE_START_MS)) return no("slower", `the main pool's ${Math.round(left)} ms left`); // i18n-ignore
    this.asideJob = { svc, gen };
    void this.asideRun(ent, svc, s, held, shown, cities).catch((err) => no("error", String(err))).finally(() => {
      this.asideJob = null;
      this.asideIdle();
      this.asideSoon();
      this.refineAside();
    });
  }

  /** T-4220: a side job's plan, its zones opened and its solve, as `asideGo` decides (its results are not shown yet:
   * stage 7) */
  private async asideRun(ent: AsideLog, svc: Service, s: Solve, held: boolean, shown: AsideShown, cities: CityId[]) {
    const { version, gen } = ent;
    const no = (refused: string, why: string) => { this.asideEnd(ent, { refused, why }); this.asideNothing(svc); };
    const s1 = (ms: number) => `${(ms / 1000).toFixed(1)} s`; // i18n-ignore
    const pool = this.asidePool(), { net, ids } = packService(svc);
    const plan = await this.asideAsk(pool, (p) => p.aside({ kind: "aside", version, net, ids, rounds: ROUNDS, cities, gen, shown, ...(perfOff("periods") ? { fresh: true } : {}) }), (m) => (m.kind === "asidePlan" && m.version === version ? m.plan : undefined));
    ent.planMs = performance.now() - ent.at;
    if (!plan) return no("pool", "the side pool ended"); // i18n-ignore
    if (!plan.refused) this.sideFresh(svc, plan);
    if (plan.refused) return no(plan.refused, plan.why ?? "");
    ent.fresh = plan.fresh.map((z) => z.id);
    ent.periods = plan.periods;
    ent.expMs = plan.ms;
    if (!plan.fresh.length) return no("nothing", "no zone's view moved"); // i18n-ignore
    if (plan.ms === null) return no("time", "a fresh population's pass times are not known"); // i18n-ignore
    const level = plan.fresh.filter((z) => (this.h.levels.levelPosted.get(z.id) ?? LOD_FINE) !== z.level);
    if (level.length) return no("level", `${level.map((z) => z.id).join(",")} held at another level now`); // i18n-ignore
    if (!this.asideFits(plan.fresh)) return no("memory", `with ${ent.fresh.join(",")} open there the side pool would pass the memory budget`); // i18n-ignore
    const openExp = this.asideOpenMs(plan.fresh), main = this.asideMainMs(s, held, plan);
    ent.openExp = openExp;
    ent.mainMs = main;
    if (main === null || !(plan.ms + openExp < ASIDE_GAIN * main)) return no("slower", `${s1(plan.ms + openExp)} against the main pool's ${main === null ? "not known" : s1(main)}`); // i18n-ignore
    // (the newest network and the newest snapshot win: a side job for an older one is never solved)
    const still = () => this.asideWanted()?.svc === svc && this.h.shownSnap.forAside()?.gen === gen;
    if (!still()) return this.asideEnd(ent, { superseded: true });
    const t0 = performance.now();
    if (!(await this.asideOpen(plan.fresh))) return no("pool", "the side pool ended while its zones opened"); // i18n-ignore
    ent.openMs = performance.now() - t0;
    const now = this.h.shownSnap.forAside();
    if (!still() || !now) return this.asideEnd(ent, { superseded: true });
    let results = 0;
    // (each cluster's periods, by its zones)
    const got = new Map<string, (Result | undefined)[]>();
    this.asideSeq = this.h.netSeq.get(svc) ?? -1;
    const done = await this.asideAsk(pool, (p) => p.asideSolve({ kind: "solve", version, net, ids, rounds: ROUNDS, ...(perfOff("chunks") ? { exactMarket: true } : {}), ...(perfOff("farChunks") ? { nearChunks: true } : {}), ...(perfOff("periods") ? { fresh: true } : {}), aside: { gen, cities, shown: now } }), (m) => {
      if (m.kind === "asideDone" && m.version === version) return m;
      if (m.kind === "result" && m.version === version && m.cluster?.aside) {
        results++;
        const k = m.cluster.cities.join();
        if (!got.has(k)) got.set(k, PERIODS.map(() => undefined));
        got.get(k)![m.period] = m;
      }
      return undefined;
    });
    if (!done) return no("pool", "the side pool ended while it solved"); // i18n-ignore
    ent.workerMs = done.ms;
    ent.results = results;
    ent.sums = done.sums;
    if (done.plan.refused) return no(done.plan.refused, done.plan.why ?? "");
    if (done.stale) return this.asideEnd(ent, { stale: true });
    const not = await this.asideShow(ent, svc, now, done.plan, got);
    this.asideEnd(ent, not ? { done: true, notShown: not } : { done: true });
    // (not shown with its network still the newest: none comes for it; a newer one's side job is decided next)
    if (not && this.h.latest() === svc) this.asideNothing(svc);
  }

  /**
   * T-4307: the side job decided for `svc` shows nothing and none comes for it (refused, failed, or not shown with `svc`
   * still the newest). Figures on screen from an older network's side job go: they may be of an edit the player has
   * undone or changed again since, and nothing would replace them before the main pool's result of `svc` (on a big
   * game a whole solve later). The main pool's figures show until then, as with no side job; T-2605's refine of an edit
   * of the zone in view may run for `svc` instead (`refineAside`). Figures of `svc`'s own network stay.
   */
  private asideNothing(svc: Service) {
    this.asideNone.add(svc);
    const o = this.side;
    if (o && (this.h.netSeq.get(svc) ?? -1) > o.seq) this.dropOverlay();
  }

  /** T-4220: a side job decided, its log entry ended (on the dev server, the console's line) */
  private asideEnd(ent: AsideLog, more: Partial<AsideLog>) {
    Object.assign(ent, more, { endAt: performance.now() });
    if (!import.meta.env.DEV) return;
    const s1 = (ms: number | null | undefined) => (ms === null || ms === undefined ? "not known" : `${(ms / 1000).toFixed(1)} s`); // i18n-ignore
    const head = `T4220 aside v${ent.version} (${ent.held ? "held behind" : "the network of"} v${ent.on}, snapshot gen ${ent.gen})`; // i18n-ignore
    const fresh = ent.fresh ? `${ent.fresh.join(",")} fresh, periods ${ent.periods?.join(",") || "none"}` : ""; // i18n-ignore
    // i18n-ignore
    console.info(ent.refused ? `${head}: refused, ${ent.refused}: ${ent.why}${fresh ? ` (${fresh})` : ""}` : ent.superseded ? `${head}: a newer network or snapshot came before its solve${fresh ? ` (${fresh})` : ""}` : `${head}: ${fresh}; ${ent.stale ? "stale (a newer job came first)" : `${ent.results} results, ${ent.notShown ? `not shown (${ent.notShown})` : `${ent.shown} clusters shown`}`}; ${s1(ent.endAt! - ent.at)} in all: plan ${s1(ent.planMs)}, opening ${s1(ent.openMs)}, worker ${s1(ent.workerMs)}; expected ${s1(ent.expMs)} and ${s1(ent.openExp)} opening against the main pool's ${s1(ent.mainMs)}`);
  }

  /** the side job's figures on screen, by cluster (`game`: the `gameLoadSeq` they are of; `removed`: lines on screen its
   * network no longer has), until the main pool shows its network or a newer one there (`sideCovered`), a later side
   * job's replace them, or a newer network's plan finds one of its fresh zones as on screen (`sideFresh`) */
  private side: { svc: Service; seq: number; game: number; version: number; removed: Set<string>; clusters: SideCluster[] } | null = null;
  /** per zone, the newest network (`netSeq`) a final of the main pool has been shown for; `coveredAll`: a whole final's */
  private coveredAt = new Map<CityId, number>();
  private coveredAll = -1;
  /** the network order of the last side job solved: once the main pool shows it or a newer one, the side pool ends */
  private asideSeq = Infinity;

  /**
   * T-4220 (notes/T-4220.md, "The pick" 6, "Stage 7"): a side job's figures put on screen over the main pool's, in place
   * of any earlier side job's. Not when its network is no longer the newest (an undo or another edit came meanwhile, which
   * the next side job covers), another game came, or the main pool has shown a final of its network or a newer one in the
   * cluster (a held edit's own local result, which races it once the running solve's final is in). Its lines read as
   * worked out (`linesSettled`); questions, the bubbles, the level of detail and "Calculating trips" stay the main
   * pool's. Resolves why nothing was shown, or "".
   */
  private asideShow(ent: AsideLog, svc: Service, shown: AsideShown, plan: AsideAnswer, got: Map<string, (Result | undefined)[]>): Promise<string> {
    const seq = this.h.netSeq.get(svc) ?? -1, game = gameLoadSeq.peek();
    const { net, layout } = packService(svc);
    return new Promise<string>((done) => this.h.inOrder(async () => {
      let why = "";
      try {
        // i18n-ignore (the dev log's)
        const gone = () => (game !== gameLoadSeq.peek() ? "another game" : this.h.latest() !== svc ? "a newer network came" : !this.h.days[0]?.view ? "nothing on screen" : "");
        if ((why = gone())) return;
        const off = new Uint32Array(net.lineN.length + 1);
        for (let l = 0; l < net.lineN.length; l++) off[l + 1] = off[l] + net.lineN[l];
        const wide = shown.flags.wide || shown.flags.whole;
        const clusters: SideCluster[] = [];
        for (const c of plan.clusters) {
          // (a side job's results name the cluster's fresh zones, `sideJob`)
          const res = got.get(c.fresh.join());
          if (!res || res.some((r) => !r) || this.coveredFrom(c.zones) >= seq) continue;
          const idx = Array.from(res[0]!.cluster!.lines), all = idx.map((l) => layout[l]).filter(Boolean);
          // (a city's population sees the cluster's lines with a stop it reaches, `reachView`; with `wide` or `whole`, all)
          const reach = wide ? [] : c.fresh.map((id) => cityReach(net, id, shown.zones.find((z) => z.id === id)?.box ?? null));
          const sees = (l: number) => wide || reach.some((r) => { for (let k = off[l]; k < off[l + 1]; k++) if (r[net.stops[k]]) return true; return false; });
          const seen = new Set(idx.filter(sees).map((l) => layout[l]?.id).filter((id): id is string => !!id));
          const ests = await this.h.daysOf({ version: ent.version, svc }, all, ROUNDS, true, res as Result[], true);
          clusters.push({ zones: c.zones, fresh: c.fresh, all, seen, ests });
        }
        if ((why = gone())) return;
        const keep = clusters.filter((c) => this.coveredFrom(c.zones) < seq);
        // i18n-ignore
        if (!keep.length) return void (why = clusters.length ? "the main pool showed its network first" : "no cluster whole");
        const ids = new Set(layout.map((l) => l.id));
        this.side = { svc, seq, game, version: ent.version, removed: new Set([...this.h.days[0].view!.lines.keys()].filter((id) => !ids.has(id))), clusters: keep };
        this.h.days = this.h.mainDays;
        const under = this.h.mainDays[0].view!;
        linesSettled(keep.flatMap((c) => (c.ests[0].view ? [...this.sideTakes(c, under, c.ests[0].view)] : [])), this.h.netWorld.get(svc) ?? -1);
        ent.shown = keep.length;
      } finally {
        done(why);
      }
    }));
  }

  /** `days` with the side job's figures over them: in each cluster the lines it takes (`sideTakes`) with their stations and
   * purpose entries, and its fresh zones' views; lines its network removed go. The totals, the market's figures, the other
   * zones, lines and stations, the bubbles and the view's version, round and final flag stay as `days` has them. */
  sideOver(days: DayDemand[]): DayDemand[] {
    const o = this.side;
    if (!o) return days;
    if (o.game !== gameLoadSeq.peek()) {
      this.side = null;
      return days;
    }
    // (kinds of day standing in for another share their views: put over once)
    const made = new Map<DayDemand, { ests: DayDemand[]; out: DayDemand }[]>();
    return days.map((d, k) => {
      const under = d.view;
      if (!under) return d;
      const ests = o.clusters.map((c) => c.ests[k]);
      const was = made.get(d)?.find((m) => m.ests.every((e, i) => e === ests[i]));
      if (was) return was.out;
      const lines = new Map(under.lines), stations = new Map(under.stations);
      for (const id of o.removed) lines.delete(id);
      let purposes = under.purposes;
      const zones: [CityId, DemandView][] = [];
      o.clusters.forEach((c, i) => {
        const est = ests[i]?.view;
        if (!est) return;
        const take = this.sideTakes(c, under, est), at = new Set<string>();
        for (const l of c.all) if (take.has(l.id)) for (const id of [...l.stops, ...(l.back ?? [])]) if (est.stations.has(id)) at.add(id);
        for (const id of take) lines.set(id, est.lines.get(id)!);
        for (const id of at) stations.set(id, est.stations.get(id)!);
        if (est.purposes) {
          purposes = new Map(purposes);
          for (const [key, p] of est.purposes) {
            const old = purposes.get(key);
            const pl = new Map(old?.lines), ps = new Map(old?.stations);
            for (const id of take) { const l = p.lines.get(id); if (l) pl.set(id, l); }
            for (const id of at) { const v = p.stations.get(id); if (v) ps.set(id, v); }
            purposes.set(key, { lines: pl, stations: ps });
          }
        }
        for (const id of c.fresh) { const v = ests[i].cities.get(id); if (v) zones.push([id, v]); }
      });
      const view = { ...under, lines, stations, purposes };
      const cities = new Map<CityId, DemandView>();
      for (const [id, v] of d.cities) cities.set(id, { ...v, lines, stations, purposes });
      for (const [id, v] of zones) cities.set(id, { ...view, tripsPerDay: v.tripsPerDay, railTripsPerDay: v.railTripsPerDay, trainShareByPeriod: v.trainShareByPeriod, split: v.split });
      const out: DayDemand = { view, cities, intercity: d.intercity };
      made.set(d, [...(made.get(d) ?? []), { ests, out }]);
      return out;
    });
  }

  /** the lines of side cluster `c` that take its figures over `under`'s: those a fresh zone's population sees, and those
   * `under` has no figures for on their stops, trains and cars (added or changed since); never one `under` shows at
   * other fares (T-3303) */
  private sideTakes(c: SideCluster, under: DemandView, est: DemandView): Set<string> {
    const out = new Set<string>();
    for (const l of c.all) {
      const got = est.lines.get(l.id);
      if (!got) continue;
      const was = under.lines.get(l.id);
      const fits = !!was && was.stops?.join() === got.stops?.join() && was.tph?.join() === got.tph?.join() && was.cars === got.cars;
      if ((c.seen.has(l.id) || !fits) && takesMarketless(was, got)) out.add(l.id);
    }
    return out;
  }

  /** T-4220: the main pool shows a final of `s` for `zones` (null: its whole final). The side job's figures there of
   * `s`'s network or an older one go; once it is the network of the side job in hand (with none, of the last one) or a
   * newer one, the side pool ends too (`asideIdle` keeps it through an older final, for an edit made during the next
   * whole solve). */
  sideCovered(s: Solve, zones: readonly CityId[] | null) {
    const seq = this.h.netSeq.get(s.svc) ?? -1;
    if (!zones) this.coveredAll = Math.max(this.coveredAll, seq);
    else for (const id of zones) this.coveredAt.set(id, Math.max(this.coveredAt.get(id) ?? -1, seq));
    const o = this.side;
    if (o && seq >= o.seq) {
      const z = zones && new Set(zones);
      o.clusters = z ? o.clusters.filter((c) => !c.zones.some((id) => z.has(id))) : [];
      for (const l of s.layout) o.removed.delete(l.id);
      if (!o.clusters.length) this.side = null;
    }
    // (T-4307: the job in hand's figures could then never be shown: a hung or slow one ends here too)
    const job = this.asideJob;
    if (seq >= (job ? this.h.netSeq.get(job.svc) ?? -1 : this.asideSeq)) this.endAside();
  }
  /** the newest network a final of the main pool has been shown for in any of `zones` */
  private coveredFrom(zones: readonly CityId[]): number {
    return Math.max(this.coveredAll, ...zones.map((id) => this.coveredAt.get(id) ?? -1));
  }

  /** T-4220: a newer network's plan. A cluster of the side job's figures on screen with a fresh zone the plan finds as on
   * screen (the edit there undone) is of an edit the player no longer has: it goes, and the main pool's figures show */
  private sideFresh(svc: Service, plan: AsideAnswer) {
    const o = this.side;
    if (!o || (this.h.netSeq.get(svc) ?? -1) <= o.seq) return;
    const fresh = new Set(plan.fresh.map((z) => z.id));
    const keep = o.clusters.filter((c) => c.fresh.every((id) => fresh.has(id)));
    if (keep.length === o.clusters.length) return;
    o.clusters = keep;
    if (!keep.length) this.side = null;
    this.h.days = this.h.mainDays;
  }

  /** T-4220: another game: the side job's figures and what the main pool has shown go */
  dropSide() {
    this.coveredAt.clear();
    this.coveredAll = -1;
    this.asideSeq = Infinity;
    this.asideFails = 0;
    this.dropOverlay();
  }

  /** the side job's figures leave the screen (only those: what the main pool has shown stays known, `coveredFrom`) */
  dropOverlay() {
    if (!this.side) return;
    this.side = null;
    this.h.days = this.h.mainDays;
  }

  /** T-4220: the side pool, started if it is not running (T-2605's refine aside ends: its zone's figures stay shown until
   * the next result) */
  private asidePool(): FocusPool {
    if (this.apool?.alive) return this.apool;
    this.endFocus();
    this.alevel.clear();
    return (this.apool = new FocusPool(1, [periodsOfWorker(0, 1)], {
      message: (_, msg) => this.atake?.(msg),
      opened: (id) => { this.aopening.get(id)?.(); this.aopening.delete(id); },
      // i18n-ignore
      failed: (why) => { console.warn(`demand: the side pool stopped (${why})`); this.h.lastTrouble = `side pool stopped: ${why}`; this.asideBroken = true; this.asideFails++; this.endAside(); },
    }, this.h.viewMsg(), false, ASIDE_MAX_ZONES));
  }

  /** T-4220: the side pool's workers go; an exchange or an opening waiting on it ends */
  endAside() {
    const p = this.apool;
    if (!p) return;
    this.apool = null;
    p.end();
    this.alevel.clear();
    for (const r of this.aopening.values()) r();
    this.aopening.clear();
    this.atake?.(null);
    // (T-2605's relevel aside waited for it)
    queueMicrotask(() => this.refineAside());
  }

  /** T-4220: the side pool ends unless a whole solve runs that an edit could still be made during and it holds a zone */
  asideIdle() {
    const p = this.apool, s = this.h.cur;
    if (!p || this.asideJob) return;
    if (!p.open.length || !s || s.barrier !== false || s.rough || s.published >= ROUNDS) this.endAside();
  }

  /** an exchange with the side pool: `send`, then each of its messages to `take` until it answers (null: the pool ended) */
  private asideAsk<T>(pool: FocusPool, send: (p: FocusPool) => void, take: (msg: FromDemand) => T | undefined): Promise<T | null> {
    if (this.apool !== pool || !pool.alive) return Promise.resolve(null);
    this.atake?.(null); // (one at a time: an earlier exchange still waiting is answered as ended, T-4297)
    return new Promise<T | null>((done) => {
      this.atake = (msg) => {
        const v = msg ? take(msg) : null;
        if (v === undefined) return;
        this.atake = null;
        done(v);
      };
      send(pool);
    });
  }

  /** T-4220: `zones` open in the side pool at their levels (false: it ended meanwhile, or a pack did not download). Past its
   * cap the oldest of its other zones close first, so the pool never closes one of these to open another */
  private async asideOpen(zones: { id: CityId; level: number }[]): Promise<boolean> {
    const pool = this.apool;
    if (!pool?.alive) return false;
    const want = new Set(zones.map((z) => z.id));
    const go = zones.filter(({ id, level }) => !(pool.open.includes(id) && this.alevel.get(id) === level));
    for (const { id } of go) if (pool.holds(id)) pool.close(id);
    for (const id of [...pool.open, ...pool.opening]) if (!want.has(id) && pool.open.length + pool.opening.size + go.length > ASIDE_MAX_ZONES) pool.close(id);
    try {
      await Promise.all(go.map(async ({ id, level }) => {
        const [header, bin] = await this.h.downloadPack(id);
        if (this.apool !== pool) return;
        this.aopening.get(id)?.();
        const opened = new Promise<void>((r) => this.aopening.set(id, r));
        this.alevel.set(id, level);
        const own = bin.byteOffset === 0 && bin.byteLength === bin.buffer.byteLength ? bin.buffer as ArrayBuffer : bin.slice().buffer;
        pool.post({ id, header: new TextDecoder().decode(header), bin: own, level });
        await opened;
      }));
    } catch (err) {
      console.warn(`demand: a side job's zone did not download (${String(err)})`); // i18n-ignore
      return false;
    }
    return this.apool === pool && zones.every(({ id }) => pool.open.includes(id));
  }

  /** T-4220: the ms to open `zones` in the side pool where not open there at their levels, as the load's model has a city
   * pack (`OPEN_CITY_MS`, `OPEN_MS_PER_MB`), one after another in its one worker */
  private asideOpenMs(zones: { id: CityId; level: number }[]): number {
    const p = this.apool;
    return zones.reduce((ms, { id, level }) => (p?.open.includes(id) && this.alevel.get(id) === level ? ms : ms + OPEN_CITY_MS + OPEN_MS_PER_MB.city * (this.h.bytes.get(id) ?? GUESS_BYTES) / 1e6), 0);
  }

  /** T-4220: the main pool's expected ms to the edit's lines: the running whole solve's time left, and for a network held
   * behind it, its local stage after that, the plan's periods dealt over the solving workers as the main pool deals them */
  private asideMainMs(s: Solve, held: boolean, plan: AsideAnswer): number | null {
    const left = unitsLeft(s, this.h.computeN, performance.now());
    if (left === null || !held || plan.ms === null || !plan.periods.length) return left;
    const most = Math.max(...this.h.periodsOf.slice(0, this.h.computeN).map((qs) => plan.periods.filter((q) => qs.includes(q)).length));
    return left + plan.ms * most / plan.periods.length;
  }

  /** T-4220: the side pool with `zones` open there too fits the memory budget as `memShort` counts the page: a worker's JS
   * (`MEM_WORKER`), its WASM (as last reported, else a start's), the snapshot copied there, and each zone not open there at
   * its level by `zoneGB` */
  private asideFits(zones: { id: CityId; level: number }[]): boolean {
    const p = this.apool?.alive ? this.apool : null;
    let add = this.h.memWorker + this.h.shownSnap.bytes() + (p?.mem.length ? p.mem.reduce((a, b) => a + (b ?? 0), 0) : this.h.memBase);
    for (const { id, level } of zones) if (!(p?.open.includes(id) && this.alevel.get(id) === level)) add += zoneGB(id, level === LOD_COARSE) * 2 ** 30;
    return this.h.memFits(add);
  }

  /** the newest network and the snapshot a side job's dev call goes against, or null (logged) */
  private devAsideOn(what: string) {
    const svc = this.h.latest(), shown = this.h.shownSnap.forAside(), cities = svc && this.asideCities(svc);
    // i18n-ignore
    if (!svc || !shown || !cities || this.asideJob) { console.info(`T4220 ${what}: ${this.asideJob ? "a side job is in hand" : "no whole snapshot held"}`); return null; }
    return { ...packService(svc), svc, shown, version: this.h.nextVersion(), cities };
  }

  /**
   * T-4220 stage 3, dev server only (`?debug=1`, `twDemand.client.asidePlan()`): the side job's plan for the newest
   * network against the snapshot held, in the side pool, logged and returned.
   */
  async asidePlan(): Promise<AsideAnswer | null> {
    if (!import.meta.env.DEV) return null;
    const on = this.devAsideOn("aside plan"); // i18n-ignore
    if (!on) return null;
    this.asideJob = { svc: on.svc, gen: on.shown.gen };
    try { return await this.devPlan(on); } finally { this.asideJob = null; this.asideIdle(); }
  }
  private async devPlan(on: NonNullable<ReturnType<DemandAside["devAsideOn"]>>): Promise<AsideAnswer | null> {
    const { net, ids, cities, version, shown } = on, t0 = performance.now();
    const plan = await this.asideAsk(this.asidePool(), (p) => p.aside({ kind: "aside", version, net, ids, rounds: ROUNDS, cities, gen: shown.gen, shown, ...(perfOff("periods") ? { fresh: true } : {}) }), (m) => (m.kind === "asidePlan" && m.version === version ? m.plan : undefined));
    if (!plan) return null;
    const qs = (m: number) => PERIODS.map((_, q) => q).filter((q) => m & (1 << q)).join(",") || "none";
    const s = (ms: number | null) => (ms === null ? "not known" : `${(ms / 1000).toFixed(1)} s`); // i18n-ignore
    // i18n-ignore
    console.info(plan.refused ? `T4220 aside plan v${version} (snapshot ${shown.pops.length} populations): refused, ${plan.refused}: ${plan.why}` : `T4220 aside plan v${version} (snapshot ${shown.pops.length} populations): ${plan.fresh.length ? plan.fresh.map((z) => `${z.id}${z.level === LOD_COARSE ? " coarse" : ""}`).join(",") : "no zone"} fresh of ${shown.zones.length}; ${plan.clusters.map((c) => `cluster ${c.zones.slice(0, 6).join(",")}${c.zones.length > 6 ? ",..." : ""}: periods ${c.solve.join(",") || "none"} solved, ${qs(c.keep)} kept, ${s(c.ms)}`).join("; ") || "nothing to solve"}; expected ${s(plan.ms)}; planned in ${Math.round(plan.planMs)} ms, answered in ${Math.round(performance.now() - t0)} ms`);
    return plan;
  }

  /**
   * T-4220 stage 4, dev server only (`?debug=1`, `twDemand.client.aside()`): a side job for the newest network against the
   * snapshot held, in the side pool: planned, its fresh zones opened there at the level the snapshot's solve held them
   * (refused when the main pool holds one at another level now), then solved, whatever the start rule would say. Logs
   * `T4220 aside ...` and returns the plan, its end (`asideDone`), its results by period and bubble sums, and from those
   * results by the page's own reduction (`dayViews`, the weekday) each of its clusters' lines' riders and stations'
   * boardings, to set beside a main-pool solve of the same network.
   */
  async aside(): Promise<{ plan: AsideAnswer; done?: Extract<FromDemand, { kind: "asideDone" }>; results?: Result[]; sums?: Extract<FromDemand, { kind: "sums" }>[]; lines?: Record<string, number>; stations?: Record<string, number>; openMs?: number; ms?: number } | null> {
    if (!import.meta.env.DEV) return null;
    const on = this.devAsideOn("aside"); // i18n-ignore
    if (!on) return null;
    this.asideJob = { svc: on.svc, gen: on.shown.gen };
    try { return await this.devAside(on); } finally { this.asideJob = null; this.asideIdle(); }
  }
  private async devAside(on: NonNullable<ReturnType<DemandAside["devAsideOn"]>>) {
    const t0 = performance.now(), plan = await this.devPlan(on);
    if (!plan || plan.refused) return plan && { plan };
    const { net, ids, layout, cities, version, shown } = on;
    const off = plan.fresh.filter((z) => (this.h.levels.levelPosted.get(z.id) ?? LOD_FINE) !== z.level);
    // i18n-ignore
    if (off.length) { console.info(`T4220 aside v${version}: refused, level: ${off.map((z) => z.id).join(",")} held at another level now`); return { plan: { ...plan, refused: "level" as const, why: off.map((z) => z.id).join(",") } }; }
    const tOpen = performance.now(), pool = this.apool;
    if (!pool || !(await this.asideOpen(plan.fresh))) return { plan };
    const openMs = performance.now() - tOpen, results: Result[] = [], sums: Extract<FromDemand, { kind: "sums" }>[] = [];
    const done = await this.asideAsk(pool, (p) => p.asideSolve({ kind: "solve", version, net, ids, rounds: ROUNDS, ...(perfOff("chunks") ? { exactMarket: true } : {}), ...(perfOff("farChunks") ? { nearChunks: true } : {}), ...(perfOff("periods") ? { fresh: true } : {}), aside: { gen: shown.gen, cities, shown } }), (m) => {
      if (m.kind === "asideDone") return m;
      if (m.kind === "result" && m.cluster?.aside) results.push(m);
      else if (m.kind === "sums" && m.aside) sums.push(m);
      return undefined;
    });
    if (!done) return { plan };
    // each cluster's five periods, its lines' riders and stations' boardings a weekday as the page works them out
    const lines: Record<string, number> = {}, stations: Record<string, number> = {};
    const byCluster = new Map<string, Result[]>();
    for (const r of results) { const k = r.cluster!.cities.join(); byCluster.set(k, [...(byCluster.get(k) ?? []), r]); }
    for (const rs of byCluster.values()) {
      const res = PERIODS.map((_, q) => rs.find((r) => r.period === q));
      if (res.some((r) => !r)) continue;
      const own = new Set(rs[0].cluster!.lines);
      const [d] = dayViews({ version, round: ROUNDS, final: true, layout: layout.filter((_, i) => own.has(i)), res: res.map((r) => dayResultOf(r!)), dayTable: this.h.dayTable, peakHourFactor: PERIODS.map((_, q) => this.h.periodTable[q * PERIOD_STRIDE + 5] ?? 1), solved: [], places: INTERCITY_PLACES.length, days: [0], noCorridors: true });
      for (const [id, l] of d.view.lines) lines[id] = l.ridersPerDay;
      for (const [id, st] of d.view.stations) stations[id] = st.boardings;
    }
    const s1 = (ms: number) => `${(ms / 1000).toFixed(1)} s`; // i18n-ignore
    const solved = [...new Set(results.map((r) => r.period))].sort().join(",");
    // i18n-ignore
    console.info(done.plan.refused ? `T4220 aside v${version}: refused, ${done.plan.refused}: ${done.plan.why}` : done.stale ? `T4220 aside v${version}: stale (a newer job came first)` : `T4220 aside v${version} (snapshot gen ${shown.gen}): ${plan.fresh.map((z) => z.id).join(",")} fresh of ${shown.zones.length} zones; ${results.length} results (periods ${solved}); ${Object.keys(lines).length} lines, ${Math.round(Object.values(lines).reduce((a, b) => a + b, 0))} riders; bubble sums of ${done.sums?.join(",") || "none"}; ${s1(done.ms)} in the worker, expected ${plan.ms === null ? "not known" : s1(plan.ms)}, opening ${s1(openMs)}, ${s1(performance.now() - t0)} in all`);
    return { plan, done, results, sums, lines, stations, openMs, ms: performance.now() - t0 };
  }

  // --- T-2045: the zone in view solved alone, to its last round, while a game load solves ---------

  /** the focus pool of the game loading (`demandFocus.ts`), null outside a load or with ?perfOff=focus */
  fpool: FocusPool | null = null;
  /** its solve in hand */
  fsolve: Solve | null = null;
  /** per zone, the focus solve its figures are shown from and those figures (its lines alone, for
   * putting in again over the load's own estimates) */
  fshown = new Map<CityId, { s: Solve; ests: DayDemand[]; round: number }>();
  /** the focus pool's bubble sums, as `pushed` */
  fpushed = new Map<string, { mask: number; sums: Float32Array; everyday: Float32Array | null }[]>();
  fversions = new Set<number>();
  /** zones whose pack the focus pool is downloading */
  private ffetching = new Set<CityId>();
  /** ?debug=1: when each focus solve was sent, its zone, and each round shown */
  flog: { version: number; zone: CityId; sentAt: number; openAt?: number; roundAt: number[] }[] = [];
  /** ?debug=1: each pack the focus pool downloaded, when asked and when in */
  fdlog: { id: CityId; at: number; got: number }[] = [];
  /** ?debug=1: when each zone opened in the focus pool */
  fopened: Map<CityId, number> | null = null;
  /** T-2605: the zone the focus pool refines aside (outside a load), or null */
  frefine: CityId | null = null;

  /**
   * T-2605: the zone in view went fine while a whole solve without the barrier runs, which solves it coarse; the
   * main pool's refine of it waits for that solve's final (`firm`), a minute or more on a big game. So a focus
   * pool solves the zone alone at fine level meanwhile, and its figures and bubbles stand for the zone (its lines
   * keep the shown ones) until a solve of the main pool covers it fine. `?perfOff=refineAside` off. T-4220: an edit
   * held behind that solve is the side job's; this waits while a side job is in hand or about to be decided, and refines
   * an edit of the zone in view only once its side job shows nothing (T-4307: a refused side job leaves the wait as it
   * was before T-4220). A side pool kept for a later edit gives way to it.
   */
  refineAside() {
    const id = activeCity.peek(), s = this.h.cur, svc = this.h.latest();
    if (this.h.levels.lod !== "auto" || this.h.failed || this.h.hold || gameLoadArmed() || this.asideJob || this.asideTimer || (this.fpool?.alive && !this.frefine)) return;
    if (!s || !svc || !this.h.firm() || !this.h.solveNeed(svc)?.has(id)) return;
    // the zone gone fine, which the solve in hand covers coarse; or an edit of the zone held behind that solve
    const relevel = this.h.levels.levelPosted.has(id) && this.h.levels.levelFor(id) === LOD_FINE && s.cities.includes(id) && this.coarseIn(s, id);
    const edit = svc !== s.svc && this.asideNone.has(svc) && this.side?.svc !== svc && (this.h.levels.edited.get(id) ?? -Infinity) > Date.now() - (performance.now() - s.arrivedAt);
    if (!relevel && !edit) return;
    if (this.fpool?.alive && this.frefine === id && (this.fsolve?.svc ?? svc) === svc) return;
    this.endAside();
    this.endFocus();
    this.startFocus();
    if (!this.fpool) return;
    this.frefine = id;
    this.focusSoon();
  }

  /** T-2605: `s` covers `id` coarse, or not at all */
  private coarseIn(s: Solve, id: CityId): boolean {
    return !s.cities.includes(id) || (s.coarse ?? []).includes(id);
  }

  /** T-2605: the zone refined aside keeps its figures over `s`: `s` covers it coarse, or is of an older network */
  asideOver(s: Solve): boolean {
    const id = this.frefine, f = id ? this.fsolve ?? this.fshown.get(id)?.s : undefined;
    return !!id && (this.coarseIn(s, id) || (!!f && f.svc !== s.svc && f.version > s.version));
  }

  /** T-2605: `days` with the zone refined aside put back in, over a solve it is kept over */
  refineOver(days: DayDemand[], s: Solve): DayDemand[] {
    const id = this.frefine, f = id ? this.fshown.get(id) : undefined;
    if (!id || !f || !this.asideOver(s)) return days;
    return this.withZone(days, f.ests, [id], false, new Set(s.layout.map((l) => l.id)), true);
  }

  /** T-2605: `s`'s coarse zones as shown: the zone refined aside is shown fine over it */
  shownCoarse(s: Solve): CityId[] | undefined {
    const id = this.frefine;
    return id && this.fshown.has(id) && this.asideOver(s) ? (s.coarse ?? []).filter((x) => x !== id) : s.coarse;
  }

  /** T-2605: the focus pool stays past `s`'s final */
  refineKept(s: Solve): boolean {
    return !!this.fpool?.alive && this.asideOver(s);
  }

  /** A game is loading: start the focus pool (its WASM starts while the save's network is worked out). */
  startFocus() {
    // (none on a small device: its workers would be a second copy of the zone in the tab's memory, T-2122)
    if (this.fpool || perfOff("focus") || smallDevice() || addressLimited() || this.h.failed) return;
    // (at most FOCUS_WORKERS solving workers: each worker is memory of its own, T-2045's follow-up)
    const n = Math.max(1, Math.min(this.h.computeN, Number(new URLSearchParams(location.search).get("focusWorkers")) || FOCUS_WORKERS));
    this.fpool = new FocusPool(n, Array.from({ length: n }, (_, i) => periodsOfWorker(i, n)), {
      message: (i, msg) => this.focusMessage(i, msg),
      opened: (id) => { (this.fopened ??= new Map()).set(id, performance.now()); this.focusSoon(); },
      failed: (why) => { console.warn(`demand: the focus pool stopped (${why})`); this.h.lastTrouble = `focus pool stopped: ${why}`; this.endFocus(); }, // i18n-ignore
    }, this.h.viewMsg(), perfOff("focusAux"));
  }

  /** The load's whole solve has landed (or a cached result, a new network, a failure): the zones
   * shown from the focus pool keep their figures until the next publish replaces them. */
  endFocus() {
    if (!this.fpool && !this.fshown.size) return;
    this.stopFocusPool();
    this.fshown.clear();
    focusZones.value = new Map();
  }

  /** T-2533: a cached result is shown: no zone's figures come from the focus pool, which answers the zone in view's
   * questions until the same network's solve can (`focusAsked`, `retireFocus`) */
  hideFocus() {
    this.fshown.clear();
    if (focusZones.peek().size) focusZones.value = new Map();
  }

  /** T-2533: with a cached result shown, the zone in view waits for its focus solve: none sent yet, the pool alive and
   * the workers' solve with no round of it; `fsent` is woken when a focus solve is sent or the pool ends */
  focusComing(): boolean {
    const id = activeCity.peek(), svc = this.h.latest(), s = this.h.cur;
    if (!this.fpool?.alive || !this.h.cacheShown() || this.focusAsked(id) || !svc || !this.h.solveNeed(svc)?.has(id)) return false;
    const a = s?.ahead?.cities.includes(id) ? s.clusterRes?.get(s.ahead.key)?.published ?? -1 : -1;
    return !(s && s.svc === svc && Math.max(s.published, a) >= 0);
  }
  fsent: (() => void)[] = [];
  wakeFocusAsks() {
    for (const r of this.fsent.splice(0)) r();
  }

  /** T-2533: the focus solve asked about `zone` while a cached result of its network is shown */
  focusAsked(zone: CityId): Solve | null {
    const f = this.fsolve;
    return f && this.fpool?.alive && f.cities[0] === zone && this.h.cacheShown() && f.svc === this.h.log.find((s) => s.version === CACHE_VERSION)?.svc ? f : null;
  }

  /** The pool's workers go (their WASM memory with them); questions still waiting on them get no answer. */
  private stopFocusPool() {
    this.fpool?.end();
    this.fpool = this.fsolve = this.frefine = null;
    this.fpushed.clear();
    this.ffetching.clear();
    for (const [id, q] of this.h.pendingQueries) if (q.focus) { this.h.pendingQueries.delete(id); q.done([]); }
    this.wakeFocusAsks();
  }

  /**
   * T-2495: the pool's workers end before the load's final once the main pool's own estimates are shown
   * and the pool is no longer ahead of them for any zone it shows (its round no later than theirs) or
   * has settled it (its last round shown): about 0.5 GB for the rest of the load. The zones it settled
   * keep its figures until the final (`withFocus`, `focusZones`); their questions go to the main pool's
   * next round meanwhile (`target`). `?perfOff=focusEnd` keeps the pool to the final.
   */
  retireFocus() {
    const p = this.fpool, s = this.h.cur, dv = demandView.peek();
    if (!p?.alive || perfOff("focusEnd") || !s || s.rough || this.frefine) return;
    // T-2533: with a cached result shown, once the same network's solve is sent (the pool and that solve together held
    // 1.0-1.3 GB more on Anita's North America save) and the focus solve's round 0 has answered what was asked of it;
    // at once if that solve already has a round of the zone in view
    const f = this.fsolve;
    if (dv?.version === CACHE_VERSION) {
      if (s.svc !== this.h.log.find((x) => x.version === CACHE_VERSION)?.svc) return;
      const id = f?.cities[0] ?? activeCity.peek(), a = s.ahead?.cities.includes(id) ? s.clusterRes?.get(s.ahead.key)?.published ?? -1 : -1;
      const asked = f && f.svc === s.svc && (f.published < 0 || [...this.h.pendingQueries.values()].some((q) => q.focus));
      if (asked && Math.max(s.published, a) < 0) return;
      this.fretiredAt = performance.now();
      return this.stopFocusPool();
    }
    if (!s.showEstimates || s.published < 0 || s.published >= ROUNDS || dv?.version !== s.version) return;
    // (a zone the main pool's estimates do not cover, or a solve that has shown nothing yet, keeps it)
    const done = (id: CityId, f: { s: Solve; round: number }) => f.s.svc !== s.svc || (f.round >= 0 && s.cities.includes(id) && (f.round >= ROUNDS || f.round <= s.published));
    if (f && !done(f.cities[0], { s: f, round: f.published })) return;
    for (const [id, v] of this.fshown) if (!done(id, v)) return;
    this.fretiredAt = performance.now();
    this.stopFocusPool();
  }
  retireTimer = 0;
  /** ?debug=1: when the pool ended ahead of the load's final (`retireFocus`) */
  fretiredAt: number | null = null;

  /** T-2459: the focus pool has `id` of `svc` in hand: being solved, or shown */
  focusSolves(svc: Service, id: CityId): boolean {
    return !!this.fpool?.alive && ((this.fsolve?.svc === svc && this.fsolve.cities[0] === id) || this.fshown.get(id)?.s.svc === svc);
  }

  /**
   * T-4501: the zone the focus pool solves now: the one refined aside (T-2605); else the zone in view until the pool has
   * shown it a round, then the city view's zone while the load's solve covers it and shows it nothing. The main pool
   * gives such a zone figures only at its cluster's round 0, on one worker a whole solve's first round; alone it takes
   * its own time. Not where the main pool solves its cluster ahead (T-2459: the card then
   * waits for the zone in view's last focus round), nor with a cached result shown (its figures are final).
   */
  private focusTarget(svc: Service | null, early: boolean): CityId | null {
    if (this.frefine) return this.frefine;
    const view = viewedZone.peek() && zonesLoadForView.peek() ? activeCity.peek() : null;
    const sel = early || !svc || perfOff("focusSelected") || this.h.cacheShown() ? null : this.h.selectedZone();
    if (!sel) return view;
    const need = this.h.solveNeed(svc);
    if (view && need?.has(view) && !this.fshown.has(view)) return view;
    const f = this.fsolve;
    if (f?.svc === svc && f.cities[0] === sel) return sel;
    const s = this.h.cur;
    const main = s && !s.rough && s.svc === svc && s.cities.includes(sel) ? s : null;
    if (main && this.h.selectedAhead(main) && main.ahead?.cities.includes(sel)) return view;
    const round = main ? (main.ahead?.cities.includes(sel) ? main.clusterRes?.get(main.ahead.key)?.published ?? -1 : main.published) : -1;
    const shown = round >= 0 && cityDemandViews.peek().has(sel);
    return need?.has(sel) && !this.fshown.has(sel) && !shown ? sel : view;
  }

  /** The zone in view, reached and with no settled figures, is solved in the focus pool; T-4501: then the city view's
   * zone (`focusTarget`). */
  focusSoon() {
    const p = this.fpool;
    if (!p?.alive) return;
    // T-2533: before the loading game's network, its pack opens there already if the save's stations reach the zone
    const a = this.h.ahead, early = gameLoadArmed() && !!a && !a.arrived;
    const svc = early ? null : this.h.latest();
    const id = this.focusTarget(svc, early);
    if (!id) return;
    if (!(svc ? this.h.solveNeed(svc) : early ? this.h.reachedSet(a!.svc) : null)?.has(id)) return;
    if (focusZones.peek().get(id) || (this.fsolve?.cities[0] === id && this.fsolve.svc === svc)) return;
    if (!p.holds(id)) {
      if (this.ffetching.has(id)) return;
      this.ffetching.add(id);
      const fl = { id, at: performance.now(), got: 0 };
      this.fdlog.push(fl);
      void this.h.downloadPack(id).then(([header, bin]) => {
        this.ffetching.delete(id);
        fl.got = performance.now();
        if (this.fpool !== p) return;
        const own = bin.byteOffset === 0 && bin.byteLength === bin.buffer.byteLength ? bin.buffer as ArrayBuffer : bin.slice().buffer;
        p.post({ id, header: new TextDecoder().decode(header), bin: own, level: this.h.levels.levelFor(id) });
      }, () => this.ffetching.delete(id));
      return;
    }
    if (!svc || !p.open.includes(id)) return; // its `opened` (or the network's arrival) comes back here
    const { net, layout, ids } = packService(svc);
    const version = this.h.nextVersion();
    const now = performance.now();
    const s: Solve = { version, svc, layout, results: PERIODS.map(() => null), byRound: Array.from({ length: ROUNDS + 1 }, () => PERIODS.map(() => null)), published: -1, arrivedAt: now, sentAt: now, periodMs: [], setupMs: [], memBytes: [], cities: [id], markets: [], coarse: this.h.levels.levelFor(id) === LOD_COARSE ? [id] : [], showEstimates: true, rough: true, barrier: true };
    this.fsolve = s;
    this.fversions.add(version);
    this.h.log.push(s);
    if (this.h.log.length > 50) this.h.log.shift();
    this.flog.push({ version, zone: id, sentAt: now, openAt: this.fopened?.get(id), roundAt: [] });
    p.solve({ kind: "solve", version, net, rounds: ROUNDS, barrier: true, first: id, only: [id], keep: true, ids, ...(perfOff("estimate") ? { exact0: true } : {}) });
    this.wakeFocusAsks();
    this.h.lengthsAhead(); // T-2476: the city view's graph of the zone, of round 0
  }

  private focusMessage(i: number, msg: FromDemand) {
    if (this.h.reply(i, msg)) return;
    markStep();
    if (msg.kind === "sums") {
      if (!this.fversions.has(msg.version)) return;
      const key = `${msg.version}:${msg.round}:${msg.city}:${msg.day ?? 0}`;
      const list = this.fpushed.get(key) ?? [];
      list.push({ mask: msg.mask, sums: msg.sums, everyday: msg.everyday });
      this.fpushed.set(key, list);
      return;
    }
    const s = this.fsolve;
    if (msg.kind !== "result" || !s || msg.version !== s.version) return;
    if (msg.onlyLines && !s.onlyLines) s.onlyLines = msg.onlyLines;
    const round = msg.summary[0];
    if (msg.part) {
      // T-1543's parts, added up as the main pool's are
      const key = `:${round}:${msg.period}`;
      const m = (s.partsIn ??= new Map());
      const list = m.get(key) ?? [];
      m.set(key, list);
      list[msg.part[0]] = msg;
      if (list.filter(Boolean).length < msg.part[1]) return;
      m.delete(key);
      if (!s.byRound[round]?.[msg.period]) this.focusMessage(i, addParts(list));
      return;
    }
    const results = s.byRound[round];
    if (!results || round <= s.published) return;
    results[msg.period] = msg;
    for (let r = s.published + 1; r <= ROUNDS; r++) {
      if (!s.byRound[r].every(Boolean)) break;
      s.results = s.byRound[r];
      s.published = r;
      // (T-2533: with a cached result shown its round 0 answers the zone's questions; the rounds after would only take
      // the cores from the main pool's solve)
      if (r < ROUNDS && !this.h.cacheShown()) this.fpool?.go(s.version, r + 1);
      this.publishFocus(s, r);
      if (r > 0) s.byRound[r - 1] = [];
    }
  }

  /** A round of the focus solve: the zone's figures and its lines' shown, alone while nothing else is,
   * else put in the shown result, as a cluster solved ahead is (T-402). */
  private publishFocus(s: Solve, round: number) {
    const id = s.cities[0], final = round >= ROUNDS, res = s.results as Result[];
    if (this.frefine === id) return this.publishRefine(s, round, res);
    const lines = s.onlyLines ? Array.from(s.onlyLines, (l) => s.layout[l]).filter(Boolean) : s.layout;
    this.h.inOrder(async () => {
      const w = this.h.cur;
      // T-2533: with a cached result shown its rounds answer questions only (`focusAsked`)
      if (this.h.cacheShown()) {
        const l = this.flog.find((x) => x.version === s.version);
        if (l) l.roundAt[round] = performance.now();
        return void this.retireFocus();
      }
      // (the load's own solve further on than a round before the last, or landed)
      if (!this.fpool || (!final && w && !w.rough && w.svc === s.svc && w.published > round) || (w && this.h.cityVersion.get(id) === w.version)) return void this.retireFocus();
      const ests = await this.h.daysOf(s, lines, round, false, res, true);
      if (!this.fpool) return;
      const shown = this.h.days[0].view;
      const alone = !shown || (shown.version === s.version);
      const days = alone ? await this.h.daysOf(s, s.layout, round, false, res) : this.withZone(this.h.days, ests, [id], false, new Set(s.layout.map((l) => l.id)));
      if (!this.fpool) return;
      // (before the figures go out: the bubbles' effect asks at once where they come from, T-2508)
      this.fshown.set(id, { s, ests, round });
      this.h.days = days;
      focusZones.value = new Map(focusZones.peek()).set(id, final);
      if (!alone) this.h.askTurn(); // T-2453
      const l = this.flog.find((x) => x.version === s.version);
      if (l) l.roundAt[round] = performance.now();
      this.h.levels.lodShown([id], s.coarse);
      this.h.progress();
      this.h.checkHold();
      this.retireFocus();
      this.focusSoon(); // T-4501: the city view's zone next, once the zone in view has a round
    });
  }

  /** T-2605: a round of the zone refined aside: its own figures and bubbles over the shown ones. Its lines and
   * stations, which carry only its riders here, keep the main pool's, unless it solves an edit held behind the
   * solve in hand (the shown lines are then of the network before). */
  private publishRefine(s: Solve, round: number, res: Result[]) {
    const id = s.cities[0], final = round >= ROUNDS;
    this.h.inOrder(async () => {
      if (this.frefine !== id || !this.h.days[0]?.view) return;
      // (the main pool's own solve of the network, sent since, has shown the zone)
      const w = this.h.cur;
      if (w && w.svc === s.svc && w.version > s.version && (this.h.cityVersion.get(id) === w.version || w.published >= ROUNDS)) return void this.endFocus();
      // (T-2793: only lines the shown figures have none for: on any other, its stops changed or not, its riders from
      // this zone alone would read far below the shown ones)
      const dv = demandView.peek();
      const lines = (s.onlyLines ? Array.from(s.onlyLines, (l) => s.layout[l]).filter(Boolean) : s.layout).filter((l) => !dv?.lines.has(l.id));
      const days = await this.h.daysOf(s, lines, round, false, res, true);
      if (this.frefine !== id) return;
      const ests = lines.length ? days : days.map((d) => (d.view ? { ...d, view: { ...d.view, lines: new Map(), stations: new Map(), purposes: new Map() } } : d));
      this.fshown.set(id, { s, ests, round });
      this.h.days = this.withZone(this.h.days, ests, [id], false, new Set(s.layout.map((l) => l.id)), true);
      focusZones.value = new Map(focusZones.peek()).set(id, final);
      this.h.askTurn();
      const l = this.flog.find((x) => x.version === s.version);
      if (l) l.roundAt[round] = performance.now();
      this.h.levels.lodShown([id], []);
    });
  }

  /** The load's own estimates of a round, with the zones shown from the focus pool put back in where
   * the focus solve is as far on (or settled); T-2605: and the zone refined aside over a solve of it coarse,
   * its final too. */
  withFocus(days: DayDemand[], s: Solve, round: number, final = false): DayDemand[] {
    // (T-2495: also once the pool's workers have ended, `retireFocus`)
    if (!this.fshown.size) return days;
    days = this.refineOver(days, s);
    if (final) return days;
    const ids = new Set(s.layout.map((l) => l.id));
    for (const [id, f] of this.fshown) {
      if (id === this.frefine) continue;
      if (f.s.svc !== s.svc) continue;
      if (f.round < ROUNDS && f.round < round) {
        this.fshown.delete(id);
        const z = new Map(focusZones.peek());
        z.delete(id);
        focusZones.value = z;
        continue;
      }
      days = this.withZone(days, f.ests, [id], false, ids);
    }
    return days;
  }

  /** `days` with the figures of `ests` put in for `zones` (their views) and the market's if `market`. Lines the
   * network no longer has (`ids`) go. T-2793: `ests` is a solve of these zones alone, so its riders on a line are only
   * theirs (a long line's a few percent of its own): a line goes in only where `days` has none, whatever its stops
   * were solved on (`lineLoadsFor` carries them). Stations likewise when `aside` (a zone refined aside, T-2605); the
   * load's focus zones keep their stations' figures. */
  private withZone(days: DayDemand[], ests: DayDemand[], zones: CityId[], market: boolean, ids: Set<string>, aside = false): DayDemand[] {
    return days.map((d, k) => {
      if (!d.view) return d;
      const est = ests[k];
      const lines = new Map(d.view.lines), stations = new Map(d.view.stations);
      let shareBoard = d.view.shareBoard ? new Map(d.view.shareBoard) : undefined;
      for (const id of lines.keys()) if (!ids.has(id)) lines.delete(id);
      if (shareBoard) for (const id of shareBoard.keys()) if (!ids.has(id)) shareBoard.delete(id);
      for (const [id, l] of est.view!.lines) if (!lines.has(id)) lines.set(id, l);
      if (est.view!.shareBoard) {
        shareBoard ??= new Map();
        for (const [id, sb] of est.view!.shareBoard) if (!shareBoard.has(id)) shareBoard.set(id, sb);
      }
      for (const [id, v] of est.view!.stations) if (!aside || !stations.has(id)) stations.set(id, v);
      let purposes = d.view.purposes;
      if (est.view!.purposes) {
        purposes = new Map(purposes);
        for (const [key, p] of est.view!.purposes) {
          const old = purposes.get(key);
          const pl = new Map(old?.lines), ps = new Map(old?.stations);
          for (const [id, l] of p.lines) if (!pl.has(id)) pl.set(id, l);
          for (const [id, v] of p.stations) if (!aside || !ps.has(id)) ps.set(id, v);
          purposes.set(key, { lines: pl, stations: ps });
        }
      }
      const view = { ...d.view, lines, ...(shareBoard?.size ? { shareBoard } : { shareBoard: undefined }), stations, purposes };
      const cities = new Map<CityId, DemandView>();
      for (const [id, v] of d.cities) cities.set(id, { ...v, lines, stations, purposes });
      for (const id of zones) {
        const v = est.cities.get(id);
        if (v) cities.set(id, { ...view, tripsPerDay: v.tripsPerDay, railTripsPerDay: v.railTripsPerDay, trainShareByPeriod: v.trainShareByPeriod, split: v.split });
      }
      return { view, cities, intercity: market ? est.intercity : d.intercity };
    });
  }
}
