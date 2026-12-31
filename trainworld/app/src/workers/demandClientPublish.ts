// Publishing solved demand views, clusters, steps, bare views and idle refreshes (T-2374).

import { batch } from "@preact/signals";
import { activeCity, CITIES, type CityId } from "../game/cities";
import { splitOf } from "../game/types";
import { AVERAGE_DAY, DEMAND_DAYS, PLAIN_KIND, type DayKind, type DemandDay } from "../game/days";
import { display, selection } from "../game/ui";
import {
  cityDemandViews,
  demandAskTurn,
  demandBehindFrom,
  demandByDay,
  demandScope,
  demandSolving,
  demandStep,
  demandUpdating,
  sentNetwork,
  submittedNetwork,
  demandView,
  finalWorld,
  focusZones,
  lineLoadsFor,
  noDays,
  settledDemand,
  NO_CORRIDORS,
  type CorridorBook,
  type Corridors,
  type DayDemand,
  type DemandView,
} from "../game/demand";
import { clock } from "../game/clock";
import { PERIODS } from "../game/periods";
import { reportDemandCosts } from "../game/openedZones";
import { finalFiguresIn, gameLoadArmed } from "../game/loading";
import { linesSettled } from "../game/lineFigures";
import { noteEditSolve } from "../game/editLeft";
import { takesMarketless } from "../game/fareInEffect";
import type { Fares } from "../game/fareCurve";
import type { BareFigures, ToDemand } from "./demandProtocol";
import type { ModelPurpose } from "../game/purposes";
import { foldedLayout, dayFactor, dayResultOf, dayViews, lookResults, type DayResult, summaryOnDay, unpackDays, type CorridorRail, type DayInput, type DayViews, type PackedDays } from "./demandSums";
import { periodsOfWorker, PERIOD_STRIDE } from "./demandPack";
import { localStep } from "./demandSteps";
import { EARLY_ROUND, ROUNDS } from "./demandLoadModel";
import { yieldNow } from "./yieldNow";
import type { DemandClient } from "./demandClient";
import {
  EDIT_SETTLE_MS,
  madeDays,
  REFRESH_IDLE_MS,
  type Result,
  type Service,
  type Solve,
  type Step,
} from "./demandClientCores";

/** thrown by `daysOf` to end the publish of a solve whose game was replaced while its days were worked out */
const OUTDATED = new Error("outdated"); // i18n-ignore

export class DemandClientPublish {
  /** T-1208: the publishes waiting for their views (`inOrder`) */
  private dayQueue: Promise<void> = Promise.resolve();
  /** the networks of the publishes queued or under way (`inOrder`) */
  private publishing = new Set<{ svc: Service }>();
  /** T-1008: the market's corridor books by key, the newest last (`dayCorridors`) */
  corridorBooks = new Map<string, CorridorBook>();
  /** the books asked for again (`corridorsAgain`) and not back yet */
  tableAsked = new Set<string>();
  /** The kinds of day the shown views were made for (`daysOf`), joined. */
  private madeKey = "";
  /** T-2188: city edits ended at their local result since the last solve that left no local result anywhere; the refresh's timer */
  private localEdits = 0;
  private refreshTimer = 0;
  /** T-7621: the solve whose refresh waits for zones to open again (its version): `flush` sends it once they have */
  refreshFor = -1;

  /** every worker's bubble sums for a round of the newest solve, sent unasked (T-119): `version:round:city:day`; gone
   * as the next is sent, whose workers answer from the final they keep (T-7552) */
  pushed = new Map<string, { mask: number; sums: Float32Array; everyday: Float32Array | null }[]>();
  /** T-392: zones whose shown figures come from a cluster published ahead of a newer solve's final
   * (the version they came from); questions about them go to that solve */
  cityVersion = new Map<CityId, number>();
  /** T-7552: as `cityVersion`, the regional market's */
  marketVersion: number | undefined;
  /** T-2409: the edits' networks no final has covered yet, oldest first, with the game minute each came */
  uncovered: { svc: WeakRef<Service>; minute: number }[] = [];
  /** T-421: a game load's zones still without their final after its card went at the view's */
  unsettled: Set<CityId> | null = null;
  /** T-2658: the world version each network was last given at */
  netWorld = new WeakMap<Service, number>();
  /** T-2188: when the player's last edit reached the pool (`submitNetwork`), performance.now() */
  editAt = 0;
  /** The end of a solve that leaves a refresh to come, or a cached local result: a new quiet period starts, no player edit. */
  private localAt = 0;
  /** the last final: its network, its workers' results (`refreshDays` reads them while a newer solve runs, which emptied the
   * final's own), and its average day (none once the pool failed) */
  settled: { version: number; svc: Service; layout: Solve["layout"]; res: Result[]; day: DayDemand | null } | null = null;

  showSettled() {
    settledDemand.value = this.settled && this.settled.svc === this.h.latest() && !gameLoadArmed() ? this.settled.day : null;
  }

  private settle({ version, svc, layout }: Pick<Solve, "version" | "svc" | "layout">, res: Result[], days: DayDemand[]) {
    this.settled = { version, svc, layout, res, day: days[AVERAGE_DAY] };
    this.showSettled();
  }

  constructor(private readonly h: DemandClient) {}

  /** the shown figures, which every publish merges into and writes */
  get days(): DayDemand[] { return this.away ?? demandByDay.peek(); }
  set days(days: DayDemand[]) { if (this.away) this.away = days; else demandByDay.value = days; }

  /** The figures in hand while no one sees them: the lines were numbered again, and whether they are for the network as
   * numbered now is known once it comes. Their solve, still running, goes on writing here. */
  private away: DayDemand[] | null = null;
  putAway() {
    this.away ??= demandByDay.peek();
    demandByDay.value = noDays();
  }
  /** The network came, and is the one the figures put away are for (`same`) or another. */
  judgeAway(same: boolean) {
    if (!this.away) return;
    if (!same) return this.forgetFigures();
    demandByDay.value = this.away;
    this.away = null;
  }

  /** Nothing in hand is for the network that came: back to a first open. */
  forgetFigures() {
    const s = this.h.cur;
    this.away = null;
    this.h.cur = this.h.waiting = null;
    this.h.lastKey = "";
    if (s && s.published < ROUNDS) this.h.solver.endWork(s);
    this.h.versionBeforeGame = this.h.version;
    sentNetwork.value = null;
    submittedNetwork.value = null;
    batch(() => {
      this.days = noDays();
      this.pushed.clear();
      this.cityVersion.clear();
      this.marketVersion = undefined;
      this.settled = null;
      this.showSettled();
    });
  }

  clearRefreshTimer() {
    clearTimeout(this.refreshTimer);
    if (this.refreshFor !== -1) {
      this.refreshFor = -1;
      this.h.levels.refreshFine.clear();
    }
  }

  /** The final may show before the workers confirm whether local figures remain. */
  refreshComes(): boolean {
    return this.h.solver.doneBy.size < this.h.computeN ? !!this.h.cur?.endLocal : this.localEdits > 0;
  }

  noteCachedLocal() {
    this.localEdits = 1;
    this.localAt = performance.now();
    this.refreshSoon();
  }

  lengthsAhead() {
    const sel = selection.peek();
    if (sel?.kind !== "city") return;
    const id = sel.city as CityId, f = this.h.asides.fsolve;
    // T-2476: a focus solve of the zone that has shown no round yet: its round 0, so the graph comes with
    // round 0's figures (asked once they showed, of round 1 by then, it came a round later: 9 s on the
    // Tokyo save)
    if (f && this.h.asides.fpool?.alive && f.cities[0] === id && f.published < 0)
      void this.h.queries.tripLengths(id, { version: f.version, round: 0, view: demandView.peek()?.version ?? f.version, wait: true, solve: f, shown: -1 });
    else void this.h.queries.tripLengths(id);
  }

  /** The bubble sums of `s`'s rounds before `round` are never read again (T-2485: 20 MB a load) */
  private dropSums(s: Solve, round: number, cities?: CityId[]) {
    for (const key of this.pushed.keys()) {
      const [v, r, id] = key.split(":");
      if (+v === s.version && +r < round && (!cities || cities.includes(id))) this.pushed.delete(key);
    }
  }

  /** T-7552: the solves whose figures are on screen: the view's, and those of the clusters and the market put in it since */
  onScreen(): number[] {
    return [...new Set([demandView.peek()?.version, this.marketVersion, ...this.cityVersion.values()])].filter((v) => v !== undefined);
  }

  /** A solve sent: the log keeps the newest 50, and those on screen however old, whose plan a question about them needs. */
  noteSolve(s: Solve) {
    const log = this.h.log;
    log.push(s);
    if (log.length <= 50) return;
    const on = this.onScreen();
    const old = log.findIndex((x) => x !== s && !on.includes(x.version));
    if (old >= 0) log.splice(old, 1);
  }

  /** Even a finished market cluster may lack trips from other clusters until the whole view is final. */
  localBubbles(): boolean {
    return !demandView.peek()?.final;
  }

  /** T-2508: which solve `cellModes` reads a zone's legs from: the focus pool's (and whether settled), a
   * cluster's final (T-392), or the view's; and whose trips with other places it adds: the market's put in the view
   * (`marketVersion`), the view's, or none. The bubbles are asked again when it
   * changes, also while the view keeps its version (a game load's or an edit's figures put into the result shown before). */
  legsKey(zone: CityId = activeCity.peek()): string {
    const f = this.h.asides.focusSource(zone), view = demandView.peek(), market = this.localBubbles() ? "none" : this.marketVersion ?? "";
    if (f) return `f${f.s.version}${f.round >= ROUNDS ? "F" : ""}:${market}`;
    const look = this.lookVersion(zone);
    if (look !== undefined) return `look${look}`;
    const src = this.cityVersion.get(zone);
    return `${src !== undefined ? `c${src}` : `v${view?.version}`}:${market}`;
  }

  /** T-1208: `work` once every earlier publish has been applied, so the views change in the order
   * they were published while their sums are worked out in the sums worker. The network of `s` is held until then: a
   * newer solve may replace `s` meanwhile (`replaceSolve`). None of it for a solve of the game before (`daysOf` too). */
  inOrder(s: Pick<Solve, "version" | "svc">, work: () => Promise<void> | void) {
    const held = { svc: s.svc };
    this.publishing.add(held);
    this.dayQueue = this.dayQueue
      .then(async () => { await yieldNow(); if (!this.outdated(s)) await work(); })
      .catch((err) => { if (err !== OUTDATED) console.error("demand publish:", err); })
      .finally(() => void this.publishing.delete(held));
  }
  private outdated(s: Pick<Solve, "version">): boolean {
    return s.version <= this.h.versionBeforeGame;
  }

  /** T-1208: a solve's views of every kind of day for the lines of `layout`, worked out in the sums
   * worker (here where it fails), with the zones open bare among the cities and the corridors' table. */
  async daysOf(s: Pick<Solve, "version" | "svc">, layout: Solve["layout"], round: number, final: boolean, res: DayResult[], noCorridors = false): Promise<DayDemand[]> {
    // T-1373: the going-out and coming-back days only while one is near; meanwhile each is the
    // ordinary day's it stands in for (`PLAIN_KIND`). The away day is always made (T-1372).
    const made = madeDays();
    this.madeKey = made.join();
    const input: DayInput = {
      version: s.version, round, final, layout, res: res.map(dayResultOf), dayTable: this.h.solver.dayTable,
      peakHourFactor: PERIODS.map((_, q) => this.h.solver.periodTable[q * PERIOD_STRIDE + 5] ?? 1),
      // only the cities this solve covered (T-149: a city not loaded has no view, and its controls wait)
      solved: round < 0 ? Object.keys(res[0].citySummary) : CITIES.filter(({ id }) => res.every((r) => r.citySummary[id])).map(({ id }) => id),
      days: made, noCorridors,
    };
    // packed in the worker (`packDays`), worked out whole here where it fails
    const got = (await this.h.queries.inSums<PackedDays | DayViews[]>({ kind: "days", input }, [], () => dayViews(input)))!;
    const service = new Map(layout.length ? s.svc.lines.map((l) => [l.id, l] as const) : []);
    // T-2266, T-2286: the riders pay the fares this solve priced them at
    const fares = s.svc.fare.nodes ? s.svc.fare as Fares : undefined;
    const madeOut: DayDemand[] = [];
    for (const v of Array.isArray(got) ? got : unpackDays(got, layout, res.length)) {
      // T-1419: the stops each line's figures are for, to carry them onto an edited line; T-1492: and
      // its service, so a panel's running cost moves with the fares these figures give
      for (const l of layout) {
        const d = v.view.lines.get(l.id), sl = service.get(l.id);
        // (T-3542: per period, as the service's)
        if (d) { d.stops = l.stops; if (sl) { d.tph = Array.from(sl.tph); d.cars = sl.cars; d.runCost = sl.runCost; } }
      }
      if (fares) {
        v.view.solvedFares = fares;
        for (const d of v.view.lines.values()) d.solvedFares = fares;
      }
      madeOut.push({ view: v.view, cities: v.cities, intercity: { ...v.intercity, corridors: this.corridorsOf(v.intercity.corridors) } });
      // Unpack one kind of day per task, and keep signal subscribers out of the last day's task.
      await yieldNow();
    }
    if (this.outdated(s)) throw OUTDATED;
    // A zone can open during the yields and update only the views about to be replaced.
    const bare = this.bareIds();
    for (let i = 0; i < madeOut.length; i++) {
      const d = madeOut[i];
      for (const id of bare) if (!d.cities.has(id)) d.cities.set(id, this.bareView(id, made[i], d.view!));
    }
    return DEMAND_DAYS.map((k) => madeOut[made.indexOf(made.includes(k) ? k : PLAIN_KIND[k as DayKind])]);
  }

  /** T-1373: when a superholiday's rush days come near or go, the shown final result's views again
   * with them or without. */
  refreshDays() {
    const key = madeDays().join();
    if (!this.madeKey || key === this.madeKey) return;
    const shown = this.days[0].view, s = this.settled;
    if (!shown?.final || s?.version !== shown.version) return;
    this.madeKey = key;
    const round = shown.round;
    this.inOrder(s, async () => {
      if (this.days[0].view !== shown) return;
      const days = await this.daysOf(s, s.layout, round, true, s.res);
      batch(() => {
        this.days = days;
        this.settle(s, s.res, days);
      });
    });
  }

  /**
   * T-1008: a kind of day's corridors with the market's book (sent once, shared by every result);
   * none while the book is lost (a newer market's pushed it out), which the workers then send
   * again with their next results.
   */
  private corridorsOf(c: CorridorRail | null): Corridors {
    if (!c) return NO_CORRIDORS;
    const book = this.corridorBooks.get(c.key);
    if (!book) {
      if (!this.tableAsked.has(c.key)) { this.tableAsked.add(c.key); for (const w of this.h.workers) w.postMessage({ kind: "corridorsAgain" } satisfies ToDemand); }
      return NO_CORRIDORS;
    }
    this.corridorBooks.delete(c.key);
    this.corridorBooks.set(c.key, book);
    const { key: _, ...rail } = c;
    return { book, ...rail };
  }

  lookVersion(id: CityId): number | undefined {
    const v = cityDemandViews.peek().get(id);
    return v && v.round < 0 ? v.version : undefined;
  }

  publishLooks(s: Solve, id: CityId, figures: BareFigures) {
    const looks = s.got.looks ??= { rows: new Map(), queued: false };
    looks.rows.set(id, figures);
    if (looks.queued) return;
    looks.queued = true;
    const current = () => s === this.h.cur && s.showEstimates && s.published < 0;
    this.inOrder(s, async () => {
      looks.queued = false;
      if (!current() || !looks.rows.size) return;
      const rows = new Map(looks.rows);
      const days = await this.daysOf(s, [], -1, false, lookResults(rows), true);
      if (!current()) return;
      const shown = this.days[0].view;
      if (!shown || shown.round < 0 || this.outdated(shown)) this.days = days;
      else {
        // Keep a cluster already shown, including its lines. A restarted load may replace older looks.
        this.days = this.days.map((d, k) => {
          const cities = new Map(d.cities);
          for (const id of rows.keys()) {
            const old = cities.get(id), v = days[k].cities.get(id);
            if (v && (!old || old.round < 0 || !this.h.packs.solvedShown(id))) cities.set(id, v);
          }
          return { ...d, view: d.view && { ...d.view }, cities };
        });
      }
    });
  }

  /** Every period has reached `round`: build the view the UI reads. */
  publish(s: Solve, round: number) {
    if (round === 0) s.firstAt = performance.now();
    if (s === this.h.cur && s.barrier) demandStep.value = { done: round + 1, of: ROUNDS + 1 };
    if (round === 0) s.got.looks = undefined;
    this.dropSums(s, Math.max(0, round - 1));
    // T-232: a round before the final one is shown only when nothing final would be held instead
    const final = round >= ROUNDS && !s.rough;
    const res = s.got.results as Result[];
    if (!final && !s.showEstimates) {
      if (s.newZones) this.fillNewZones(s, round, res);
      // T-324: lines new or changed since the shown result have no figures; theirs come from the
      // first estimate at once, every other figure waits for the final round as above (after an edit its rounds
      // all come with its final: the zone in view's cluster's preview gives them, `publishCluster`)
      if (round === 0 && s === this.h.cur && s.barrier !== false) this.publishNewLines(s, res);
      if (this.h.cache.cacheShown()) this.h.asides.retireFocus(); // (T-2533: a cached result's network solved again)
      return;
    }
    this.inOrder(s, async () => {
      const days = await this.daysOf(s, s.layout, round, final, res);
      // a cache of the same network shown meanwhile (T-328) holds its estimates back
      if (!final && !s.showEstimates) return;
      // T-2045: the zones the focus pool has as far on keep its figures until this solve's final
      batch(() => {
        // Effects asking for the final's totals and their later purpose breakdown need the same legs key.
        if (final) {
          this.cityVersion.clear();
          this.marketVersion = undefined;
          this.h.packs.noteMissing(s.cities);
        }
        this.days = this.h.asides.withFocus(days, s, round, final);
        if (final) this.settle(s, res, days);
      });
      this.h.asides.refineShown();
      if (final) { finalWorld.value = this.netWorld.get(s.svc) ?? -1; finalFiguresIn(); }
      this.h.levels.lodShown(s.cities, this.h.asides.shownCoarse(s));
      if (final && s === this.h.cur && !this.h.asides.refineKept(s)) this.h.asides.endFocus();
      else this.h.asides.retireFocus();
      if (final) {
        s.refinedAt = performance.now();
        // T-3599: the next edit's time left starts from this one's pace and tail
        if (!s.barrier && !s.refresh && s.work && s.lastUnitAt !== undefined) noteEditSolve(s.work, s.refinedAt - s.lastUnitAt, s.localEndAt !== undefined && s.wholeAt !== undefined && s.wholeAt > s.localEndAt ? s.wholeAt - s.localEndAt : null);
        // T-3932: the edit's wait, from the first edit this solve's chain of restarts follows on from (T-3925)
        if (!s.barrier && !s.refresh && s === this.h.cur) this.h.memCtrl.editTimed = { ms: s.refinedAt - (s.restartFrom ?? s.sentAt), workers: this.h.computeN };
        this.coverEdits(s);
        this.h.queries.aheadP.clear();
        this.h.memCtrl.flushPendingCloses(s.version);
        this.dropSums(s, ROUNDS);
        // (also with a newer solve in hand, sent while this one's days were worked out)
        if (s.version > this.h.versionBeforeGame) this.unsettled = null;
        if (s === this.h.cur) {
          // T-4055: a pack that began opening during the solve (a zone at another level, a market) makes it stale:
          // its figures show, and its network waits to be solved again once the pack is open, that solve the final
          const need = this.h.waiting ? null : this.h.packs.solveNeed(s.svc);
          const stale = !!need && !this.h.solver.covers(s, need);
          if (stale) this.h.waiting = { svc: s.svc, arrivedAt: performance.now() };
          else demandUpdating.value = false;
          demandSolving.value = null;
          if (!stale) setTimeout(() => void this.h.cache.writeCache(s), 0); // T-328; a task of its own (T-789)
          // T-1734: what was held back meanwhile
          if (s.barrier === false || this.h.waiting) this.h.solver.flush();
          // T-2560: the levels of detail waited for this solve as for a load's card (`checkHold`)
          this.cacheSolved(s);
        }
      }
      this.h.bars.progress();
      this.h.checkHold();
      if (final) this.h.packs.sweep(); // (T-4501: the bare copies this final made redundant close)
    });
  }

  /** no edit up to `s`'s network waits for figures any more */
  private coverEdits(s: Solve) {
    const k = this.uncovered.findIndex((u) => u.svc.deref() === s.svc);
    if (k < 0) return;
    this.uncovered.splice(0, k + 1);
    demandBehindFrom.value = this.uncovered[0]?.minute ?? null;
  }

  private cacheSolved(s: Solve) {
    if (s.svc !== this.h.cacheSolve) return;
    this.h.cacheSolve = null;
    this.h.levels.touchFine(Date.now());
    this.h.levels.lodSoon();
  }

  /** T-7606: `s`, the solve in hand, ends with the figures shown kept as they are: what waited for its final goes on, as
   * `publish` ends a solve, after what is still to be shown of the solves before it. */
  keepLast(s: Solve) {
    this.inOrder(s, () => {
      if (s !== this.h.cur) return;
      finalWorld.value = this.netWorld.get(s.svc) ?? -1;
      this.coverEdits(s);
      demandUpdating.value = false;
      demandSolving.value = null;
      this.unsettled = null;
      // the figures kept may be a local result's, or this solve itself may be owed one quiet refresh after two holes:
      // it waits its 2 minutes again (a refused refresh does not come back by itself, or it would for good)
      if (!s.refresh) { this.localAt = performance.now(); this.refreshSoon(); }
      this.h.solver.flush();
      this.cacheSolved(s);
      this.h.asides.retireFocus();
      this.h.bars.progress();
      this.h.checkHold();
      // (not while an edit's own solve has gone or waits for a pack: its final says so)
      if (s === this.h.cur && !this.h.waiting) finalFiguresIn();
    });
  }

  /**
   * T-324: the first estimate's figures for the lines the shown result has none for that fit (new
   * lines, and lines whose stops changed), added to the shown result. Everything else shown stays
   * as it is: other lines, the split, the bubbles, and stations a shown line already serves (a
   * station only the new lines serve gets the estimate too). The view keeps the shown solve's
   * version and round, so queries and the bubbles behave as before; the final round replaces all.
   */
  private publishNewLines(s: Solve, res: Result[], cluster?: Uint32Array) {
    this.inOrder(s, async () => {
      const shown = this.days[0].view;
      const base = this.h.log.find((x) => x.version === shown?.version);
      if (!base || !shown) return;
      const key = (l: ReturnType<typeof foldedLayout>[number]) => l.stops.join(",") + (l.returnRow ? "/" + l.returnRow.stops.join(",") : "");
      const had = new Map(foldedLayout(base.layout).map(l => [l.id, key(l)]));
      // a line given early figures by an earlier solve's estimate is still "new" against the base
      // (T-2793: a rough solve's figures are one zone's riders, only for a line that has no figures yet; a cluster's round
      // has only its own lines' (T-1533), so a line outside would read none; any other line with its shown figures carried
      // onto its new stops keeps them until the final. T-4614: an estimate shown, a rough solve's above all, which an
      // intercity line reads as near none, takes a whole solve's)
      const inRes = cluster ? new Set(Array.from(cluster, (k) => s.layout[k]?.id)) : null;
      const fresh = foldedLayout(s.layout).filter((l) => had.get(l.id) !== key(l) && (!inRes || inRes.has(l.id)) && (!shown.lines.has(l.id) || (!s.rough && (!!shown.lines.get(l.id)!.estimate || !lineLoadsFor(shown, l.id, "all", l.stops, undefined, l.returnRow?.n)))));
      if (!fresh.length) return;
      s.earlyAt = performance.now();
      s.earlyLines = fresh.map((l) => l.id);
      const ests = await this.daysOf(s, fresh.flatMap(l => l.returnRow ? [l, l.returnRow] : [l]), 0, false, res, true);
      this.days = this.days.map((d, k) => {
        if (!d.view) return d;
        const est = ests[k].view!;
        const lines = new Map(d.view.lines), stations = new Map(d.view.stations);
        // (T-3303: the zone in view's round, longer trips as last solved)
        const takes = new Set(fresh.filter(({ id }) => { const l = est.lines.get(id); return !!l && takesMarketless(d.view!.lines.get(id), l); }).map((l) => l.id));
        for (const id of takes) lines.set(id, { ...est.lines.get(id)!, estimate: true });
        for (const [id, v] of est.stations) if (!stations.has(id)) stations.set(id, v);
        let purposes = d.view.purposes;
        if (est.purposes) {
          purposes = new Map(purposes);
          for (const [key, p] of est.purposes) {
            const old = purposes.get(key);
            const pl = new Map(old?.lines), ps = new Map(old?.stations);
            for (const id of takes) { const l = p.lines.get(id); if (l) pl.set(id, l); }
            for (const [id, v] of p.stations) if (!ps.has(id) && !d.view.stations.has(id)) ps.set(id, v);
            purposes.set(key, { lines: pl, stations: ps });
          }
        }
        return { ...d, view: { ...d.view, lines, stations, purposes } };
      });
    });
  }

  /** T-2793, T-4614: `s`'s early output takes the zones no solve shown covers (`solvedShown`: none at all, or a zone reached
   * since, its bare copy's with no rail) before its final: a barrier's rounds, an edit's preview and steps */
  private fillsNew(s: Solve): boolean {
    return !s.showEstimates && (!!s.newZones || (s.barrier === false && !s.rough && !s.refresh));
  }
  /** T-2793: this solve's round for the zones no solve shown covers (`fillsNew`): their views only, never final (a star
   * or an achievement waits for one). A round's riders per line are partial, and over a final result they would take
   * every line's figures down with them. `res`: a whole result or a cluster's (T-392), whose own zones alone it fills. */
  private fillNewZones(s: Solve, round: number, res: Result[]) {
    const ids = s.cities.filter((id) => res.every((r) => r.citySummary[id]));
    // (T-4614: with the solve shown gone from the log, which zones it covered is not known)
    if (!ids.length || !this.h.log.some((x) => x.version === demandView.peek()?.version)) return;
    this.inOrder(s, async () => {
      if (s !== this.h.cur || !ids.some((id) => !this.h.packs.solvedShown(id))) return;
      const ests = await this.daysOf(s, [], round, false, res, true);
      if (s !== this.h.cur) return;
      // (a cluster's final, the focus pool's figures or a final covering it beat these, filled before or not)
      const want = ids.filter((id) => !this.h.packs.solvedShown(id));
      const filled = (s.filled ??= new Set());
      let any = false;
      const next = this.days.map((d, k) => {
        if (!d.view) return d;
        let cities = d.cities;
        for (const id of want) {
          const v = ests[k]?.cities.get(id);
          if (!v) continue;
          if (cities === d.cities) cities = new Map(d.cities);
          cities.set(id, { ...d.view, final: false, estimate: s.rough ? undefined : true, tripsPerDay: v.tripsPerDay, railTripsPerDay: v.railTripsPerDay, trainShareByPeriod: v.trainShareByPeriod, split: v.split });
          filled.add(id);
          any = true;
        }
        return cities === d.cities ? d : { ...d, cities };
      });
      if (!any) return;
      this.days = next;
      this.h.levels.lodShown([...filled], s.coarse);
      this.h.checkHold();
    });
  }

  /** T-1733: the whole solve after an edit's local results may start (once a version) */
  wholeGo(s: Solve, early = false) {
    if (s !== this.h.cur || s.wholeSent || s.endLocal) return;
    s.wholeSent = true;
    for (const w of this.h.workers.slice(0, this.h.computeN)) w.postMessage({ kind: "whole", version: s.version, ...(early ? { early: true as const } : {}) } satisfies ToDemand);
  }

  /** T-2188: a city edit's solve ends at its local results (once a version, never after `whole`) */
  endLocal(s: Solve) {
    if (s !== this.h.cur || s.wholeSent || s.endLocal) return;
    s.endLocal = true;
    for (const w of this.h.workers.slice(0, this.h.computeN)) w.postMessage({ kind: "endLocal", version: s.version } satisfies ToDemand);
  }

  /** T-2188: every solving worker has sent `done` for `s`: a city edit that ended at its local result counts
   * towards the refresh, a solve leaving no local result anywhere (a whole one, the refresh) clears it */
  solveDone(s: Solve) {
    if (s !== this.h.cur) return;
    const local = !!s.localHeld?.slice(0, this.h.computeN).some(Boolean);
    if (!local) this.localEdits = 0;
    else {
      if (s.endLocal || !this.localEdits) this.localEdits++;
      // (T-4260: the final result may have been kept before this `done` said it holds local figures)
      if (!this.h.cache.cachedLocal && !this.h.waiting) void this.h.cache.writeCache(s);
    }
    // (from here, not the edit: a refresh sent before a long solve's figures are out would keep its notice up)
    if (this.refreshOwed()) this.localAt = performance.now();
    this.refreshSoon();
    // T-3373 B stage 8: record measured per-population costs into the save header, and re-deal between solves if >25% imbalanced
    if (this.h.holding && !s.rough && s.unitMs?.size && !this.h.packs.netOnItsWay() && s.svc === this.h.latest()) {
      // (the plan balances whole solves, so a local solve's times are not its costs)
      if (!local) for (const [unit, row] of s.unitMs) this.h.holding.noteMeasured(unit, { cost: row });
      this.h.holding.noteWork(this.h.memCtrl.solveWork());
      const saved = this.h.holding.savedCosts();
      if (Object.keys(saved).length) reportDemandCosts(saved);
      if (!this.h.waiting && !this.h.memCtrl.solving() && !this.h.memCtrl.respawn.size && this.h.computeN > 1) {
        // T-5142: defer re-deal past publish(s, ROUNDS)'s async daysOf; running applyRedeal before
        // publish checks covers(s, need) deletes moved units from opened, marking s stale and triggering a duplicate solve
        this.inOrder(s, () => {
          try {
            if (s !== this.h.cur || this.h.failed || this.h.waiting || this.h.memCtrl.solving() || this.h.memCtrl.respawn.size || this.h.computeN <= 1 || !this.h.holding) return;
            const { room, totalRoom } = this.h.memCtrl.planRoom(this.h.computeN);
            const changes = this.h.holding.maybeRedeal(room, totalRoom, (w) => periodsOfWorker(w, this.h.computeN));
            if (changes?.length) this.h.memCtrl.applyRedeal(changes, new Set(), s.version);
          } finally {
            this.h.packs.endKeeping();
          }
        });
      } else this.h.packs.endKeeping();
    }
  }

  /** A non-rough, non-refresh solve refused twice for holes still owes one quiet refresh. */
  private refusedOwed(s: Solve | null = this.h.cur): boolean {
    return !!s?.refused && !!s.fresh && !s.rough && !s.refresh;
  }

  /** Local results are shown, zones wait to go coarse (T-7621), or the solve in hand was refused twice. */
  private refreshOwed(): boolean {
    return this.localEdits > 0 || this.h.levels.leaving().length > 0 || this.refusedOwed();
  }

  /** Any solve sent clears the timer. A solve's end or a cached local result can be newer than the last edit. */
  private refreshSoon() {
    clearTimeout(this.refreshTimer);
    if (!this.refreshOwed()) return;
    const idleFrom = Math.max(this.editAt, this.localAt);
    this.refreshTimer = setTimeout(() => this.refreshNow(), Math.max(0, idleFrom + REFRESH_IDLE_MS - performance.now()));
  }

  /** T-2188: the network shown solved whole again, quietly, while nothing else waits; a game paused with "Recalculate
   * trips while paused" off waits for it to run, as an edit does (T-3427). The zones waiting to change level open
   * again first, and `flush` comes back here once they have: a solve sent before would leave them out. */
  refreshNow() {
    const s = this.h.cur, again = () => { this.refreshTimer = setTimeout(() => this.refreshNow(), REFRESH_IDLE_MS); };
    clearTimeout(this.refreshTimer);
    if (this.h.failed || (!this.refreshOwed() && this.refreshFor !== s?.version)) return; // (T-4260: a failed pool does not recover, so there is nothing to wait for)
    // (a network held or the clock held passes: try again, as a pause below does)
    if (!s || s.published < ROUNDS || s.rough || this.h.waiting || this.h.hold || gameLoadArmed() || (!display.peek().recalcWhilePaused && !clock.running.peek())) return again();
    const need = this.h.packs.solveNeed(s.svc);
    const opening = this.h.levels.leave() || !need || !this.h.packs.allOpen(need);
    if (opening) {
      this.refreshFor = s.version;
      return again();
    }
    this.clearRefreshTimer();
    if (this.localEdits || this.refusedOwed(s) || !this.h.solver.covers(s, need)) this.h.solver.dispatch(s.svc, performance.now(), true);
  }

  /** T-2188: an edit waits for the refresh (T-3925: past 40% of it), which then shows as an edit's whole solve does */
  showRefresh(s: Solve) {
    if (!s.refresh || s.refresh.shown) return;
    s.refresh.shown = true;
    demandUpdating.value = true;
    demandStep.value = { done: 0, of: 1 };
    demandScope.value = s.cities.length;
    demandSolving.value = s.refresh.solving ? new Set(s.refresh.solving) : null;
  }

  /** T-2453: views ask their questions again (`demandAskTurn`) */
  askTurn() {
    this.lengthsAhead();
    demandAskTurn.value++;
  }

  ownFigures(zone: CityId): boolean {
    const view = cityDemandViews.peek().get(zone);
    return !!view && !view.estimate;
  }

  /** T-2453: A zone can still be loading after the hold ends if it has no figures or only an estimate. */
  unsettledZone(zone: CityId): boolean {
    const focus = focusZones.peek().get(zone);
    return focus === undefined ? !!this.h.hold || !!this.unsettled?.has(zone) || !this.ownFigures(zone) : !focus;
  }

  /** T-2453: a round of a cluster solved ahead (T-402) while other figures are shown (the zone in
   * view's from the focus pool): the zone the city view shows, when the cluster has it and it shows
   * nothing settled, takes that round's view of it; the lines and the rest wait for the final.
   * T-2476: so does the zone in view when no focus pool shows it (a small device, a focus pool that
   * stopped), which otherwise showed its figures with no rail until the cluster's final. */
  private async selectedRound(s: Solve, res: Result[], cities: CityId[], round: number) {
    const view = this.h.packs.viewedSet().has(activeCity.peek()) ? activeCity.peek() : null;
    const want = () => [view, this.h.packs.selectedZone()].filter((id): id is CityId => !!id && cities.includes(id) && this.unsettledZone(id));
    const ids = want();
    if (!ids.length) return;
    const ests = await this.daysOf(s, [], round, false, res, true);
    if (s !== this.h.cur) return;
    const now = want().filter((id) => ids.includes(id) && this.cityVersion.get(id) !== s.version);
    if (!now.length) return;
    this.days = this.days.map((d, k) => {
      if (!d.view) return d;
      const cities = new Map(d.cities);
      for (const id of now) {
        const v = ests[k]?.cities.get(id);
        if (v) cities.set(id, { ...d.view, tripsPerDay: v.tripsPerDay, railTripsPerDay: v.railTripsPerDay, trainShareByPeriod: v.trainShareByPeriod, split: v.split });
      }
      return { ...d, cities };
    });
    this.h.levels.lodShown(now, s.coarse);
  }

  /**
   * T-2624: a local result's periods so far, before the rest are in: its lines take the solved periods' figures
   * (`localStep`), and nothing else changes. Only while every solving worker solves locally and `whole` has not
   * gone (else the result may never be whole, and a half shown would stand through the whole solve); never marks
   * a line's figures worked out, a zone's version or the local result shown, which the whole local result does.
   * The same for an edit's whole solve of the zone in view's cluster (`step`) where no local result was shown,
   * each period's final as it lands; the cluster's or the solve's final replaces them.
   */
  publishStep(s: Solve, e: { published: number; steps?: Step; byRound?: (Result | null)[][] }, res: (Result | null)[], c: { cities: CityId[]; lines: Uint32Array; market: boolean; local?: boolean }, round = ROUNDS) {
    if (s !== this.h.cur || s.barrier !== false || s.rough || s.refresh || e.published >= round) return;
    const local = !!c.local, n = this.h.computeN;
    const off = () => (local ? s.wholeSent : s.localShownAt !== undefined);
    if (off() || (local && !Array.from({ length: n }, (_, k) => s.localPlans?.[k]).every((v) => v !== undefined && v > 0))) return;
    const got = res.find((r): r is Result => !!r);
    if (!got) return;
    // T-4614: a whole solve's step gives the zones no solve shown covers their solved periods, the preview's for the rest
    const pre = local ? undefined : e.byRound?.[0];
    if (pre && this.fillsNew(s)) {
      const mixed = res.map((r, q) => r ?? pre[q]);
      if (mixed.every(Boolean)) this.fillNewZones(s, round, mixed as Result[]);
    }
    const solved = res.map(Boolean), full = res.map((r) => r ?? got);
    const st = (e.steps ??= { base: null, asked: [], shown: [] });
    st.asked.push(performance.now());
    const fresh = Array.from(c.lines, (l) => s.layout[l]).filter(Boolean);
    this.inOrder(s, async () => {
      const shown = this.days[0].view;
      if (s !== this.h.cur || off() || e.published >= round || !shown || shown.version === s.version) return;
      const t0 = performance.now();
      // (the unsolved periods' places hold a solved one's figures, which `localStep` never reads)
      const ests = await this.daysOf(s, fresh, round, false, full, true);
      if (s !== this.h.cur || off() || e.published >= round) return;
      const t1 = performance.now();
      const base = (st.base ??= this.days);
      const was = this.h.log.find((x) => x.version === base[0].view?.version)?.layout ?? [];
      const layoutWas = new Map(foldedLayout(was).map((l) => [l.id, l])), layoutNow = new Map(foldedLayout(fresh).map((l) => [l.id, l]));
      const ids = [...layoutNow.keys()];
      // (the fares rule once: every kind of day's figures of a solve are at its fares; T-2188: a step of a whole solve too,
      // whose unsolved periods keep the shown riders, which would then pay the new fares: a fare edit in a one-city game)
      const held = new Set(ids.filter((id) => { const g = ests[0].view?.lines.get(id); return !!g && !takesMarketless(base[0].view?.lines.get(id), g); }));
      const keep = (id: string) => !held.has(id);
      // (kinds of day standing in for another share its views: merged once)
      const made = new Map<DayDemand, [DayDemand, DayDemand, DayDemand]>();
      const merged = this.days.map((d, k) => {
        const m = made.get(ests[k]);
        if (m && m[0] === d && m[1] === base[k]) return m[2];
        const out = localStep(d, base[k], ests[k], solved, ids, layoutNow, layoutWas, keep);
        made.set(ests[k], [d, base[k], out]);
        return out;
      });
      const t2 = performance.now();
      this.days = this.h.asides.refineOver(merged, s);
      st.shown.push(performance.now());
      // i18n-ignore
      if (import.meta.env.DEV) console.info(`T2624 v${s.version} step ${st.shown.length} of ${c.cities.slice(0, 4).join(",")}: periods ${solved.flatMap((v, q) => (v ? [q] : [])).join(",")}, views ${Math.round(t1 - t0)} ms, merged ${Math.round(t2 - t1)} ms, shown ${Math.round(performance.now() - t2)} ms`);
    });
  }

  /**
   * T-392: a cluster's final figures, solved ahead of the rest of the solve, put in the shown result:
   * its lines and their stations, its zones' views, and the regional market's if it is in it. The
   * other figures stay as they are, the network-wide totals among them, until the solve's final;
   * the view keeps the shown version, and questions about the cluster's zones go to this solve
   * (`cityVersion`), whose workers hold it. T-402: `round` below the last comes from a cluster
   * solved ahead in a solve with the barrier.
   */
  publishCluster(s: Solve, res: Result[], c: { cities: CityId[]; market: boolean; lines: Uint32Array; local?: boolean }, round: number) {
    if (s !== this.h.cur) return;
    if (round === 0 && s.got.looks) {
      for (const id of c.cities) s.got.looks.rows.delete(id);
      this.dropSums(s, 0, c.cities);
    }
    const final = round >= ROUNDS;
    // T-2879: two crowding rounds shown early after an edit, refined to three at `final`
    const early = !final && round === EARLY_ROUND && s.barrier === false && !s.rough && !s.refresh && (c.local ? !s.wholeSent : s.localShownAt === undefined);
    // (T-4614: after an edit, the zone in view's cluster's free-flow round, the only one before its final)
    if (!final && this.fillsNew(s)) this.fillNewZones(s, round, res);
    // T-1533: after an edit, the zone in view's cluster's free-flow round gives new lines their figures
    if (round === 0 && !final && !s.showEstimates) return this.publishNewLines(s, res, c.lines);
    // T-1790: the zone in view's cluster solved ahead counts its own rounds
    if (s.barrier && c.cities.includes(activeCity.peek())) demandStep.value = { done: round + 1, of: ROUNDS + 1 };
    // T-2453: its zones' questions now go to its next round
    if (s.barrier && !final) this.askTurn();
    const fresh = Array.from(c.lines, (l) => s.layout[l]).filter(Boolean);
    this.inOrder(s, async () => {
      const shown = this.days[0].view;
      // T-402: with nothing shown yet, or only this solve's own figures of the cluster, a view of the
      // cluster alone, which the solve's own results replace (its totals are the cluster's, so never
      // the solve's final); its rounds before the last only where the solve's estimates are shown
      const alone = !shown || shown.version === s.version;
      if (!final && !early && s.showEstimates && !alone) return this.selectedRound(s, res, c.cities, round);
      if (!final && !early && (!s.showEstimates || !alone)) return;
      // (a final's zones are its version's before the figures go out: the bubbles' effect asks at once where they
      // come from, T-2508)
      const settle = () => { if (!final) return; for (const id of c.cities) this.cityVersion.set(id, s.version); if (c.market) this.marketVersion = s.version; };
      if (alone) {
        const days = await this.daysOf(s, fresh, round, false, res);
        if (s.got.looks) days.forEach((d, k) => {
          for (const [id, v] of this.days[k].cities) if (v.round < 0 && !c.cities.includes(id)) d.cities.set(id, v);
        });
        settle();
        this.days = this.h.asides.refineOver(days, s);
        this.h.asides.refineShown();
      } else {
        const ests = await this.daysOf(s, fresh, round, final, res, !c.market);
        if (s !== this.h.cur || (early && (c.local ? s.wholeSent : s.localShownAt !== undefined))) return;
        const ids = new Set(s.layout.map((l) => l.id));
        settle();
        const merged = this.days.map((d, k) => {
          if (!d.view) return d;
          const est = ests[k];
          const lines = new Map(d.view.lines), stations = new Map(d.view.stations);
          for (const id of lines.keys()) if (!ids.has(id)) lines.delete(id);
          // T-3303: a result without the market keeps a shown line solved at other fares
          const held = new Set<string>();
          if (!c.market || c.local) for (const [id, l] of est.view!.lines) if (!takesMarketless(lines.get(id), l)) held.add(id);
          for (const [id, l] of est.view!.lines) if (!held.has(id)) lines.set(id, l);
          for (const [id, v] of est.view!.stations) stations.set(id, v);
          let purposes = d.view.purposes;
          if (est.view!.purposes) {
            purposes = new Map(purposes);
            for (const [key, p] of est.view!.purposes) {
              const old = purposes.get(key);
              const pl = new Map(old?.lines), ps = new Map(old?.stations);
              for (const [id, l] of p.lines) if (!held.has(id)) pl.set(id, l);
              for (const [id, v] of p.stations) ps.set(id, v);
              purposes.set(key, { lines: pl, stations: ps });
            }
          }
          const view = { ...d.view, lines, stations, purposes };
          const cities = new Map<CityId, DemandView>();
          for (const [id, v] of d.cities) cities.set(id, { ...v, lines, stations, purposes });
          for (const id of c.cities) {
            const v = est.cities.get(id);
            if (v) cities.set(id, { ...view, tripsPerDay: v.tripsPerDay, railTripsPerDay: v.railTripsPerDay, trainShareByPeriod: v.trainShareByPeriod, split: v.split });
          }
          return { view, cities, intercity: c.market ? est.intercity : d.intercity };
        });
        this.days = this.h.asides.refineOver(merged, s);
      }
      this.h.levels.lodShown(c.cities, this.h.asides.shownCoarse(s));
      if (final) {
        for (const id of c.cities) this.cityVersion.set(id, s.version);
        if (s.barrier) this.askTurn(); // T-2453: its zones' questions now go to its final
        // T-2045: a cluster's own final beats the focus pool's figures of its zones (T-2605: not one solved coarse
        // over the zone refined aside)
        const kept = this.h.asides.asideOver(s) ? this.h.asides.frefine : null;
        if (c.cities.some((id) => id !== kept && this.h.asides.fshown.has(id))) {
          const z = new Map(focusZones.peek());
          for (const id of c.cities) if (id !== kept) { this.h.asides.fshown.delete(id); z.delete(id); }
          focusZones.value = z;
          if (this.h.asides.frefine && c.cities.includes(this.h.asides.frefine) && !kept) this.h.asides.endFocus();
        }
        // T-1733: its lines' riders are worked out (a local result's too, longer trips as last solved)
        linesSettled(fresh.map((l) => l.id), this.netWorld.get(s.svc) ?? -1, !!c.local && !s.endLocal);
        if (c.local) {
          const first = s.localShownAt === undefined;
          s.localShownAt ??= performance.now();
          if (!s.endLocal) setTimeout(() => this.wholeGo(s), EDIT_SETTLE_MS);
          // T-3616: a network held through a quick local solve goes now
          if (first && this.h.waiting) setTimeout(() => { if (this.h.cur === s) this.h.solver.flush(); }, 0);
        }
        // T-1790: an edit's step 2 (the whole solve) once every local result is in
        if (c.local && s === this.h.cur && (s.localShown = (s.localShown ?? 0) + 1) >= Math.max(...(s.localPlans ?? [0])) && demandStep.peek().of === 2 && !s.endLocal) {
          demandStep.value = { done: 1, of: 2 };
          demandScope.value = s.cities.length;
        }
        for (const id of c.cities) this.unsettled?.delete(id);
        if (!s.refresh || s.refresh.shown) {
          const left = new Set(demandSolving.peek() ?? []);
          for (const id of c.cities) left.delete(id);
          demandSolving.value = left;
        }
      }
      this.h.bars.progress();
      this.h.checkHold();
      if (final) this.h.asides.retireFocus();
    });
  }

  /**
   * T-325: a bare zone's view of one kind of day, worked out from its figures exactly as
   * `dayResult` and `dayDemand` work out a solved city's (the figures are what a solve gives it).
   */
  private bareView(id: CityId, day: DemandDay, network: DemandView): DemandView {
    const b = (this.h.packs.bareOpen.get(id) ?? this.h.packs.bareKept.get(id))!;
    let trips = 0, rail = 0, walk = 0, none = 0;
    const trainShareByPeriod: [string, number][] = PERIODS.map((period, q) => {
      const s = day !== 0 && this.h.solver.dayTable.length ? summaryOnDay(b.summary[q], b.parts[q], b.keys, (key) => dayFactor(this.h.solver.dayTable, day, key as ModelPurpose, q)) : b.summary[q];
      const [, t, ra, wa] = s;
      trips += t; rail += ra; walk += wa; none += s[13] ?? 0;
      return [period.name, t > 0 ? 100 * ra / t : 0];
    });
    // A bare copy solves every period. It must never inherit a morning's bubble key.
    return { ...network, round: Math.max(0, network.round), tripsPerDay: trips, railTripsPerDay: rail, trainShareByPeriod, split: splitOf(trips, rail, walk, none) };
  }

  /** Zones with bare figures: open bare, or closed since (T-301). */
  private bareIds(): CityId[] {
    return [...this.h.packs.bareOpen.keys(), ...this.h.packs.bareKept.keys()];
  }

  /** T-325: zones opened bare since the shown result join its city views at once (no solve). */
  addBareViews() {
    const days = this.days;
    let changed = false;
    const next = days.map((d, k) => {
      if (!d.view) return d;
      const add = this.bareIds().filter((id) => !d.cities.has(id));
      if (!add.length) return d;
      changed = true;
      const cities = new Map(d.cities);
      for (const id of add) cities.set(id, this.bareView(id, k as DemandDay, d.view));
      return { ...d, cities };
    });
    if (changed) this.days = next;
  }
}
