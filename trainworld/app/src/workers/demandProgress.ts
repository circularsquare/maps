// The demand pool's loading bars (T-243, T-1195, T-4650): the load in hand's, the whole solve still running after its
// card, and each loading zone's, from the demand client; each one `Wait` (game/loadBarCore.ts `tickWait`), its time left
// worked out fresh each tick (T-6202). A whole solve's is one rule from before it is sent to its end, game/loadLeft.ts
// through demandLoadModel.ts `wholeInputs` (T-7916); a zone's packs are `dataLeft`.

import { activeCity, type CityId } from "../game/cities";
import { demandUpdating, focusZones } from "../game/demand";
import { editStamp } from "../game/editCap";
import { editPrior } from "../game/editLeft";
import { choosing, convertingNow, noteLoad, gameLoadArmed, gameWait, loadProgress, startup, zoneLoads, zoneSteps, type ZoneStep } from "../game/loading";
import { barPlace, leftOf, rememberWait, STAGE_TEXT, type Stage, tickWait, type Wait } from "../game/loadBar";
import { leftAt, loadLeft, openingMs, partsOf, rememberSpeed, startSpeed, type Sizes, type Tally } from "../game/loadLeft";
import { timed } from "../game/stepTimes";
import { checkPatches } from "../game/worldDiff";
import { ROUNDS, READY_ROUND, HOLD_ROUND, OPEN_MS_PER_MB, PACE_SOLVE_MS, unitsLeft, OPEN_CITY_MS, OPEN_MARKET_MS, GUESS_BYTES, loadSizes, marketItem, isMarket, marketZone, serviceSizes, stopCount, wholeInputs, wholeLeft } from "./demandLoadModel";
import { addTrips, stepTrips, tripsWait, type TripsWait } from "../game/tripsWait";
import type { DemandClient, Solve } from "./demandClient";

/** the load the percentage describes: its items, the solve that completes it, its bar (`Wait`);
 * `since`, `wait`: T-884, when the wait the bar measures began (a game load's: its pick or load) and
 * which game wait it is (game/loading.ts `gameWait`); null for a load without a hold */
export interface LoadJob extends Wait {
  items: string[];
  cities: CityId[];
  startup: boolean;
  version?: number;
  wait: number | null;
}

const PROGRESS_GAP_MS = 100;
const PIECE_SUM_MS = 500;

interface PieceSum {
  at: number;
  deps: unknown[];
  parts: ReturnType<typeof partsOf>;
  start: number;
  snapshot?: Tally;
}

/** The loading bar: the load in hand's stages (`jobProgress`) and each loading zone's own bar (`zoneProgress`), written to
 * game/loading.ts's signals from the demand client. */
export class DemandProgress {
  constructor(private h: DemandClient) {}

  private progressTimer = 0;
  /** T-243: while a load runs the bar also moves with time, so progress is recomputed this often */
  private progressTick = 0;
  /** the load the percentage describes */
  job: LoadJob | null = null;
  /** the load's timer ends with it */
  stopTick() {
    clearInterval(this.progressTick);
    this.progressTick = 0;
  }
  endJob() {
    this.job = null;
    this.stopTick();
  }
  /** T-884: a game load's card goes with the solve in hand: its wait is remembered for the game's next load (a new game's
   * under "new", for the next new game), and how fast its solve ran for this browser's next one.
   * T-3881: only a load that ran a solve of its own says how long one takes. One that ended with a cached result's card,
   * or with zones that needed none, took seconds, and the next load of the game (a cold one) would be expected to take
   * that long. */
  rememberLoad() {
    const { job } = this, s = this.h.cur, w = gameWait(), endAt = performance.now();
    if (!job || !s || job.wait !== w.seq || job.version !== s.version || this.h.cache.cacheShown()) return;
    rememberWait(w.key, { ms: Math.round(endAt - job.since), stops: stopCount(s.svc), workers: this.h.computeN });
    // (only a solve of its own over PACE_SOLVE_MS on a network with stops says how this browser runs one; a new game's empty one, behind a slow download, does not)
    if (s.tally && endAt - s.sentAt > PACE_SOLVE_MS && stopCount(s.svc) > 0) rememberSpeed(serviceSizes(this.h, s.svc, s.cities), s.tally);
  }

  progressSoon() {
    if (!this.progressTimer) this.progressTimer = setTimeout(() => { this.progressTimer = 0; this.progress(); }, 100) as unknown as number;
  }

  private progressAt = -Infinity;
  /** At most every PROGRESS_GAP_MS: a big load calls this on every message, about 830 times in 30 s on Japan
   * (T-1172), and a call that comes too soon runs once the gap is over. */
  progress() {
    const t0 = performance.now();
    if (t0 - this.progressAt < PROGRESS_GAP_MS) {
      if (!this.progressTimer) this.progressTimer = setTimeout(() => { this.progressTimer = 0; this.progress(); }, PROGRESS_GAP_MS - (t0 - this.progressAt) + 1) as unknown as number;
      return;
    }
    this.progressAt = t0;
    timed("bars.progress", () => {
      this.jobProgress();
      this.zoneProgress();
    });
  }

  private sums = new Map<string, PieceSum>();

  private left(s: Solve | null, sizes: Sizes, to: number, now: number, only = false) {
    const { plans, tally, passes, complete } = wholeInputs(this.h, s, sizes, only);
    const key = `${to}:${only}`;
    // A guessed plan depends on the holding plan, which changes in place.
    if (!complete) this.sums.delete(key);
    const deps = [tally, sizes, this.h.computeN, ...plans, ...passes.at, ...passes.ahead];
    let sum = this.sums.get(key);
    const check = checkPatches();
    if (!sum || now - sum.at >= PIECE_SUM_MS || deps.some((v, i) => v !== sum!.deps[i]) || (check && !sum.snapshot)) {
      const start = startSpeed();
      const parts = timed("bars.parts", () => partsOf(sizes, plans, tally, start, to, passes));
      const snapshot = check && complete ? {
        ...tally, plans, at: [...tally.at], first: new Map(tally.first), last: new Map(tally.last),
        rest: new Map(tally.rest), told: new Map(tally.told),
      } : undefined;
      sum = { at: now, deps, parts, start, snapshot };
      if (complete) this.sums.set(key, sum);
    }
    const ms = leftAt(sum.parts, now);
    if (check && sum.snapshot && ms !== loadLeft(sizes, plans, sum.snapshot, sum.start, to, now, passes))
      console.error("T-8380 check: time left from kept pieces differs from the full sum", key);
    return ms;
  }

  private trips: TripsWait | null = null;
  private tripsAt = -Infinity;
  private stamp = editStamp.peek();

  /** Only a player's edit that changes demand can move the bar back. */
  network(gameLoad: boolean, changed: boolean) {
    const stamp = editStamp.peek();
    if (gameLoad) this.endTrips();
    else if (changed && stamp !== this.stamp) addTrips(this.trips);
    this.stamp = stamp;
  }

  endTrips() {
    this.trips = null;
    tripsWait.value = null;
  }

  /** T-6191: the running whole solve's wait (a game load's after its card, T-421), or T-3882's, a kept result shown with its
   * network's whole solve not sent yet: version -1 until the solve sent for it takes it over, the same wait */
  solveWait: (Wait & { version: number }) | null = null;
  /** T-6191: each zone loading outside the load in hand: its wait, from when it was first listed */
  zoneWaits = new Map<CityId, Wait>();

  /** T-343: every zone fetched (in every worker or bare) whose figures have not arrived, with its bar (game/loading.ts
   * `zoneLoads`) and time left (`zoneSteps`): the load in hand's for its zones, the running whole solve's for the zones
   * left after the card (T-421), else its own wait; and the running whole solve's time left. */
  zoneProgress(now = performance.now()) {
    const next = new Map<CityId, number>();
    const steps = new Map<CityId, ZoneStep>();
    const load = loadProgress.peek();
    const s = this.h.cur, net = this.h.latest();
    const sn = this.h.packs.solveNeed(net);
    // T-2524: a whole solve with the barrier still running, for the zones it holds up and the tag; T-3882: or a kept result
    // shown, its network's whole solve not sent yet (the packs still opening)
    const whole = !!s && !this.h.failed && !!s.barrier && !s.rough && s.published < ROUNDS;
    const kept = !whole && !this.h.failed && (!s || s.rough) && !!net && demandUpdating.peek() && this.h.cache.cacheShown();
    if (whole && this.solveWait?.version === -1) this.solveWait.version = s!.version;
    let unsentMs: number | undefined;
    const unsent = () => (unsentMs ??= sn && net ? wholeLeft(this.h, null, serviceSizes(this.h, net, sn), ROUNDS, now) : 0);
    let left: { leftMs: number; measured: boolean } | null = null;
    if (whole || kept) {
      const version = whole ? s!.version : -1, measured = whole && s!.published >= 0;
      if (this.solveWait?.version !== version) this.solveWait = { version, since: whole ? s!.sentAt : now, best: 0 };
      const ms = whole ? this.left(s, serviceSizes(this.h, s!.svc, s!.cities), ROUNDS, now) : unsent();
      tickWait(this.solveWait, { now, left: ms, measured });
      left = { leftMs: ms, measured };
    } else this.solveWait = null;
    // (an estimate that only counts down is not worth a render: the bars and the note count down between)
    const ends = (a: { leftMs: number | null; at: number }, b: { leftMs: number | null; at: number }) => (a.leftMs === null) === (b.leftMs === null) && Math.abs((a.at + (a.leftMs ?? 0)) - (b.at + (b.leftMs ?? 0))) < 1000;
    const waits = new Map<CityId, Wait>();
    const loaded = this.loadedBy(sn);
    const pending = this.h.waiting;
    // The last round can be in while its figures are still being prepared for the map.
    const run = s && !s.rough && s.version > this.h.versionBeforeGame && (!s.refresh || s.refresh.shown)
      && s.refinedAt === undefined && !s.refused ? s : null;
    const prior = () => this.h.memCtrl.editWait(this.h.computeN) ?? editPrior.gapMs + editPrior.tailMs;
    const edit = run && !run.barrier && run.published < ROUNDS
      ? unitsLeft(run, this.h.computeN, now) ?? { ms: leftOf(prior(), now - run.sentAt), bounded: false }
      : null;
    const updating = demandUpdating.peek() || (!!pending && this.h.pub.uncovered.length > 0);
    if (this.h.failed) {
      this.endTrips();
    } else if (this.trips ? now - this.tripsAt >= 250 || !updating : updating) {
      // A market already on its way can outlive the selection that requested it.
      // Once open, it joins the next solve even if it is no longer wanted.
      const markets = [...this.h.packs.fetching].filter(id => isMarket(id) && !loaded(id));
      // Publication can clear demandUpdating before flush can send the next
      // calculation. Check the same coverage across that gap as during the solve.
      const follows = !!pending || markets.length > 0 || (!!s && !!sn && !this.h.solver.covers(s, sn));
      const queued = !!run && follows && !(pending && this.h.solver.quickHold(run));
      // A check held for the edit can reopen a city after an otherwise final result.
      // Keep ticking without charging for another solve until one is needed.
      if (!updating && !follows) {
        if (!this.h.levels.levelChangePending) this.endTrips();
      } else {
        const running = run ? edit?.ms ?? left?.leftMs ?? 0 : this.h.gameSolved ? prior() : sn && net ? unsent() : null;
        const missing = follows && sn ? [...sn].filter(id => !loaded(id)).concat(markets) : markets;
        const result = stepTrips(this.trips, {
          now, sentAt: run?.sentAt ?? pending?.arrivedAt ?? now, left: running,
          measured: edit?.bounded ?? !!left?.measured, followOn: queued ? prior() : 0,
          data: missing.length ? this.dataLeft(missing, loaded, now) : 0,
        });
        this.trips = result.wait;
        tripsWait.value = result.progress;
      }
      this.tripsAt = now;
    }
    for (const id of [...this.h.packs.fetching, ...this.h.packs.fetchingBare, ...this.h.packs.fetchingUndecided]) {
      if (isMarket(id) || !this.h.pub.unsettledZone(id) || next.has(id) || this.h.pub.unsettled?.has(id) || this.h.failed) continue;
      // (a zone of the load in hand has the card's bar)
      if (this.job?.cities.includes(id)) {
        next.set(id, this.job.best);
        steps.set(id, { step: load?.step ?? STAGE_TEXT.data, leftMs: load?.leftMs ?? null, at: now });
        continue;
      }
      const toSolve = !!sn?.has(id);
      const ofSolve = !!s && s.cities.includes(id);
      const covering = whole && ofSolve ? left : null;
      const w = this.zoneWaits.get(id) ?? { since: now, best: 0 };
      waits.set(id, w);
      // its packs, then (T-2552) the solve that covers it; measured once a whole solve's passes are and it is open in every
      // solving worker
      const ms = this.dataLeft([id], loaded, now) + (!toSolve ? 0 : covering ? covering.leftMs : edit && ofSolve ? edit.ms : unsent());
      const t = tickWait(w, { now, left: ms, measured: toSolve && !!covering?.measured && this.h.packs.opened.has(id) });
      next.set(id, t.shown);
      // T-4359: once open where the solves need it, it waits on the calculation, never on its packs
      const calc = (toSolve && this.h.packs.opened.has(id)) || (this.h.packs.isOpen(id) && !!covering);
      steps.set(id, { step: calc ? STAGE_TEXT.demand : STAGE_TEXT.data, leftMs: t.leftMs, at: now });
    }
    this.zoneWaits = waits;
    // T-421: a game load's zones still solving after its card went at the view's final read the whole solve's wait until
    // theirs lands
    const sw = this.solveWait;
    if (sw && left && this.h.pub.unsettled?.size) {
      for (const id of this.h.pub.unsettled) {
        if (next.has(id) || this.h.asides.focusFinal(id, net)) continue;
        next.set(id, sw.best);
        steps.set(id, { step: STAGE_TEXT.demand, leftMs: left.leftMs, at: now });
      }
    }
    for (const [id, final] of focusZones.peek()) {
      if (final || id === this.h.asides.frefine || next.has(id) || this.h.failed) continue;
      if (this.job?.cities.includes(id)) {
        next.set(id, this.job.best);
        steps.set(id, { step: load?.step ?? STAGE_TEXT.demand, leftMs: load?.leftMs ?? null, at: now });
      } else if (sw && left) {
        next.set(id, sw.best);
        steps.set(id, { step: STAGE_TEXT.demand, leftMs: left.leftMs, at: now });
      }
    }
    const moving = waits.size > 0 || !!sw || !!this.trips;
    const prev = zoneLoads.peek();
    if (next.size !== prev.size || [...next].some(([id, f]) => prev.get(id) !== f)) zoneLoads.value = next;
    const prevSteps = zoneSteps.peek();
    const same = (a: ZoneStep, b?: ZoneStep) => !!b && a.step === b.step && ends(a, b);
    if (steps.size !== prevSteps.size || [...steps].some(([id, z]) => !same(z, prevSteps.get(id)))) zoneSteps.value = steps;
    // a bare zone's load (and, T-421, a released solve's zones) moves with time; nothing else ticks for it
    if (moving && !this.progressTick) this.progressSoon();
  }

  /** the last bar's parts: each step's expected ms and share done (window.twDemand.client.bars.barParts with ?debug=1) */
  barParts?: Record<string, number>;

  /** The loading progress: each stage with its share of the bar, T-1195 (game/loadBar.ts, game/loading.ts). */
  private jobProgress() {
    if (this.h.failed) return;
    const svc = this.h.latest();
    const known = this.h.hold ? this.h.packs.needed(svc) : this.h.packs.viewedSet();
    // T-889, T-1194: a game load whose network has not arrived has a load in hand (its first stage),
    // whatever the camera passes over on its way to the save's view
    const preNet = gameLoadArmed() && !choosing.peek();
    if (known?.size === 0 && !preNet) {
      // T-318: nothing to load or solve (dead space); the load in hand, if any, finishes unseen
      if (this.job) this.endJob();
      loadProgress.value = null;
      return;
    }
    const need = known ?? this.h.packs.viewedSet();
    const viewed = activeCity.peek();
    // T-325: a city the solves must cover is loaded when open in every worker; another, when open bare
    const sn = this.h.packs.solveNeed(svc);
    const loaded = this.loadedBy(sn);
    const markets = new Set(this.h.hold ? this.h.packs.marketWanted.map(marketItem) : []);
    const marketsMissing = [...markets].filter((item) => !this.h.packs.opened.has(item));
    // Only the held game waits for the main workers to open zones whose figures are already final.
    const waiting = (id: CityId) => !!this.h.hold || !(this.h.asides.focusFinal(id, svc) || (this.h.cache.cacheShown() && this.h.cache.cachedCities.has(id)));
    // T-347: a game load's solve is done at its final round (its hold comes with its network); any other load's, at its
    // estimate
    const doneRound = this.h.hold || preNet ? HOLD_ROUND : READY_ROUND;
    const missing = [...need].filter((id) => !loaded(id) && waiting(id)).sort((a, b) => (a === viewed ? -1 : b === viewed ? 1 : 0));
    const atStartup = startup.peek() === "loading";
    const s = this.h.cur;
    if (!this.job) {
      // T-243: a loaded game whose cities are all open (a browser slot) still waits for its solve
      const heldSolve = !!this.h.hold && this.h.hold.version !== undefined && s?.version === this.h.hold.version && s.published < doneRound;
      if (!missing.length && !(atStartup && marketsMissing.length) && !heldSolve && !preNet) {
        if (!atStartup) loadProgress.value = null;
        return;
      }
      this.job = { ...this.h.newJob(atStartup), version: heldSolve && !missing.length ? s!.version : undefined };
    }
    const job = this.job;
    // T-4362: a load holds what is wanted now. A zone the view has left (or a station no longer reaches) drops out of it, and
    // closes on its own timer as any other, instead of staying open until the load ends; with the reach unknown, nothing drops
    if (known) {
      const wanted = (item: string) => isMarket(item) ? markets.has(item) : known.has(item as CityId) && waiting(item as CityId);
      if (!job.items.every(wanted)) { job.items = job.items.filter(wanted); job.cities = job.cities.filter(wanted); }
    }
    for (const id of missing) if (!job.items.includes(id)) { job.items.push(id); job.cities.push(id); }
    for (const item of marketsMissing) if (!job.items.includes(item)) job.items.push(item);
    if (atStartup && need.has(viewed) && !job.cities.includes(viewed)) job.cities.unshift(viewed);
    const needsSolve = this.h.jobNeedsSolve(job);
    // T-1195: a game load's network has reached the pool (before it, the save is still being opened)
    const netIn = job.wait === null || !preNet;
    const allLoaded = job.items.every(loaded);
    // (T-402: or, when the load's zones are all in the cluster solved ahead, that cluster's round;
    // T-421: a game load's, once the zone in view has its final)
    const aheadRes = s?.ahead && job.cities.every((id) => s.ahead!.cities.includes(id)) ? s.got.clusterRes?.get(s.ahead.key) : undefined;
    const ahead = aheadRes ? aheadRes.published ?? -1 : -1;
    const ofJob = !!s && job.version !== undefined && s.version === job.version;
    const solved = !preNet && (!needsSolve || (ofJob && (Math.max(s.published, ahead) >= doneRound || (!!this.h.hold && this.h.viewHasFinal(s)))));
    if (solved && allLoaded) {
      if (needsSolve) this.rememberLoad();
      this.endJob();
      loadProgress.value = null;
      return;
    }
    if (!this.progressTick) this.progressTick = setInterval(() => this.progress(), 100) as unknown as number;
    const now = performance.now();
    // T-6244: an old save's conversion has its own bar, from the sim's counted steps, and no time before its first unit
    const conv = netIn ? null : convertingNow();
    if (conv) {
      const gone = now - conv.since;
      const leftMs = conv.done > 0 ? leftOf(gone * conv.of / conv.done, gone) : null;
      const count = { unit: conv.unit, done: conv.done, of: conv.of };
      loadProgress.value = { cities: job.cities.filter((id) => !isMarket(id)), fraction: barPlace(conv, conv.done / conv.of, true), step: STAGE_TEXT.convert, startup: job.startup, leftMs, count };
      return;
    }
    // T-7916: the time left, fresh each tick (game/loadLeft.ts), to the round the card goes at (T-347), of the cluster solved
    // ahead alone when that ends the card (T-402). Before the network it is sized by the save's own stations and lines;
    // before those are read, no figure
    let left: number | null = null, measured = false;
    const early = netIn ? null : this.h.packs.ahead;
    // A save's stations can start opening packs before the network puts them in the job.
    const packs = early ? [...this.h.packs.fetching] : job.items;
    if (netIn && !needsSolve) left = this.dataLeft(job.items, loaded, now);
    else if (netIn || early) {
      const run = ofJob && netIn ? s! : null, zones = early ? this.h.packs.solveNeed(early.svc) : run?.cities ?? sn ?? job.cities, at = early?.svc ?? run?.svc ?? svc;
      if (zones && at) {
        const sizes = early ? loadSizes(early.layout, zones, (id) => this.h.packs.guessTrips(id, early.svc)) : serviceSizes(this.h, at, zones);
        const only = !!(this.h.hold && run?.ahead && [...this.h.packs.viewedSet()].every((id) => run.ahead!.cities.includes(id)));
        left = this.left(run, sizes, doneRound, now, only) + this.openLeft(job, packs, loaded, now, run?.tally?.last.size ? null : openingMs(sizes));
        // (packs still opening after the first pass: their time is a guess, and the card stays at half)
        measured = !!run && allLoaded && ((only ? run.got.clusterRes?.get(run.ahead!.key)?.published : run.published) ?? -1) >= 0;
      }
    }
    const t = tickWait(job, { now, left, measured });
    const loadingData = !allLoaded || (early && !packs.every(loaded));
    const step: Stage = loadingData ? "data" : netIn ? "demand" : "game";
    this.barParts = { stops: svc ? stopCount(svc) : -1, lines: svc?.lines.length ?? -1, zones: sn?.size ?? -1, items: job.items.length, workers: this.h.computeN, netIn: netIn ? 1 : 0, elapsed: now - job.since, published: s && job.version === s.version ? s.published : -2, sent: s && job.version === s.version ? now - s.sentAt : -1, measured: measured ? 1 : 0, shown: t.shown, left: t.leftMs ?? -1 }; // ?debug=1
    const cities = job.cities.filter((id) => !isMarket(id));
    noteLoad("demand " + step, { zones: cities, workers: this.h.computeN }); // T-3927, T-3933
    loadProgress.value = { cities, fraction: t.shown, step: STAGE_TEXT[step], startup: job.startup, leftMs: t.leftMs };
  }

  /** T-325: a city the solves must cover is loaded when open in every worker; another, when open bare (T-484: a pack
   * waiting to be tried again counts as done: a load does not wait for it) */
  private loadedBy(sn: Set<CityId> | null): (item: string) => boolean {
    return (item) => this.h.packs.broken.has(item) || this.h.levels.releveling.has(item as CityId) || (isMarket(item) || sn === null || sn.has(item as CityId) ? this.h.packs.opened.has(item) : this.h.packs.isOpen(item));
  }

  /** T-7916: the time left of a load besides its solve. A game's until the solve's first piece is done (`opening` ms in all,
   * null after): counted from its stations' coming, never under what the downloads still need; else its packs', if any
   * still open */
  private openLeft(job: LoadJob, items: readonly string[], loaded: (item: string) => boolean, now: number, opening: number | null): number {
    if (job.wait === null || opening === null) return this.dataLeft(items, loaded, now);
    return Math.max(0, opening - (now - Math.max(job.since, this.h.packs.stationsAt)), this.packsLeft(items, loaded, now).download);
  }

  private dataLeft(items: readonly string[], loaded: (item: string) => boolean, now: number): number {
    const p = this.packsLeft(items, loaded, now);
    return p.download + p.open;
  }

  /** The time `items`' packs still need: downloads at the rate so far (T-793), a file still in line (`FetchLine`)
   * counted as the average one begun; openings from their sizes, less what the
   * solving workers have acked (the aux worker opens far faster; a market pack in counts less, as the market is composed
   * after a batch's last, T-1195) */
  private packsLeft(items: readonly string[], loaded: (item: string) => boolean, now: number): { download: number; open: number } {
    let got = 0, total = 0, begun = 0, inLine = 0, dlStart = Infinity, openLeft = 0;
    if (items.every(loaded)) return { download: 0, open: 0 };
    const downloaded = items.every((i) => this.h.packs.bytes.has(i) || loaded(i));
    const markets = items.filter(isMarket).length;
    for (const item of items) {
      const done = loaded(item);
      let size = 0;
      if (!downloaded) for (const f of isMarket(item) ? [`${marketZone(item)}.market.json`] : [`${item}.json`, `${item}.bin`]) {
        const d = this.h.packs.downloads.get(f);
        if (d) { begun++; got += Math.min(d.got, d.total || d.got); total += d.total || d.got; dlStart = Math.min(dlStart, d.at); size += d.total || d.got; }
        else if (!done && !this.h.packs.bytes.has(item)) inLine++;
      }
      if (done) continue;
      const mb = (this.h.packs.bytes.get(item) ?? (size || GUESS_BYTES)) / 1e6;
      const ms = isMarket(item) ? Math.max(OPEN_MARKET_MS, this.h.packs.marketOpenMs) / markets + mb * OPEN_MS_PER_MB.market : OPEN_CITY_MS + mb * OPEN_MS_PER_MB.city;
      openLeft += ms * (1 - Math.min(1, (isMarket(item) ? 0.3 : 0.9) * (this.h.packs.packAcks.get(item) ?? 0) / Math.max(1, this.h.placedHolders(item).length)));
    }
    if (begun) total += inLine * total / begun;
    const dlLeft = downloaded ? 0 : got > 0 && total > got ? (now - dlStart) * (total - got) / got : 300;
    return { download: dlLeft, open: openLeft };
  }
}
