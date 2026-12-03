// The demand pool's loading bar (T-243, T-1195, T-4650): the load in hand's stages and each loading zone's bar, from what the
// pool reports through `ProgressHost`. The time model it reads is in demandLoadModel.ts.

import { activeCity, type CityId } from "../game/cities";
import { cityDemandViews, demandUpdating } from "../game/demand";
import { choosing, noteLoad, gameLoadArmed, gameWait, loadProgress, quietLoad, solveLeft, startup, zoneLoads, zoneSteps, type ZoneStep } from "../game/loading";
import { barPlace, type BarPlace, CACHE_SHOW_MS, GAME_MS, GUESS_SHARES, lastWait, loadPace, nextLeft, rememberPace, rememberWait, sameSize, type Pace, sharesOf, solveStage, STAGE_TEXT, stagedFraction, stageInHand, STEP_CAP, timeShare, type StageMs, zoneShare } from "../game/loadBar";
import { clock } from "../game/clock";
import { PERIODS } from "../game/periods";
import { ROUNDS, READY_ROUND, HOLD_ROUND, OPEN_MS_PER_MB, PACE_SOLVE_MS, setupOf, unitsBound, lateRateOf, OPEN_CITY_MS, OPEN_MARKET_MS, SOLVE_MS, SOLVE_FIT_WORKERS, solveModelMs, GUESS_BYTES, marketItem, isMarket, marketZone, solveWaves, FINAL_FACTOR, rememberSolve, solveEstimate, stopCount, lastLoad } from "./demandLoadModel";
import type { Download, LoadLog, Service, Solve } from "./demandClient";

/** the load the percentage describes: its items, the solve that completes it, its best percentage;
 * `since`, `wait`: T-884, when the wait the bar measures began (a game load's: its pick or load) and
 * which game wait it is (game/loading.ts `gameWait`); null for a load without a hold;
 * T-1195: `shares`, the bar's share for each stage (game/loadBar.ts), set when the load starts and
 * again when a game's network arrives (`modelled`), unless a remembered load set them; `netAt` and
 * `dataAt`, when the game stage and the data stage ended; T-1479: `modelSolve`, the solve model's
 * time for the network (before this browser's pace), `solveRounds` the solve's first and later rounds
 * as last seen, `left` the time left shown and when; T-2574: `viaCache`, the cache read expected to end the load
 * (`expectCache`), `cacheNet` whether its shares were set with the network in, `cacheReadyAt` when its packs and
 * network were in */
export interface LoadJob {
  items: string[];
  cities: CityId[];
  startup: boolean;
  version?: number;
  best: number;
  anchor?: { shown: number; frac: number };
  since: number;
  wait: number | null;
  shares?: StageMs;
  modelled?: boolean;
  netAt?: number;
  dataAt?: number;
  pace?: Pace;
  modelData?: number;
  modelSolve?: number;
  solveRounds?: { first: number; rest: number; measured: boolean };
  firstLand?: number[];
  left?: { ms: number; at: number };
  viaCache?: object;
  cacheNet?: boolean;
  cacheReadyAt?: number;
}

/** What the bar reads of the pool, and the pool's side of ending a load. `job` is the load in hand, kept by the pool. */
export interface ProgressHost {
  readonly cur: Solve | null;
  readonly failed: boolean;
  readonly computeN: number;
  /** a load's solve stage on `workers` solving workers, relative to one: EDIT_SERIAL + the rest times the busiest worker's share */
  solveRate(workers: number): number;
  job: LoadJob | null;
  readonly hold: { version?: number } | null;
  readonly fetching: Set<string>;
  readonly fetchingBare: Set<CityId>;
  readonly fetchingUndecided: Set<CityId>;
  readonly opened: Set<string>;
  readonly downloads: Map<string, Download>;
  readonly bytes: Map<string, number>;
  readonly start: { loads: LoadLog[] };
  readonly packAcks: Map<string, number>;
  readonly broken: Map<string, unknown>;
  readonly marketWanted: CityId[];
  readonly cachedCities: Set<CityId>;
  readonly marketOpenMs: number;
  /** a game load's zones still without their final after its card went at the view's */
  readonly unsettled: Set<CityId> | null;
  /** zones being opened again at another level: open as far as loading goes */
  readonly releveling: Set<CityId>;
  latest(): Service | null;
  aheadSize(): { stations: number; zones: number | null } | null;
  solveNeed(svc: Service | null): Set<CityId> | null;
  needed(svc: Service | null): Set<CityId> | null;
  isOpen(item: string): boolean;
  solvingHolders(item: string): number[];
  endJob(): void;
  viewedSet(): Set<CityId>;
  cacheShown(): boolean;
  newJob(atStartup: boolean): LoadJob;
  jobNeedsSolve(job: LoadJob): boolean;
  viewHasFinal(s: Solve): boolean;
  selectedAhead(s: Solve): boolean;
}

const PROGRESS_GAP_MS = 100;
/** the newest load matching `f` (a pack can be opened, closed and opened again) */

/** The loading bar: the load in hand's stages (`jobProgress`) and each loading zone's own bar (`zoneProgress`), written to
 * game/loading.ts's signals from what the pool reports through `ProgressHost`. */
export class DemandProgress {
  constructor(private h: ProgressHost) {}

  private progressTimer = 0;
  /** T-243: while a load runs the bar also moves with time, so progress is recomputed this often */
  private progressTick = 0;
  /** the load's timer ends with it */
  stopTick() {
    clearInterval(this.progressTick);
    this.progressTick = 0;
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
    this.jobProgress();
    this.zoneProgress();
  }

  /** T-3882: since when a cached result has been shown with its network's solve not sent (`zoneProgress`) */
  private pendingSince: number | undefined;
  /** T-343, T-2552: each loading zone's bar as shown so far (its best and place) */
  zonePlaces = new Map<CityId, BarPlace>();
  /** T-421: a startup solve released at the view's final, remembered (LAST_SOLVE) at its own */
  timeRest?: { version: number; stops: number; finalMs?: number };

  /** T-343: every zone fetched (in every worker or bare) whose figures have not arrived, with its
   * share done (game/loading.ts `zoneLoads`): the load in hand's for its zones, else its own
   * download and opening, each weighted by its expected time as the load's are. */
  zoneProgress() {
    const shown = cityDemandViews.peek(), now = performance.now();
    const next = new Map<CityId, number>();
    const steps = new Map<CityId, ZoneStep>();
    const load = loadProgress.peek();
    const s = this.h.cur;
    // T-2524: the time a whole solve with the barrier still needs (a load's, or a cached result's network
    // solved again), for the zones it holds up and the note of a click waiting on it
    const st = s && s.published < ROUNDS && !this.h.failed && (this.h.unsettled?.size || s.barrier)
      ? solveStage(s.sentAt, s.roundAt, s.published, s.byRound[s.published + 1]?.filter(Boolean).length ?? 0, s.roundFirstAt, ROUNDS, solveEstimate(stopCount(s.svc), "all"), loadPace().later, now, PERIODS.length, solveWaves, setupOf(s))
      : null;
    const was = solveLeft.peek();
    const units = s && !this.h.failed ? unitsBound(s, this.h.computeN, now) : null;
    const byUnits = st ? units?.ms ?? null : null;
    // T-4264: the running solve's share by its units, where they bound its time left (null otherwise): a zone's bar
    // waiting on it passes half only on this
    const unitsShare = s && units?.bounded ? Math.max(1, now - s.sentAt) / (Math.max(1, now - s.sentAt) + units.ms) : null;
    let left = st && s?.barrier && !s.rough ? { version: s.version, leftMs: nextLeft(was?.version === s.version ? was.leftMs : null, byUnits ?? st.left, was ? now - was.at : 0), at: now, bounded: byUnits !== null && !!units?.bounded } : null;
    // T-3882: a cached result shown, its network's whole solve not sent yet (the packs still opening): no unit measures it,
    // so a solve as this browser last took one stands in, counted down from when the wait began (never bounded)
    const net = this.h.latest();
    if (!left && (!s || s.rough) && net && demandUpdating.peek() && this.h.cacheShown()) {
      this.pendingSince ??= now;
      const since = now - this.pendingSince;
      const target = Math.max(solveEstimate(stopCount(net), "all") - since, 0.2 * since);
      left = { version: -1, leftMs: nextLeft(was?.version === -1 ? was.leftMs : null, target, was ? now - was.at : 0), at: now, bounded: false };
    } else this.pendingSince = undefined;
    // (an estimate that only counts down is not worth a render: the bars and the note count down between)
    const ends = (a: { leftMs: number | null; at: number }, b: { leftMs: number | null; at: number }) => (a.leftMs === null) === (b.leftMs === null) && Math.abs((a.at + (a.leftMs ?? 0)) - (b.at + (b.leftMs ?? 0))) < 1000;
    if (!left || !was || left.version !== was.version || !ends(left, was) || left.bounded !== was.bounded) solveLeft.value = left;
    const sl = solveLeft.peek();
    const solving: ZoneStep = { step: STAGE_TEXT.demand, leftMs: sl?.leftMs ?? null, at: sl?.at ?? now };
    let moving = false;
    // T-2552: each bar keeps its place as the card's does (`barPlace`); none is kept while the card is up, which
    // hides the bars, so a zone's bar starts from its own share when it shows
    const cardUp = !!clock?.held.peek() && !quietLoad.peek();
    const places = new Map<CityId, BarPlace>();
    const placed = (id: CityId, f: number, bounded: number | null) => {
      if (cardUp) return barPlace({ best: 0 }, f, bounded);
      const p = this.zonePlaces.get(id) ?? { best: 0 };
      places.set(id, p);
      return barPlace(p, f, bounded);
    };
    const sn = this.h.solveNeed(this.h.latest());
    for (const id of [...this.h.fetching, ...this.h.fetchingBare, ...this.h.fetchingUndecided]) {
      if (isMarket(id) || shown.has(id) || next.has(id) || this.h.unsettled?.has(id) || this.h.failed) continue;
      let f: number, bounded: number | null = null;
      const ofJob = !!this.h.job?.cities.includes(id);
      if (ofJob) {
        f = this.h.job!.best;
        steps.set(id, { step: load?.step ?? STAGE_TEXT.data, leftMs: load?.leftMs ?? null, at: now });
      } else {
        // (a zone a solve covers opens in every solving worker: their acks are its real progress)
        const toSolve = !!sn?.has(id);
        const covered = !!s && !s.rough && s.cities.includes(id);
        // T-4359: once open where the solves need it, it waits on the calculation, never on its packs (an edit's solve has no
        // `st`; its time left is its workers' units)
        const calc = (toSolve && this.h.opened.has(id)) || (this.h.isOpen(id) && !!st && covered);
        steps.set(id, !calc ? { step: STAGE_TEXT.data, leftMs: null, at: now } : covered && st ? solving : { step: STAGE_TEXT.demand, leftMs: covered ? units?.ms ?? null : null, at: now });
        let got = 0, total = 0, at = Infinity;
        for (const file of [`${id}.json`, `${id}.bin`]) {
          const d = this.h.downloads.get(file);
          if (d) { got += d.got; total += d.total || d.got; at = Math.min(at, d.at); }
        }
        const bytes = this.h.bytes.get(id);
        const dl = bytes !== undefined ? 1 : total > 0 ? Math.min(0.99, got / total) : 0;
        const dlMs = at === Infinity ? 300 : dl >= 1 || got === 0 ? Math.max(300, now - at) : (now - at) / dl;
        const openMs = Math.max(300, (bytes ?? (total || GUESS_BYTES)) / 1e6 * OPEN_MS_PER_MB.city);
        const log = lastLoad(this.h.start.loads, (l) => l.item === id && l.downloadedAt !== undefined && !l.openedAt);
        const acked = toSolve ? Math.min(1, 0.9 * (this.h.packAcks.get(id) ?? 0) / this.h.solvingHolders(id).length) : 0;
        const open = this.h.isOpen(id) ? 1 : Math.max(acked, log ? Math.min(STEP_CAP, (now - log.downloadedAt!) / openMs) : 0);
        // T-2552: and it waits for that solve: the one running, to its final with the barrier and to its first
        // round without, else the next, expected as the solves before it took
        let solveMs = 0, solve = 0;
        if (toSolve) {
          if (covered && s) {
            const zs = st ?? solveStage(s.sentAt, s.roundAt, s.published, s.byRound[s.published + 1]?.filter(Boolean).length ?? 0, s.roundFirstAt, READY_ROUND, solveEstimate(stopCount(s.svc)), loadPace().later, now, PERIODS.length, solveWaves, setupOf(s));
            solveMs = zs.ms;
            solve = zs.share;
            if (open >= 1) bounded = unitsShare;
          } else {
            const svc = this.h.latest();
            solveMs = solveEstimate(svc ? stopCount(svc) : null);
          }
          moving = true;
        }
        f = zoneShare({ dlMs, dl, openMs, open, solveMs, solve });
        if (!this.h.isOpen(id)) moving = true;
      }
      // (a zone of the load in hand has the card's bar, placed already)
      next.set(id, ofJob ? f : placed(id, f, bounded));
    }
    // T-421: a game load's zones still solving after its card went at the view's final, until theirs
    // lands (through any newer solve: they have no final figures yet)
    if (s && st && this.h.unsettled?.size) {
      for (const id of this.h.unsettled) {
        if (next.has(id)) continue;
        next.set(id, placed(id, st.share, unitsShare));
        steps.set(id, solving);
        moving = true;
      }
    }
    this.zonePlaces = places;
    const prev = zoneLoads.peek();
    if (next.size !== prev.size || [...next].some(([id, f]) => prev.get(id) !== f)) zoneLoads.value = next;
    const prevSteps = zoneSteps.peek();
    const same = (a: ZoneStep, b?: ZoneStep) => !!b && a.step === b.step && ends(a, b);
    if (steps.size !== prevSteps.size || [...steps].some(([id, z]) => !same(z, prevSteps.get(id)))) zoneSteps.value = steps;
    // a bare zone's load (and, T-421, a released solve's zones) moves with time; nothing else ticks for it
    if (moving && !this.progressTick) this.progressSoon();
  }

  /** the last bar's parts: each step's expected ms and share done (window.twDemand.client.barParts with ?debug=1) */
  barParts?: Record<string, number>;

  /** The loading progress: each stage with its share of the bar, T-1195 (game/loadBar.ts, game/loading.ts). */
  private jobProgress() {
    if (this.h.failed) return;
    const known = this.h.needed(this.h.latest());
    // T-889, T-1194: a game load whose network has not arrived has a load in hand (its first stage),
    // whatever the camera passes over on its way to the save's view
    const preNet = gameLoadArmed() && !choosing.peek();
    if (known?.size === 0 && !preNet) {
      // T-318: nothing to load or solve (dead space); the load in hand, if any, finishes unseen
      if (this.h.job) this.h.endJob();
      loadProgress.value = null;
      return;
    }
    const need = known ?? this.h.viewedSet();
    const viewed = activeCity.peek();
    // T-325: a city the solves must cover is loaded when open in every worker; another, when open bare
    const sn = this.h.solveNeed(this.h.latest());
    // (T-484: a pack waiting to be tried again counts as done: the load does not wait for it)
    const loaded = (item: string) => this.h.broken.has(item) || this.h.releveling.has(item as CityId) || (isMarket(item) || sn === null || sn.has(item as CityId) ? this.h.opened.has(item) : this.h.isOpen(item));
    const marketsMissing = this.h.marketWanted.map(marketItem).filter((item) => !this.h.opened.has(item));
    // T-328: a zone the shown cached result covers has its figures; it loads unseen (T-347: not
    // while a game load's card is up, which counts everything to the fresh final)
    const cached = this.h.cacheShown() && !this.h.hold ? this.h.cachedCities : null;
    // T-347: a game load's solve is done at its final round; any other load's, at its estimate
    const doneRound = this.h.hold ? HOLD_ROUND : READY_ROUND;
    const missing = [...need].filter((id) => !loaded(id) && !cached?.has(id)).sort((a, b) => (a === viewed ? -1 : b === viewed ? 1 : 0));
    const atStartup = startup.peek() === "loading";
    const s = this.h.cur;
    if (!this.h.job) {
      // T-243: a loaded game whose cities are all open (a browser slot) still waits for its solve
      const heldSolve = !!this.h.hold && this.h.hold.version !== undefined && s?.version === this.h.hold.version && s.published < doneRound;
      if (!missing.length && !(atStartup && marketsMissing.length) && !heldSolve && !preNet) {
        if (!atStartup) loadProgress.value = null;
        return;
      }
      this.h.job = { ...this.h.newJob(atStartup), version: heldSolve && !missing.length ? s!.version : undefined };
    }
    const job = this.h.job;
    // T-4362: a load holds what is wanted now. A zone the view has left (or a station no longer reaches) drops out of it, and
    // closes on its own timer as any other, instead of staying open until the load ends; with the reach unknown, nothing drops
    if (known) {
      const markets = new Set(this.h.marketWanted.map(marketItem));
      const wanted = (item: string) => (isMarket(item) ? markets.has(item) : known.has(item as CityId));
      if (!job.items.every(wanted)) { job.items = job.items.filter(wanted); job.cities = job.cities.filter(wanted); }
    }
    for (const id of missing) if (!job.items.includes(id)) { job.items.push(id); job.cities.push(id); }
    for (const item of marketsMissing) if (!job.items.includes(item)) job.items.push(item);
    if (atStartup && need.has(viewed) && !job.cities.includes(viewed)) job.cities.unshift(viewed);
    const needsSolve = this.h.jobNeedsSolve(job);
    // T-1195: the game stage ends when a game load's network reaches the pool, the data stage when every
    // item of the load is open
    const netIn = job.wait === null || !preNet;
    if (netIn) job.netAt ??= performance.now();
    job.dataAt = netIn && job.items.every(loaded) ? job.dataAt ?? performance.now() : undefined;
    // (T-402: or, when the load's zones are all in the cluster solved ahead, that cluster's round;
    // T-421: a game load's, once the zone in view has its final)
    const ahead = s?.ahead && job.cities.every((id) => s.ahead!.cities.includes(id)) ? s.clusterRes?.get(s.ahead.key)?.published ?? -1 : -1;
    const ofJob = !!s && job.version !== undefined && s.version === job.version;
    const solved = !preNet && (!needsSolve || (ofJob && (Math.max(s.published, ahead) >= doneRound || (!!this.h.hold && this.h.viewHasFinal(s)))));
    if (solved && job.items.every(loaded)) {
      // T-884: a game load's card goes with this; its wait is remembered for the game's next load (a new
      // game's under "new", for the next new game), T-1195: each stage's time while it was in hand
      const w = gameWait(), end = performance.now();
      // T-3881: only a load that ran a solve of its own says how long one takes. One that ended with a cached result's
      // card, or with zones that needed none, has a demand stage of seconds, and the next load of the game (a cold
      // one) would give its solve that small a share of the bar and sit at the end of it for minutes.
      if (job.wait === w.seq && s && job.solveRounds) {
        const net = job.netAt ?? job.since, data = Math.max(net, job.dataAt ?? end);
        rememberWait(w.key, { ms: Math.round(end - job.since), stops: stopCount(s.svc), stages: { game: Math.round(net - job.since), data: Math.round(data - net), demand: Math.round(end - data) }, workers: this.h.computeN });
        const pace = job.pace ?? loadPace();
        const r = job.solveRounds;
        rememberPace({
          data: job.modelData && data - net > 500 ? (data - net) / job.modelData : pace.data,
          game: net - job.since > 200 ? (net - job.since) / GAME_MS : pace.game,
          solve: job.modelSolve && end - data > PACE_SOLVE_MS ? (end - data) / job.modelSolve : pace.solve,
          later: r?.measured && r.first > 0 && end - data > PACE_SOLVE_MS ? r.rest / r.first : pace.later,
          lateRate: (end - data > PACE_SOLVE_MS ? lateRateOf(s, this.h.computeN) : null) ?? pace.lateRate,
        });
      }
      // remembered for the next load's estimate (T-243): a startup's solve, so it describes the
      // game a reload opens; T-347, T-421: and the time to the card going, which its bar measures
      // (not a bare start's, T-351: its solve covers no zone and says nothing of the next game's)
      if (job.startup && s && s.cities.length) {
        const stops = stopCount(s.svc);
        // (T-2459: a card that went at the focus pool's final of the zone in view goes now; T-2879: or at HOLD_ROUND)
        const at = s.refinedAt ?? (this.h.selectedAhead(s) ? performance.now() : (s.ahead && s.clusterRes?.get(s.ahead.key)?.roundAt?.[HOLD_ROUND]) ?? s.roundAt?.[HOLD_ROUND] ?? performance.now());
        const finalMs = at !== undefined ? Math.round(at - s.sentAt) : undefined;
        // T-421: a solve released at the view's final is remembered again at its own final (`publish`);
        // T-884: and now, since a later solve (a zone opened after the card) may take its place first
        const first = s.firstAt !== undefined ? s.firstAt - s.sentAt : finalMs !== undefined ? finalMs / FINAL_FACTOR : undefined;
        if (first !== undefined) rememberSolve(Math.round(first), stops, finalMs, s.refinedAt !== undefined ? finalMs : undefined);
        if (s.refinedAt === undefined) this.timeRest = { version: s.version, stops, finalMs };
      }
      this.h.endJob();
      loadProgress.value = null;
      return;
    }
    if (!this.progressTick) this.progressTick = setInterval(() => this.progress(), 100) as unknown as number;
    const now = performance.now();
    const within = (since: number | undefined, expected: number) => timeShare(since, expected, now);
    // Downloading: bytes; expected to take as long as its rate so far says.
    let got = 0, total = 0, dlStart = Infinity, dlEnd = 0;
    // Opening: each item in every worker, expected from its size; worker acks are its real progress.
    let openMs = 0, openDone = 0, openStart = Infinity;
    const markets = job.items.filter(isMarket).length;
    for (const item of job.items) {
      let size = 0;
      for (const f of isMarket(item) ? [`${marketZone(item)}.market.json`] : [`${item}.json`, `${item}.bin`]) {
        const d = this.h.downloads.get(f);
        if (d) { got += Math.min(d.got, d.total || d.got); total += d.total || d.got; dlStart = Math.min(dlStart, d.at); dlEnd = Math.max(dlEnd, d.end ?? now); size += d.total || d.got; }
      }
      const mb = (this.h.bytes.get(item) ?? (size || GUESS_BYTES)) / 1e6;
      const ms = isMarket(item) ? Math.max(OPEN_MARKET_MS, this.h.marketOpenMs) / markets + mb * OPEN_MS_PER_MB.market : OPEN_CITY_MS + mb * OPEN_MS_PER_MB.city;
      openMs += ms;
      // T-1195: by the packs in at the solving workers (the aux worker opens far faster); a market pack
      // in counts less, as the market is composed after a batch's last
      openDone += loaded(item) ? ms : ms * Math.min(1, (isMarket(item) ? 0.3 : 0.9) * (this.h.packAcks.get(item) ?? 0) / this.h.solvingHolders(item).length);
      const log = lastLoad(this.h.start.loads, (l) => l.item === item);
      if (log?.downloadedAt !== undefined) openStart = Math.min(openStart, log.downloadedAt);
    }
    const downloaded = job.items.every((i) => this.h.bytes.has(i) || loaded(i));
    const dl = downloaded ? 1 : total > 0 ? Math.min(0.99, got / total) : 0;
    // (T-793: a finished download stays as long as it took, rather than growing with the clock)
    const dlElapsed = dlStart < Infinity ? (downloaded && dlEnd > 0 ? dlEnd : now) - dlStart : 0;
    const dlMs = downloaded ? dlElapsed : got > 0 && total > got ? dlElapsed * total / got : 300;
    const open = openMs > 0 ? Math.max(openDone / openMs, job.items.every(loaded) ? 1 : within(openStart < Infinity ? openStart : undefined, openMs)) : 1;
    // Solving: period results landed, and time against the expected solve (none for a load of
    // zones opened bare, T-325).
    const svc = this.h.latest();
    // (T-351: a solve covering no zone, the market alone, is short)
    const stops = svc ? stopCount(svc) : null;
    // T-1195: what this browser measured on the slot's last load, while the network is about its size
    const rec = job.wait !== null ? lastWait(gameWait().key) : null;
    // (a wait remembered on other workers than these: its solve as it would take on these)
    const was = rec?.stages && sameSize(rec, stops) ? { ...rec.stages, demand: rec.stages.demand < PACE_SOLVE_MS || !rec.workers ? rec.stages.demand : rec.stages.demand * this.h.solveRate(this.h.computeN) / this.h.solveRate(rec.workers) } : null;
    job.pace ??= loadPace();
    // T-1479 (T-890): a game's solve with nothing remembered of it, from the solve model fitted on
    // measured loads, scaled by how this browser's last solve compared with that model
    const gameLoad = !!this.h.hold || gameLoadArmed();
    // (the model's loads ran on SOLVE_FIT_WORKERS: on fewer workers a solve takes longer, which a first load of a big save met as a guess half the wait)
    const onWorkers = this.h.solveRate(this.h.computeN) / this.h.solveRate(SOLVE_FIT_WORKERS);
    if (netIn && stops !== null && sn) job.modelSolve ??= solveModelMs(stops, sn.size) * onWorkers;
    // T-5327: until the network is in (on a big save most of the wait before the solve), the save's built stations, sent
    // as soon as it is decoded, size the model: a station for a stop, one zone until their reach is worked out
    const saveAhead = !netIn && gameLoad ? this.h.aheadSize() : null;
    const model = job.modelSolve ?? (saveAhead ? solveModelMs(saveAhead.stations, saveAhead.zones ?? 1) * onWorkers : undefined);
    const prior = !needsSolve ? 0 : was ? was.demand : sn?.size === 0 ? SOLVE_MS.base : gameLoad && model !== undefined ? model * job.pace.solve : solveEstimate(stops, gameLoad);
    let solveMs = prior, solve = 0, solveLeft = prior;
    // T-4347: the time left shows from the start, on `prior` until the workers' units tell (T-4209 held it back: a guess of
    // 3 min became 8 on asianita; a rough figure that is then corrected beats a blank one, and the bar stays under half
    // while the time is a guess, `bounded`)
    // T-4264: the solve's share by its units, once they bound its time left and the stages before it are done (null
    // otherwise): the bar passes half only on this
    let bounded: number | null = null;
    if (needsSolve && s && job.version !== undefined && s.version === job.version) {
      // T-793: a game load's zone in view is final with its cluster solved ahead (T-402): that cluster's rounds
      const a = this.h.hold && s.ahead && [...this.h.viewedSet()].every((id) => s.ahead!.cities.includes(id)) ? s.clusterRes?.get(s.ahead.key) : undefined;
      const published = (a ?? s).published, byRound = (a ?? s).byRound;
      const landed = byRound[published + 1]?.filter(Boolean).length ?? 0;
      // (a cluster solved ahead keeps no landing times: seen here, to 0.1 s)
      if (a && landed > 0) (job.firstLand ??= [])[published + 1] ??= now;
      const st = solveStage(s.sentAt, (a ?? s).roundAt, published, landed, a ? job.firstLand : s.roundFirstAt, doneRound, prior, job.pace.later, now, PERIODS.length, solveWaves, a ? 0 : setupOf(s));
      solveMs = st.ms;
      solve = st.share;
      solveLeft = st.left;
      // T-3876: by the workers' units where they can tell, as an edit's solve is (the round model creeps toward
      // 83% and all four rounds land in the last seconds on one worker); the zone in view's cluster solved ahead
      // ends at its own units
      const units = unitsBound(s, this.h.computeN, now, a ? "view" : "all");
      if (units !== null) {
        const el = Math.max(1, now - s.sentAt);
        solveLeft = units.ms;
        solve = el / (el + units.ms);
        solveMs = el + units.ms;
        if (units.bounded && job.dataAt !== undefined) bounded = solve;
      }
      job.solveRounds = { first: st.first, rest: st.rest, measured: published >= 1 };
    }
    // T-1195: each stage's share of the bar is its expected time: the slot's last load's, else, before
    // the network is in, GUESS_SHARES, then the game stage as it took and the others as modelled. The
    // stage in hand moves by what has landed or its time against its expectation, never past its share.
    // (the model's data time scaled by how this browser's last load compared with it, T-1195)
    const dataMs = dlMs + openMs;
    // T-2574: a cached result expected to end the load: the game stage, the packs' download (their digests are the
    // cache's key) and the result's showing; nothing is opened or solved before the card goes
    const viaCache = job.viaCache !== undefined, gameExp = was?.game ?? GAME_MS * job.pace.game;
    if (viaCache && netIn && downloaded) job.cacheReadyAt ??= now;
    if (viaCache) {
      if (job.cacheNet !== netIn || !job.shares) job.shares = sharesOf({ game: netIn ? (job.netAt ?? job.since) - job.since : gameExp, data: dlMs, demand: CACHE_SHOW_MS });
      job.cacheNet = netIn;
    } else if (!job.shares || (!job.modelled && netIn)) {
      if (netIn) job.modelData = job.items.every(loaded) ? 0 : dataMs;
      const ms: StageMs | null = was ?? (netIn ? { game: (job.netAt ?? job.since) - job.since, data: job.modelData! * job.pace.data, demand: needsSolve ? prior : 0 } : null);
      job.shares = ms ? sharesOf(ms) : GUESS_SHARES;
      job.modelled = netIn;
    }
    // the data stage by its bytes and the packs open in every worker, or by its time against its expectation
    const openReal = openMs > 0 ? openDone / openMs : 1;
    const dataPart = !netIn && !job.items.length ? 0 : dataMs > 0 ? (dlMs * dl + openMs * openReal) / dataMs : 1;
    const shown = viaCache && this.h.cacheShown(), ready = job.cacheReadyAt;
    const parts: StageMs = {
      game: netIn ? 1 : within(job.since, gameExp),
      data: viaCache ? (downloaded ? 1 : Math.min(STEP_CAP, dl)) : job.dataAt !== undefined ? 1 : Math.min(STEP_CAP, Math.max(dataPart, netIn ? within(job.netAt, was?.data ?? dataMs * job.pace.data) : 0)),
      demand: viaCache ? (shown ? 1 : within(ready, CACHE_SHOW_MS)) : !needsSolve ? 1 : solve,
    };
    const shares = job.shares!;
    const fraction = Math.min(0.99, stagedFraction(shares, parts));
    barPlace(job, fraction, viaCache ? null : bounded);
    // T-1479: the time left, each stage's expected time minus its time so far; a stage running late is
    // guessed to go on a share of its time so far. Unknown on a first load until its stations ahead or network are in.
    // T-1654: always a figure; a late round is estimated from the periods landed (`solveStage`).
    let target: number | null = null;
    if (viaCache) {
      const sinceGame = now - job.since, sinceReady = ready === undefined ? 0 : now - ready;
      target = (netIn ? 0 : Math.max(gameExp - sinceGame, 0.2 * sinceGame)) + (downloaded ? 0 : Math.max(300, dlMs - dlElapsed)) + (shown ? 0 : Math.max(CACHE_SHOW_MS - sinceReady, 0.2 * sinceReady));
    } else if (netIn || was || saveAhead) {
      const sinceGame = now - job.since;
      const gameLeft = netIn ? 0 : Math.max(gameExp - sinceGame, 0.2 * sinceGame);
      const dataExp = was?.data ?? dataMs * job.pace.data;
      const sinceData = job.netAt !== undefined ? now - job.netAt : 0;
      const dataLeft = job.dataAt !== undefined ? 0 : !netIn ? dataExp : Math.max(dataExp - sinceData, 0.3 * sinceData * (1 - dataPart));
      target = gameLeft + dataLeft + (needsSolve ? solveLeft : 0);
    }
    if (target !== null) job.left = { ms: nextLeft(job.left?.ms ?? null, target, job.left ? now - job.left.at : 0), at: now };
    const cityMb =job.items.filter((i) => !isMarket(i)).reduce((n, i) => n + (this.h.bytes.get(i) ?? 0), 0) / 1e6;
    this.barParts = { dlMs, dl, openMs, open, openReal, dataPart, solveMs, solve, prior, stops: stops ?? -1, lines: svc?.lines.length ?? -1, zones: sn?.size ?? -1, items: job.items.length, cityMb, workers: this.h.computeN, netIn: netIn ? 1 : 0, sinceNet: job.netAt !== undefined ? now - job.netAt : -1, sinceData: job.dataAt !== undefined ? now - job.dataAt : -1, elapsed: now - job.since, published: s && job.version === s.version ? s.published : -2, sent: s && job.version === s.version ? now - s.sentAt : -1,...Object.fromEntries(Object.entries(shares).map(([k, v]) => [`share_${k}`, v])), ...Object.fromEntries(Object.entries(parts).map(([k, v]) => [`part_${k}`, v])), was: was ? 1 : 0, viaCache: viaCache ? 1 : 0, fraction, bounded: bounded ?? -1, shown: job.best, leftTarget: target ?? -1, left: job.left?.ms ?? -1, modelSolve: job.modelSolve ?? -1, solveLeft }; // ?debug=1
    const cities = job.cities.filter((id) => !isMarket(id));
    noteLoad("demand " + stageInHand(parts), { zones: cities, workers: this.h.computeN }); // T-3927, T-3933
    loadProgress.value = { cities, fraction: job.best, step: STAGE_TEXT[stageInHand(parts)], startup: job.startup, leftMs: job.left?.ms ?? null };
  }
}
