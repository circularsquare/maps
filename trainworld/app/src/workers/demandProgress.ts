// The demand pool's loading bar (T-243, T-1195, T-4650): the load in hand's stages and each loading zone's bar, from
// the demand client. The time model it reads is in demandLoadModel.ts.

import { activeCity, type CityId } from "../game/cities";
import { cityDemandViews, demandUpdating } from "../game/demand";
import { choosing, noteLoad, gameLoadArmed, gameWait, loadProgress, quietLoad, solveLeft, startup, zoneLoads, zoneSteps, type ZoneStep } from "../game/loading";
import { barPlace, type BarPlace, solveGuess, lastWait, loadEnd, loadPace, loadShare, nextLeft, rememberPace, rememberWait, sameSize, solveStage, STAGE_TEXT, STEP_CAP, type Stage, zoneShare } from "../game/loadBar";
import { clock } from "../game/clock";
import { PERIODS } from "../game/periods";
import { ROUNDS, READY_ROUND, HOLD_ROUND, OPEN_MS_PER_MB, PACE_SOLVE_MS, setupOf, unitsBound, lateRateOf, OPEN_CITY_MS, OPEN_MARKET_MS, SOLVE_MS, SOLVE_FIT_WORKERS, solveModelMs, GUESS_BYTES, marketItem, isMarket, marketZone, solveWaves, FINAL_FACTOR, rememberSolve, solveEstimate, stopCount, lastLoad } from "./demandLoadModel";
import { LOAD_SERIAL, solveRate, waitOn } from "./demandClientCores";
import type { DemandClient } from "./demandClient";

/** the load the percentage describes: its items, the solve that completes it, its best percentage;
 * `since`, `wait`: T-884, when the wait the bar measures began (a game load's: its pick or load) and
 * which game wait it is (game/loading.ts `gameWait`); null for a load without a hold;
 * T-6184: `end`, when the card is expected to go (game/loadBarCore.ts `loadEnd`: the one stored figure the time left and
 * the bar come from), `recorded` when it is this slot's last load's (the network's arrival may replace it), and `netEst`,
 * the model's time for the work from the network's arrival (at pace 1) and when it was made, for the next load's pace */
export interface LoadJob {
  items: string[];
  cities: CityId[];
  startup: boolean;
  version?: number;
  best: number;
  anchor?: { shown: number; frac: number };
  since: number;
  wait: number | null;
  end?: number;
  recorded?: boolean;
  netEst?: { at: number; ms: number };
}

const PROGRESS_GAP_MS = 100;
/** the newest load matching `f` (a pack can be opened, closed and opened again) */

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
    const st = s && s.published < ROUNDS && !this.h.failed && (this.h.pub.unsettled?.size || s.barrier)
      ? solveStage(s.sentAt, s.roundAt, s.published, s.byRound[s.published + 1]?.filter(Boolean).length ?? 0, s.roundFirstAt, ROUNDS, solveEstimate(stopCount(s.svc), "all"), loadPace().later, now, PERIODS.length, solveWaves, setupOf(s))
      : null;
    const was = solveLeft.peek();
    const units = s && !this.h.failed ? unitsBound(s, this.h.computeN, now) : null;
    const el = s ? Math.max(1, now - s.sentAt) : 1;
    const ofUnits = units ? { ...units, share: el / (el + units.ms) } : null;
    const guess = st ? solveGuess(st, ofUnits) : null;
    // T-4264: the running solve's share by its units, where they bound its time left (null otherwise): a zone's bar
    // waiting on it passes half only on this
    const unitsShare = ofUnits?.bounded ? ofUnits.share : null;
    let left = st && guess && s?.barrier && !s.rough ? { version: s.version, leftMs: nextLeft(was?.version === s.version ? was.leftMs : null, guess.left, was ? now - was.at : 0), at: now, bounded: guess.bounded } : null;
    // T-3882: a cached result shown, its network's whole solve not sent yet (the packs still opening): no unit measures it,
    // so a solve as this browser last took one stands in, counted down from when the wait began (never bounded)
    const net = this.h.latest();
    if (!left && (!s || s.rough) && net && demandUpdating.peek() && this.h.cache.cacheShown()) {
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
    const sn = this.h.packs.solveNeed(this.h.latest());
    for (const id of [...this.h.packs.fetching, ...this.h.packs.fetchingBare, ...this.h.packs.fetchingUndecided]) {
      if (isMarket(id) || shown.has(id) || next.has(id) || this.h.pub.unsettled?.has(id) || this.h.failed) continue;
      let f: number, bounded: number | null = null;
      const ofJob = !!this.job?.cities.includes(id);
      if (ofJob) {
        f = this.job!.best;
        steps.set(id, { step: load?.step ?? STAGE_TEXT.data, leftMs: load?.leftMs ?? null, at: now });
      } else {
        // (a zone a solve covers opens in every solving worker: their acks are its real progress)
        const toSolve = !!sn?.has(id);
        const covered = !!s && !s.rough && s.cities.includes(id);
        // T-4359: once open where the solves need it, it waits on the calculation, never on its packs (an edit's solve has no
        // `st`; its time left is its workers' units)
        const calc = (toSolve && this.h.packs.opened.has(id)) || (this.h.packs.isOpen(id) && !!st && covered);
        steps.set(id, !calc ? { step: STAGE_TEXT.data, leftMs: null, at: now } : covered && st ? solving : { step: STAGE_TEXT.demand, leftMs: covered ? units?.ms ?? null : null, at: now });
        let got = 0, total = 0, at = Infinity;
        for (const file of [`${id}.json`, `${id}.bin`]) {
          const d = this.h.packs.downloads.get(file);
          if (d) { got += d.got; total += d.total || d.got; at = Math.min(at, d.at); }
        }
        const bytes = this.h.packs.bytes.get(id);
        const dl = bytes !== undefined ? 1 : total > 0 ? Math.min(0.99, got / total) : 0;
        const dlMs = at === Infinity ? 300 : dl >= 1 || got === 0 ? Math.max(300, now - at) : (now - at) / dl;
        const openMs = Math.max(300, (bytes ?? (total || GUESS_BYTES)) / 1e6 * OPEN_MS_PER_MB.city);
        const log = lastLoad(this.h.start.loads, (l) => l.item === id && l.downloadedAt !== undefined && !l.openedAt);
        const acked = toSolve ? Math.min(1, 0.9 * (this.h.packs.packAcks.get(id) ?? 0) / Math.max(1, this.h.placedHolders(id).length)) : 0;
        const open = this.h.packs.isOpen(id) ? 1 : Math.max(acked, log ? Math.min(STEP_CAP, (now - log.downloadedAt!) / openMs) : 0);
        // T-2552: and it waits for that solve: the one running, to its final with the barrier and to its first
        // round without, else the next, expected as the solves before it took
        let solveMs = 0, solve = 0;
        if (toSolve) {
          if (covered && s) {
            const zs = st ?? solveStage(s.sentAt, s.roundAt, s.published, s.byRound[s.published + 1]?.filter(Boolean).length ?? 0, s.roundFirstAt, READY_ROUND, solveEstimate(stopCount(s.svc)), loadPace().later, now, PERIODS.length, solveWaves, setupOf(s));
            solveMs = zs.ms;
            solve = guess && zs === st ? guess.share : zs.share;
            if (open >= 1) bounded = unitsShare;
          } else {
            const svc = this.h.latest();
            solveMs = solveEstimate(svc ? stopCount(svc) : null);
          }
          moving = true;
        }
        f = zoneShare({ dlMs, dl, openMs, open, solveMs, solve });
        if (!this.h.packs.isOpen(id)) moving = true;
      }
      // (a zone of the load in hand has the card's bar, placed already)
      next.set(id, ofJob ? f : placed(id, f, bounded));
    }
    // T-421: a game load's zones still solving after its card went at the view's final, until theirs
    // lands (through any newer solve: they have no final figures yet)
    if (s && st && this.h.pub.unsettled?.size) {
      for (const id of this.h.pub.unsettled) {
        if (next.has(id)) continue;
        next.set(id, placed(id, guess ? guess.share : st.share, unitsShare));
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

  /** the last bar's parts: each step's expected ms and share done (window.twDemand.client.bars.barParts with ?debug=1) */
  barParts?: Record<string, number>;

  /** The loading progress: each stage with its share of the bar, T-1195 (game/loadBar.ts, game/loading.ts). */
  private jobProgress() {
    if (this.h.failed) return;
    const known = this.h.packs.needed(this.h.latest());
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
    const sn = this.h.packs.solveNeed(this.h.latest());
    // (T-484: a pack waiting to be tried again counts as done: the load does not wait for it)
    const loaded = (item: string) => this.h.packs.broken.has(item) || this.h.levels.releveling.has(item as CityId) || (isMarket(item) || sn === null || sn.has(item as CityId) ? this.h.packs.opened.has(item) : this.h.packs.isOpen(item));
    const marketsMissing = this.h.packs.marketWanted.map(marketItem).filter((item) => !this.h.packs.opened.has(item));
    // T-328: a zone the shown cached result covers has its figures; it loads unseen (T-347: not
    // while a game load's card is up, which counts everything to the fresh final)
    const cached = this.h.cache.cacheShown() && !this.h.hold ? this.h.cache.cachedCities : null;
    // T-347: a game load's solve is done at its final round; any other load's, at its estimate
    const doneRound = this.h.hold ? HOLD_ROUND : READY_ROUND;
    const missing = [...need].filter((id) => !loaded(id) && !cached?.has(id)).sort((a, b) => (a === viewed ? -1 : b === viewed ? 1 : 0));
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
      const markets = new Set(this.h.packs.marketWanted.map(marketItem));
      const wanted = (item: string) => (isMarket(item) ? markets.has(item) : known.has(item as CityId));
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
    const aheadRes = s?.ahead && job.cities.every((id) => s.ahead!.cities.includes(id)) ? s.clusterRes?.get(s.ahead.key) : undefined;
    const ahead = aheadRes ? aheadRes.published ?? -1 : -1;
    const ofJob = !!s && job.version !== undefined && s.version === job.version;
    const solved = !preNet && (!needsSolve || (ofJob && (Math.max(s.published, ahead) >= doneRound || (!!this.h.hold && this.h.viewHasFinal(s)))));
    if (solved && allLoaded) {
      // T-884: a game load's card goes with this; its wait is remembered for the game's next load (a new
      // game's under "new", for the next new game)
      const w = gameWait(), endAt = performance.now();
      // T-3881: only a load that ran a solve of its own says how long one takes. One that ended with a cached result's
      // card, or with zones that needed none, took seconds, and the next load of the game (a cold one) would be
      // expected to take that long and sit at the end of its bar for minutes.
      if (job.wait === w.seq && s && ofJob && needsSolve && !this.h.cache.cacheShown() && job.netEst) {
        rememberWait(w.key, { ms: Math.round(endAt - job.since), stops: stopCount(s.svc), workers: this.h.computeN });
        const pace = loadPace(), took = endAt - job.netEst.at;
        // (only a solve of its own over PACE_SOLVE_MS on a network with stops says how this browser runs one; a new game's empty one, behind a slow download, does not)
        const long = endAt - s.sentAt > PACE_SOLVE_MS && stopCount(s.svc) > 0;
        // (the rounds of the solve that ended the card: the cluster solved ahead's when it did)
        const ra = (aheadRes ?? s).roundAt ?? [];
        const first = ra.length ? ra[0] - s.sentAt : 0, rest = ra.length > 1 ? (ra[ra.length - 1] - ra[0]) / (ra.length - 1) : 0;
        rememberPace({
          solve: long ? took / job.netEst.ms : pace.solve,
          later: long && first > 0 && rest > 0 ? rest / first : pace.later,
          lateRate: (long ? lateRateOf(s, this.h.computeN) : null) ?? pace.lateRate,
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
      this.endJob();
      loadProgress.value = null;
      return;
    }
    if (!this.progressTick) this.progressTick = setInterval(() => this.progress(), 100) as unknown as number;
    const now = performance.now();
    const svc = this.h.latest();
    // (T-351: a solve covering no zone, the market alone, is short)
    const stops = svc ? stopCount(svc) : null;
    const gameLoad = !!this.h.hold || gameLoadArmed();
    const n = Math.max(1, this.h.computeN);
    // the units of the solve this load waits for, where its workers can tell: T-3876, an edit's solve is timed so, as the
    // round model creeps toward 83% and all four rounds land in the last seconds on one worker; the zone in view's
    // cluster solved ahead (T-402) ends at its own units
    const a = this.h.hold && s?.ahead && [...this.h.packs.viewedSet()].every((id) => s.ahead!.cities.includes(id)) ? s.clusterRes?.get(s.ahead.key) : undefined;
    const units = needsSolve && ofJob ? unitsBound(s!, this.h.computeN, now, a ? "view" : "all") : null;
    // T-6184: only units that have proven themselves (and the packs all open) say when the card goes; the rest may be far
    // under or over
    const proven = units?.proven && netIn && allLoaded ? units.ms : null;
    // The one stored figure, `job.end`: from this slot's last load at the pick, else from the model at the network's arrival
    // (and there, a remembered one for another size of network is replaced)
    let model: number | null = null, replace = false;
    const arrival = netIn && !job.netEst;
    const rec = job.wait !== null && (job.end === undefined || arrival) ? lastWait(gameWait().key) : null;
    // (before the network the stops are the last game's: its size says nothing of the record's)
    if (job.end === undefined && rec && (!arrival || sameSize(rec, stops))) { model = job.since + waitOn(rec.ms, rec.workers ?? n, n, LOAD_SERIAL, true); job.recorded = true; }
    if (arrival) {
      // (the model's loads ran on SOLVE_FIT_WORKERS: on fewer workers a solve takes longer, which a first load of a big save met as a guess half the wait;
      // an empty network's solve is short)
      const onWorkers = solveRate(n) / solveRate(SOLVE_FIT_WORKERS);
      const solve = !needsSolve ? 0 : gameLoad && stops !== null && sn ? (stops > 0 && sn.size > 0 ? solveModelMs(stops, sn.size) * onWorkers : SOLVE_MS.base) : solveEstimate(stops, gameLoad);
      const ms = this.dataLeft(job, loaded, now) + solve;
      job.netEst = { at: now, ms };
      replace = job.recorded === true && !(rec && sameSize(rec, stops));
      if (replace || (job.end === undefined && model === null)) { model = now + (gameLoad ? ms * loadPace().solve : ms); job.recorded = false; }
    }
    job.end = loadEnd(job.end ?? null, { now, since: job.since, model, units: proven, replace }) ?? undefined;
    const fraction = job.end !== undefined ? loadShare(job.since, job.end, now) : 0;
    barPlace(job, fraction, proven !== null ? fraction : null);
    const step: Stage = !netIn ? "game" : !allLoaded ? "data" : "demand";
    this.barParts = { stops: stops ?? -1, lines: svc?.lines.length ?? -1, zones: sn?.size ?? -1, items: job.items.length, workers: this.h.computeN, netIn: netIn ? 1 : 0, elapsed: now - job.since, published: s && job.version === s.version ? s.published : -2, sent: s && job.version === s.version ? now - s.sentAt : -1, netEstMs: job.netEst?.ms ?? -1, unitsMs: units?.ms ?? -1, proven: proven ?? -1, fraction, shown: job.best, left: job.end !== undefined ? job.end - now : -1 }; // ?debug=1
    const cities = job.cities.filter((id) => !isMarket(id));
    noteLoad("demand " + step, { zones: cities, workers: this.h.computeN }); // T-3927, T-3933
    loadProgress.value = { cities, fraction: job.best, step: STAGE_TEXT[step], startup: job.startup, leftMs: job.end !== undefined ? Math.max(0, job.end - now) : null };
  }

  /** The time the load's packs still need: downloads at the rate so far (T-793), openings from their sizes, less what the
   * solving workers have acked (the aux worker opens far faster; a market pack in counts less, as the market is composed
   * after a batch's last, T-1195) */
  private dataLeft(job: LoadJob, loaded: (item: string) => boolean, now: number): number {
    let got = 0, total = 0, dlStart = Infinity, openLeft = 0;
    const markets = job.items.filter(isMarket).length;
    for (const item of job.items) {
      let size = 0;
      for (const f of isMarket(item) ? [`${marketZone(item)}.market.json`] : [`${item}.json`, `${item}.bin`]) {
        const d = this.h.packs.downloads.get(f);
        if (d) { got += Math.min(d.got, d.total || d.got); total += d.total || d.got; dlStart = Math.min(dlStart, d.at); size += d.total || d.got; }
      }
      const mb = (this.h.packs.bytes.get(item) ?? (size || GUESS_BYTES)) / 1e6;
      const ms = isMarket(item) ? Math.max(OPEN_MARKET_MS, this.h.packs.marketOpenMs) / markets + mb * OPEN_MS_PER_MB.market : OPEN_CITY_MS + mb * OPEN_MS_PER_MB.city;
      if (!loaded(item)) openLeft += ms * (1 - Math.min(1, (isMarket(item) ? 0.3 : 0.9) * (this.h.packs.packAcks.get(item) ?? 0) / Math.max(1, this.h.placedHolders(item).length)));
    }
    const downloaded = job.items.every((i) => this.h.packs.bytes.has(i) || loaded(i));
    const dlLeft = downloaded ? 0 : got > 0 && total > got ? (now - dlStart) * (total - got) / got : 300;
    return dlLeft + openLeft;
  }
}
