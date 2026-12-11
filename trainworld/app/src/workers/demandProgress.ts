// The demand pool's loading bars (T-243, T-1195, T-4650): the load in hand's, the whole solve still running after its
// card, and each loading zone's, from the demand client; each one `Wait` (game/loadBarCore.ts `tickWait`). The time model
// they read is in demandLoadModel.ts and `solveMs`.

import { activeCity, type CityId } from "../game/cities";
import { cityDemandViews, demandUpdating } from "../game/demand";
import { choosing, noteLoad, gameLoadArmed, gameWait, loadProgress, solveLeft, startup, zoneLoads, zoneSteps, type ZoneStep } from "../game/loading";
import { lastWait, loadPace, rememberPace, rememberWait, sameSize, STAGE_TEXT, type Stage, tickWait, type Wait } from "../game/loadBar";
import { ROUNDS, READY_ROUND, HOLD_ROUND, OPEN_MS_PER_MB, PACE_SOLVE_MS, unitsBound, lateRateOf, OPEN_CITY_MS, OPEN_MARKET_MS, SOLVE_MS, SOLVE_FIT_WORKERS, solveModelMs, GUESS_BYTES, marketItem, isMarket, marketZone, stopCount } from "./demandLoadModel";
import { LOAD_SERIAL, solveRate, waitOn } from "./demandClientCores";
import type { DemandClient } from "./demandClient";

/** the load the percentage describes: its items, the solve that completes it, its bar (`Wait`);
 * `since`, `wait`: T-884, when the wait the bar measures began (a game load's: its pick or load) and
 * which game wait it is (game/loading.ts `gameWait`); null for a load without a hold;
 * T-6184: `end`, when the card is expected to go, `recorded` when it is this slot's last load's (the network's arrival may
 * replace it), and `netEst`, the model's time for the work from the network's arrival (at pace 1) and when it was made,
 * for the next load's pace */
export interface LoadJob extends Wait {
  items: string[];
  cities: CityId[];
  startup: boolean;
  version?: number;
  wait: number | null;
  recorded?: boolean;
  netEst?: { at: number; ms: number };
}

/** T-6191: the one solve model, at pace 1: a whole solve of `stops` line stops covering `zones` zones on `workers` solving
 * workers, to the end of crowding round `round`. T-6184's fit (to HOLD_ROUND, on SOLVE_FIT_WORKERS: on fewer a solve takes
 * longer), each round after the first at `later` of the first (this browser's last load's, `loadPace`). */
export function solveMs(stops: number, zones: number, workers: number, round: number): number {
  const fit = stops > 0 && zones > 0 ? solveModelMs(stops, zones) * solveRate(workers) / solveRate(SOLVE_FIT_WORKERS) : SOLVE_MS.base;
  const later = loadPace().later;
  return fit * (1 + round * later) / (1 + HOLD_ROUND * later);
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

  /** T-6191: the running whole solve's wait (a game load's after its card, T-421), or T-3882's, a kept result shown with its
   * network's whole solve not sent yet: version -1 until the solve sent for it takes it over, the same wait */
  solveWait: (Wait & { version: number }) | null = null;
  /** T-6191: each zone loading outside the load in hand: its wait, from when it was first listed */
  zoneWaits = new Map<CityId, Wait & { solve: boolean }>();

  /** T-343: every zone fetched (in every worker or bare) whose figures have not arrived, with its bar (game/loading.ts
   * `zoneLoads`) and time left (`zoneSteps`): the load in hand's for its zones, the running whole solve's for the zones
   * left after the card (T-421), else its own wait; and the running whole solve's time left (`solveLeft`). */
  zoneProgress() {
    const shown = cityDemandViews.peek(), now = performance.now();
    const next = new Map<CityId, number>();
    const steps = new Map<CityId, ZoneStep>();
    const load = loadProgress.peek();
    const s = this.h.cur, net = this.h.latest(), n = Math.max(1, this.h.computeN), pace = loadPace().solve;
    const sn = this.h.packs.solveNeed(net);
    // T-2524: a whole solve with the barrier still running, for the zones it holds up and the tag; T-3882: or a kept result
    // shown, its network's whole solve not sent yet (the packs still opening)
    const whole = !!s && !this.h.failed && !!s.barrier && !s.rough && s.published < ROUNDS;
    const kept = !whole && !this.h.failed && (!s || s.rough) && !!net && demandUpdating.peek() && this.h.cache.cacheShown();
    if (whole && this.solveWait?.version === -1) this.solveWait.version = s!.version;
    let left: { version: number; leftMs: number; at: number; bounded: boolean } | null = null;
    if (whole || kept) {
      const svc = whole ? s!.svc : net!, version = whole ? s!.version : -1;
      if (this.solveWait?.version !== version) this.solveWait = { version, since: whole ? s!.sentAt : now, best: 0 };
      const w = this.solveWait;
      const model = w.end === undefined ? w.since + solveMs(stopCount(svc), whole ? s!.cities.length : sn?.size ?? 0, n, ROUNDS) * pace : null;
      const units = whole ? unitsBound(s!, this.h.computeN, now) : null;
      const proven = units?.proven ? units.ms : null;
      const t = tickWait(w, { now, model, units: proven });
      if (t.leftMs !== null) left = { version, leftMs: t.leftMs, at: now, bounded: proven !== null };
    } else this.solveWait = null;
    // (an estimate that only counts down is not worth a render: the bars and the note count down between)
    const ends = (a: { leftMs: number | null; at: number }, b: { leftMs: number | null; at: number }) => (a.leftMs === null) === (b.leftMs === null) && Math.abs((a.at + (a.leftMs ?? 0)) - (b.at + (b.leftMs ?? 0))) < 1000;
    const was = solveLeft.peek();
    if (!left || !was || left.version !== was.version || !ends(left, was) || left.bounded !== was.bounded) solveLeft.value = left;
    const waits = new Map<CityId, Wait & { solve: boolean }>();
    const loaded = this.loadedBy(sn);
    for (const id of [...this.h.packs.fetching, ...this.h.packs.fetchingBare, ...this.h.packs.fetchingUndecided]) {
      if (isMarket(id) || shown.has(id) || next.has(id) || this.h.pub.unsettled?.has(id) || this.h.failed) continue;
      // (a zone of the load in hand has the card's bar)
      if (this.job?.cities.includes(id)) {
        next.set(id, this.job.best);
        steps.set(id, { step: load?.step ?? STAGE_TEXT.data, leftMs: load?.leftMs ?? null, at: now });
        continue;
      }
      const toSolve = !!sn?.has(id);
      const covered = !!s && !s.rough && s.cities.includes(id);
      // its packs, then (T-2552) the whole solve that covers it, set when it is first listed; the reach coming to take it in
      // adds that solve's work (a zone listed before the network's reach is known)
      const was = this.zoneWaits.get(id);
      const replace = !!was && toSolve && !was.solve;
      const model = was && !replace ? null : now + (this.dataLeft([id], loaded, now) + (toSolve ? solveMs(net ? stopCount(net) : 0, sn!.size, n, ROUNDS) : 0)) * pace;
      const w = was ?? { since: now, best: 0, solve: toSolve };
      w.solve ||= toSolve;
      waits.set(id, w);
      // (open in every solving worker, its covering solve's proven units bound it)
      const units = toSolve && covered && this.h.packs.opened.has(id) ? unitsBound(s!, this.h.computeN, now) : null;
      const t = tickWait(w, { now, model, units: units?.proven ? units.ms : null, replace });
      next.set(id, t.shown);
      // T-4359: once open where the solves need it, it waits on the calculation, never on its packs
      const calc = (toSolve && this.h.packs.opened.has(id)) || (this.h.packs.isOpen(id) && whole && covered);
      steps.set(id, { step: calc ? STAGE_TEXT.demand : STAGE_TEXT.data, leftMs: t.leftMs, at: now });
    }
    this.zoneWaits = waits;
    // T-421: a game load's zones still solving after its card went at the view's final read the whole solve's wait until
    // theirs lands
    const sw = this.solveWait;
    if (sw && left && this.h.pub.unsettled?.size) {
      for (const id of this.h.pub.unsettled) {
        if (next.has(id)) continue;
        next.set(id, sw.best);
        steps.set(id, { step: STAGE_TEXT.demand, leftMs: left.leftMs, at: now });
      }
    }
    const moving = waits.size > 0 || !!sw;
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
    const loaded = this.loadedBy(sn);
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
      // (T-347: a game load's solve is waited to the round its card goes at, any other's to its first estimate)
      const solve = needsSolve ? solveMs(stops ?? 0, sn?.size ?? job.cities.length, n, gameLoad ? HOLD_ROUND : READY_ROUND) : 0;
      const ms = this.dataLeft(job.items, loaded, now) + solve;
      job.netEst = { at: now, ms };
      replace = job.recorded === true && !(rec && sameSize(rec, stops));
      if (replace || (job.end === undefined && model === null)) { model = now + ms * loadPace().solve; job.recorded = false; }
    }
    const t = tickWait(job, { now, model, units: proven, replace });
    const step: Stage = !netIn ? "game" : !allLoaded ? "data" : "demand";
    this.barParts = { stops: stops ?? -1, lines: svc?.lines.length ?? -1, zones: sn?.size ?? -1, items: job.items.length, workers: this.h.computeN, netIn: netIn ? 1 : 0, elapsed: now - job.since, published: s && job.version === s.version ? s.published : -2, sent: s && job.version === s.version ? now - s.sentAt : -1, netEstMs: job.netEst?.ms ?? -1, unitsMs: units?.ms ?? -1, proven: proven ?? -1, shown: t.shown, left: t.leftMs ?? -1 }; // ?debug=1
    const cities = job.cities.filter((id) => !isMarket(id));
    noteLoad("demand " + step, { zones: cities, workers: this.h.computeN }); // T-3927, T-3933
    loadProgress.value = { cities, fraction: t.shown, step: STAGE_TEXT[step], startup: job.startup, leftMs: t.leftMs };
  }

  /** T-325: a city the solves must cover is loaded when open in every worker; another, when open bare (T-484: a pack
   * waiting to be tried again counts as done: a load does not wait for it) */
  private loadedBy(sn: Set<CityId> | null): (item: string) => boolean {
    return (item) => this.h.packs.broken.has(item) || this.h.levels.releveling.has(item as CityId) || (isMarket(item) || sn === null || sn.has(item as CityId) ? this.h.packs.opened.has(item) : this.h.packs.isOpen(item));
  }

  /** The time `items`' packs still need: downloads at the rate so far (T-793), openings from their sizes, less what the
   * solving workers have acked (the aux worker opens far faster; a market pack in counts less, as the market is composed
   * after a batch's last, T-1195) */
  private dataLeft(items: readonly string[], loaded: (item: string) => boolean, now: number): number {
    let got = 0, total = 0, dlStart = Infinity, openLeft = 0;
    const markets = items.filter(isMarket).length;
    for (const item of items) {
      let size = 0;
      for (const f of isMarket(item) ? [`${marketZone(item)}.market.json`] : [`${item}.json`, `${item}.bin`]) {
        const d = this.h.packs.downloads.get(f);
        if (d) { got += Math.min(d.got, d.total || d.got); total += d.total || d.got; dlStart = Math.min(dlStart, d.at); size += d.total || d.got; }
      }
      const mb = (this.h.packs.bytes.get(item) ?? (size || GUESS_BYTES)) / 1e6;
      const ms = isMarket(item) ? Math.max(OPEN_MARKET_MS, this.h.packs.marketOpenMs) / markets + mb * OPEN_MS_PER_MB.market : OPEN_CITY_MS + mb * OPEN_MS_PER_MB.city;
      if (!loaded(item)) openLeft += ms * (1 - Math.min(1, (isMarket(item) ? 0.3 : 0.9) * (this.h.packs.packAcks.get(item) ?? 0) / Math.max(1, this.h.placedHolders(item).length)));
    }
    const downloaded = items.every((i) => this.h.packs.bytes.has(i) || loaded(i));
    const dlLeft = downloaded ? 0 : got > 0 && total > got ? (now - dlStart) * (total - got) / got : 300;
    return dlLeft + openLeft;
  }
}
