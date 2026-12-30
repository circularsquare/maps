// The focus pool (T-2045, T-2605): the zone in view solved alone, or refined aside while a whole solve runs, with the
// figures it puts on screen (T-4650, split from demandClient.ts).

import { activeCity, viewedZone, type CityId } from "../game/cities";
import { type DayDemand, type DemandView, demandView, focusZones, roughZones } from "../game/demand";
import { FOCUS_WORKERS, FocusPool } from "./demandFocus";
import { addressLimited, smallDevice } from "./deviceMemory";
import { gameLoadArmed, markStep } from "../game/loading";
import { isMemoryFailure } from "../game/loadText";
import { zonesLoadForView } from "../game/zones";
import { LOD_COARSE } from "./demandLod";
import type { FromDemand } from "./demandProtocol";
import { addParts } from "./demandSums";
import { CACHE_VERSION } from "./demandCache";
import { ROUNDS } from "./demandLoadModel";
import { packService, periodsOfWorker } from "./demandPack";
import type { DemandClient, Result, Service, Solve } from "./demandClient";
import { newGot, replaceSolve } from "./solveGot";

/** an edit held behind a whole solve is refined aside this long after the last edit: each network restarts the focus pool,
 * so edits arriving together start it once */
const REFINE_QUIET_MS = 1000;

export class DemandAside {
  private refineTimer = 0;

  constructor(private h: DemandClient) {}

  /** ms until the edit held behind the running whole solve (a load's too) may be refined aside (0 or less: now); null with none held
   * there, or one taken to go at that solve's local result (`quickHold`) */
  private refineIn(): number | null {
    const s = this.h.cur, w = this.h.waiting;
    if (!s || !w || w.svc === s.svc || gameLoadArmed() || !this.h.solver.firm() || this.h.solver.quickHold(s)) return null;
    return this.h.pub.editAt + REFINE_QUIET_MS - performance.now();
  }

  /** the zone in view refined or solved where it needs it, once a held edit has been quiet `REFINE_QUIET_MS` */
  refineSoon() {
    clearTimeout(this.refineTimer);
    this.refineTimer = 0;
    const wait = this.refineIn() ?? 0;
    if (wait > 0) {
      this.refineTimer = window.setTimeout(() => this.refineSoon(), wait + 5);
      return;
    }
    this.refineAside();
    this.focusSoon();
  }

  /** One pool for the zone in view and the city view's zone, shared with refinement. */
  fpool: FocusPool | null = null;
  private focusInHand: Solve | null = null;
  /** its solve in hand, the only one of the focus pool's that holds what its workers sent (`replaceSolve`) */
  get fsolve(): Solve | null { return this.focusInHand; }
  set fsolve(s: Solve | null) { this.focusInHand = replaceSolve(this.focusInHand, s); }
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
  /** A reopened pack no longer holds the solve shown before eviction. */
  fopened = new Map<CityId, number>();
  /** T-2605: the zone the focus pool refines aside, or null */
  frefine: CityId | null = null;
  /** the line figures shown that came from a zone refined aside, which a later round or network of it may replace */
  private put = new WeakSet<object>();

  /**
   * T-2605: the zone in view went fine while a whole solve runs, which solves it coarse; the
   * main pool's refine of it waits for that solve's final (`firm`), a minute or more on a big game. So a focus
   * pool solves the zone alone at fine level meanwhile, and its figures and bubbles stand for the zone (its lines
   * keep the shown ones) until a solve of the main pool covers it fine. The same for an edit of the zone in view held
   * behind that solve, once edits are quiet (`refineIn`), also while a load's card is up.
   */
  refineAside() {
    const id = activeCity.peek(), s = this.h.cur, svc = this.h.latest();
    if (this.h.levels.lod !== "auto" || this.h.failed || gameLoadArmed() || this.refineTimer || (this.fpool?.alive && !this.frefine)) return;
    if (!s || !svc || !this.h.solver.firm()) return;
    // A quiet refresh can already cover the zone fine while the player still sees coarse figures.
    const relevel = !this.h.hold && this.h.levels.refining(id) && s.cities.includes(id)
      && (this.coarseIn(s, id) || (s.refresh && roughZones.peek().has(id) && this.h.levels.isLookedAt(id)));
    const edit = (this.refineIn() ?? Infinity) <= 0 && (this.h.levels.edited.get(id) ?? -Infinity) > Date.now() - (performance.now() - s.arrivedAt);
    if ((!relevel && !edit) || !this.h.packs.solveNeed(svc)?.has(id)) return;
    if (this.fpool?.alive && this.frefine === id && (this.fsolve?.svc ?? svc) === svc) return;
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

  private startFocus() {
    // (none on a small device: its workers would be a second copy of the zone in the tab's memory, T-2122)
    // (nor once the page has run out of memory: a pool that did would start again at the next edit)
    if (this.fpool || smallDevice() || addressLimited() || this.h.memCtrl.ranOut || this.h.failed) return;
    // (at most FOCUS_WORKERS solving workers: each worker is memory of its own, T-2045's follow-up)
    const n = Math.max(1, Math.min(this.h.computeN, Number(new URLSearchParams(location.search).get("focusWorkers")) || FOCUS_WORKERS));
    this.fpool = new FocusPool(n, Array.from({ length: n }, (_, i) => periodsOfWorker(i, n)), {
      message: (i, msg) => this.focusMessage(i, msg),
      opened: (id) => { this.fopened.set(id, performance.now()); this.focusSoon(); },
      failed: (why) => { if (isMemoryFailure(why)) this.h.memCtrl.ranOut = true; console.warn(`demand: the focus pool stopped (${why})`); this.h.memCtrl.lastTrouble = `focus pool stopped: ${why}`; this.endFocus(); }, // i18n-ignore
    }, this.h.viewMsg());
  }

  /** A main final, network change or failure invalidates the focus results. */
  endFocus() {
    clearTimeout(this.refineTimer);
    this.refineTimer = 0;
    if (!this.fpool && !this.fshown.size) return;
    this.stopFocusPool();
    this.fshown.clear();
    focusZones.value = new Map();
  }

  /** A kept result replaces only the zones it covers. */
  hideFocus() {
    const zones = new Map(focusZones.peek());
    for (const id of this.fshown.keys()) if (this.h.cache.cachedCities.has(id)) {
      this.fshown.delete(id);
      zones.delete(id);
    }
    if (zones.size !== focusZones.peek().size) focusZones.value = zones;
  }

  focusFinal(id: CityId, svc: Service | null): boolean {
    return !!focusZones.peek().get(id) && this.fshown.get(id)?.s.svc === svc;
  }

  /** Figures survive eviction, but only an open zone can answer questions. */
  shownFocus(id: CityId) {
    const f = this.fshown.get(id);
    return f && this.fpool?.open.includes(id) && this.fopened.get(id)! <= f.s.sentAt ? f : undefined;
  }

  /** Bubbles can use the worker's round even when the city figures come from the cache. */
  focusSource(id: CityId) {
    const s = this.focusAsked(id);
    return s && s.published >= 0 ? { s, round: s.published } : this.shownFocus(id);
  }

  private cached(id: CityId): boolean {
    return this.h.cache.cacheShown() && this.h.cache.cachedCities.has(id);
  }

  /** A question can wait for the focus solve only when it is next to be sent. */
  focusComing(): boolean {
    const id = activeCity.peek();
    return !!this.fpool?.alive && this.cached(id) && !this.focusAsked(id) && this.focusTarget(this.h.latest()) === id;
  }
  fsent: (() => void)[] = [];
  wakeFocusAsks() {
    for (const r of this.fsent.splice(0)) r();
  }

  /** T-2533: the focus solve asked about `zone` while a cached result of its network is shown */
  focusAsked(zone: CityId): Solve | null {
    const f = this.fsolve;
    return f && this.fpool?.alive && f.cities[0] === zone && this.cached(zone) && f.svc === this.h.log.find((s) => s.version === CACHE_VERSION)?.svc ? f : null;
  }

  /** The pool's workers go (their WASM memory with them); questions still waiting on them get no answer. */
  private stopFocusPool() {
    this.fpool?.end();
    this.fpool = this.fsolve = this.frefine = null;
    this.fpushed.clear();
    this.ffetching.clear();
    for (const [id, q] of this.h.queries.pendingQueries) if (q.focus) { this.h.queries.pendingQueries.delete(id); q.done([]); }
    this.wakeFocusAsks();
  }

  /**
   * A final still needs its worker for bubbles and clicks while the zone stays in view.
   */
  retireFocus() {
    if (!this.fpool?.alive || this.frefine || this.focusTarget(this.h.latest())) return;
    const f = this.fsolve;
    if (f && f.svc === this.h.latest() && (this.cached(f.cities[0]) ? f.published < 0 : this.h.pub.unsettledZone(f.cities[0]))) return;
    if ([...this.h.queries.pendingQueries.values()].some((q) => q.focus)) return;
    this.stopFocusPool();
  }
  retireTimer = 0;

  /** T-2459: the focus pool has `id` of `svc` in hand: being solved, or shown */
  focusSolves(svc: Service, id: CityId): boolean {
    return !!this.fpool?.alive && ((this.fsolve?.svc === svc && this.fsolve.cities[0] === id) || this.fshown.get(id)?.s.svc === svc);
  }

  /**
   * A zone needing figures takes priority over one whose worker is answering questions.
   * The view goes first, then the selected city. A kept zone only needs a worker until
   * the main solve has a round of it.
   */
  private focusTarget(svc: Service | null, early = false): CityId | null {
    if (this.frefine) return this.frefine;
    const view = viewedZone.peek() && zonesLoadForView.peek() ? activeCity.peek() : null;
    const need = early ? this.h.packs.reachedSet(this.h.packs.ahead!.svc) : this.h.packs.solveNeed(svc);
    const s = this.h.cur;
    let held: CityId | null = null;
    for (const id of [view, early ? null : this.h.packs.selectedZone()]) {
      if (!id || !need?.has(id)) continue;
      if (this.cached(id)) {
        const ahead = s?.ahead?.cities.includes(id) ? s.got.clusterRes?.get(s.ahead.key)?.published ?? -1 : -1;
        if (s && !s.rough && s.svc === svc && s.cities.includes(id) && Math.max(s.published, ahead) >= 0) continue;
        if (!held || !this.cached(held)) {
          const asked = this.focusAsked(id);
          if (!asked || asked.published < 0) return id;
        }
        held ??= id;
      } else if (this.focusFinal(id, svc)) {
        if (!this.shownFocus(id)) return id;
        held ??= id;
      } else if (!early && this.h.canEstimateZone("focus") && this.h.pub.unsettledZone(id)) return id;
    }
    return held;
  }

  focusSoon() {
    const a = this.h.packs.ahead, early = gameLoadArmed();
    // Until the new stations arrive, latest() still belongs to the preceding game.
    if (early && (!a || a.arrived)) return;
    const svc = early ? null : this.h.latest();
    const id = this.focusTarget(svc, early);
    if (!id) return this.retireFocus();
    if (!this.fpool && !this.refineTimer) this.startFocus();
    const p = this.fpool;
    if (!p?.alive || (p.holds(id) && this.fsolve?.cities[0] === id && this.fsolve.svc === svc)) return;
    if (this.focusFinal(id, svc) && this.shownFocus(id)) return;
    if (!p.holds(id)) {
      if (this.ffetching.has(id)) return;
      this.ffetching.add(id);
      const fl = { id, at: performance.now(), got: 0 };
      this.fdlog.push(fl);
      void this.h.packs.downloadPack(id).then(([header, bin]) => {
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
    const version = ++this.h.version;
    const now = performance.now();
    const s: Solve = { version, svc, ids, layout, got: newGot(ROUNDS), published: -1, arrivedAt: now, sentAt: now, periodMs: [], setupMs: [], memBytes: [], cities: [id], markets: [], coarse: this.h.levels.levelFor(id) === LOD_COARSE ? [id] : [], showEstimates: true, rough: true, barrier: true };
    this.fsolve = s;
    this.fversions.add(version);
    this.h.pub.noteSolve(s);
    this.flog.push({ version, zone: id, sentAt: now, openAt: this.fopened.get(id), roundAt: [] });
    p.solve({ kind: "solve", version, net, rounds: ROUNDS, barrier: true, first: id, only: [id], keep: true, ids });
    this.wakeFocusAsks();
    this.h.pub.lengthsAhead(); // T-2476: the city view's graph of the zone, of round 0
  }

  private focusMessage(i: number, msg: FromDemand) {
    if (this.h.solver.reply(i, msg)) return;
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
    const round = msg.summary[0], got = s.got;
    if (msg.part) {
      // T-1543's parts, added up as the main pool's are
      const key = `:${round}:${msg.period}`;
      const m = (got.partsIn ??= new Map());
      const list = m.get(key) ?? [];
      m.set(key, list);
      list[msg.part[0]] = msg;
      if (list.filter(Boolean).length < msg.part[1]) return;
      m.delete(key);
      if (!got.byRound[round]?.[msg.period]) this.focusMessage(i, addParts(list));
      return;
    }
    const results = got.byRound[round];
    if (!results || round <= s.published) return;
    results[msg.period] = msg;
    for (let r = s.published + 1; r <= ROUNDS; r++) {
      if (!got.byRound[r].every(Boolean)) break;
      got.results = got.byRound[r];
      s.published = r;
      // (T-2533: with a cached result shown its round 0 answers the zone's questions; the rounds after would only take
      // the cores from the main pool's solve)
      if (r < ROUNDS && !this.cached(s.cities[0])) this.fpool?.go(s.version, r + 1);
      this.publishFocus(s, r);
      if (r > 0) got.byRound[r - 1] = [];
    }
  }

  /** A round of the focus solve: the zone's figures and its lines' shown, alone while nothing else is,
   * else put in the shown result, as a cluster solved ahead is (T-402). */
  private publishFocus(s: Solve, round: number) {
    const id = s.cities[0], final = round >= ROUNDS, res = s.got.results as Result[];
    if (this.frefine === id) return this.publishRefine(s, round, res);
    const pool = this.fpool;
    const lines = s.onlyLines ? Array.from(s.onlyLines, (l) => s.layout[l]).filter(Boolean) : s.layout;
    this.h.pub.inOrder(s, async () => {
      if (!pool || this.fpool !== pool || s.svc !== this.h.latest()) return;
      const w = this.h.cur;
      // T-2533: with a cached result shown its rounds answer questions only (`focusAsked`)
      if (this.cached(id)) {
        const l = this.flog.find((x) => x.version === s.version);
        if (l) l.roundAt[round] = performance.now();
        this.h.pub.askTurn();
        return this.focusSoon();
      }
      // (the load's own solve further on than a round before the last, or landed)
      if ((!final && w && !w.rough && w.svc === s.svc && w.published > round) || (w && this.h.pub.cityVersion.get(id) === w.version)) return void this.retireFocus();
      const stale = () => this.fpool !== pool || s.svc !== this.h.latest() || this.cached(id);
      const ests = await this.h.pub.daysOf(s, lines, round, false, res, true);
      if (stale()) return;
      const shown = this.h.pub.days[0].view;
      const alone = !shown || (shown.version === s.version);
      const days = alone ? await this.h.pub.daysOf(s, s.layout, round, false, res) : this.withZone(this.h.pub.days, ests, [id], false, new Set(s.layout.map((l) => l.id)));
      if (stale()) return;
      // (before the figures go out: the bubbles' effect asks at once where they come from, T-2508)
      this.fshown.set(id, { s, ests, round });
      this.h.pub.days = days;
      focusZones.value = new Map(focusZones.peek()).set(id, final);
      if (!alone) this.h.pub.askTurn(); // T-2453
      const l = this.flog.find((x) => x.version === s.version);
      if (l) l.roundAt[round] = performance.now();
      this.h.levels.lodShown([id], s.coarse);
      this.h.bars.progress();
      this.h.checkHold();
      this.retireFocus();
      this.focusSoon();
    });
  }

  /** T-2605: a round of the zone refined aside: its own figures and bubbles over the shown ones. Its lines and
   * stations, which carry only its riders here, keep the main pool's, unless it solves an edit held behind the
   * solve in hand (the shown lines are then of the network before). */
  private publishRefine(s: Solve, round: number, res: Result[]) {
    const id = s.cities[0], final = round >= ROUNDS;
    this.h.pub.inOrder(s, async () => {
      // (a later edit has the same zone refined aside again, by another solve)
      if (this.fsolve !== s || !this.gameShown()) return;
      // A quiet solve sent earlier can finish the zone fine before the first side round arrives.
      const w = this.h.cur;
      if (w && w.svc === s.svc && (w.version > s.version || !this.coarseIn(w, id))
        && (this.h.pub.cityVersion.get(id) === w.version || w.published >= ROUNDS)) return void this.endFocus();
      // (T-2793: only lines the main pool's shown figures have none for: on any other, its stops changed or not, its
      // riders from this zone alone would read far below the shown ones)
      const dv = demandView.peek();
      const lines = (s.onlyLines ? Array.from(s.onlyLines, (l) => s.layout[l]).filter(Boolean) : s.layout).filter((l) => !dv || this.takesAside(dv, l.id));
      const days = await this.h.pub.daysOf(s, lines, round, false, res, true);
      if (this.fsolve !== s) return;
      const ests = lines.length ? days : days.map((d) => (d.view ? { ...d, view: { ...d.view, lines: new Map(), stations: new Map(), purposes: new Map() } } : d));
      this.fshown.set(id, { s, ests, round });
      this.h.pub.days = this.withZone(this.h.pub.days, ests, [id], false, new Set(s.layout.map((l) => l.id)), true);
      for (const d of ests) for (const l of d.view?.lines.values() ?? []) this.put.add(l);
      focusZones.value = new Map(focusZones.peek()).set(id, final);
      this.h.pub.askTurn();
      const l = this.flog.find((x) => x.version === s.version);
      if (l) l.roundAt[round] = performance.now();
      this.h.levels.lodShown([id], []);
    });
  }

  /** `view` has no figures of line `id`, or only a zone's refined aside */
  private takesAside(view: DemandView, id: string): boolean {
    const l = view.lines.get(id);
    return !l || this.put.has(l);
  }

  /** Figures of this game are on screen, the load's or its cached result's, to put the zone refined aside into */
  private gameShown(): boolean {
    const v = this.h.pub.days[0]?.view;
    return !!v && (v.version > this.h.versionBeforeGame || this.h.cache.cacheShown());
  }

  /** The zone refined aside before anything of the game was shown goes in once the load's first figures are. */
  refineShown() {
    const s = this.fsolve;
    if (s && this.frefine === s.cities[0] && s.published >= 0 && !this.fshown.has(this.frefine)) this.publishRefine(s, s.published, s.got.results as Result[]);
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
   * theirs (a long line's a few percent of its own): a line goes in only where `days` has none (`takesAside`), whatever its stops
   * were solved on (`lineLoadsFor` carries them). Stations likewise when `aside` (a zone refined aside, T-2605); the
   * load's focus zones keep their stations' figures. */
  private withZone(days: DayDemand[], ests: DayDemand[], zones: CityId[], market: boolean, ids: Set<string>, aside = false): DayDemand[] {
    return days.map((d, k) => {
      if (!d.view) return d;
      const est = ests[k];
      const lines = new Map(d.view.lines), stations = new Map(d.view.stations);
      for (const id of lines.keys()) if (!ids.has(id)) lines.delete(id);
      const takes = new Set([...est.view!.lines.keys()].filter((id) => this.takesAside(d.view!, id)));
      for (const id of takes) lines.set(id, est.view!.lines.get(id)!);
      for (const [id, v] of est.view!.stations) if (!aside || !stations.has(id)) stations.set(id, v);
      let purposes = d.view.purposes;
      if (est.view!.purposes) {
        purposes = new Map(purposes);
        for (const [key, p] of est.view!.purposes) {
          const old = purposes.get(key);
          const pl = new Map(old?.lines), ps = new Map(old?.stations);
          for (const [id, l] of p.lines) if (takes.has(id) || !pl.has(id)) pl.set(id, l);
          for (const [id, v] of p.stations) if (!aside || !ps.has(id)) ps.set(id, v);
          purposes.set(key, { lines: pl, stations: ps });
        }
      }
      const view = { ...d.view, lines, stations, purposes };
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
