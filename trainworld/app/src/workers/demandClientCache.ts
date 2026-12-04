// Main-thread demand cache read, write, stand-in and ahead-of-network loading (T-2374).

import { activeCity, cityById, type CityId } from "../game/cities";
import { DEMAND_DAYS } from "../game/days";
import { marketOff } from "../game/ui";
import { demandUpdating, heldRows, INTERCITY_PLACES, seedRows, type CorridorBook, type Corridors, type DayDemand } from "../game/demand";
import { gameLoadArmed } from "../game/loading";
import { perfOff } from "../perfFlags";
import { loadFootprints } from "./cityReach";
import { LOD_COARSE } from "./demandLod";
import type { DemandLod } from "./demandLodState";
import type { DemandAside } from "./demandAside";
import type { DemandProgress, LoadJob } from "./demandProgress";
import { concat, type DemandQueries } from "./demandQueries";
import { mobileDevice } from "./deviceMemory";
import { packService } from "./demandPack";
import { isMarket, marketItem, marketZone, ROUNDS } from "./demandLoadModel";
import type { ToDemand } from "./demandProtocol";
import type { NetworkSnapshot } from "./protocol";
import { readDemandAhead, readDemandCache, readDemandNet, writeDemandAhead, writeDemandCache } from "./saveFile";
import { BETA_BUILD } from "../game/trackBuild";
import { saveSlotsState } from "./clockClient";
import { netDigest, netDiff, type NetDigest } from "./netDigest";
import {
  BUILD,
  CACHE_FORMAT,
  CACHE_VERSION,
  DEMAND_KEY,
  cacheAvailable,
  canonical,
  coarseOf,
  fromStored,
  holdsAhead,
  keptModes,
  noStandIn,
  sha256,
  standsIn,
  standsInNeed,
  storedSize,
  toStored,
  type CacheKey,
  type Ids,
  type StoredDemand,
} from "./demandCache";
import { CACHED_ROWS, keyOf, serviceFromSnapshot, type Near, type Service, type Solve } from "./demandClientCores";

export interface CacheLog {
  at: number;
  ahead?: boolean;
  hash?: string;
  readMs?: number;
  miss?: string;
  missWhy?: Record<string, unknown>;
  standIn?: string;
  shownAt?: number;
  skip?: string;
  wrote?: { at: number; ms: number; bytes: number; ok: boolean; ahead?: boolean; standIn?: boolean };
}

/** T-5453: a provisional result is kept this long after the last edit's network, and at most this often */
const STAND_IN_AFTER_MS = 20_000;
const STAND_IN_GAP_MS = 60_000;

export interface CacheHost {
  readonly poolN: number;
  readonly job: LoadJob | null;
  readonly cur: Solve | null;
  readonly failed: boolean;
  readonly log: Solve[];
  readonly workers: Worker[];
  readonly computeN: number;
  readonly levels: DemandLod;
  readonly asides: DemandAside;
  readonly queries: DemandQueries;
  readonly bars: DemandProgress;
  readonly unknownReach: Set<CityId>;
  readonly focusCity: CityId;
  days: DayDemand[];
  nextVersion(): number;
  latest(): Service | null;
  nearOf(svc: Service): Near;
  solveNeed(svc: Service | null): Set<CityId> | null;
  reachedSet(svc: Service | null): Set<CityId> | null;
  viewedSet(): Set<CityId>;
  oldGameZones(reached: Set<CityId>): CityId[];
  wantsMarket(svc: Service | null): CityId[];
  addBareViews(): void;
  checkHold(): void;
  noteCachedLocal(): void;
  /** T-5453: worker 0's packs wait for the first state too (`OpenHold`), and go now */
  holdAhead(): void;
  releaseAhead(): void;
}

export class DemandClientCache {
  /** T-2794: not on a small device, which has no memory for the copies a write makes or a worker to write them;
   * T-2867: nor with intercity trips off, the choice of a player short of memory */
  readonly cacheOn: boolean;
  /** off: no cache is written (a check turns it off to leave a network uncached) */
  cacheWrites = true;
  /** SHA-256 of each pack opened in every worker (and "market"), as it downloads */
  private packHash = new Map<string, { p: Promise<string>; set: (h: string) => void }>();
  /** the zones of the cached result shown, and its network's hash */
  cachedCities = new Set<CityId>();
  private cachedHash: string | null = null;
  /** its bubbles, if it kept them */
  cachedModes: StoredDemand["modes"] | null = null;
  /** T-4202: it is another demand code's result standing in, so the fresh final is written over it */
  private cachedStandIn = false;
  /** the zones it was solved coarse */
  private cachedCoarse: CityId[] = [];
  cachedLocal = false;
  private cacheSeq = 0;
  private finalsInFlight = 0;
  /** T-5453: the provisional result's timer after an edit, the hash it was last written under and when */
  private standInTimer = 0;
  private standInHash: string | null = null;
  private standInAt = -Infinity;
  /** what the last read and write did (window.twDemand.client.cacheLog with ?debug=1) */
  cacheLog: CacheLog | null = null;
  /** every read's `cacheLog`, oldest first */
  cacheLogs: CacheLog[] = [];
  /** T-789: the demand cache's writer (`writeStored`) and its writes waiting for an answer */
  private cacheWriter: Worker | null = null;
  private cacheWriteWaits = new Map<number, (ok: boolean) => void>();
  private cacheWriteId = 0;
  /** the loading save's network key, and the network its load sent (for the cache written for it) */
  loadKey: { key: string; svcKey?: string; snapshot?: NetworkSnapshot } | null = null;
  /** the network of the cached result found for the loading save, and whether it is shown */
  early: { svc: Service; key: string; shown?: boolean } | null = null;
  /** the save key of the cached result shown, if it held one */
  private cachedAhead: string | null = null;
  /** the network's arrival after a cached result found ahead of it: when, and whether it was the same */
  aheadLog: { at: number; same: boolean; shown: boolean } | null = null;

  constructor(private readonly h: CacheHost, test: boolean) {
    this.cacheOn = cacheAvailable() && !test && !mobileDevice() && !marketOff();
    // T-5453: not at `pagehide`, which ends the tab before a write this size commits
    if (this.cacheOn) document.addEventListener("visibilitychange", () => { if (document.visibilityState === "hidden") void this.writeStandIn(); });
  }

  /** The hash of a pack's bytes, waited for until it has downloaded. */
  packHashOf(id: string) {
    let h = this.packHash.get(id);
    if (!h) {
      let set!: (s: string) => void;
      const p = new Promise<string>((r) => (set = r));
      this.packHash.set(id, (h = { p, set }));
    }
    return h;
  }

  hashPack(id: string, parts: Uint8Array[]) {
    if (!this.cacheOn) return;
    const h = this.packHashOf(id);
    Promise.all(parts.map((b) => sha256(b as Uint8Array<ArrayBuffer>))).then((hs) => h.set(hs.join("")), () => h.set("unhashed"));
  }

  /** The cache key of a solve covering `cities` (and those zones' market packs), once their packs
   * have downloaded. T-1223: a zone solved coarse (`coarse`) keys its pack's hash with ":coarse". */
  private async keyFor(cities: CityId[], markets: CityId[], coarse: CityId[]): Promise<CacheKey> {
    const ids = [...markets.map(marketItem), ...cities];
    const hashes = await Promise.all(ids.map((id) => this.packHashOf(id).p));
    const c = new Set<string>(coarse);
    return { ...this.keyBase(), packs: Object.fromEntries(ids.map((id, i) => [id, c.has(id) ? `${hashes[i]}:coarse` : hashes[i]])) };
  }
  private keyBase(): Omit<CacheKey, "packs"> {
    return { format: CACHE_FORMAT, demand: DEMAND_KEY, workers: this.h.poolN, flags: new URLSearchParams(location.search).get("perfOff") ?? "" };
  }

  /** T-2574: a game load's cached result is expected (`log` found it, its packs still to check): the card's bar
   * counts to its showing (`jobProgress`), the card going with it (`cacheDone`). Not with the old card. `on` false:
   * that read (any, for null) is no longer expected to show. */
  expectCache(log: object | null, on: boolean) {
    const job = this.h.job;
    if (!job || job.wait === null) return;
    if (on) { if (!perfOff("cacheCard")) job.viaCache = log!; }
    else if (job.viaCache && (!log || job.viaCache === log)) {
      // (the full load's shares again, from where the bar stands)
      job.viaCache = job.cacheNet = job.cacheReadyAt = undefined;
      job.modelled = false;
    }
  }

  /** A whole game's network arrived: show its cached result if there is one for exactly this network and nothing of
   * its solve is shown yet; as a stand-in, solved again, unless it is the final of these packs and this build. */
  async tryCache(svc: Service, ahead?: StoredDemand) {
    const log: CacheLog = (this.cacheLog = { at: performance.now(), ...(ahead ? { ahead: true } : {}) });
    this.cacheLogs.push(log);
    // T-1539: found ahead of the network, it stands while that save still loads and no network came
    const late = () => (ahead ? this.early?.svc !== svc || !gameLoadArmed() : this.h.latest() !== svc || (this.h.cur?.svc === svc && this.h.cur.published >= 0 && !this.h.cur.rough));
    try {
      const canon = canonical(svc);
      const hash = (log.hash = await sha256(canon.text));
      const stored = ahead ?? await readDemandCache<StoredDemand>(hash, saveSlotsState.peek().active);
      log.readMs = performance.now() - log.at;
      if (!stored) {
        log.miss = "none";
        if (!ahead) void this.whyMissed(log, svc);
        return;
      }
      // the zones this solve will cover
      await loadFootprints(this.h.nearOf(svc).near);
      const need = this.h.solveNeed(svc);
      // T-2588: ahead of the network, a zone opened before the reach was known that this network neither
      // reaches nor views is not counted: closeStrays closes it before the load's solve
      if (ahead && need) {
        const reached = this.h.reachedSet(svc), viewed = this.h.viewedSet();
        if (reached) {
          for (const id of this.h.unknownReach) if (!reached.has(id) && !viewed.has(id)) need.delete(id);
          for (const id of this.h.oldGameZones(reached)) need.delete(id);
        }
      }
      const kept = Object.keys(stored.packs ?? {}).filter((k) => !isMarket(k));
      // T-4202, T-4586, T-5453: after an update, a data run or other zones reached, the kept result of this network
      // stands in while this build solves it, for the zones of it this solve covers
      const stand = !perfOff("standIn");
      if (!need || (!stand && (need.size !== kept.length || kept.some((id) => !need.has(id))))) return void (log.miss = "zones");
      const cities = kept.filter((id) => need.has(id));
      const markets = this.h.wantsMarket(svc);
      // (T-2574: what can be checked before the packs are in)
      const had = Object.keys(stored.packs ?? {}).filter(isMarket).map(marketZone);
      if (!stand && (had.length !== markets.length || markets.some((id) => !had.includes(id)))) return void (log.miss = "markets");
      const base = { ...this.keyBase(), packs: stored.packs ?? {} };
      const pre = stand ? noStandIn(stored, base) : standsIn(stored, base);
      if (pre) return void (log.miss = pre);
      if (!late()) this.expectCache(log, true);
      // (T-1223: the levels the solve will have; before the fine set is made, the save's list's)
      const saved = !this.h.levels.lodZones && this.h.levels.lod === "auto" ? this.h.levels.savedFine : null;
      const coarse = cities.filter((id) => (saved ? !saved.includes(id) : this.h.levels.levelFor(id) === LOD_COARSE));
      const key = await this.keyFor(cities, markets, coarse);
      const differs = standsInNeed(stored, key, cities.length, need.size);
      const why = differs && (stand ? noStandIn(stored, key) : differs);
      if (why) return void (log.miss = why);
      if (differs) log.standIn = differs;
      // (T-1533: a rough solve's estimate gives way to it)
      if (late() || this.h.failed) return void (log.miss = "late");
      this.applyCache(svc, stored.standIn ? { ...canon, lineStops: svc.lines.map((l) => l.stops.length) } : canon, { ...stored, modes: keptModes(stored, key) }, hash, cities, !!differs);
      if (ahead && this.early) this.early.shown = true;
      log.shownAt = performance.now();
    } catch (err) {
      log.miss = "error: " + String(err);
    } finally {
      if (log.miss) this.expectCache(log, false);
    }
  }

  /** T-4585: a load found no kept result for its network: what the network of the slot's kept result was, and what
   * differs (the diagnostics' dm-cache) */
  private async whyMissed(log: CacheLog, svc: Service) {
    try {
      const kept = await readDemandNet<NetDigest>(saveSlotsState.peek().active);
      if (!kept) return void (log.missWhy = { kept: null });
      log.missWhy = { kept: new Date(kept.at).toISOString(), diff: netDiff(kept.net, netDigest(svc)) ?? "none in the digests" }; // i18n-ignore: diagnostics, not shown to players
    } catch { /* diagnostics only */ }
  }

  /** Show a cached result as a final one under CACHE_VERSION; the solve of the same network carries
   * on, its estimates are not shown, and its final round replaces it whole (T-4202: a stand-in's too). */
  private applyCache(svc: Service, ids: Ids, stored: StoredDemand, hash: string, cities: CityId[], standIn = false) {
    const days = fromStored(stored, ids, INTERCITY_PLACES.length);
    if (days.length !== DEMAND_DAYS.length) throw new Error("days");
    // T-5453: a stand-in's zones this solve no longer covers are not shown as solved
    const own = new Set(cities);
    for (const d of days) for (const id of d.cities.keys()) if (!own.has(id)) d.cities.delete(id);
    const now = performance.now();
    // (a market this session never downloads has no pack hash to key a later write by)
    const wanted = this.h.wantsMarket(svc);
    // a solve entry for it, so its layout and zones are known as a shown solve's are (T-324, T-325);
    // first in the log, so the newest solve stays last
    this.h.log.unshift({ version: CACHE_VERSION, svc, layout: packService(svc).layout, results: [], byRound: [], published: stored.round, arrivedAt: now, sentAt: now, periodMs: [], setupMs: [], memBytes: [], cities, markets: Object.keys(stored.packs ?? {}).filter(isMarket).map(marketZone).filter((id) => wanted.includes(id)), showEstimates: false });
    this.cachedCities = new Set(cities);
    this.cachedHash = hash;
    this.cachedModes = stored.modes ?? null;
    seedRows(stored.rows ?? []);
    this.cachedAhead = stored.ahead?.save ?? null;
    this.cachedStandIn = standIn;
    this.cachedLocal = !!stored.local;
    if (stored.local) this.h.noteCachedLocal();
    if (this.h.cur?.svc === svc) this.h.cur.showEstimates = false;
    // T-2045: every zone has its final figures; T-2533: the focus pool stays for the zone in view's questions
    this.h.asides.hideFocus();
    // T-1533: a rough solve under way gives way, so the packs it holds back open at once (a rough
    // solve of no zone, without the barrier, ends the worker's at its next look)
    if (this.h.cur?.rough) {
      const version = this.h.nextVersion();
      for (const w of this.h.workers) w.postMessage({ kind: "solve", version, ...(({ net, ids }) => ({ net, ids }))(packService(this.h.cur.svc)), rounds: ROUNDS, only: [] } satisfies ToDemand);
    }
    demandUpdating.value = true;
    this.h.days = days;
    // T-5453: the levels its figures were solved at, which a stand-in's may not be this solve's
    this.cachedCoarse = coarseOf(stored.packs ?? {}).filter((id) => own.has(id));
    this.h.levels.lodShown(cities, this.cachedCoarse);
    this.h.addBareViews();
    // T-2560: the card and the held clock go now, once the network is in (`cacheDone`)
    this.h.bars.progress();
    this.h.checkHold();
  }

  cacheShown(): boolean {
    return this.h.days[0]?.view?.version === CACHE_VERSION;
  }

  /** A final result landed: keep it beside the save (not from a test page or a tab without the slot). */
  async writeCache(s: Solve) {
    if (this.h.latest() === s.svc) clearTimeout(this.standInTimer);
    this.finalsInFlight++;
    try { await this.writeFinal(s); } finally { this.finalsInFlight--; }
  }

  private async writeFinal(s: Solve) {
    const slots = saveSlotsState.peek();
    const skip = (why: string) => void ((this.cacheLog ??= { at: performance.now() }).skip = why);
    if (!this.cacheOn || !this.cacheWrites || !slots.writable || !slots.active) return skip("off");
    const days = this.h.days;
    if (days.some((d) => d.view?.version !== s.version)) return skip("days");
    // (the last asked writes: one asked before it can finish its reads after it, T-4266)
    const seq = ++this.cacheSeq;
    // (T-4260: held local whether or not this solve ended local: another city's whole solve leaves the figures of one an
    // edit left local as they are)
    const local = !!s.localHeld?.slice(0, this.h.computeN).some(Boolean);
    const t0 = performance.now();
    const canon = canonical(s.svc), sent = s.sent ?? s;
    const stored = toStored(days, sent.cities, canon);
    const [hash, key] = await Promise.all([sha256(canon.text), this.keyFor(sent.cities, sent.markets, s.coarse ?? [])]);
    // the bubbles, when they were asked for this result (the day shown, every purpose, the viewed zone)
    const m = this.h.queries.modesP, city = this.h.focusCity;
    const cm = m && m.version === s.version ? await m.p : null;
    // T-1539: the network the loaded save worked out, so the next load of it shows this at once
    const lk = this.loadKey;
    const ahead = lk?.snapshot && lk.svcKey === keyOf(s.svc) ? { save: lk.key, snapshot: lk.snapshot, build: BUILD } : null;
    if (seq !== this.cacheSeq) return skip("newer");
    // the result shown at load is the same one, unless it can now add its bubbles or its network, or it stood in (T-4202)
    if (hash === this.cachedHash && !this.cachedStandIn && this.cachedLocal === local && (this.cachedModes || !cm) && (!ahead || this.cachedAhead === ahead.save)) return skip("same");
    const modes = cm && { city, data: concat([cm.homeRail, cm.homeWalk, cm.homeDrive, cm.workRail, cm.workWalk, cm.workDrive, cm.homeNone, cm.workNone]), ...(m!.day ? { day: m!.day } : {}) };
    const ms = performance.now() - t0;
    const bytes = storedSize(stored) + (modes?.data.byteLength ?? 0);
    // T-2136: with the zone in view's and the built zones' corridor rows, which no worker has at the next load until it holds the market
    const bookKey = days[0].intercity?.corridors.book.key;
    const rows = bookKey ? heldRows(bookKey, cityById(activeCity.peek())?.place ?? -1, CACHED_ROWS) : [];
    const net = netDigest(s.svc); // (T-4585)
    // (before the write's wait, so a provisional result asked meanwhile sees this network's final kept, T-5453)
    this.cachedHash = hash;
    this.standInHash = null;
    this.cachedLocal = local;
    this.cachedAhead = ahead?.save ?? null;
    this.cachedStandIn = false;
    const ok = await this.writeStored(slots.active, hash, { ...key, at: Date.now(), round: s.published, days: stored, ...(modes ? { modes } : {}), ...(ahead ? { ahead } : {}), ...(rows.length ? { rows } : {}), ...(local ? { local: true as const } : {}), net } satisfies StoredDemand);
    (this.cacheLog ??= { at: t0 }).wrote = { at: performance.now(), ms, bytes, ok, ...(ahead ? { ahead: true } : {}) };
  }

  /** T-5453: an edit's network came: the figures on screen are kept under it soon after, unless its final lands first. */
  noteEdit() {
    if (!this.cacheOn) return;
    clearTimeout(this.standInTimer);
    this.standInTimer = window.setTimeout(() => void this.writeStandIn(), STAND_IN_AFTER_MS);
  }

  /**
   * T-5453: the figures on screen kept under the network now, marked provisional, when it is not the network of the
   * final kept: a load after the player leaves before an edit's final lands shows them (as a stand-in, so it solves
   * again) instead of the whole load. Asked after edits settle and when the tab is hidden; at most once a minute, one
   * network once. Lines and stations the network no longer has, and lines whose stops changed in number, are left out.
   */
  async writeStandIn() {
    const slots = saveSlotsState.peek(), days = this.h.days, svc = this.h.latest();
    if (!this.cacheOn || !this.cacheWrites || !slots.writable || !slots.active || !svc || this.h.job || this.h.failed) return;
    // (a final being kept is the newer, and what is shown is its network's already)
    if (this.finalsInFlight) return;
    // (only figures a final solve left: a cold load's estimates are not kept)
    const v = days[0]?.view?.version;
    if (v === undefined || !days.every((d) => d.view?.final)) return;
    const s = this.h.log.find((x) => x.version === v);
    if (!s || s.svc === svc) return;
    const wait = this.standInAt + STAND_IN_GAP_MS - performance.now();
    if (wait > 0) return void (clearTimeout(this.standInTimer), this.standInTimer = window.setTimeout(() => void this.writeStandIn(), wait));
    // (not bumped: a final's write supersedes this one, never this one a final's)
    const seq = this.cacheSeq;
    const canon = canonical(svc);
    const hash = await sha256(canon.text);
    if (hash === this.cachedHash || hash === this.standInHash) return;
    this.standInAt = performance.now();
    const t0 = performance.now();
    const sent = s.sent ?? s;
    const stored = toStored(days, sent.cities, { ...canon, lineStops: svc.lines.map((l) => l.stops.length) });
    const key = await this.keyFor(sent.cities, sent.markets, s.version === CACHE_VERSION ? this.cachedCoarse : s.coarse ?? []);
    // (a final asked meanwhile is newer)
    if (seq !== this.cacheSeq || this.finalsInFlight) return;
    const bookKey = days[0].intercity?.corridors.book.key;
    const rows = bookKey ? heldRows(bookKey, cityById(activeCity.peek())?.place ?? -1, CACHED_ROWS) : [];
    // (it replaces the slot's final, so going back to that network keeps the figures again)
    this.standInHash = hash;
    this.cachedHash = null;
    const ok = await this.writeStored(slots.active, hash, { ...key, at: Date.now(), round: s.published, days: stored, ...(rows.length ? { rows } : {}), net: netDigest(svc), standIn: true } satisfies StoredDemand);
    (this.cacheLog ??= { at: t0 }).wrote = { at: performance.now(), ms: performance.now() - t0, bytes: storedSize(stored), ok, standIn: true };
  }

  /**
   * T-789: the cache written by a worker of its own (`cacheWrite.worker.ts`), the corridors copied a
   * day per task and transferred, since cloning them into IndexedDB took the main thread longer
   * than a frame. Where no worker starts, written on the main thread.
   */
  private async writeStored(slot: string, hash: string, v: StoredDemand): Promise<boolean> {
    if (!this.cacheWriter) {
      try {
        const w = new Worker(new URL("./cacheWrite.worker.ts", import.meta.url), { type: "module" });
        w.onmessage = (e: MessageEvent<{ id: number; ok: boolean }>) => { this.cacheWriteWaits.get(e.data.id)?.(e.data.ok); this.cacheWriteWaits.delete(e.data.id); };
        w.onerror = () => { for (const done of this.cacheWriteWaits.values()) done(false); this.cacheWriteWaits.clear(); };
        this.cacheWriter = w;
      } catch {
        return writeDemandCache(slot, hash, v);
      }
    }
    const transfer: ArrayBuffer[] = [];
    const days: StoredDemand["days"] = [];
    // T-1008: the days share the market's book, copied once (the clone keeps it shared)
    const books = new Map<CorridorBook, CorridorBook>();
    const own = <T extends Uint16Array | Uint32Array | Float64Array | Float32Array>(a: T): T => { const b = a.slice() as T; transfer.push(b.buffer as ArrayBuffer); return b; };
    for (const d of v.days) {
      const c = d.intercity?.corridors;
      if (c) {
        let t = books.get(c.book);
        if (!t) books.set(c.book, (t = { key: c.book.key, n: c.book.n, totals: own(c.book.totals), own: own(c.book.own), apart: own(c.book.apart) }));
        const copy: Corridors = { book: t, longerScale: c.longerScale, commuteScale: c.commuteScale, railAt: own(c.railAt), longerRail: own(c.longerRail), commuteRail: own(c.commuteRail), railFrom: own(c.railFrom), railTo: own(c.railTo), railAir: own(c.railAir) };
        days.push({ ...d, intercity: { ...d.intercity!, corridors: copy } });
      } else days.push(d);
    }
    if (v.modes) transfer.push(v.modes.data.buffer as ArrayBuffer);
    const rows = v.rows?.map(({ place, rows: r }) => ({ place, rows: { key: r.key, n: r.n, at: own(r.at), from: own(r.from), to: own(r.to), longer: own(r.longer), commute: own(r.commute), air: own(r.air), car: own(r.car) } }));
    const id = ++this.cacheWriteId;
    return new Promise((resolve) => {
      this.cacheWriteWaits.set(id, resolve);
      this.cacheWriter!.postMessage({ id, slot, hash, value: { ...v, days, ...(rows ? { rows } : {}) }, beta: BETA_BUILD }, transfer);
    });
  }

  /**
   * A save is loading whose network inputs have key `key` (demandCache.ts `saveNetKey`). A cached
   * result written for the network a load of the same inputs worked out holds that network, so it
   * shows now, through the same checks as at the network's arrival (`tryCache`), while the clock
   * worker works the network out again. The network that arrives is compared with it.
   */
  netAhead(key: string) {
    this.loadKey = { key };
    this.early = null;
    if (!this.cacheOn || perfOff("cacheAhead") || this.h.failed) return;
    void (async () => {
      const stored = await readDemandAhead<StoredDemand>(key);
      if (!stored) this.cacheLogs.push({ at: performance.now(), ahead: true, miss: "none", hash: key });
      if (!stored?.ahead || stored.ahead.save !== key || this.loadKey?.key !== key || !gameLoadArmed()) return;
      const svc = serviceFromSnapshot(stored.ahead.snapshot);
      const early: { svc: Service; key: string; shown?: boolean } = { svc, key: keyOf(svc) };
      this.early = early;
      if (holdsAhead(stored, key)) this.h.holdAhead();
      try { await this.tryCache(svc, stored); } finally { if (!early.shown) this.h.releaseAhead(); }
    })();
  }

  /**
   * T-5453: the game in hand was written with save key `key`, its network `snap` (the last the clock worker sent). Kept
   * for the next final's write (`loadKey`), and pointed at the slot's kept final now if that is this network's, so a
   * load after an edit finds it ahead of its network too, not only a load with no edit since the last.
   */
  async netSaved(key: string, snap: NetworkSnapshot) {
    if (!this.cacheOn || this.h.job) return;
    const svc = serviceFromSnapshot(snap), svcKey = keyOf(svc);
    this.loadKey = { key, svcKey, snapshot: snap };
    const slots = saveSlotsState.peek(), kept = this.cachedHash;
    // (a final being written puts the slot's pointer itself)
    if (!this.cacheWrites || !slots.writable || !slots.active || !kept || this.cachedStandIn || this.cachedAhead === key || this.finalsInFlight) return;
    if (await sha256(canonical(svc).text) !== kept || this.cachedHash !== kept || this.loadKey?.key !== key || this.finalsInFlight) return;
    if (await writeDemandAhead(slots.active, kept, { save: key, snapshot: snap, build: BUILD })) this.cachedAhead = key;
  }

  /** The network arrived and is not the one the cached result shown ahead of it was for. */
  dropEarly(svc: Service) {
    this.h.releaseAhead();
    const i = this.h.log.findIndex((s) => s.version === CACHE_VERSION && s.svc === svc);
    if (i >= 0) this.h.log.splice(i, 1);
    this.expectCache(null, false);
    if (!this.cacheShown()) return;
    queueMicrotask(() => this.h.asides.wakeFocusAsks());
    this.cachedCities = new Set();
    this.cachedHash = this.cachedAhead = null;
    this.cachedModes = null;
    this.cachedStandIn = false;
    this.cachedCoarse = [];
    this.cachedLocal = false;
    this.h.days = DEMAND_DAYS.map(() => ({ view: null, cities: new Map(), intercity: null }));
  }
}
