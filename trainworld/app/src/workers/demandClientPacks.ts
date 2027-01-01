// Pack downloading, opening, closing, reach calculation and failure retry (T-2374).

import { untracked } from "@preact/signals";
import { activeCity, CITIES, cityById, getWorldFrame, viewedZone, type CityId } from "../game/cities";
import { focusFirst } from "../game/cityBubbles";
import { invariants, invariantsOn } from "../game/invariants";
import { marketOff, selection, tool } from "../game/ui";
import { cityDemandViews, demandAskTurn, demandView, marketComing, missingCities } from "../game/demand";
import { refusedWhy } from "../game/loadText";
import { demandIdle, gameLoadArmed, markAlive, markStep, startup, zoneFailures } from "../game/loading";
import { marketZonesNear } from "./demandClusters";
import { citiesReached, footprintOf, loadFootprints, REACH_M, servedShare, zonesNearStations, type Footprint } from "./cityReach";
import { COARSE_SHARE, GB_PER_MTRIPS, LOD_COARSE } from "./demandLod";
import { nearbyZones, zoneAt, zonesLoadForView } from "../game/zones";
import { packToLngLat } from "../game/coords";
import { addOpened } from "../game/openedZones";
import { memoryNeed, memoryRefusal } from "../game/memoryCheck";
import { inactiveCities, isActive, isInactive } from "../game/inactiveCities";
import { trackZones } from "../game/trackZones";
import { viewCentre } from "../game/listScope";
import { zoneAttractions } from "./demandAttractions";
import type { BareFigures, CityPack, OpenRejected, ToDemand } from "./demandProtocol";
import { MARKET_UNIT, type SavedCosts } from "./demandPlan";
import { dataUrl } from "../game/dataBase";
import { detoursAt, fetchMarketDrives } from "../game/marketRule";
import { bordersJson } from "../game/borderTable";
import { MARKET, sha256 } from "./demandCache";
import { patientFetch } from "./patientFetch";
import { FetchLine, NEVER_WAITS } from "./fetchLine";
import { OpenHold } from "./openHold";
import { periodsOfWorker } from "./demandPack";
import { isMarket, lastLoad, marketItem, marketZone, type Layout } from "./demandLoadModel";
import { type BinGz, binGzOf, gunzip, isGzip, unpackBin } from "./packZip";
import { fetchBytes } from "./rangeFetch";
import type { DemandClient } from "./demandClient";
import {
  BROKEN_RETRY_MS,
  CLOSE_MS,
  KEEP_SPARE,
  MARKET_CORRIDORS,
  MARKET_ROWS,
  MEM_RETRY_MS,
  MEM_WORKER,
  RETRY_MS,
  type Download,
  type LoadLog,
  type Near,
  type Service,
  type Solve,
} from "./demandClientCores";
import { sameBytes } from "../same";

/** `FetchLine` ranks: 0 the zone in view, 1 the selected one, then these */
const RANK_NEARBY = 2, RANK_CITY = 3, RANK_MARKET = 4;
/** What failed together is not tried again all in one moment; never longer than `ms` */
const spread = (ms: number) => ms * (0.75 + Math.random() / 4);


const retryDelay = (tries: number) => BROKEN_RETRY_MS[Math.min(tries, BROKEN_RETRY_MS.length) - 1];

/** a pack that could not be had: an invariant break where they are logged, the live site's plain warning elsewhere
 * (offline or a timeout is common there, and not a broken pack) */
function missed(item: string, why: string) {
  if (invariantsOn()) invariants.event({ rule: "pack.unreachable", id: `pack ${item}`, cause: why });
  else console.warn("demand:", why);
}

export class DemandClientPacks {
  /** T-351: zones opened in every worker ahead of a station (`prefetchViewed`, `stationsAhead`) */
  private prefetched = new Set<CityId>();
  /** `arrived`: the loaded game's network is in */
  ahead: { svc: Service; layout: Layout; markets: Set<CityId>; arrived?: boolean } | null = null;
  /** T-7916: when the last loaded save's stations came (performance.now()), which its opening is counted from */
  stationsAt = -Infinity;
  /** T-899: a saved game's pick has not yet moved the camera to the save's own view, so the zone in view is
   * only the page's default (New York): nothing loads for the view until the save's stations or network arrive
   * (or after 10 s, if neither does). */
  viewHeld: boolean;
  private reach = new WeakMap<Service, Set<CityId>>();
  private nearZones = new WeakMap<Service, Near>();
  private fetchingFootprints = new Set<CityId>();
  /** the last reach worked out, by its stations' positions (`nearOf`'s key); none kept while a
   * footprint has failed, since it may load later and change the reach */
  private reachLast: { key: string; reached: Set<CityId> } | null = null;
  private nearLast: Near | null = null;
  /** T-396, T-377, T-801: a zone's market pack is opened once the zone is reached, a station is
   * within its riders' reach (`marketZonesNear`), or it is selected (a zone, or a bubble selection in
   * it); never for viewing alone, since each is tens of MB in every solving worker. It closes as a
   * city pack does (`sweep`). */
  marketWanted: CityId[] = [];
  /** T-301: when each open item was last needed, and the sweep's next timed run */
  private lastNeeded = new Map<string, number>();
  private closeTimer = 0;
  /** T-4501: when each zone's bubbles were last drawn, as `sweep` saw */
  private lastDrawn = new Map<string, number>();
  /** T-5382 Stage 1: when each zone in the dedicated aux worker was last on or near screen */
  private lastAux = new Map<string, number>();
  /** what `sweep` last kept, and the zones it saw drawn */
  private keptAtSweep = new Set<string>();
  private drawnAtSweep = new Set<string>();
  private auxAtSweep = new Set<string>();
  /**
   * T-2579: zones opened in every worker before the reach was known (`fetchCity`: the zone in view as
   * the page started, the last game's place while a save loads). In a game load's hold, once its network's
   * reach is known, one it neither reaches nor views closes before the solve covers it: the load's
   * figures, and the cache written from them, hold no zone that another load of the same network
   * would not open.
   */
  unknownReach = new Set<CityId>();
  oldGameSwept = false;
  /** T-2756: when each pack download in flight started (before its headers came), for the status tag's slow-connection line */
  private downloadsOpen = new Map<object, number>();
  private packsInFlight = new Map<string, Promise<[Uint8Array, Uint8Array]>>();
  /** every download of a city pack, a market pack, a slice of market-zones.bin or the market's rows */
  private readonly line = new FetchLine();
  private keeping = false;
  private kept = new Map<CityId, [Uint8Array, Uint8Array, BinGz | null]>();
  /** T-173: worker 0 opens a small synthetic everyday layer before it is ready, and the other
   * solving workers get no city pack until then. With five workers opening New York's everyday
   * layer at once from the browser's baseline WebAssembly code, the optimised code came seconds
   * late (7-8 s in every worker instead of 1.5-2 s); compiled code is shared by a page's workers,
   * so after one worker's warm-up they all open on optimised code. Null once released. */
  held: (() => void)[] | null = [];
  worker0Ready = false;
  /** T-4583: the other solving workers' packs (and the markets) also wait for the clock worker's first whole state, so
   * the map shows up sooner: they opened beside it took about twice as long (NYC, notes/T-4230.md). A timer ends the wait. */
  stateHold = true;
  /** T-5453: worker 0's packs too, while a kept result found ahead of the network shows (`OpenHold`) */
  readonly aheadHold = new OpenHold();
  /** arms `aheadHold` while the first state is still awaited (never after: nothing would release it) */
  holdAhead() { if (this.stateHold) this.aheadHold.arm(); }
  private bareMiss = new Map<CityId, { tries: number; until: number }>();
  private auxMiss = new Map<CityId, { tries: number; timer?: ReturnType<typeof setTimeout> }>();
  /** T-889: a market pack downloaded while others still download waits for them, so the solving
   * workers compose the market once for them all (1.5-3.5 s a time on a big game's markets). Each with its newest
   * asking, the one that sends it: a re-deal asks again while the first is under way. */
  private marketsDownloading = new Map<CityId, LoadLog>();
  private marketsHeld = new Map<CityId, { bytes: Uint8Array; detours: Uint8Array }>();
  private heldRows: Uint8Array | null = null;
  /** T-776: the world market's rows, downloaded once, beside the first market pack (a fraction of
   * its size, so in before it; preloading them with a zone's city pack cost a new game 0.2 s). */
  private rows: Promise<Uint8Array> | null = null;
  private rowsSent = false;
  /** T-279: the routed drives (market-drives.bin), in with the rows and sent beside them; null
   * where the file is missing, every drive then the rule's. T-2485: dropped once the workers have
   * them (12 MB), downloaded again for a replacement worker; `drivesSha` keys the cache. */
  private drives: Uint8Array | null = null;
  private drivesSha: Promise<string> | null = null;
  /** T-4199: the corridor file (about 420 KB), in with the rows, kept for a replacement worker */
  corridorFile: Uint8Array | null = null;
  /** Items (a city id or "market:<id>") whose download failed, with the timer that tries again (0: never). Demand
   * carries on without them: they are left out of what is needed, waited for and solved. */
  broken = new Map<string, number>();
  /** How many times in a row each item could not be had, kept while it is tried again: until it arrives or nothing wants it */
  private misses = new Map<string, number>();
  /** T-492: items a worker could not open, with how many times: the zone stays flagged until the
   * item opens. The first failure is tried again once (the pack may have been rewritten while it
   * downloaded); a second one is final, since a pack that downloads whole and does not open twice is
   * broken, not caught mid-write. */
  openFails = new Map<string, number>();
  /** Cities whose own pack failed, until it is in and a final takes it, or nothing wants it (`noteMissing`) */
  private failedCities = new Set<CityId>();
  /** failed zones the player has looked at: each is asked for until it arrives (`again`) */
  private looked = new Set<CityId>();
  /** T-3628: each flagged zone's raw reason, for a feedback report */
  failWhy = new Map<CityId, string>();
  /** T-4051: the last market batch's time from its download to open in every worker, after the load (none before) */
  marketOpenMs = 0;

  /** T-3373 B stage 8: accumulated market open ms and WASM delta on one worker during a load */
  mktOpenMs = 0;
  mktMem = 0;
  downloads = new Map<string, Download>();
  /** workers that have opened each item, and the items every worker has opened */
  acks = new Map<string, number>();
  /** T-1174: the items each worker has acknowledged (`acks` counts each worker once, since a
   * replacement reopens what its worker held) */
  ackedBy: Set<string>[] = [];
  /** T-1195: workers that have opened each item inside a batch still opening (`packOpened`) */
  packAcks = new Map<string, number>();
  /** city packs and the market ("market") being fetched or fetched */
  fetching = new Set<string>();
  opened = new Set<string>();
  /** Full copies in the dedicated helper, unused when `auxShared`. */
  auxFetching = new Set<CityId>();
  auxOpen = new Set<CityId>();
  /** Nearby requests behind the save's downloads. A pack already in hand travels with its request. */
  private auxHeld = new Map<CityId, CityPack | null>();
  private focusWatch?: () => void;
  /** T-325: cities fetched to open bare (the aux worker only), and those open so, with their figures */
  fetchingBare = new Set<CityId>();
  /** T-351: cities fetched before the reach was known, decided (bare or every worker) once downloaded */
  fetchingUndecided = new Set<CityId>();
  bareOpen = new Map<CityId, BareFigures>();
  /** T-301: the figures of zones open bare and closed since, still shown (no station reaches them) */
  bareKept = new Map<CityId, BareFigures>();
  /** bytes of each item, the weight of its opening in the percentage */
  bytes = new Map<string, number>();
  onOpen: { item: string; f: (ok: boolean) => void; pin: boolean }[] = [];
  onAuxOpen: { item: CityId; bareOk?: boolean; pin?: boolean; f: (ok: boolean) => void }[] = [];
  onBareOpen: { item: CityId; f: (ok: boolean) => void }[] = [];
  /** T-7552: zones whose bubbles asked for a bare copy (`bubbleCopy`) and whose full answer is still out: the copy stays
   * open although a solve shown covers the zone */
  private bubbleCopies = new Set<CityId>();

  constructor(private readonly h: DemandClient, savedGame: boolean) {
    this.viewHeld = savedGame;
  }

  /** estimated WASM bytes for `unit` before its open is measured */
  estUnitMem(unit: string): number {
    if (unit === MARKET_UNIT) return 0.29 * 2 ** 30;
    const trips = cityById(unit as CityId)?.localTrips ?? 1;
    const scale = this.h.levels.openLevel(unit as CityId) === LOD_COARSE ? COARSE_SHARE : 1;
    return GB_PER_MTRIPS * (trips / 1e6) * scale * 2 ** 30;
  }
  /** a zone's cost for `holding` before its passes are measured: its local trips that `svc`'s stations can serve
   * (`servedShare`; all of them while its footprint or the network is not in) */
  guessTrips(id: CityId, svc: Service | null): number {
    const trips = cityById(id)?.localTrips ?? 1, f = svc && footprintOf(id);
    return f ? trips * servedShare(f, this.nearOf(svc).ll) : trips;
  }

  resetMarketRows() {
    this.rows = null;
    this.rowsSent = false;
  }

  clearReachCache(svc: Service) {
    this.reach.delete(svc);
    this.nearZones.delete(svc);
  }

  /**
   * T-351: in a game with no station (a bare start), a building tool picked opens the viewed zone,
   * open bare, in every worker too, so the first station's solve need not wait for it (about 2.4 s
   * for New York in five workers). No solve covers it for that (`solveNeed`); it joins the solves
   * once a station reaches it, as any zone. Not while a game load's card is up.
   */
  prefetchViewed() {
    const t = tool.peek();
    if (t !== "track" && t !== "station" && t !== "blueprint") return;
    const svc = this.h.latest(), id = activeCity.peek();
    if (this.h.hold || !svc || svc.stations.length || !viewedZone.peek() || this.h.failed) return;
    if (!this.fetchingBare.has(id) || this.fetching.has(id) || this.fetchingUndecided.has(id)) return;
    this.prefetched.add(id);
    this.fetchCity(id, "full");
  }

  /**
   * T-889: a save being loaded has these built stations (x, y in world metres). Working its network out
   * takes the clock worker several seconds on a big game (Japan's about 8), so the zones the stations
   * reach and the markets `wantsMarket` will want for them start downloading and opening now, as
   * `ensure` opens them once the network arrives. They count as prefetched, so no solve covers one
   * the network turns out not to reach; a market it does not want is closed (`settleAhead`). T-7916: `lines`, each line's
   * stops as places in that list, size the time left meanwhile and nothing else: the service made here has none.
   */
  stationsAhead(xy: Float64Array, lines: number[][], fine: string[] | null = null, built: string[][] | null = null, costs: SavedCosts | null = null) {
    this.endKeeping();
    // T-1223: a game loading: its fine set is made afresh, from the save's list if it has one
    this.h.levels.lodReset(fine, built);
    this.mktOpenMs = 0;
    this.mktMem = 0;
    this.h.holding?.seed(costs);
    queueMicrotask(() => this.releaseView()); // after the camera's move to the save's view, which follows this call
    if (this.h.failed || xy.length < 2) { this.ahead = null; return; }
    const stations: Service["stations"] = [];
    for (let k = 0; k + 1 < xy.length; k += 2) stations.push({ id: "", x: xy[k], y: xy[k + 1] });
    const svc: Service = { fare: { base: 0, perKm: 0 }, stations, lines: [] };
    this.ahead = { svc, layout: { stations, lines }, markets: new Set() };
    this.stationsAt = performance.now();
    void loadFootprints(this.nearOf(svc).near).then(() => {
      const a = this.ahead;
      if (a?.svc !== svc || this.h.failed) return;
      const reached = this.reachedSet(svc);
      if (!reached?.size) return;
      // T-4744: the start menu judged the zones the stations are in; these are the zones the workers will hold
      const refused = memoryRefusal([...reached]);
      if (refused) return this.h.fail(refusedWhy(refused.text), false, "memory check refused, too many zones"); // i18n-ignore
      if (this.h.levels.lod === "auto" && !this.h.levels.lodZones) this.h.levels.initFine([...this.withoutBroken(new Set(reached))]);
      // T-3373: a big save's pool is cut before its packs open, by their estimate
      const need = memoryNeed([...reached]);
      this.h.memCtrl.capAhead(need.wasmGB * 2 ** 30 + MEM_WORKER, need.auxGB * 2 ** 30);
      // T-1533: the zone in view first (T-2453: then the selected zone)
      const firsts = this.firstZones();
      const rank = (id: CityId) => { const k = firsts.indexOf(id); return k < 0 ? firsts.length : k; };
      const zones = [...this.withoutBroken(new Set(reached))].sort((x, y) => rank(x) - rank(y));
      const mktZones = marketOff() ? [] : [...new Set([...reached, ...this.nearOf(svc).markets])];
      // T-3373 B stage 8: plan the save's units (with copies of dominant cities / market) before packs open
      if (this.h.holding && this.h.computeN > 1 && zones.length) {
        this.keeping = true;
        const specs: { id: string; trips?: number; mem?: number }[] = zones.map((id) => ({ id, trips: this.guessTrips(id, svc), mem: this.estUnitMem(id) }));
        if (mktZones.length) specs.push({ id: MARKET_UNIT, mem: this.estUnitMem(MARKET_UNIT) });
        const { room, totalRoom } = this.h.memCtrl.planRoom(this.h.computeN);
        const changes = this.h.holding.planAll(specs, this.h.computeN, room, totalRoom, (w) => periodsOfWorker(w, this.h.computeN));
        this.h.memCtrl.applyRedeal(changes, new Set());
      }
      const fetchZone = (id: CityId) => {
        if (this.fetching.has(id) || this.fetchingUndecided.has(id)) return;
        this.prefetched.add(id);
        this.fetchCity(id, "full");
      };
      for (const id of zones) fetchZone(id);
      for (const id of mktZones) {
        const item = marketItem(id);
        if (this.fetching.has(item) || this.broken.has(item)) continue;
        a.markets.add(id);
        this.fetchMarket(id);
      }
      this.h.asides.focusSoon(); // (T-2533: the focus pool's pack too)
      this.h.bars.progress();
    });
  }

  /** T-889: the loaded game's network has arrived with its reach (`reached`): markets opened ahead
   * that it does not want close, before a solve of it would count them. */
  private settleAhead(reached: Set<CityId>) {
    const a = this.ahead;
    if (!a?.arrived) return;
    this.ahead = null;
    const want = reached.size ? this.marketZones(this.h.latest()) : new Set<CityId>();
    const extra = [...a.markets].filter((id) => !want.has(id));
    if (!extra.length) return;
    console.warn("demand: markets opened ahead that the network does not want", extra);
    const open = extra.filter((id) => this.opened.has(marketItem(id)));
    if (open.length) this.closeFull([], open);
  }

  netOnItsWay(): boolean {
    return gameLoadArmed() || !!(this.ahead && !this.ahead.arrived);
  }

  inGameLoad(): boolean {
    return !!this.h.hold || this.netOnItsWay();
  }

  /** Extra opens for proximity or crossing track must never hold the clock. Bubble copies have their own queue. */
  private nearbyOpen(): boolean {
    return startup.peek() === "ready" && !this.inGameLoad();
  }

  // --- Loading only what is needed (T-149) -------------------------------------------------------

  /** T-318: the viewed zone alone; empty over dead space, where nothing loads for the view, and
   * (T-871) zoomed out past `ZONE_LOAD_ZOOM`. T-4533: there, a zone the player picked (`pickedZone`) is
   * the one to open, else nothing is needed, the client sits idle and its market (the trips to other places) is
   * never opened nor calculated. */
  viewedSet(): Set<CityId> {
    return this.withoutBroken(new Set(this.lookingAt()));
  }
  /** the zone the player is looking at, by view or by pick, whether or not it can be had */
  private lookingAt(): CityId[] {
    if (this.viewHeld) return [];
    if (viewedZone.peek() && zonesLoadForView.peek()) return [activeCity.peek()];
    const picked = this.pickedZone();
    return picked ? [picked] : [];
  }

  /** The zone the selection is about: a city, the commuters of the zone in view, or a trip with an end in another
   * zone (the market holds its trips, T-979). */
  private pickedZone(): CityId | null {
    const sel = selection.peek();
    if (sel?.kind === "city") return sel.city as CityId;
    const leaves = sel?.kind === "trip" && !!sel.to && (!!sel.far || [sel.from, sel.to].some(([x, y]) => zoneAt(...packToLngLat(x, y)) !== activeCity.peek()));
    return sel?.kind === "commuters" || leaves ? activeCity.peek() : null;
  }

  releaseView() {
    if (!this.viewHeld) return;
    this.viewHeld = false;
    this.ensure();
    this.h.asides.focusSoon();
    demandAskTurn.value++; // (bubbles asked for meanwhile were refused)
  }

  /** T-2453: the zone the city view shows (a city selection), when it is not the zone in view */
  selectedZone(): CityId | null {
    const sel = selection.peek();
    return sel?.kind === "city" && sel.city !== activeCity.peek() ? (sel.city as CityId) : null;
  }
  /** T-1533, T-2453: the zones that go first through every queue, in order: the zone in view, then
   * the zone the city view shows */
  firstZones(): CityId[] {
    const sel = this.selectedZone();
    return sel ? [activeCity.peek(), sel] : [activeCity.peek()];
  }

  /** The cities a solve of `svc` needs open: the viewed one, and every one a built station reaches.
   * Null while that is not known yet (the footprints are still loading). */
  needed(svc: Service | null): Set<CityId> | null {
    const out = this.viewedSet();
    if (!svc) return this.withoutBroken(out);
    const reached = this.reachedSet(svc);
    if (!reached) return null;
    for (const id of reached) out.add(id);
    return this.withoutBroken(out);
  }

  /** The cities `svc`'s stations reach; null while that is not known (no network yet, or the
   * footprints of zones whose boxes the stations come near still loading; T-404). A zone whose
   * footprint failed counts as reached. */
  reachedSet(svc: Service | null): Set<CityId> | null {
    if (!svc) return null;
    if (svc.stations.length === 0 && !svc.alone?.length) return new Set();
    let reached = this.reach.get(svc);
    if (reached) return reached;
    const { ll, near, key } = this.nearOf(svc);
    // (a timetable edit is a new service with the same stations)
    if (this.reachLast?.key === key) {
      this.reach.set(svc, this.reachLast.reached);
      return this.reachLast.reached;
    }
    const missing = near.filter((id) => footprintOf(id) === undefined);
    if (missing.length) {
      const fresh = missing.filter((id) => !this.fetchingFootprints.has(id));
      for (const id of fresh) this.fetchingFootprints.add(id);
      if (fresh.length) void loadFootprints(fresh).then(() => {
        for (const id of fresh) this.fetchingFootprints.delete(id);
        this.ensure();
        this.h.asides.focusSoon();
        demandAskTurn.value++; // (bubbles drawn with their train share unknown for want of the reach, `noShare`)
      });
      return null;
    }
    reached = new Set();
    const fps: Footprint[] = [];
    for (const id of near) {
      const f = footprintOf(id);
      if (f) fps.push(f);
      else reached.add(id);
    }
    for (const id of citiesReached(fps, ll)) reached.add(id);
    this.reach.set(svc, reached);
    this.reachLast = fps.length === near.length ? { key, reached } : null;
    return reached;
  }

  nearOf(svc: Service): Near {
    let o = this.nearZones.get(svc);
    if (!o) {
      const at = [...svc.stations.map((s): [number, number] => [s.x, s.y]), ...(svc.alone ?? [])];
      const key = [...at, inactiveCities()].join(";");
      if (this.nearLast?.key === key) o = this.nearLast;
      else {
        const f = getWorldFrame(), ll = new Float64Array(2 * at.length);
        const markets = new Set<CityId>();
        at.forEach(([x, y], k) => {
          const [lon, lat] = f.toLonLat(x, y);
          ll[2 * k] = lon; ll[2 * k + 1] = lat;
          for (const id of marketZonesNear(lon, lat)) markets.add(id);
        });
        o = this.nearLast = { key, ll, near: zonesNearStations(ll, REACH_M).filter(isActive), markets: [...markets].filter(isActive) };
      }
      this.nearZones.set(svc, o);
    }
    return o;
  }

  /** T-325: the cities a solve of `svc` must cover: every one its stations reach, and every one
   * opened in all workers (the viewed city at startup, before the reach was known). Null while
   * the reach is not known. */
  solveNeed(svc: Service | null): Set<CityId> | null {
    const reached = this.reachedSet(svc);
    if (!reached) return null;
    const out = new Set(reached);
    // (T-351: not a zone opened ahead of a station that does not reach it yet)
    for (const id of this.fetching) if (!isMarket(id) && !this.prefetched.has(id as CityId)) out.add(id as CityId);
    return this.withoutBroken(out);
  }

  /** Open in every worker, or bare in the aux worker (T-325). */
  isOpen(item: string): boolean {
    return this.opened.has(item) || this.bareOpen.has(item as CityId);
  }

  // A pin can be outside the packs kept for bubbles, especially at a wide zoom.
  private pinCity?: CityId;
  get travelCity() { return this.pinCity; }
  set travelCity(id: CityId | undefined) {
    const old = this.pinCity;
    this.pinCity = id;
    if (old && old !== id) {
      // Free the travel query now. Keep the waiter for bareOpened to release a late helper copy.
      for (const w of this.onOpen) if (w.pin && w.item === old) w.f(false);
      this.onAuxOpen = this.onAuxOpen.filter(w => {
        if (!w.pin || w.item !== old) return true;
        w.f(false);
        return false;
      });
      if (this.auxFetching.has(old) && !this.auxWanted().has(old)) this.closeAux([old]);
      this.releasePin(old);
      this.sweep();
    }
  }

  private pinOnly(id: CityId) {
    return !this.bubbleCopies.has(id) && this.keepSet()?.has(id) === false;
  }

  private releasePin(id: CityId) {
    if (this.bareOpen.has(id) && this.pinOnly(id)) this.closeBare([id]);
  }

  openTravelPin(id: CityId) {
    if (this.h.failed || this.broken.has(id) || isInactive(id)) return Promise.resolve(false);
    // A nearby download may already have finished and be waiting for its turn to draw bubbles.
    const held = this.auxHeld.get(id);
    if (held && !this.fetching.has(id) && !this.fetchingBare.has(id)) {
      this.auxHeld.delete(id);
      this.postBare(held);
    } else this.want(id, false);
    return !this.h.auxShared && this.fetching.has(id) ? this.whenAuxOpen(id, true, true) : this.whenOpen(id, true);
  }

  private endRelevel(id: CityId) {
    if (!this.h.levels.releveling.delete(id)) return false;
    // Failure or a paused refresh can leave the version unchanged.
    this.h.queries.staleDone();
    return true;
  }

  /** T-325: `city` is answered by the aux worker's bare copy: open bare, and the figures it shows are no solve's that
   * covers it (`solvedShown`; a city reached since stays bare until one is). */
  isBare(city: CityId): boolean {
    return this.bareOpen.has(city) && !this.solvedShown(city);
  }
  /** T-4501: zone `id` shows the figures of a solve that covers it: the focus pool's (T-2045), its cluster's final
   * (T-392) or the solve shown's */
  solvedShown(id: CityId): boolean {
    if (this.h.asides.fshown.has(id)) return true;
    if (this.h.pub.cityVersion.has(id)) return true;
    const v = demandView.peek()?.version;
    const s = this.h.log.find((s) => s.version === v);
    if (this.h.pub.lookVersion(id) !== undefined) return true;
    if (s?.showEstimates && !s.rough && s.published < 0) return !!s.ahead?.cities.includes(id) && (s.got.clusterRes?.get(s.ahead.key)?.published ?? -1) >= 0;
    return !!s?.cities.includes(id);
  }

  allOpen(need: Set<CityId>): boolean {
    return this.h.memCtrl.allReady() && this.marketWanted.every((id) => this.opened.has(marketItem(id))) && [...need].every((id) => this.opened.has(id));
  }

  marketZones(svc: Service | null): Set<CityId> {
    // T-2802: a small device opens no market: the world's rows and a zone's pack took its one solving worker from 33 to 184 MB on a first line
    if (marketOff()) return new Set();
    // T-979: a trip with an end in another zone is read from the market too
    const picked = this.pickedZone();
    return new Set<CityId>([...(this.knownReach() ?? []), ...(svc ? this.nearOf(svc).markets : []), ...(picked && isActive(picked) ? [picked] : [])]);
  }
  wantsMarket(svc: Service | null): CityId[] {
    const out = this.marketZones(svc);
    this.marketWanted = CITIES.map((c) => c.id).filter((id) => out.has(id) && !this.broken.has(marketItem(id)));
    return this.marketWanted;
  }

  /** Fetch whatever the newest service and the view need, the viewed city first; then solve if all is open. */
  ensure() {
    if (this.h.failed) return;
    for (const id of this.lookingAt()) if (zoneFailures.peek().has(id)) this.looked.add(id);
    const known = this.needed(this.h.latest());
    const need = known ?? this.viewedSet();
    // T-318; T-889: not while a loaded game's network is on its way (the camera moving to its view
    // may pass over dead space, which hid the card for a moment)
    demandIdle.value = known?.size === 0 && !gameLoadArmed();
    // T-325: a city no station reaches opens bare; while the reach is not known (startup), the
    // viewed city's pack is fetched and decided once downloaded (T-351)
    const reached = this.knownReach();
    // T-1223: a game's first fine set before any of its packs is sent (not a loading save's before its
    // network arrives: the reach known now is the last game's)
    if (this.h.levels.lod === "auto" && !this.h.levels.lodZones && reached && (!this.ahead || this.ahead.arrived)) this.h.levels.initFine([...this.withoutBroken(new Set(reached))]);
    // (the loaded network's reach can pass what its stations ahead gave: those zones are the load's
    // too, coarse unless the first fine set has them or an edit made in the hold reached them)
    else if (this.h.levels.lod === "auto" && this.h.levels.lodZones && reached && this.h.hold && (!this.ahead || this.ahead.arrived)) this.h.levels.reachedInLoad(reached);
    // T-1533: the zone in view's pack first, ahead of the markets and the other zones
    // (T-2453: then the selected zone's)
    for (const id of this.firstZones()) if (need.has(id)) this.want(id, reached === null ? null : reached.has(id));
    // over dead space with no station in reach there is nothing to open, the market included
    if (need.size) for (const id of this.wantsMarket(this.h.latest())) if (!this.fetching.has(marketItem(id))) this.fetchMarket(id);
    if (known) this.settleAhead(known);
    // T-729: the save's list of zones reached
    if (reached?.size) addOpened(reached);
    for (const id of need) this.want(id, reached === null ? null : reached.has(id));
    if (this.nearbyOpen()) for (const id of nearbyZones.peek()) this.want(id, !!reached?.has(id));
    this.line.pump();
    this.ensureAux();
    this.settleWaiters(); // (T-7552: a zone whose bubbles wait for their copy may be the one in view now)
    this.openCrossed(reached);
    this.h.solver.flush();
    this.h.bars.progress();
    this.sweep();
    this.noteMarkets();
    this.noteMissing();
  }

  /** `missingCities` follows the packs, the reach and the figures shown. `solved`: a final of these cities is about to show. */
  noteMissing(solved: readonly CityId[] = []) {
    if (!this.failedCities.size && !missingCities.peek().size) return;
    // (with a game on its way, the network in hand is the last one's)
    const reached = this.netOnItsWay() ? new Set<CityId>() : untracked(() => this.knownReach());
    if (!reached) return;
    for (const id of this.failedCities) if (!this.misses.has(id) && !this.openFails.has(id) && (solved.includes(id) || !reached.has(id))) this.failedCities.delete(id);
    const out = [...this.failedCities].filter((id) => reached.has(id) && !this.solvedShown(id) && !this.h.cache.cachedRiders(id));
    const was = missingCities.peek();
    if (out.length !== was.size || out.some((id) => !was.has(id))) missingCities.value = new Set(out);
  }

  /** T-4502: a wanted market pack is on its way into a solve (`marketComing`); none is solved while idle */
  private noteMarkets() {
    const on = !this.h.idle() && this.marketWanted.some((id) => this.fetching.has(marketItem(id)));
    if (on !== marketComing.peek()) marketComing.value = on;
  }

  // --- Closing what is no longer needed (T-301) ---------------------------------------------------

  /** What must stay open: the zones viewed, beside the view or reached (the load in hand holds only these), and the
   * markets `marketZones` wants. Null while the reach is not known. */
  private keepSet(): Set<string> | null {
    const reached = this.knownReach();
    if (!reached) return null;
    const keep = new Set<string>([...this.viewedSet(), ...nearbyZones.peek(), ...reached]);
    if (this.travelCity) keep.add(this.travelCity);
    for (const id of this.marketZones(this.h.latest())) keep.add(marketItem(id));
    return keep;
  }

  /** A pan can leave many helper copies behind during a load. Only the solving packs need to wait. */
  sweep() {
    clearTimeout(this.closeTimer);
    this.closeTimer = 0;
    if (this.h.failed || startup.peek() === "failed") return;
    if (!this.netOnItsWay()) {
      const redundant = [...this.bareOpen.keys()].filter((id) => this.opened.has(id) && this.solvedShown(id) && !this.bubbleCopies.has(id));
      if (redundant.length) this.closeBare(redundant);
    }
    const now = performance.now();
    const loading = this.inGameLoad();
    const wait = !this.h.memCtrl.allReady() || this.held || startup.peek() !== "ready" || loading;
    const keep = wait ? null : this.keepSet();
    const full: CityId[] = [], bare: CityId[] = [], markets: CityId[] = [];
    // A paused game with a still view may have no other reason to sweep again.
    let next = wait ? now + MEM_RETRY_MS : Infinity;
    const expired = (ids: CityId[], times: Map<string, number>) => {
      const last = (id: CityId) => times.get(id) ?? 0;
      return ids.sort((a, b) => last(b) - last(a)).filter((id, i) => {
        if (i >= KEEP_SPARE || now - last(id) >= CLOSE_MS) return true;
        next = Math.min(next, last(id) + CLOSE_MS);
        return false;
      });
    };
    if (keep) {
      this.stillWanted(this.lastNeeded, this.keptAtSweep, keep, now);
      this.keptAtSweep = keep;
      const inFlight = (id: CityId) => this.fetchingUndecided.has(id) || (this.fetching.has(id) && !this.opened.has(id)) || (this.fetchingBare.has(id) && !this.bareOpen.has(id));
      const spare = CITIES.map((c) => c.id)
        .filter((id) => !keep.has(id) && (this.opened.has(id) || this.bareOpen.has(id)) && !inFlight(id));
      for (const id of expired(spare, this.lastNeeded)) (this.opened.has(id) ? full : bare).push(id);
      for (const item of this.opened) {
        if (!isMarket(item) || keep.has(item)) continue;
        const until = (this.lastNeeded.get(item) ?? 0) + CLOSE_MS;
        if (now >= until) markets.push(marketZone(item));
        else next = Math.min(next, until);
      }
    }
    if (loading || keep) {
      const drawn = new Set<string>(this.drawnZones());
      this.stillWanted(this.lastDrawn, this.drawnAtSweep, drawn, now);
      this.drawnAtSweep = drawn;
      const offscreen = [...this.bareOpen.keys()].filter((id) => !drawn.has(id) && !this.bubbleCopies.has(id)
        && (loading || (this.opened.has(id) && keep?.has(id))));
      bare.push(...expired(offscreen, this.lastDrawn));
      if (!this.h.auxShared) {
        const auxKeep = new Set<string>(this.auxWanted());
        this.stillWanted(this.lastAux, this.auxAtSweep, auxKeep, now);
        this.auxAtSweep = auxKeep;
        const auxClose = expired([...this.auxOpen].filter((id) => !auxKeep.has(id) && !full.includes(id)), this.lastAux);
        if (auxClose.length) this.closeAux(auxClose);
      }
    }
    if (bare.length) this.closeBare(bare);
    if (full.length || markets.length) this.closeFull(full, markets);
    if (next < Infinity) this.closeTimer = setTimeout(() => this.sweep(), Math.max(1000, next - now + 50)) as unknown as number;
  }

  /** The load log's last entry of `item` (open bare, or in every worker) closed now, or opened now
   * unless it opened before. */
  private logLoad(item: string, bare: boolean, at: "openedAt" | "closedAt") {
    const log = lastLoad(this.h.start.loads, (l) => l.item === item && !!l.bare === bare);
    if (log && (at === "closedAt" || log.openedAt === undefined)) log[at] = performance.now();
  }

  /** T-4433: the bare copies of zones solve `s` covers (a round of it is about to be shown) */
  closeCovered(s: Solve) {
    const ids = [...this.bareOpen.keys()].filter((id) => this.opened.has(id) && s.cities.includes(id) && !this.bubbleCopies.has(id));
    if (ids.length) this.closeBare(ids);
  }

  /** `ids` are wanted now (`at`), and those wanted at the last sweep (`last`) were until now: the pan or edit that ends a
   * want is what sweeps, and a zone in view for minutes with no sweep would otherwise close as soon as it is left */
  private stillWanted(at: Map<string, number>, last: Set<string>, ids: Set<string>, now: number) {
    for (const id of last) if (!ids.has(id)) at.set(id, now);
    for (const id of ids) at.set(id, now);
  }

  /** Close zones open bare in the aux worker; their figures stay shown. */
  private closeBare(ids: CityId[]) {
    this.h.workers[this.h.auxAt].postMessage({ kind: "close", ids, bare: true } satisfies ToDemand);
    for (const id of ids) {
      this.bareKept.set(id, this.bareOpen.get(id)!);
      this.bareOpen.delete(id);
      this.fetchingBare.delete(id);
      this.h.queries.dropCells(id);
      this.logLoad(id, true, "closedAt");
    }
  }

  /** T-5382 Stage 1: close solved zones in the dedicated aux worker only (solving workers keep them). */
  private closeAux(ids: CityId[]) {
    this.h.workers[this.h.auxAt].postMessage({ kind: "close", ids } satisfies ToDemand);
    for (const id of ids) {
      this.auxOpen.delete(id);
      this.auxFetching.delete(id);
      this.h.queries.dropCells(id);
      this.onAuxOpen = this.onAuxOpen.filter((w) => (w.item === id ? (w.f(false), false) : true));
    }
  }

  /**
   * Close packs open in every worker (and their bare copies). No station reaches them, so they carry
   * no rider on any line and the shown figures stand: the solves stop counting them as covered, and
   * the next solve leaves them out. A worker solving with one closes it when that solve ends.
   */
  private closeFull(ids: CityId[], markets: CityId[]) {
    for (const w of this.h.workers) w.postMessage({ kind: "close", ids, ...(markets.length ? { markets } : {}) } satisfies ToDemand);
    for (const p of this.h.memCtrl.pendingCloses) {
      if (!p) continue;
      for (const id of ids) p.ids.delete(id);
      for (const id of markets) p.markets.delete(id);
    }
    const items: string[] = [...ids, ...markets.map(marketItem)];
    for (const id of items) {
      this.opened.delete(id);
      this.unack(id);
      this.packAcks.delete(id);
      this.fetching.delete(id);
      this.auxHeld.delete(id as CityId);
      this.auxOpen.delete(id as CityId);
      this.auxFetching.delete(id as CityId);
      this.onAuxOpen = this.onAuxOpen.filter((w) => (w.item === id ? (w.f(false), false) : true));
      this.prefetched.delete(id as CityId);
      this.h.pub.cityVersion.delete(id as CityId);
      this.h.levels.levelPosted.delete(id as CityId);
      this.endRelevel(id as CityId);
      this.h.queries.dropCells(id);
      this.logLoad(id, false, "closedAt");
    }
    if (this.h.holding) {
      for (const id of ids) this.h.holding.drop(id);
      if (markets.length && ![...this.fetching].some(isMarket)) { this.h.holding.drop(MARKET_UNIT); this.mktOpenMs = 0; this.mktMem = 0; }
    }
    for (const s of this.h.log) {
      s.cities = s.cities.filter((id) => !ids.includes(id));
      s.markets = s.markets.filter((id) => !markets.includes(id));
      if (s.plan) {
        const cities = s.plan.cities.filter((c) => !ids.includes(c.id));
        const market = s.markets.length ? s.plan.market : null;
        const marketSolver = market !== null ? s.plan.marketSolver : undefined;
        const active = [...new Set([...cities.flatMap((c) => c.solver ?? [c.by]), ...(market === null ? [] : marketSolver ?? [market])])].sort((a, b) => a - b);
        s.plan = { cities, market, ...(marketSolver ? { marketSolver } : {}), active: active.length ? active : [0] };
      }
    }
    const alsoBare = ids.filter((id) => this.bareOpen.has(id));
    if (alsoBare.length) this.closeBare(alsoBare);
    this.noteMarkets();
  }

  /** T-351: the reach as far as opening a pack goes. A new game's (`?new=1`) is known to be empty
   * before its network arrives: it has no stations. */
  knownReach(): Set<CityId> | null {
    const svc = this.h.latest();
    if (!svc && this.h.newGame && !this.h.lastKey) return new Set();
    return this.reachedSet(svc);
  }

  /**
   * T-1047: a zone built track crosses (game/trackZones.ts) that no station reaches opens bare, for
   * the figures its bubble and city view show: no station is in reach of its people, so a solve would
   * give it the same figures (T-149) at a pack in every worker. One at a time, nearest the view first,
   * once nothing else is opening bare and outside a load, so the view's zones keep the aux worker
   * first. Nothing keeps it open: it closes as a spare zone does and its figures stay (`bareKept`).
   */
  private openCrossed(reached: Set<CityId> | null) {
    if (!reached || !this.nearbyOpen()) return;
    const busy = (id: CityId) => this.fetchingUndecided.has(id) || (this.fetchingBare.has(id) && !this.bareOpen.has(id));
    if ([...this.fetchingBare, ...this.fetchingUndecided].some(busy)) return;
    const c = viewCentre.peek() ?? [0, 0], k = Math.cos((c[1] * Math.PI) / 180);
    let best: CityId | null = null, bd = Infinity;
    for (const id of trackZones.peek().built) {
      if (reached.has(id) || isInactive(id) || this.broken.has(id) || this.isOpen(id) || this.bareKept.has(id) || this.fetching.has(id)) continue;
      const z = cityById(id);
      const d = z ? ((z.center[0] - c[0]) * k) ** 2 + (z.center[1] - c[1]) ** 2 : Infinity;
      if (best === null || d < bd) { best = id; bd = d; }
    }
    if (best !== null) this.fetchCity(best, "bare");
  }

  /** Fetch `id` to open in every worker (`full`), bare in the aux worker (false), or (null: the
   * reach is not known yet) either, decided once downloaded; unless already. */
  private want(id: CityId, full: boolean | null) {
    if (this.fetching.has(id) || this.fetchingUndecided.has(id) || this.broken.has(id)) return;
    if (full) this.fetchCity(id, "full");
    else if (full === null) this.fetchCity(id, this.fetchingBare.has(id) ? "full" : "undecided");
    else if (!this.fetchingBare.has(id) && !this.auxHeld.get(id)) this.fetchCity(id, "bare");
  }

  private cityRank(id: CityId): number {
    const first = this.firstZones().indexOf(id);
    return first >= 0 ? first : nearbyZones.peek().includes(id) ? RANK_NEARBY : RANK_CITY;
  }

  /** Download one pack file, tried again after a failure (T-484: a server restarting or a pack
   * being replaced fails a fetch for a moment). */
  download(file: string, rank = () => RANK_MARKET): Promise<Uint8Array> {
    return this.retried(rank, () => this.fetchPackFile(file, rank() <= 0));
  }
  /** Each try takes its own place in the line, and its clock (`timed`, `patientFetch`'s) starts there. */
  private async retried<T>(rank: () => number, run: () => Promise<T>): Promise<T> {
    for (let attempt = 0; ; attempt++) {
      try {
        return await this.line.run(rank, () => this.timed(run));
      } catch (err) {
        if (attempt >= RETRY_MS.length || this.h.failed) throw err;
        await new Promise((r) => setTimeout(r, spread(RETRY_MS[attempt])));
      }
    }
  }

  endKeeping() {
    this.keeping = false;
    this.kept.clear();
  }

  /** Callers asking for an item at once (the load, the focus pool, a replacement worker) share its download, each with
   * its own bytes, since each hands them to a worker. The first caller's bytes too come a step after the download, so
   * every copy is made before any caller runs (and transfers its own). */
  private async shared(item: string, fetch: () => Promise<[Uint8Array, Uint8Array]>): Promise<[Uint8Array, Uint8Array]> {
    const under = this.packsInFlight.get(item);
    if (under) return under.then(([a, b]) => [a.slice(), b.slice()]);
    const p = fetch();
    this.packsInFlight.set(item, p);
    p.finally(() => this.packsInFlight.delete(item)).catch(() => {});
    return p;
  }

  async downloadPack(id: CityId): Promise<[Uint8Array, Uint8Array, Uint32Array]> {
    const [bytes, attractions] = await Promise.all([this.packBytes(id), zoneAttractions(id)]);
    return [...bytes, attractions];
  }
  private async packBytes(id: CityId): Promise<[Uint8Array, Uint8Array]> {
    const kept = this.kept.get(id);
    if (kept) {
      const [header, packed, z] = kept;
      return [header.slice(), z ? await unpackBin(packed, z) : packed.slice()];
    }
    return this.shared(id, () => this.fetchPack(id));
  }

  /** A city pack's header and .bin from the same build of it: the header is read again after the
   * .bin and they are fetched again if it changed meanwhile (T-484: a pack rewritten mid-load). */
  private async fetchPack(id: CityId): Promise<[Uint8Array, Uint8Array]> {
    const rank = () => this.cityRank(id);
    for (let attempt = 0; ; attempt++) {
      const [header, bin] = await Promise.all([this.download(`${id}.json`, rank), this.download(`${id}.bin`, rank)]);
      // (ahead of its like not begun: behind them, no city would open until every city was down)
      const again = await this.download(`${id}.json`, () => rank() - 0.5);
      if (sameBytes(header, again)) {
        // T-2486: a published pack's .bin is gzip members; the workers and the sim get the raw layout
        const z = binGzOf(header);
        // a packed .bin under a header without the index (from another upload) would never open: a failed load instead
        if (!z && isGzip(bin)) throw new Error(`${id}.bin is packed but ${id}.json has no bin_gz`);
        const raw = z ? await unpackBin(bin, z) : bin;
        // The second header already matches. Only a raw bin would be detached by the first transfer.
        if (this.keeping) this.kept.set(id, [again, z ? bin : bin.slice(), z]);
        return [header, raw];
      }
      if (attempt >= RETRY_MS.length) throw new Error(`${id}.json kept changing while it loaded`);
      await new Promise((r) => setTimeout(r, RETRY_MS[attempt]));
    }
  }

  private async timed<T>(run: () => Promise<T>): Promise<T> {
    if (this.h.failed) throw new Error("the demand pool has stopped"); // i18n-ignore
    const token = {};
    this.downloadsOpen.set(token, performance.now());
    try {
      return await run();
    } finally {
      this.downloadsOpen.delete(token);
    }
  }

  /** the oldest pack download in flight's start, performance.now(), or null */
  oldestDownload(): number | null {
    let o: number | null = null;
    for (const at of this.downloadsOpen.values()) if (o === null || at < o) o = at;
    return o;
  }

  /** `high` (T-1533): the zone in view's, ahead of the browser's other requests waiting for a connection */
  private async fetchPackFile(file: string, high: boolean): Promise<Uint8Array> {
    const r = await patientFetch(file === MARKET_ROWS || file === MARKET_CORRIDORS ? file : dataUrl(file), high ? { priority: "high" } as RequestInit : undefined);
    if (!r.ok) throw new Error(`${r.status} ${r.url}`);
    const d: Download = { got: 0, total: Number(r.headers.get("Content-Length")) || 0, at: performance.now() };
    this.downloads.set(file, d);
    if (!r.body) {
      const b = new Uint8Array(await r.arrayBuffer());
      d.got = d.total = b.length;
      d.end = performance.now();
      return b;
    }
    const reader = r.body.getReader(), chunks: Uint8Array[] = [];
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      d.got += value.length;
      markAlive();
      markStep();
      this.h.bars.progressSoon();
    }
    // a compressed response's length is not its body's: the body is what was downloaded
    d.total = d.got;
    d.end = performance.now();
    if (chunks.length === 1) return chunks[0];
    const out = new Uint8Array(d.got);
    let o = 0;
    for (const c of chunks) { out.set(c, o); o += c.length; }
    return out;
  }

  /** Post an `open` to every worker (the last takes the original buffer, the others copies).
   * T-173: until the first worker is ready, the other solving workers' city packs wait (`held`). */
  private post(open: { pack?: CityPack; intercity?: { id: CityId; bytes: Uint8Array; detours: Uint8Array }[]; rows?: Uint8Array }) {
    // T-776: the market's rows go with the first market pack, the same way as its bytes
    const rows = open.intercity && !this.rowsSent ? open.rows : undefined;
    if (rows) this.rowsSent = true;
    const fp = this.h.asides.fpool;
    if (open.pack && fp?.alive && open.pack.id === activeCity.peek() && !fp.holds(open.pack.id)) fp.post({ ...open.pack, bin: open.pack.bin.slice(0) });
    // T-3373 B: to the item's holders and the aux worker; skip holders that already acked it (re-deal adding a copy)
    const rawTo = this.h.solvingHolders(open.pack ? open.pack.id : MARKET);
    const need = (i: number) => {
      if (open.pack) return !this.ackedBy[i]?.has(open.pack.id);
      if (open.intercity) return open.intercity.some((m) => !this.ackedBy[i]?.has(marketItem(m.id)));
      return true;
    };
    const filtered = this.h.holding ? rawTo.filter(need) : rawTo;
    const to = filtered.length ? filtered : rawTo;
    const lastSolving = to.filter((i) => i < this.h.computeN).pop();
    const lastAll = to[to.length - 1];
    this.h.workers.forEach((w, i) => {
      if (!to.includes(i)) return;
      const last = i === lastAll;
      const pack = open.pack && { ...open.pack, bin: last ? open.pack.bin : open.pack.bin.slice(0) };
      // T-180: a market pack as bytes, each solving worker its own copy (the last solving one the
      // original), decoded there: decoding megabytes and cloning the text six times held the main
      // thread up while the player could already pan. The aux worker never opens one: empty bytes.
      const own = <T extends Uint8Array>(b: T) => (i === this.h.computeN ? new Uint8Array(0) : i === lastSolving ? b : b.slice());
      const ms = open.intercity?.map((m) => ({ id: m.id, pack: own(m.bytes), detours: own(m.detours) })), r = rows && own(rows);
      const dr = r?.byteLength && this.drives ? this.drives.slice() : undefined;
      const cf = r?.byteLength && this.corridorFile ? this.corridorFile.slice() : undefined;
      const msg: ToDemand = { kind: "open", packs: pack ? [pack] : [], ...(ms ? { intercity: ms } : {}), ...(r?.byteLength ? { rows: r, borders: bordersJson() } : {}), ...(dr ? { drives: dr } : {}), ...(cf ? { corridors: cf } : {}) };
      const transfer: Transferable[] = pack ? [pack.bin] : [];
      for (const m of ms ?? []) for (const b of [m.pack, m.detours]) if (b.byteLength) transfer.push(b.buffer as ArrayBuffer);
      if (r?.byteLength) transfer.push(r.buffer as ArrayBuffer);
      if (dr) transfer.push(dr.buffer as ArrayBuffer);
      if (cf) transfer.push(cf.buffer as ArrayBuffer);
      // T-1533: the zone in view's pack as it is sent (a held one may go seconds later), T-2453: or the selected zone's
      const send = () => w.postMessage(pack && this.firstZones().includes(pack.id) ? { ...msg, first: true } : msg, transfer);
      if (pack && i > 0 && i < this.h.computeN && this.held) this.held.push(send);
      else if (!(pack && i === 0 && i < this.h.computeN && this.aheadHold.hold(send))) send();
    });
    if (rows) this.drives = null;
  }

  releaseHeld() {
    if (!this.held || !this.worker0Ready || this.stateHold) return;
    const held = this.held;
    this.held = null;
    held.forEach((send) => send());
    this.postMarkets();
  }

  /** `full`: to every worker; `bare` (T-325): to the aux worker alone; `undecided` (T-351): either,
   * by the reach known once it has downloaded. A bare pack reached later needs another download
   * unless the page still holds it for the load's first re-deal decision. */
  fetchCity(id: CityId, mode: "full" | "bare" | "undecided") {
    if (isInactive(id)) return; // T-7505: its people aren't loaded, whatever is looked at
    if (mode === "full") {
      this.bytes.delete(id); // A previous open's size doesn't mean this download has finished.
      this.fetching.add(id);
      this.h.solvingHolders(id); // (T-3373 B: placed in the order asked)
    } else if (mode === "bare") this.fetchingBare.add(id);
    else this.fetchingUndecided.add(id);
    const log: LoadLog = { item: id, requestedAt: performance.now(), ...(mode === "bare" ? { bare: true } : {}) };
    this.h.start.loads.push(log);
    const pin = mode === "bare" && this.travelCity === id;
    const cancelled = () => {
      if (!pin || this.travelCity === id || !this.pinOnly(id)) return false;
      this.fetchingBare.delete(id);
      log.closedAt = performance.now();
      this.onOpen = this.onOpen.filter(w => w.pin && w.item === id ? (w.f(false), false) : true);
      this.settleWaiters();
      return true;
    };
    this.downloadPack(id).then(([header, bin, attractions]) => {
      if (cancelled()) return;
      log.downloadedAt = performance.now();
      this.recovered(id);
      // T-351: fetched before the reach was known: bare if it is known now and leaves the zone out,
      // else in every worker (a save's network comes after its viewed pack)
      let bare = mode === "bare";
      if (mode === "undecided") {
        this.fetchingUndecided.delete(id);
        const reached = this.knownReach();
        bare = reached !== null && !reached.has(id) && !this.fetching.has(id);
        if (bare) { log.bare = true; this.fetchingBare.add(id); }
        else {
          if (reached === null && !this.fetching.has(id)) this.unknownReach.add(id);
          this.fetching.add(id);
        }
      }
      if (!bare) this.bytes.set(id, bin.byteLength);
      const own = bin.byteOffset === 0 && bin.byteLength === bin.buffer.byteLength ? bin.buffer as ArrayBuffer : bin.slice().buffer;
      const pack = { id, header: new TextDecoder().decode(header), bin: own, attractions };
      // T-328: hashed before the bytes go to the workers (WebCrypto copies them at the call), with the attractions, which
      // number the zone's last cells
      if (!bare) this.h.cache.hashPack(id, [header, bin, new Uint8Array(attractions.buffer)]);
      if (!bare) {
        // T-4051: a zone with no figures shown opens bare in the aux worker first, ahead of its full open there, so
        // the solve that covers it, sent once every worker has it, finds its view and takes the short path
        // (`newZones` made it round by round: 125 s against 35 for Medellin on a big save)
        // (T-7914: and the copy its bubbles wait for comes from this download)
        const first = this.bareFirst(id) || (this.onBareOpen.some((w) => w.item === id) && !this.fetchingBare.has(id));
        const aux = !this.h.auxShared && !this.auxFetching.has(id) && !this.auxOpen.has(id) && (this.auxWanted().has(id) || this.onAuxOpen.some((w) => w.item === id));
        if ((first || aux) && this.nearbyWaits(id)) this.auxHeld.set(id, { ...pack, bin: own.slice(0) });
        else {
          if (first) this.copyBare(pack, log.requestedAt);
          if (aux) this.postAux({ ...pack, bin: own.slice(0) });
        }
        // T-1223: at the level the fine set gives it now
        const level = this.h.levels.openLevel(id);
        this.h.levels.levelPosted.set(id, level);
        this.post({ pack: { ...pack, level } });
        return this.postMarkets();
      }
      // T-7552: a copy for a zone's bubbles that nothing wants any more
      if (this.fetching.has(id) && !this.bubbleCopies.has(id) && (this.opened.has(id) || !this.bareFirst(id))) {
        if (!this.bareOpen.has(id)) this.fetchingBare.delete(id);
        log.closedAt = performance.now();
        return this.settleWaiters();
      }
      // A pan can turn a download that started in focus into a nearby copy.
      if (this.nearbyWaits(id)) {
        this.fetchingBare.delete(id);
        this.auxHeld.set(id, pack);
        log.closedAt = performance.now();
      } else this.postBare(pack);
      if (mode === "undecided") this.postMarkets();
    }).catch((err) => {
      if (cancelled()) return;
      const why = `city pack ${id}: ${String(err)}`; // i18n-ignore: a developer diagnostic
      if (mode === "bare" && this.fetching.has(id)) return this.bareMissed(id, why);
      this.unreachable(id, id, why);
      this.postMarkets();
    });
  }

  /** A zone about to open in every worker that an edit's solve would find with no figures shown (`dispatch`); never a
   * loading save's, whose packs open ahead of its network and so of the load's hold (`stationsAhead`, T-4433) */
  private bareFirst(id: CityId): boolean {
    return !this.inGameLoad() && !!demandView.peek()?.final && !cityDemandViews.peek().has(id) && !this.bareOpen.has(id) && !this.bareKept.has(id);
  }

  /** Nearby drawings need only the helper and can start before the clock runs. */
  private drawnZones(): CityId[] {
    return [...this.viewedSet(), ...(this.phoneLoading() ? [] : nearbyZones.peek().filter(isActive))];
  }

  private auxWanted(): Set<CityId> {
    const out = new Set<CityId>(this.drawnZones());
    if (this.travelCity) out.add(this.travelCity);
    const sel = this.selectedZone();
    if (sel) out.add(sel);
    return out;
  }
  private ensureAux() {
    const wanted = this.auxWanted();
    for (const id of this.auxHeld.keys()) if (!wanted.has(id)) this.auxHeld.delete(id);
    if (this.h.auxShared) return;
    for (const id of wanted) this.fetchAux(id);
  }
  private postAux(pack: CityPack) {
    this.auxHeld.delete(pack.id);
    this.auxFetching.add(pack.id);
    this.h.workers[this.h.auxAt].postMessage({ kind: "open", packs: [pack], ...(this.firstZones().includes(pack.id) ? { first: true } : {}) } satisfies ToDemand, [pack.bin]);
  }
  private fetchAux(id: CityId) {
    if (!this.fetching.has(id) || this.auxFetching.has(id) || this.auxOpen.has(id) || this.broken.has(id)) return;
    // An outstanding full download hands its own bytes to the helper.
    if (!this.bytes.has(id) || this.auxMiss.get(id)?.timer !== undefined) return;
    if (this.nearbyWaits(id)) {
      if (!this.auxHeld.has(id)) this.auxHeld.set(id, null);
      return;
    }
    const held = this.auxHeld.get(id);
    if (held) return this.postAux(held);
    this.auxHeld.delete(id);
    this.auxFetching.add(id);
    this.downloadPack(id).then(([header, bin, attractions]) => {
      if (this.h.failed || !this.auxFetching.has(id) || !this.fetching.has(id)) return;
      const own = bin.byteOffset === 0 && bin.byteLength === bin.buffer.byteLength ? bin.buffer as ArrayBuffer : bin.slice().buffer;
      const pack = { id, header: new TextDecoder().decode(header), bin: own, attractions };
      if (this.nearbyWaits(id)) {
        this.auxFetching.delete(id);
        this.auxHeld.set(id, pack);
      } else this.postAux(pack);
    }).catch((err) => this.auxMissed(id, `city pack ${id} (aux): ${String(err)}`)); // i18n-ignore
  }
  private auxOpened(id: CityId) {
    if (!this.auxFetching.has(id)) return;
    this.auxOpen.add(id);
    clearTimeout(this.auxMiss.get(id)?.timer);
    this.auxMiss.delete(id);
    this.lastAux.set(id, performance.now());
    if (this.travelCity === id || this.drawnZones().includes(id)) demandAskTurn.value++;
    this.settleWaiters();
    // (one off screen by now has no close timer from the last sweep)
    if (!this.auxWanted().has(id)) this.sweep();
  }
  clearAuxRetries() {
    for (const miss of this.auxMiss.values()) clearTimeout(miss.timer);
    this.auxMiss.clear();
  }
  private auxMissed(id: CityId, why: string) {
    if (this.h.failed) return;
    missed(id, why);
    this.auxFetching.delete(id);
    this.auxOpen.delete(id);
    this.settleWaiters();
    const miss = this.auxMiss.get(id) ?? { tries: 0 };
    if (miss.timer !== undefined) return;
    this.auxMiss.set(id, miss);
    miss.tries++;
    miss.timer = setTimeout(() => {
      miss.timer = undefined;
      if (!this.h.failed && !this.h.auxShared && this.auxWanted().has(id)) this.fetchAux(id);
    }, retryDelay(miss.tries));
  }
  whenAuxOpen(id: CityId, bareOk = false, pin = false): Promise<boolean> {
    if (this.h.failed) return Promise.resolve(false);
    if (this.h.auxShared) return this.whenOpen(id);
    if (this.auxOpen.has(id)) {
      this.lastAux.set(id, performance.now());
      return Promise.resolve(true);
    }
    if (bareOk && this.bareOpen.has(id)) return Promise.resolve(true);
    this.fetchAux(id);
    if (!this.auxComing(id, bareOk)) return Promise.resolve(false);
    return new Promise((f) => this.onAuxOpen.push({ item: id, bareOk, pin, f }));
  }
  /** A nearby copy can still be waiting for the view's drawing or the load's last download. */
  private auxComing(id: CityId, bareOk?: boolean) {
    return this.auxFetching.has(id) || (!!bareOk && this.fetchingBare.has(id))
      || this.auxHeld.has(id) || (this.fetching.has(id) && !this.bytes.has(id));
  }

  /**
   * T-7552: a bare copy of drawn zone `id` in the aux worker for the first drawing of its bubbles, whatever the solves
   * hold: true once it is open, false when it cannot be had now (the caller asks again). It waits for a download, the aux
   * worker and its turn (`openCopies`), never for a solve or a game's load, but on a phone (`phoneLoading`).
   */
  bubbleCopy(id: CityId): Promise<boolean> {
    if (this.h.failed || !this.drawnZones().includes(id) || this.phoneLoading()) return Promise.resolve(false);
    this.bubbleCopies.add(id);
    return new Promise((f) => {
      this.onBareOpen.push({ item: id, f });
      this.settleWaiters();
    });
  }
  /** A phone's one worker solves and draws (`auxShared`): until a loading game shows figures, a copy would hold up its packs. */
  private phoneLoading(): boolean {
    return this.h.auxShared && this.inGameLoad() && !this.h.cache.cacheShown();
  }
  /** a `bubbleCopy` wait for `id` is settled by an open under way or its turn, and by nothing else */
  private copyComing(id: CityId): boolean {
    if (this.fetchingBare.has(id)) return true;
    return this.bubbleCopies.has(id) && this.drawnZones().includes(id) && !this.broken.has(id) && (this.bareMiss.get(id)?.until ?? 0) <= performance.now();
  }
  private postBare(pack: CityPack) {
    this.fetchingBare.add(pack.id);
    this.h.workers[this.h.auxAt].postMessage({ kind: "open", packs: [pack], bare: true, ...(this.firstZones().includes(pack.id) ? { first: true } : {}) } satisfies ToDemand, [pack.bin]);
  }
  private copyBare(pack: CityPack, requestedAt = performance.now()) {
    this.h.start.loads.push({ item: pack.id, requestedAt, downloadedAt: performance.now(), bare: true });
    this.postBare({ ...pack, bin: pack.bin.slice(0) });
  }
  /** Fetch the copies waited for: the zone in view's at once, those beside it one at a time and after it, so that at most
   * one of theirs, under way already, is ahead of it. One that cannot be had is not waited for, and holds up no other. */
  private openCopies() {
    if (!this.onBareOpen.length && !this.auxHeld.size) return;
    const drawn = this.drawnZones(), viewed = this.viewedSet();
    const opening = (id: CityId) => this.fetchingBare.has(id) && !this.bareOpen.has(id);
    for (const id of drawn) {
      if (this.fetchingBare.has(id) || this.fetchingUndecided.has(id)) continue;
      const held = this.auxHeld.get(id);
      const bareOnly = held && !this.fetching.has(id);
      if (!bareOnly && !this.onBareOpen.some((w) => w.item === id)) continue;
      if (this.fetching.has(id) && !this.bytes.has(id)) continue;
      if (!viewed.has(id)) {
        if (drawn.some(opening)) return;
        if (this.nearbyWaits(id)) return;
      }
      if (held) {
        this.copyBare(held);
        if (bareOnly || this.h.auxShared || this.auxOpen.has(id) || this.auxFetching.has(id)) this.auxHeld.delete(id);
      } else this.fetchCity(id, "bare");
    }
  }
  /** Zone `id`'s bubbles have their full answer, or are no longer drawn: its copy closes where a solve shown covers it */
  bubbleCopyDone(id: CityId) {
    if (!this.bubbleCopies.delete(id)) return;
    if (this.bareOpen.has(id)) this.sweep();
    this.settleWaiters();
  }
  /** T-4501: a bare copy wanted beside the zone's open in every worker (`bubbleCopy`, `bareFirst`) could not be had:
   * the zone stays as it is in every worker, and the copy may be asked for again after BROKEN_RETRY_MS (each miss the
   * next wait) */
  private bareMissed(id: CityId, why: string) {
    if (this.h.failed) return;
    missed(id, why);
    this.fetchingBare.delete(id);
    const tries = (this.bareMiss.get(id)?.tries ?? 0) + 1;
    this.bareMiss.set(id, { tries, until: performance.now() + retryDelay(tries) });
    this.settleWaiters(); // (after the miss is noted: this fetches the next copy)
  }

  /** A zone's market pack and its zones' detours (T-7520: its block of market-zones.bin, inflated; empty where the
   * drives table lists none). Both or neither: a pack without its detours would be another market. */
  marketPack(id: CityId): Promise<[Uint8Array, Uint8Array]> {
    // the isochrone map draws nothing beyond the network until it has the pin's
    const rank = () => id === this.travelCity ? NEVER_WAITS : RANK_MARKET;
    const detours = async () => {
      const at = await detoursAt(id);
      return at ? gunzip(new Uint8Array(await this.retried(rank, () => fetchBytes(dataUrl("market-zones.bin"), ...at)))) : new Uint8Array(0);
    };
    return this.shared(marketItem(id), () => Promise.all([this.download(`${id}.market.json`, rank), detours()]));
  }

  /** T-377: a zone's market pack, to every solving worker. */
  fetchMarket(id: CityId) {
    const item = marketItem(id);
    this.fetching.add(item);
    const log: LoadLog = { item, requestedAt: performance.now() };
    this.h.start.loads.push(log);
    this.marketsDownloading.set(id, log);
    Promise.all([this.marketPack(id), this.marketRows()]).then(([[bytes, detours], rows]) => {
      log.downloadedAt = performance.now();
      if (this.marketsDownloading.get(id) !== log) return;
      this.recovered(item);
      this.bytes.set(item, bytes.byteLength);
      // T-279: the routed drives change the market's figures as its packs do
      if (this.h.cache.cacheOn) {
        const h = this.h.cache.packHashOf(item);
        Promise.all([sha256(bytes as Uint8Array<ArrayBuffer>), this.drivesSha ?? "", detours.length ? sha256(detours as Uint8Array<ArrayBuffer>) : ""]).then((hs) => h.set(hs.join("")), () => h.set("unhashed"));
      }
      this.marketsDownloading.delete(id);
      this.marketsHeld.set(id, { bytes, detours });
      this.heldRows = rows;
      this.postMarkets();
    }).catch((err) => {
      if (this.marketsDownloading.get(id) !== log) return;
      this.marketsDownloading.delete(id);
      this.unreachable(item, id, `market pack ${id}: ${String(err)}`); // i18n-ignore
      this.postMarkets();
    });
  }

  private packsDownloading(): boolean {
    return this.marketsDownloading.size > 0 || [...this.fetching].some((id) => !isMarket(id) && !this.bytes.has(id));
  }

  private nearbyWaits(id: CityId): boolean {
    if (!this.inGameLoad() || id === this.travelCity || id === activeCity.peek() || !nearbyZones.peek().includes(id)) return false;
    if (!focusFirst.peek()) return this.fetchingUndecided.size > 0 || this.packsDownloading();
    // A drawing, a failed attempt or switching bubbles off can all finish without another download.
    this.focusWatch ??= focusFirst.subscribe((waiting) => {
      if (waiting) return;
      this.focusWatch?.();
      this.focusWatch = undefined;
      queueMicrotask(() => { if (!this.h.failed) this.resumeCopies(); });
    });
    return true;
  }

  private resumeCopies() {
    this.openCopies();
    if (this.auxHeld.size) this.ensureAux();
  }

  postMarkets() {
    this.resumeCopies();
    if (!this.marketsHeld.size) return;
    // T-1533: and after the city packs still downloading or held: a worker composing a big game's
    // market (a minute for China's 370) would hold up the zone in view's pack and its rough solve
    if (this.held?.length || this.stateHold || this.packsDownloading()) return;
    // (one closed or given up on meanwhile is not sent)
    const held = [...this.marketsHeld].filter(([id]) => this.fetching.has(marketItem(id))).map(([id, m]) => ({ id, ...m }));
    this.marketsHeld.clear();
    if (held.length) this.post({ intercity: held, rows: this.heldRows ?? undefined });
  }

  private marketRows(): Promise<Uint8Array> {
    // (a corridor file that never comes is no failure: the workers work the corridors out)
    return (this.rows ??= Promise.all([this.download(MARKET_ROWS), fetchMarketDrives(), this.download(MARKET_CORRIDORS).catch(() => null)])
      .then(([rows, drives, corridors]) => {
        this.drives = drives;
        this.corridorFile = corridors;
        if (drives && this.h.cache.cacheOn) this.drivesSha = sha256(drives as Uint8Array<ArrayBuffer>);
        return rows;
      })
      .catch((err) => { this.rows = null; throw err; }));
  }

  // --- T-484: a pack that could not be downloaded --------------------------------------------------

  /** `item` (of zone `zone`) could not be downloaded even after its retries: leave it out, say so for
   * its zone, and try again later (BROKEN_RETRY_MS) if it is still needed then. */
  private unreachable(item: string, zone: CityId, why: string, retry = true) {
    if (this.h.failed) return;
    missed(item, why);
    this.fetching.delete(item);
    this.auxHeld.delete(item as CityId);
    this.fetchingBare.delete(item as CityId);
    this.auxFetching.delete(item as CityId);
    this.auxOpen.delete(item as CityId);
    this.fetchingUndecided.delete(item as CityId);
    this.prefetched.delete(item as CityId);
    this.endRelevel(item as CityId);
    this.onOpen = this.onOpen.filter((w) => (w.item === item ? (w.f(false), false) : true));
    this.onAuxOpen = this.onAuxOpen.filter((w) => (w.item === item ? (w.f(false), false) : true));
    const tries = (this.misses.get(item) ?? 0) + 1;
    this.misses.set(item, tries);
    if (item === zone) this.failedCities.add(zone);
    const wait = spread(retryDelay(tries));
    this.broken.set(item, retry ? setTimeout(() => this.again([item]), wait) as unknown as number : 0);
    this.settleWaiters(); // (as in `bareMissed`)
    this.syncFailure(zone);
    this.failWhy.set(zone, why);
    this.ensure();
    // a game load's hold may have been waiting for this zone alone
    this.h.checkHold();
  }

  /** A worker could not open a pack of the `open` it was sent: it is left out as a pack that could not
   * be downloaded is. Every worker is told to drop it (another may have opened it), and the first
   * worker's word is taken for all (the same pack fails the same way in each). */
  openRejected(r: OpenRejected, bare: boolean, worker?: number) {
    const item = r.market ? marketItem(r.id) : r.id;
    if (this.broken.has(item)) return;
    // (T-4501: a bare copy beside the zone's open in every worker: only the copy is missed; that open says for the pack)
    if (bare && !r.market && this.fetching.has(r.id)) return this.bareMissed(r.id, `city pack ${r.id} would not open bare: ${r.error}`); // i18n-ignore
    if (!this.h.auxShared && worker === this.h.auxAt && !bare && !r.market) return this.auxMissed(r.id, `city pack ${r.id} would not open in aux: ${r.error}`); // i18n-ignore
    const fails = (this.openFails.get(item) ?? 0) + 1;
    this.openFails.set(item, fails);
    if (!bare) {
      for (const w of this.h.workers) w.postMessage({ kind: "close", ids: r.market ? [] : [r.id], ...(r.market ? { markets: [r.id] } : {}) } satisfies ToDemand);
      this.opened.delete(item);
      this.unack(item);
      this.packAcks.delete(item);
    }
    this.unreachable(item, r.id, `${r.market ? "market pack" : "city pack"} ${r.id} would not open: ${r.error}`, fails < 2); // i18n-ignore
  }

  /** `zone`'s entry in `zoneFailures`, from its city and market packs: none once neither is failing (could not be
   * had, or did not open, and is not in yet) */
  private syncFailure(zone: CityId) {
    const failing = [zone, marketItem(zone)].filter((item) => this.misses.has(item) || this.openFails.has(item));
    const failures = new Map(zoneFailures.peek());
    if (failing.length) failures.set(zone, {
      retry: failing.some((item) => this.broken.get(item) !== 0),
      trying: failing.some((item) => this.fetching.has(item) || this.fetchingBare.has(item as CityId) || this.fetchingUndecided.has(item as CityId)),
    });
    else {
      failures.delete(zone);
      this.failWhy.delete(zone);
      this.looked.delete(zone);
    }
    zoneFailures.value = failures;
  }

  /** Drop what is known of failed downloads, of the zones `of` picks: another save's, or a city made inactive */
  forgetFailures(of: (zone: CityId) => boolean = () => true) {
    for (const item of [...this.broken.keys(), ...this.openFails.keys()]) {
      if (!of((isMarket(item) ? marketZone(item) : item) as CityId)) continue;
      clearTimeout(this.broken.get(item));
      this.broken.delete(item);
      this.misses.delete(item);
      this.openFails.delete(item);
    }
    for (const zone of zoneFailures.peek().keys()) if (of(zone)) this.syncFailure(zone);
    for (const id of this.failedCities) if (of(id)) this.failedCities.delete(id);
    this.noteMissing();
  }

  /** `item` downloaded, or nothing wants it any more: its zone's message goes unless a pack of it is still failing. */
  private recovered(item: string) {
    clearTimeout(this.broken.get(item));
    this.broken.delete(item);
    this.misses.delete(item);
    const zone = (isMarket(item) ? marketZone(item) : item) as CityId;
    if (zoneFailures.peek().has(zone)) this.syncFailure(zone);
  }

  /** T-3628: the page came back to the foreground or the browser went online: every pack waiting out its
   * retry delay is tried now, once. One already downloading is not in `broken`, so it is left alone. */
  retryBroken() {
    this.again([...this.broken].filter(([, timer]) => timer).map(([item]) => item)); // (a pack that would not open twice is final)
  }

  /** Try `items` again now: those still wanted, and the city packs of failed zones the player has looked at. */
  private again(items: string[]) {
    if (!items.length || this.h.failed) return;
    for (const item of items) {
      clearTimeout(this.broken.get(item));
      this.broken.delete(item);
    }
    this.ensure();
    for (const item of items) {
      const id = item as CityId;
      if (this.broken.has(item)) continue;
      if (!isMarket(item) && this.looked.has(id)) this.want(id, false);
      if (this.fetching.has(item) || this.fetchingBare.has(id) || this.fetchingUndecided.has(id)) {
        this.syncFailure((isMarket(item) ? marketZone(item) : item) as CityId);
        continue;
      }
      this.openFails.delete(item);
      this.recovered(item);
    }
    this.noteMissing();
  }

  /** `ids` without the zones that can't be had, or are inactive (T-7505) */
  withoutBroken(ids: Set<CityId>): Set<CityId> {
    for (const id of ids) if (this.broken.has(id) || isInactive(id)) ids.delete(id);
    return ids;
  }

  /** A worker opened `item`: once all have, waiting solves and queries may go. */
  openedBy(item: string, i: number) {
    if (!this.h.auxShared && i === this.h.auxAt) {
      if (!isMarket(item)) this.auxOpened(item as CityId);
      return;
    }
    if (this.broken.has(item)) return; // T-492: another worker could not open it
    const by = (this.ackedBy[i] ??= new Set());
    if (by.has(item)) return;
    by.add(item);
    if (!this.h.holds(i, item)) return; // (T-3373 B: a worker that no longer holds it, after a shrink)
    const n = (this.acks.get(item) ?? 0) + 1;
    this.acks.set(item, n);
    if (n >= this.h.solvingHolders(item).length) this.openEverywhere(item);
  }

  /** Every worker that should hold `item`, including the auxiliary worker. */
  openEverywhere(item: string) {
    this.opened.add(item);
    // T-4051: a market pack opened after the load, from its download to every worker holding it (on a big save
    // the workers finish the unit in hand and compose the market first, far past OPEN_MARKET_MS), so the next
    // zone's bar expects as long
    if (isMarket(item) && !this.h.hold && startup.peek() !== "loading") {
      const log = lastLoad(this.h.start.loads, (l) => l.item === item && !l.bare);
      if (log?.downloadedAt !== undefined && log.openedAt === undefined) this.marketOpenMs = performance.now() - log.downloadedAt;
    }
    if (this.endRelevel(item as CityId)) this.h.levels.lodShown();
    if (this.openFails.delete(item)) this.recovered(item);
    this.logLoad(item, false, "openedAt");
    this.settleWaiters();
  }

  /** T-325: the aux worker opened zones bare: their figures and city views. */
  bareOpened(figures: Record<CityId, BareFigures>) {
    for (const [id, f] of Object.entries(figures)) {
      this.bareOpen.set(id, f);
      this.bareKept.delete(id);
      this.bareMiss.delete(id);
      if (this.openFails.delete(id)) this.recovered(id);
      this.logLoad(id, true, "openedAt");
    }
    this.h.pub.addBareViews();
    // (a zone drawn whose bubbles asked before its copy was open asks again)
    if (this.drawnZones().some((id) => id in figures)) demandAskTurn.value++;
    const waiting = this.onOpen;
    this.settleWaiters();
    // The pin may have moved after the bytes went to the helper.
    for (const w of waiting) if (w.pin && w.item !== this.travelCity && w.item in figures) this.releasePin(w.item);
    // T-7552: a copy for a zone's bubbles let go while the aux worker had it in line
    if (Object.keys(figures).some((id) => this.fetching.has(id) && !this.bubbleCopies.has(id as CityId))) this.sweep();
    if (trackZones.peek().built.size) this.ensure(); // T-1047: the next zone track crosses
  }

  /** Resolve `whenOpen` waits for items now open (bare ones need only the aux worker), and fetch the next bubble copy. */
  settleWaiters() {
    const all = this.h.memCtrl.allReady();
    this.onOpen = this.onOpen.filter((w) => ((this.opened.has(w.item) && all) || this.bareOpen.has(w.item) ? (w.f(true), false) : true));
    this.onAuxOpen = this.onAuxOpen.filter((w) => {
      const open = this.auxOpen.has(w.item) || (!!w.bareOk && this.bareOpen.has(w.item));
      if (open || !this.auxComing(w.item, w.bareOk)) w.f(open);
      return !open && this.auxComing(w.item, w.bareOk);
    });
    this.onBareOpen = this.onBareOpen.filter((w) => {
      const open = this.bareOpen.has(w.item), wait = !open && this.copyComing(w.item);
      if (!wait) w.f(open);
      return wait;
    });
    this.openCopies();
  }

  unack(item: string) {
    this.acks.delete(item);
    for (const by of this.ackedBy) by?.delete(item);
  }

  whenOpen(item: string, pin = false): Promise<boolean> {
    if (this.h.failed) return Promise.resolve(false);
    if ((this.opened.has(item) && this.h.memCtrl.allReady()) || this.bareOpen.has(item as CityId)) return Promise.resolve(true);
    // (a pack that would not open twice is not tried again, nor an inactive city's; its bare copy, open before, still answers)
    if (this.broken.get(item) === 0 || isInactive(item as CityId)) return Promise.resolve(false);
    return new Promise((f) => this.onOpen.push({ item, f, pin }));
  }

  closeStrays() {
    if (!this.h.hold) return;
    const reached = this.knownReach();
    if (!reached) return;
    this.closeOldGame(reached);
    if (!this.unknownReach.size) return;
    for (const id of this.unknownReach) if (reached.has(id) || !this.fetching.has(id)) this.unknownReach.delete(id);
    const viewed = this.viewedSet();
    const stray = [...this.unknownReach].filter((id) => !viewed.has(id) && this.opened.has(id) && !this.h.levels.releveling.has(id));
    if (stray.length) this.closeFull(stray, []);
  }

  /**
   * T-4505: the zones the game before a load left open (reached by its stations, or viewed) that the save's network
   * neither reaches nor views: a solve covers every zone open in every worker, and `sweep` does not run in the hold,
   * so each would carry its periods to the load's final. They carry no rider on the save's lines.
   */
  oldGameZones(reached: Set<CityId>): CityId[] {
    const viewed = this.viewedSet();
    return [...this.opened].filter((id): id is CityId => !isMarket(id) && !reached.has(id as CityId) && !viewed.has(id as CityId) && !this.h.levels.releveling.has(id as CityId));
  }

  /** Once per load, the first time its network's reach is known: its old game's zones, markets and bare copies close. */
  private closeOldGame(reached: Set<CityId>) {
    if (this.oldGameSwept) return;
    this.oldGameSwept = true;
    const zones = this.oldGameZones(reached);
    const want = this.marketZones(this.h.latest());
    const markets = [...this.opened].filter(isMarket).map(marketZone).filter((id) => !want.has(id));
    if (zones.length || markets.length) this.closeFull(zones, markets);
    const viewed = this.viewedSet(), near = nearbyZones.peek();
    const bare = [...this.bareOpen.keys()].filter((id) => !reached.has(id) && !viewed.has(id) && !near.includes(id));
    if (bare.length) this.closeBare(bare);
    if (!this.h.auxShared) {
      const auxKeep = this.auxWanted();
      const aux = [...this.auxOpen].filter((id) => !auxKeep.has(id));
      if (aux.length) this.closeAux(aux);
    }
  }
}
