// Pack opening, closing, bare zones, market recomposition and warm-up for the demand worker (T-2374).

import { DemandApi, EverydayApi, MarketPacks, NetIn, wasm_memory_bytes } from "../wasm/demand/sim";
import { cityById, lonLatToCity, marketWorld, widenBox, zoneBox, type CityId } from "../game/cities";
import type { AttractionPoints } from "../game/attractions";
import { EVERYDAY_KEYS } from "../game/purposes";
import { PERIODS } from "../game/periods";
import type { BareFigures, MarketPack, OpenRejected, ToDemand } from "./demandProtocol";
import { disturbed } from "./demandWorkerNet";
import { bare, boxes, boxesOf, cities, composedOf, dead, everyday, failed, heap, held, heldQ, inHand, isPanic, MARKET_OF, marketParts, sendMessage, spareParts, squares, state, versions, type Population, type SolveJob } from "./demandWorkerState";

let warmed = false;
/** T-279: the routed drives that came with them, and (T-4199) the corridor file */
let marketDrives: Uint8Array | null = null;
let corridorFile: Uint8Array | null = null;

/**
 * Open city packs and, on a solving worker, the regional market. Returns each opened city's info
 * (DemandApi.info(), with its everyday purposes folded into its trips and walk share). Any pack
 * carrying the everyday arrays gets the layer (every registered city since T-142); a pack
 * without them stays commute-only.
 */
export function openPacks(packs: { id: CityId; header: string; bin: ArrayBuffer; level?: number }[], market: MarketPack[] | undefined, isBare = false, rejected: OpenRejected[] = []) {
  // T-492: a pack that does not open is left out and reported; the pool carries on
  const reject = (id: CityId, isMarket: boolean, err: unknown) => rejected.push({ id, market: isMarket, error: String(err) });
  for (const pack of packs) {
    try {
      if (isBare) {
        if (!bare.has(pack.id)) bare.set(pack.id, openBare(pack));
        continue;
      }
      const level = state.aux ? 0 : pack.level ?? 0;
      if (cities.has(pack.id)) {
        // (T-301: reopened before its close took effect: it stays)
        if (cities.get(pack.id)!.level() === level) { closeLater.ids.delete(pack.id); reopenLater.delete(pack.id); continue; }
        // T-1223: at another level; the solve in hand keeps the one it set up
        if (inHand(pack.id)) { reopenLater.set(pack.id, pack); continue; }
        dropCity(pack.id);
      }
      openCity(pack, level);
    } catch (err) {
      if (isPanic(err)) throw err;
      reject(pack.id, false, err);
    }
  }
  if (market?.length && !state.aux) {
    if (!state.marketPacks) {
      if (!state.marketRows) {
        for (const m of market) reject(m.id, true, "the market's rows have not arrived"); // i18n-ignore
        return opened(packs, isBare, rejected);
      }
      state.marketPacks = new MarketPacks(marketWorld(typeof state.marketRows === "string" ? state.marketRows : new TextDecoder().decode(state.marketRows)));
      try {
        if (marketDrives) state.marketPacks.set_drives(marketDrives);
      } catch (err) {
        if (isPanic(err)) throw err;
        console.warn("market drives:", err); // the rule's drives everywhere
      }
      if (corridorFile) state.marketPacks.set_corridors(corridorFile);
      if (state.bordersWanted) state.marketPacks.set_borders(state.bordersWanted);
      state.bordersHeld = state.bordersWanted;
      state.marketRows = null;
      marketDrives = corridorFile = null;
    }
    const have = new Set(state.marketPacks.places());
    const added: CityId[] = [];
    for (const m of market) {
      closeLater.markets.delete(m.id);
      if (have.has(MARKET_OF[m.id])) continue;
      try {
        // T-180: the page sends the pack's bytes; decoding here keeps it off the main thread
        state.marketPacks.add(typeof m.pack === "string" ? m.pack : new TextDecoder().decode(m.pack), m.detours ?? new Uint8Array(0));
        added.push(m.id);
        sendMessage({ kind: "packOpened", id: m.id, market: true }); // T-1195
      } catch (err) {
        if (isPanic(err)) throw err;
        reject(m.id, true, err);
      }
    }
    if (added.length) {
      try {
        recompose();
      } catch (err) {
        if (isPanic(err)) throw err;
        // add rejects packs that disagree with the world individually. A composition error
        // can still leave the cause unknown, so restore the previous market.
        for (const id of added) { state.marketPacks.remove(MARKET_OF[id]); reject(id, true, err); }
        recompose();
      }
    }
  }
  return opened(packs, isBare, rejected);
}

/** A city's commutes and, on a solving worker, its everyday layer, at `level` (T-1222). */
function openCity(pack: { id: CityId; header: string; bin: ArrayBuffer }, level: number) {
  const bin = new Uint8Array(pack.bin);
  const a = DemandApi.at_level(pack.header, bin, level, attractionsIn(pack.id).list);
  // T-399: the everyday layer shares the commutes' cells, zones, gravity and routes
  let e: EverydayApi | null = null;
  try {
    if (!state.aux && hasEveryday(pack.header)) e = EverydayApi.beside(a, pack.header, bin);
  } catch (err) {
    a.free();
    throw err;
  }
  cities.set(pack.id, a);
  if (e) everyday.set(pack.id, e);
  sendMessage({ kind: "packOpened", id: pack.id }); // T-1195
}

/** T-1223: zones to open again at another level once the solve in hand, which covers them, ends */
const reopenLater = new Map<CityId, { id: CityId; header: string; bin: ArrayBuffer; level?: number }>();

function opened(packs: { id: CityId }[], isBare: boolean, rejected: OpenRejected[]) {
  const failed = new Set(rejected.filter((r) => !r.market).map((r) => r.id));
  if (!isBare) for (const id of reopenLater.keys()) failed.add(id);
  return Object.fromEntries(packs.filter(({ id }) => !failed.has(id)).map(({ id }) => {
    const b = isBare ? bare.get(id) : undefined;
    const info = Array.from((b?.a ?? cities.get(id)!).info());
    // Auxiliary worker only serves commute allocation; compute workers report all local demand
    // (and so does the aux worker for a zone it holds bare, T-325).
    const extra = (b ? b.e : everyday.get(id))?.info();
    if (extra) {
      let outings = 0, walking = 0;
      for (let k=0;k<extra.length;k+=3) { outings += extra[k]; walking += extra[k]*extra[k+1]; }
      info[3] = (info[2]*info[3]+walking)/(info[2]+outings);
      info[2] += outings;
    }
    return [id, info];
  })) as Record<CityId, number[]>;
}

/** T-4696: the page's list, when it comes (`init`'s `attractionsFollow`) */
export let attractionsArrive: (rows: AttractionPoints) => void = () => {};
export const attractionsSent = new Promise<AttractionPoints>((r) => { attractionsArrive = r; });
/** The attractions in or near a zone's box: `list` as `DemandApi.at_level` takes them, x, y in the
 * pack's frame and visitors a year (those within reach of one of its cells get a cell each), and
 * `world`, each one's row in the world's list. */
export function attractionsIn(id: CityId): { list: Float32Array; world: number[] } {
  const [w, s, e, n] = widenBox(zoneBox(cityById(id)), 1000);
  const out: number[] = [], world: number[] = [];
  const { n: total, lng, lat, visitors } = state.attractions;
  for (let i = 0; i < total; i++) {
    const alng = lng[i], alat = lat[i];
    if (alng < w || alng > e || alat < s || alat > n) continue;
    const { x, y } = lonLatToCity(alng, alat, id);
    out.push(x, y, visitors[i]);
    world.push(i);
  }
  return { list: Float32Array.from(out), world };
}

const hasEveryday = (header: string) => JSON.parse(header).arrays.some((a: {name: string}) => a.name === "errand_jobs");

/**
 * T-325: a zone no station reaches, opened bare. With no station within reach every trip walks or
 * drives, so its layers are set on an empty network and solved once for every period: the same
 * figures a solve of any network gives it (no subzone, no rail), worked out the same way as
 * `run` does per period (`citySummary`, `cityParts`).
 */
function openBare(pack: { id: CityId; header: string; bin: ArrayBuffer }) {
  const bin = new Uint8Array(pack.bin);
  const a = DemandApi.at_level(pack.header, bin, 0, attractionsIn(pack.id).list);
  let e: EverydayApi | null = null;
  try {
    e = hasEveryday(pack.header) ? EverydayApi.beside(a, pack.header, bin) : null;
    return solveBare(a, e);
  } catch (err) {
    e?.free();
    a.free();
    throw err;
  }
}

/** A zone's everyday layer's figures of a period (`EverydayApi.summary`) added into its commutes'
 * (`DemandApi.summary`), in the slots that add up across populations */
export function addSummary(s: number[], v: ArrayLike<number>) {
  for (const k of [1, 2, 3, 5, 10, 11, 12, 13]) s[k] += v[k] ?? 0;
}

/** A zone's period as one row of four numbers a purpose, `n` purposes in `PURPOSE_KEYS` order: trips, by rail, walking,
 * no way. Work's come from its commutes' summary, the rest are its everyday layer's `kind_totals`, 0 for one it lacks. */
export function purposeRows(commutes: ArrayLike<number>, kinds: ArrayLike<number> | undefined, n: number): number[] {
  const rows = [...[1, 2, 3, 13].map((k) => commutes[k] ?? 0), ...Array.from(kinds ?? [])];
  return Array.from({ length: 4 * n }, (_, i) => rows[i] ?? 0);
}

export function cityRows(a: DemandApi, e: EverydayApi | null | undefined, q: number, n: number) {
  const summary = Array.from(a.summary(q));
  const parts = purposeRows(summary, e?.kind_totals(q), n);
  if (e) addSummary(summary, e.summary(q));
  return { summary, parts };
}

export function cityFigures(a: DemandApi, e?: EverydayApi | null): BareFigures {
  const keys = ["work", ...EVERYDAY_KEYS.slice(0, e?.purpose_count() ?? 0)];
  const rows = PERIODS.map((_, q) => cityRows(a, e, q, keys.length));
  return { summary: rows.map(r => r.summary), parts: rows.map(r => r.parts), keys };
}

function solveBare(a: DemandApi, e: EverydayApi | null) {
  const f0 = new Float32Array(0), u0 = new Uint32Array(0);
  a.set_network(f0, u0, u0, f0, f0, f0, NetIn.none());
  e?.set_network(f0, u0, u0, f0, f0, f0, NetIn.none());
  for (let q = 0; q < PERIODS.length; q++) {
    a.solve(q);
    e?.solve(q);
  }
  return { a, e, figures: cityFigures(a, e) };
}

/** T-301: closes of packs the solve in hand covers, applied once it has ended */
const closeLater = { ids: new Set<CityId>(), markets: new Set<CityId>() };

/** T-377: the market of every open market pack, in place of the last. That one is freed unless a
 * part still holds it (its zones' packs are in it; it carries on until its key goes). T-1198: freed
 * before the new one is composed, so its space (about 450 MB with the world's 2,567 places) takes the
 * new one rather than the worker's memory growing by a second; and a part composed of the same packs
 * (a selected zone's market opened, then closed) serves again, composing nothing. */
export function recompose() {
  const old = state.intercity;
  state.marketZones = null;
  // (T-4632: a part composed under another border table is another market)
  const places = state.marketPacks?.places().join(",") ?? "";
  const key = places && (state.bordersHeld ? `${places}|${state.bordersHeld}` : places);
  if (old && ![...marketParts.values()].includes(old) && ![...spareParts.values()].includes(old)) { state.intercity = null; forget([old]); }
  const same = key ? [...marketParts.values()].find((p) => composedOf.get(p) === key) : undefined;
  state.intercity = same ?? (key ? state.marketPacks!.market() : null);
  if (state.intercity && !same) composedOf.set(state.intercity, key);
  // T-4199: a corridor file that was given and not used: the corridors were worked out here, slower
  const cs = state.marketPacks?.corridors_state() ?? 0;
  // (T-4632: not while a border table is set, `FILE_BORDERS`: the file is the world's without one)
  if (cs > 1 && cs !== FILE_BORDERS && !corridorsWarned) {
    corridorsWarned = true;
    console.warn(`market corridor file not used (${["", "", "other rows or drives", "another sim build", "unreadable", "samples differ"][cs]}): tools/corridor_file.mjs makes it again`); // i18n-ignore
  }
}
let corridorsWarned = false;
/** sim corridor_file.rs `FILE_BORDERS` */
const FILE_BORDERS = 6;

/** T-4640: free any solved old-composition market parts held past a recompose for a local stage. */
export function dropSpareParts() {
  if (!spareParts.size) return;
  const live = new Set([...marketParts.values(), ...(state.intercity ? [state.intercity] : [])]);
  const gone = [...new Set(spareParts.values())].filter((p) => !live.has(p));
  spareParts.clear();
  if (gone.length) forget(gone);
}

/** T-301: take populations out of every kept network's clusters, then free them. */
export function forget(pops: Population[]) {
  const gone = new Set(pops);
  for (const cs of [state.jobClusters, ...[...versions.values()].map((v) => v.clusters)]) for (const c of cs) {
    if (c.part && gone.has(c.part)) c.part = null;
    c.pops = c.pops.filter((p) => !gone.has(p));
    c.solveOrder = c.solveOrder.filter((p) => !gone.has(p));
  }
  for (const p of gone) { held.delete(p); heldQ.delete(p); disturbed(p); p.free(); }
}

function dropCity(id: CityId) {
  const a = cities.get(id);
  if (!a) return;
  const e = everyday.get(id);
  cities.delete(id);
  everyday.delete(id);
  boxes.delete(id);
  if (!bare.has(id)) squares.delete(id);
  forget(e ? [e, a] : [a]);
}

/** T-377: close zones' market packs; with none left, the market and all its parts go. */
function dropMarkets(ids: CityId[]) {
  if (!state.marketPacks) return;
  let changed = false;
  for (const id of ids) changed = state.marketPacks.remove(MARKET_OF[id]) || changed;
  if (!changed) return;
  if (state.marketPacks.places().length) return recompose();
  const parts = [...new Set([...(state.intercity ? [state.intercity] : []), ...marketParts.values(), ...spareParts.values()])];
  marketParts.clear();
  spareParts.clear();
  state.intercity = null;
  state.marketZones = null;
  forget(parts);
}

export function closePacks(msg: Extract<ToDemand, { kind: "close" }>) {
  if (msg.bare) {
    for (const id of msg.ids) {
      const b = bare.get(id);
      if (!b) continue;
      bare.delete(id);
      b.e?.free();
      b.a.free();
      if (!cities.has(id)) squares.delete(id);
    }
  } else {
    for (const id of msg.ids) { reopenLater.delete(id); if (inHand(id)) closeLater.ids.add(id); else dropCity(id); }
    if (msg.markets?.length) { if (state.busy) for (const id of msg.markets) closeLater.markets.add(id); else dropMarkets(msg.markets); }
  }
  sendMessage({ kind: "closed", memBytes: wasm_memory_bytes(), heap: heap() });
}

export function closeDeferred() {
  for (const id of closeLater.ids) dropCity(id);
  closeLater.ids.clear();
  if (closeLater.markets.size) dropMarkets([...closeLater.markets]);
  closeLater.markets.clear();
  if (!reopenLater.size) return;
  const packs = [...reopenLater.values()];
  reopenLater.clear();
  const t0 = performance.now(), rejected: OpenRejected[] = [];
  for (const pack of packs) {
    dropCity(pack.id);
    try { openCity(pack, pack.level ?? 0); } catch (err) { if (isPanic(err)) throw err; rejected.push({ id: pack.id, market: false, error: String(err) }); }
  }
  const info = opened(packs, false, rejected);
  sendMessage({ kind: "opened", cityInfo: info, ...boxesOf(info), markets: [], openMs: performance.now() - t0, warmMs: 0, memBytes: wasm_memory_bytes(), heap: heap(), ...(rejected.length ? { rejected } : {}) });
}

/** T-889: `open`s not yet taken up, each with the count of `close`s that came before it. Opens
 * that arrive together are opened together: composing the market costs about as much for one pack
 * as for forty, so a big game's packs, composed one by one, took 0.7-0.9 s each. */
export const openQueue: { msg: Extract<ToDemand, { kind: "open" }>; epoch: number }[] = [];
export let closeEpoch = 0;
export function bumpCloseEpoch() { closeEpoch++; }

export function openQueued(epoch: number, onDone: () => void): Promise<void> {
  // a macrotask, so the opens already posted are delivered and join this one; T-1533: not while a
  // rough solve of the zone in view runs
  return new Promise<void>((r) => setTimeout(r, 0)).then(() => roughRun ?? undefined).then(() => {
    let first = openQueue[0];
    // taken up by an earlier batch, or after a close that comes before it in the chain
    if (!first || first.epoch !== epoch) return;
    // T-1533: city packs before market packs: a rough solve needs no market, and composing a big
    // game's market (hundreds of packs) holds the worker up for a minute
    if (!first.msg.packs.length && !state.aux) {
      let j = openQueue.findIndex((q) => q.epoch === epoch && q.msg.packs.length > 0 && !!q.msg.first);
      if (j < 0) j = openQueue.findIndex((q) => q.epoch === epoch && q.msg.packs.length > 0);
      if (j > 0) { openQueue.unshift(...openQueue.splice(j, 1)); first = openQueue[0]; }
    }
    const isBare = !!first.msg.bare && (state.aux || state.bareToo);
    // T-1533: only market packs open together (one composition for them all); a city pack opens on
    // its own, so the zone in view's, moved ahead (`first`), waits for one pack at most
    let n = 1;
    while (!state.aux && !first.msg.packs.length && n < openQueue.length && openQueue[n].epoch === epoch && !openQueue[n].msg.packs.length) n++;
    const batch = openQueue.splice(0, n).map((q) => q.msg);
    if (!state.started || dead) return;
    try {
      const t0 = performance.now();
      for (const m of batch) if (m.rows && !state.marketPacks) { state.marketRows = m.rows; marketDrives = m.drives ?? null; corridorFile = m.corridors ?? null; state.bordersWanted = m.borders ?? state.bordersWanted; }
      const packs = batch.flatMap((m) => m.packs), market = batch.flatMap((m) => m.intercity ?? []);
      const rejected: OpenRejected[] = [];
      const cityInfo = openPacks(packs, market, isBare, rejected);
      const openMs = performance.now() - t0;
      const warmMs = warmUp();
      const figures = isBare ? Object.fromEntries(packs.filter(({ id }) => bare.has(id)).map(({ id }) => [id, bare.get(id)!.figures])) : undefined;
      const markets = market.map((m) => m.id).filter((id) => !rejected.some((r) => r.market && r.id === id));
      sendMessage({ kind: "opened", cityInfo, ...(isBare || state.aux ? {} : boxesOf(cityInfo)), markets, openMs, warmMs, memBytes: wasm_memory_bytes(), heap: heap(), ...(figures ? { bare: figures } : {}), ...(rejected.length ? { rejected } : {}) });
    } catch (err) {
      failed(err);
    }
    onDone();
  });
}

/** T-1533: a rough solve of the zone in view running; the opens waiting wait for it */
let roughRun: Promise<void> | null = null;
let roughEnd: (() => void) | null = null;
export function setRough(on: boolean) {
  if (on && !roughRun) roughRun = new Promise<void>((r) => (roughEnd = r));
  else if (!on && roughRun) { roughEnd?.(); roughRun = roughEnd = null; }
}
export const roughReady = (job: SolveJob) => !!job.only?.every((id) => cities.has(id));

/** Warm-up solves on the first city a worker opens, so V8 has optimised the kernel before the first real one. */
export function warmUp(): number {
  if (warmed || !cities.size) return 0;
  warmed = true;
  return [...cities.values()].reduce((sum, a) => sum + a.warm_up(), 0);
}
