// The demand worker's shared state and small helpers (T-2374). Other demand worker modules read these bindings and write them through the `put` functions.

import { DemandApi, EverydayApi, IntercityApi, MarketPacks, last_panic, wasm_heap_bytes, wasm_heap_peak, wasm_memory_bytes } from "../wasm/demand/sim"; // demand only (T-051)
import { CITIES, type CityId } from "../game/cities";
import { PERIODS } from "../game/periods";
import { type BareFigures, type ClusterFacts, type DemandNetwork, type FromDemand, type Heap, type MarketRows, type ToDemand } from "./demandProtocol";
import { LOAD_SCALE, addInto, stepOf, toF32 } from "./exactSum";
import { cellBox, type Box, type Cluster, type PopView } from "./demandClusters";
import { ShownPop, type SnapFares } from "./demandShown";

export type SolveJob = Extract<ToDemand, { kind: "solve" }>;
export type Query = Exclude<ToDemand, { kind: "init" | "open" | "solve" | "go" | "whole" | "endLocal" | "close" | "corridorsAgain" | "rows" | "debugPanic" | "attractions" | "periods" | "first" | "view" | "loads" | "zones" | "facts" | "aside" }>;

/** WASM started (and the market opened if `init` carried it): `open` and solves wait for this. */
export let started = false;
export function putStarted(v: boolean) { started = v; }
export let aux = false;
export function putAux(v: boolean) { aux = v; }
/** T-4103: a solving worker that is the aux worker too (a phone's pool): it holds the zones open bare */
export let bareToo = false;
export function putBareToo(v: boolean) { bareToo = v; }
export const cities = new Map<CityId, DemandApi>();
/** the cities the network in hand was set on (`current`'s job): only these answer queries */
export let jobCities = new Set<CityId>();
export function putJobCities(v: Set<CityId>) { jobCities = v; }
export const everyday = new Map<CityId, EverydayApi>();
/** T-377: the zones' market packs open here, and `intercity` the market composed of all of them
 * (composed again whenever one opens or closes); it answers every question's all-mode part */
export let marketPacks: MarketPacks | null = null;
export function putMarketPacks(v: MarketPacks | null) { marketPacks = v; }
/** T-776: the world market's rows until `marketPacks` is made from them */
export let marketRows: MarketRows | null = null;
export function putMarketRows(v: MarketRows | null) { marketRows = v; }
/** T-4632: the border table `marketPacks` composes with (`DemandNetwork.borders`, "" for none), and the newest the page
 * sent, which a `marketPacks` made later takes before its first composition */
export let bordersHeld = "";
export function putBordersHeld(v: string) { bordersHeld = v; }
export let bordersWanted = "";
export function putBordersWanted(v: string) { bordersWanted = v; }
export let intercity: IntercityApi | null = null;
export function putIntercity(v: IntercityApi | null) { intercity = v; }
/** T-409: the market's parts by `Cluster.marketKey`, one per cluster the market reaches, each on its
 * cluster's network alone (`IntercityApi.beside`). A part keeps the composition it was made from
 * while its key lasts (its zones' packs are in it); a part whose key is gone is reused for a new
 * key when it is of the newest composition, the rest are freed */
export const marketParts = new Map<string, IntercityApi>();
/** T-1198: the market packs (places, in order) each composition and its parts were made of */
export const composedOf = new WeakMap<IntercityApi, string>();
/** the market's open 6 km zones' world ids and boxes (`IntercityApi.zone_boxes`), which its
 * clusters are joined by */
export let marketZones: Float64Array | null = null;
export function putMarketZones(v: Float64Array | null) { marketZones = v; }
export let mine: number[] = [];
export function putMine(v: number[]) { mine = v; }
/** T-1607: the periods whose market this worker solves in a solve with the barrier, when `share`
 * (the pool sets some market apart from its period's cities, which stay in `mine`) */
export let mkt: number[] = [];
export function putMkt(v: number[]) { mkt = v; }
export let shareMarkets = false;
export function putShareMarkets(v: boolean) { shareMarkets = v; }
/** T-3373 B stage 2 (`init.exactSum`): sums across populations in whole steps (`exactSum.ts`); then every
 * partial another worker adds to (`inbox`, `sharedMkt`, `sharedTrail`, a part's `exact`) is a Float64Array.
 * `reverseSums` (dev): the populations of every such sum taken in reverse order, to show the order changes nothing */
export let exactSums = false;
export function putExactSums(v: boolean) { exactSums = v; }
export let reverseSums = false;
export function putReverseSums(v: boolean) { reverseSums = v; }
/** the periods the solve in hand has this worker solve anything of: `mine`, and with `share` `mkt` */
export let units: number[] = [];
export function putUnits(v: number[]) { units = v; }
/** T-1607: the other side's loads of a shared period, by `${version}:${cluster}:${period}:${round}` */
/** another worker's partial sum: whole steps in an f64 under `exactSums` */
export type PartSum = Float32Array | Float64Array;
export const inbox = new Map<string, PartSum>();
/** T-3373 B: the market's zones its holder composed for a version (`zones`), for a worker holding no market */
export const zonesIn = new Map<number, Float64Array>();
/** T-3373 B stage 6: other holders' `facts`, by `version:key:from` */
export const factsIn = new Map<string, (ClusterFacts | null)[] | number>();
/** T-3373 B: each zone's everyday purposes in the solve in hand's plan (`SplitPlan.cities`), empty without one */
export let planKinds = new Map<CityId, number>();
export function putPlanKinds(v: Map<CityId, number>) { planKinds = v; }
/** T-1607: market parts last solved sharing (their shared periods held by two workers) */
export const sharedParts = new WeakSet<IntercityApi>();
export let pending: SolveJob | null = null;
export function putPending(v: SolveJob | null) { pending = v; }
export let busy = false;
export function putBusy(v: boolean) { busy = v; }
/** the version whose network `api` holds (queries about any other get nulls) */
export let current = -1;
export function putCurrent(v: number) { current = v; }
/** the round each of this worker's periods has reached; -1 before a result, -2 while a stage runs */
export const roundsHeld: number[] = [];
/**
 * What `subSums` answers, taken the moment all this worker's periods have a round, per city and
 * round (T-119). The bubbles ask for it right after a round is published, when this worker is
 * already part way into the next one; the live state would be a mixture of two rounds by then, so
 * the answer is kept from when it was whole.
 */
export const sumsByRound = new Map<string, { mask: number; sums: Float32Array; everyday: Float32Array | null }>();
export type Sums = { mask: number; sums: Float32Array; everyday: Float32Array | null };
/** T-4265: per commute population, the first and the last version it was set on since its layout (station access, its
 * subzones) last changed: bubble sums of any version between map onto its cells as they are now */
export const layoutSpan = new WeakMap<DemandApi, { from: number; to: number }>();
export function layoutAt(a: DemandApi, version: number) {
  const s = layoutSpan.get(a);
  if (s && a.layout_kept()) s.to = version;
  else layoutSpan.set(a, { from: version, to: version });
}
/** T-1904: the kind of day the page shows and the zones whose bubbles it draws (`view`) */
export let viewDay = 0;
export function putViewDay(v: number) { viewDay = v; }
export let viewZones = new Set<CityId>();
export function putViewZones(v: Set<CityId>) { viewZones = v; }
/**
 * A city's bubble sums for `rounds` of a solve, kept for `subSums` and sent unasked with the last
 * round (`kept`: by day, already worked out). The day shown's always, since a day other than a
 * weekday is otherwise read from the live state, which is a round ahead by the time it is asked
 * (T-1904: the average day's bubbles waited a whole round, the cached result's for the final), and
 * T-4265: the page keeps a final's while a whole solve after an edit leaves no worker holding them.
 * The zones on screen the weekday's as well.
 */
export function keepSums(version: number, rounds: number[], id: CityId, a: DemandApi, kept?: Map<number, Sums>, local?: true, quiet?: true) {
  for (const day of sumsDays(id)) {
    const k: Sums = kept?.get(day) ?? sumsNow(id, a, day);
    for (const r of rounds) sumsByRound.set(day === 0 ? `${id}:${r}` : `${id}:${r}:${day}`, k);
    if (quiet) continue;
    const copy = k.sums.slice();
    const extra = k.everyday?.slice() ?? null;
    sendMessage({ kind: "sums", version, round: rounds[rounds.length - 1], city: id, mask: k.mask, sums: copy, everyday: extra, ...(day ? { day } : {}), ...(local ? { local } : {}) }, [copy.buffer, ...(extra ? [extra.buffer] : [])]);
  }
}
export const sumsDays = (id: CityId) => (viewDay !== 0 && viewZones.has(id) ? [0, viewDay] : [viewDay]);
export function sumsNow(id: CityId, a: DemandApi, day: number): Sums {
  return day === 0 ? { mask: a.solved_mask(), sums: a.sub_sums(), everyday: everydayModes(everyday.get(id), 0) }
    : { mask: a.solved_mask(), sums: a.sub_sums_day(day), everyday: everydayModes(everyday.get(id), day) };
}
/** T-2215: six mode blocks per cell with the two No route blocks (trips no way serves, home end
 * and far end, T-2214) after them: the eight blocks every `cellModes`-like answer carries */
export function withNone(modes: Float32Array, none: Float32Array): Float32Array {
  if (!modes.length) return modes;
  const n = modes.length / 6, out = new Float32Array(8 * n);
  out.set(modes);
  if (none.length === 2 * n) out.set(none, 6 * n);
  return out;
}
export const everydayModes = (e: EverydayApi | undefined, day: number) => (e ? withNone(e.cell_modes_day(day), e.cell_unreach_day(-1, day)) : null);
/** the round the solve in hand is working on or last finished */
export let stageRound = -1;
export function putStageRound(v: number) { stageRound = v; }
/** T-327: the round every worker may start, by version and group (a solve marked `barrier` waits
 * for it) */
export let go = { version: -1, group: 0, round: 0 };
export function putGo(v: { version: number; group: number; round: number }) { go = v; }
export const goAllows = (version: number, group: number, round: number) =>
  go.version > version || (go.version === version && (go.group > group || (go.group === group && go.round >= round)));
/** T-402: the solve in hand's dirty clusters by group: a solve with the barrier steps the zone in
 * view's cluster alone through its rounds first, then the rest together. `stageGroup` is the group
 * being solved; `ready` the clusters set up on the network in hand */
export const groupOf = new Map<JobCluster, number>();
export let stageGroup = 0;
export function putStageGroup(v: number) { stageGroup = v; }
export const ready = new Set<JobCluster<Reader>>();
/** the group the city's cluster is solved in (undefined: kept, or in no cluster) */
export const cityGroup = (city: CityId) => { const c = jobClusters.find((c) => c.cities.includes(city)); return c ? groupOf.get(c) : undefined; };
/** a paused round boundary's resume (a `go` or a newer network) */
export let wake: (() => void) | null = null;
export function putWake(v: (() => void) | null) { wake = v; }
export type Population = DemandApi | EverydayApi | IntercityApi;
/** T-4220: a population, or a stand-in for one frozen as on screen (`ShownPop`): what the calls reading figures take */
export type Reader = Population | ShownPop;
/** T-4220: a population's kind, a stand-in's too */
export const kindOf = (p: Reader): ShownPop["kind"] => (p instanceof ShownPop ? p.kind : p instanceof IntercityApi ? "market" : p instanceof EverydayApi ? "everyday" : "commute");
export const isEveryday = (p: Reader): p is EverydayApi | ShownPop => kindOf(p) === "everyday";
/** T-1607: which of a cluster's populations a worker solves a period of: all, the cities' alone
 * (the market's in another worker) or the market's alone */
/** (T-3373 B "held": under `solve.split`, every population this worker holds, with the cluster's others elsewhere) */
export type Side = "all" | "cities" | "market" | "held";
export const onSide = (side: Side, a: Reader) => side === "all" || side === "held" || (side === "market") === (kindOf(a) === "market");
/** T-326: the network in hand's clusters, each with its populations (cities, their everyday
 * layers, the market: the order their loads are added in), and the whole network's route nodes */
/** `pops` in the order their figures are added up; `solveOrder` the same populations in the order
 * they are solved (it changes no figure; set up by kind, `setUpOrder`) */
/** `reuse`: this worker's periods (bit q) kept from the last solve, set when it is set up (T-124) */
/** `part`: the market's part for the cluster's network (T-409), among `pops` */
/** `views`: the network each population is set on (T-756: a city's stations within its reach, the
 * market's the cluster's) and its maps to the whole network's stations and route nodes */
/** (T-4220 `P` Reader: a cluster some of whose populations are stand-ins, for the readers alone: `figures`, `localSolve`) */
export type JobCluster<P extends Reader = Population> = Cluster & { pops: P[]; solveOrder: P[]; reuse: number; part: IntercityApi | Extract<P, ShownPop> | null; views: Map<P, PopView> };
/** T-3373 B stage 6/8: a local solve's or refine's part in the exchange: the cluster's index, this worker's index,
 * per-period market holder (`marketAt`), workers solving locally (`locals`/`localsQ`), holders (`holders`/`holdersQ`),
 * per-population period ownership (`solvesQ`), whether the market's window opens, and the loads' tag */
export interface HeldLocal {
  idx: number;
  me: number;
  market: number | null;
  marketAt: (q: number) => number | null;
  locals: number[];
  localsQ: (q: number) => number[];
  holders: number[];
  holdersQ: (q: number) => number[];
  solvesQ: (a: Reader, q: number) => boolean;
  window: boolean;
  tag: "local" | "refine";
}
/** T-3373 B stage 6: what a cluster's holders agreed for a solve under the split: solved (`dirty`) or kept, kept by
 * noise (T-1862), the periods every holder keeps for a local solve (T-3512), the workers holding some of it (`holders`),
 * and the zones solved locally after an edit (T-1733, T-2188) or refined (T-1609) with the workers solving them (`locals`;
 * the other holders send their frozen loads) and whether the market's window opens (T-1735) */
export interface Agreed { dirty: boolean; noise: boolean; kept: number; holders: number[]; edit?: { zones: CityId[]; window: boolean; locals: number[]; touchedLocals: number[]; intercity: boolean; whole: boolean; en: number }; refine?: { zones: CityId[]; locals: number[] } }
/** T-3373 B: this worker's sum and the other holders', each whole steps (exact sums), so in any order */
export const heldSum = (own: PartSum, others: PartSum[]): Float32Array => {
  if (!(own instanceof Float64Array)) { const t = own.slice(); for (const o of others) for (let k = 0; k < t.length; k++) t[k] += o[k]; return asF32(t); }
  const t = own.slice();
  for (const o of others) addInto(t, o);
  return toF32(t);
};
export const viewOf = (c: JobCluster<Reader>, p: Reader) => c.views.get(p)!;
/** T-1255: a population's boardings per period, on its own route nodes, from its last solve: the
 * free-flow pass's, and the last crowding round's before the cap. */
export const boards = new WeakMap<Reader, { free: (Float32Array | undefined)[]; rounds: (Float32Array | undefined)[] }>();
export const boardsOf = (p: Reader) => {
  let b = boards.get(p);
  if (!b) boards.set(p, (b = { free: [], rounds: [] }));
  return b;
};
/** T-1733: per period and round r, a population's loads as the round after r was priced on (its
 * segment loads, boardings and alightings on its own route nodes, one array; the last round's before
 * the cap), from its last solve. A local solve crowds the touched populations on the others' loads
 * round by round as the whole solve did, so with nothing changed it repeats the whole solve: priced
 * on the others' final loads instead, a 3-round solve with the market frozen took another path and
 * moved lines by 6-16% on all of Japan. */
export const trail = new WeakMap<Reader, (Float32Array | undefined)[][]>();
export function keepTrail(p: Population, q: number, r: number) {
  let t = trail.get(p);
  if (!t) trail.set(p, (t = []));
  const seg = p.seg(q), board = p.board(q), alight = p.alight(q), nr = seg.length, v = new Float32Array(3 * nr);
  v.set(seg); v.set(board.subarray(0, nr), nr); v.set(alight.subarray(0, nr), 2 * nr);
  if (r === 0) t[q] = [];
  (t[q] ??= [])[r] = v;
}
/** T-3512: the trails of the periods in `mask` put back after `disturbed` dropped them (`saved`:
 * each population's trail before), for periods kept with their inputs unchanged */
export function keepTrails(saved: Map<Population, (Float32Array | undefined)[][] | undefined>, mask: number) {
  if (!mask) return;
  for (const [p, was] of saved) {
    if (!was) continue;
    const t = trail.get(p) ?? [];
    for (let q = 0; q < PERIODS.length; q++) if (mask & (1 << q) && was[q] && !t[q]) t[q] = was[q];
    trail.set(p, t);
  }
}
/** T-3512: a population's ms over every round of each period's last whole solve here, its passes alone */
export const passMs = new WeakMap<Population, number[]>();
/** T-3599: a population's ms of each period's pass in each round, as last solved whole here (a round
 * overwritten only by the same round, so a solve cut short leaves the others as they were) */
export const passByRound = new WeakMap<Reader, number[][]>();
export function addPass(p: Population, q: number, round: number, ms: number) {
  let v = passMs.get(p);
  if (!v) passMs.set(p, (v = []));
  v[q] = (round === 0 ? 0 : v[q] ?? 0) + ms;
  let b = passByRound.get(p);
  if (!b) passByRound.set(p, (b = []));
  (b[q] ??= [])[round] = ms;
}
/** T-3599: each crowding round's time over the round before's, roughly (notes/T-3599.md) */
export const ROUND_DECAY = 0.75;
/** T-3599: the expected ms of round `round` of period q over `pops`, from their last passes; null when under
 * half have one. A population with none counts as nothing (after a load on the Asia save 2 of 213 had none,
 * or 212: then only the market, a small share, had one) */
export function passPrior(pops: readonly Reader[], q: number, round: number | "all", rounds: number): number | null {
  let sum = 0, known = 0;
  for (const p of pops) {
    const b = passByRound.get(p)?.[q];
    if (!b) continue;
    let ms = 0;
    if (round === "all") { for (let r = 0; r <= rounds; r++) ms += b[r] ?? b[Math.min(r, b.length - 1)] ?? 0; }
    else ms = b[round] ?? b[b.length - 1] ?? 0;
    sum += ms;
    known++;
  }
  return known && 2 * known >= pops.length ? sum : null;
}
/** T-3512: an edit's touched populations taking this share of their changed periods' passes or more
 * are solved whole at once: a local solve then shows its figures hardly sooner than the whole solve
 * would, and puts the whole solve that much later (the real New York save: New York and its county
 * are about 3/4 of the cluster, local 50 s and whole 70 s, against 70 s whole alone). The shares are
 * timed passes and move with the machine's load: New York's touched 46-79% across runs, all of China's
 * 10-16%, so the line sits in the gap between them, not in New York's spread */
export const LOCAL_SHARE_MAX = 0.35;
/** T-756: whole network route node -> a view's, or -1 (made when first asked) */
const nodeLocals = new WeakMap<PopView, Int32Array>();
export function nodeLocal(v: PopView, nodes: number): Int32Array {
  let m = nodeLocals.get(v);
  if (!m) {
    m = new Int32Array(nodes).fill(-1);
    v.nodeGlobal.forEach((g, k) => (m![g] = k));
    nodeLocals.set(v, m);
  }
  return m;
}
export let jobClusters: JobCluster[] = [];
export function putJobClusters(v: JobCluster[]) { jobClusters = v; }
export let jobNodes = 0;
export function putJobNodes(v: number) { jobNodes = v; }
/** T-326: the cluster `sig` each population holds every one of this worker's periods solved for,
 * to the last round */
export const held = new Map<Population, string>();
/** T-124: per population and period, the cluster's `psig` it holds that period solved for, to the
 * last round, in a solve where every population of the cluster solved it too */
export const heldQ = new Map<Population, string[]>();
/** T-1609: a period solved alone against its cluster's frozen loads (`heldQ` psig plus this), which
 * a later solve may refine against again but never keeps as a whole solve's */
export const LOCAL = "~local"; // i18n-ignore
/** T-3512: the periods of `periods` (bits) every population of c holds solved for c's `psig`, in a whole solve or a
 * local one (`LOCAL`); a stand-in from the snapshot (`ShownPop.psig`) */
export function keptIn(c: JobCluster<Reader>, periods: readonly number[]): number {
  return periods.reduce((m, q) => (c.pops.every((p) => { const h = p instanceof ShownPop ? p.psig(q) : heldQ.get(p)?.[q]; return p.solved_mask() & (1 << q) && (h === c.psig[q] || h === c.psig[q] + LOCAL); }) ? m | (1 << q) : m), 0);
}
/** T-1609: per cluster `sig` and period, the last whole solve's loads before the capacity fit over
 * those after it, where they differ (route nodes of the whole network, the three blocks as `step`'s
 * totals): the frozen loads a local refine crowds on are the populations' capped loads times this */
export const capRatio = new Map<string, ({ idx: Uint32Array; v: Float32Array } | null)[]>();
export function keepCapRatio(sig: string, q: number, before: Float32Array, after: Float32Array) {
  const idx: number[] = [], v: number[] = [];
  for (let k = 0; k < before.length; k++) if (after[k] > 0 && before[k] !== after[k]) { idx.push(k); v.push(before[k] / after[k]); }
  const list = capRatio.get(sig) ?? [];
  capRatio.delete(sig);
  list[q] = idx.length ? { idx: Uint32Array.from(idx), v: Float32Array.from(v) } : null;
  capRatio.set(sig, list);
  while (capRatio.size > 32) capRatio.delete(capRatio.keys().next().value!);
}
/** T-1862: per population, the cluster it holds whole-solved (`sig` and `psig` as `held` and `heldQ`
 * hold them, re-keyed by a keep within noise), its `shape`, and the network it was solved on */
export const heldOn = new WeakMap<Population, { sig: string; psig: string[]; shape: string; net: DemandNetwork }>();
/** T-3753: each city population's multiples of the curve as set (`countryFareScales`), the fares its riders pay */
export const popScales = new WeakMap<Reader, { base: number; rate: number }>();
/** T-1733: the page's `whole` for this version: the edit's local results are shown (and a moment
 * has passed for the next edit), so the whole solve may start */
export let wholeGo = -1;
export function putWholeGo(v: number) { wholeGo = v; }
/** T-4220 stage 8: the last solve whose `whole` came as its plans came in (`early`): none of its local results is shown */
export let wholeEarly = -1;
export function putWholeEarly(v: number) { wholeEarly = v; }
/** T-2188: the page's `endLocal` for this version: every worker's local stage is a city edit's, so each ends the
 * solve at its local results instead of waiting for `whole` */
export let endLocalGo = -1;
export function putEndLocalGo(v: number) { endLocalGo = v; }
/** T-1733: at most this long waiting for `whole` (a worker that never sends its local result) */
export const WHOLE_WAIT_MS = 300_000;
/** T-1733: the network the last solve started on, to map route nodes from it to the next one's */
export type NetIds = { lines: string[]; stations: string[]; lineN: Uint32Array; stops: Uint32Array; tph: Float32Array; times: Float32Array };
/** T-1735, T-4237: per population (a market part or a city), the network (`lastNet`) it holds solved, untouched since:
 * the baseline an edit's class is read against, whether or not its cluster has a market part */
export const marketNet = new Map<Population, NetIds>();
/** T-2188: a network's fare settings the market prices by: the fares, and each line's own multiples and distance fare
 * and each station's fare zone, by id */
export type FareOf = SnapFares;
/** T-2188: per population, the fare settings of the network it holds solved (`marketNet`'s) */
export const marketFare = new Map<Population, FareOf>();
/** T-1733: the view each city population holds every one of its periods solved on, untouched since
 * (a population set on a network again is dropped from it) */
export const cityOn = new Map<Population, PopView>();
/** T-1733: a market part's route nodes on the network now, for the network it holds solved, untouched
 * since; remapped as each solve starts */
export const marketOn = new Map<IntercityApi, Uint32Array>();
/** T-4640: per solved market part, its cluster's `stLocal` and station count on `marketNet`'s network (for `zones_at`) */
export const marketSt = new Map<IntercityApi, { stLocal: Int32Array; n: number }>();
/** T-4640: solved market parts from a superseded composition, kept by their old `marketKey` through an edit's local stage */
export const spareParts = new Map<string, IntercityApi>();
/** T-1607, T-1733: the cities' side of a shared period keeps the market's last loads there (the other
 * worker's), whole-network route nodes, remapped as each solve starts */
export const sharedMkt = new Map<IntercityApi, (PartSum | undefined)[]>();
/** T-1733: the same per round as each was priced on (`trail`), round 0 to the last */
export const sharedTrail = new Map<IntercityApi, (PartSum[] | undefined)[]>();
/** T-4220: per population whose figures are the ones on screen (its result sent, nothing set up since), the cluster it
 * was solved in */
export type ShownIn = { zones: CityId[]; marketKey: string };
export const shownIntact = new WeakMap<Population, ShownIn>();
/** T-4220: a market part's T-1735 window shown with its cluster's last local result (per period, the window's pairs'
 * new loads less their old as `marketBlocks` gives them), on network `ids`; a result of the cluster shown without one
 * drops it */
export const windowShown = new WeakMap<IntercityApi, { ids: NetIds; delta: (Float32Array[] | undefined)[] }>();

export const boxes = new Map<CityId, Box>();
/** T-3373 B: the boxes of the city packs in `cityInfo`, for the page to send to workers not holding them */
export function boxesOf(cityInfo: Record<CityId, number[]>): { boxes: Record<CityId, Box>; kinds: Record<CityId, number> } {
  const out: Record<CityId, Box> = {}, kinds: Record<CityId, number> = {};
  for (const id of Object.keys(cityInfo)) {
    const a = cities.get(id);
    if (!a) continue;
    if (!boxes.has(id)) boxes.set(id, cellBox(a.cell_xy()));
    out[id] = boxes.get(id) ?? null;
    if (!aux) kinds[id] = everyday.get(id)?.purpose_count() ?? 0; // (the aux worker opens no everyday layer)
  }
  return { boxes: out, kinds };
}
/** T-392: the clusters of the last few networks, so a question about a shown result whose cluster
 * this worker still holds is answered at once, whatever else is being solved. `railed`: the network
 * has stations and lines (a population set on it then has subzones). */
/** `markets` (T-1607): the periods whose market this worker solved for it; `split` (T-3373 B): solved under a
 * holding plan, `market` whether this worker held the market in it */
export interface Version { clusters: JobCluster[]; stations: number; railed: boolean; nodes: number; rounds: number; markets: number[]; split?: { market: boolean } }
export const maskOf = (qs: number[]) => qs.reduce((m, q) => m | (1 << q), 0);
export const versions = new Map<number, Version>();
export const KEEP_VERSIONS = 6;
/** every population of the cluster holds its network solved to the last round */
export const isHeld = (c: JobCluster) => c.pops.length > 0 && c.pops.every((p) => held.get(p) === c.sig);
/** T-325, the aux worker: each solving worker's periods as a bit mask, in worker order */
export let groupMasks: number[] = [];
export function putGroupMasks(v: number[]) { groupMasks = v; }
/** T-325, the aux worker: zones open bare, apart from `cities` (a solve never covers these) */
export const bare = new Map<CityId, { a: DemandApi; e: EverydayApi | null; figures: BareFigures }>();

/**
 * Each local cell's 600 m square (the longer-trip market's endpoint sites are built from the same
 * cells, pipeline/intercity.py), and the commuters living and working in each square, so a
 * selection of cells can be turned into the share of every square it holds (T-118). Built once
 * per city on the first longer-trip query.
 */
export interface Squares {
  key: Int32Array;
  total: Map<number, [number, number]>;
}
export const squares = new Map<CityId, Squares>();

/** A zone's place in the world market (T-377: every zone has one). */
export const MARKET_OF: Record<CityId, number> = Object.fromEntries(CITIES.map(c => [c.id, c.place]));
export const CITY_ORDER = new Map(CITIES.map((c, i) => [c.id, i]));

export const newSum = (n: number): PartSum => (exactSums ? new Float64Array(n) : new Float32Array(n));
export const termOf = (x: number, scale = LOAD_SCALE) => (exactSums ? stepOf(x, scale) : x);
export const inOrder = <T>(xs: readonly T[]): readonly T[] => (reverseSums ? xs.slice().reverse() : xs);
/** a sum as the kernel and the results take it: rounded to f32 once */
export const asF32 = (a: PartSum): Float32Array => (a instanceof Float32Array ? a : toF32(a));

/** T-4220 stage 4: the zones a side job solves here (`sideJob`) */
export let asideCities = new Set<CityId>();
export function putAsideCities(v: Set<CityId>) { asideCities = v; }
/** a zone the job in hand solves: a close of it, or an open at another level, waits for the job to end */
export const inHand = (id: CityId) => busy && (jobCities.has(id) || asideCities.has(id));
export let freshCarry = false;
export function putFreshCarry(v: boolean) { freshCarry = v; }

export function sendMessage(msg: FromDemand, transfer: Transferable[] = []) {
  postMessage(msg, { transfer });
}

/**
 * T-1174: a Rust panic (or an allocation the memory cannot grow for) aborts the WASM call as a trap,
 * never unwinding it, so the borrow wasm-bindgen took on the object stays held and every later call
 * on it throws "recursive use of an object". No call here awaits inside WASM, so two calls never
 * overlap: that error always means an earlier call aborted. The instance is then not to be trusted
 * (its allocator may be mid-change too): the worker stops and the page replaces it.
 */
export let dead = false;
export function isPanic(err: unknown): boolean {
  return err instanceof WebAssembly.RuntimeError || (err instanceof Error && /recursive use of an object|null pointer passed to rust|attempted to take ownership of Rust value/.test(err.message));
}
export function died(err: unknown) {
  if (dead) return;
  dead = true;
  let panic = "", memBytes = 0;
  try { panic = last_panic(); memBytes = wasm_memory_bytes(); } catch { /* the instance is past reading */ }
  sendMessage({ kind: "dead", error: String(err), panic, memBytes });
}
/** T-1205: `done`'s peak is its solve's (reset as each job starts) */
export const heap = (): Heap => [wasm_heap_bytes(), wasm_heap_peak(false)];
/** T-1205: the periods the pool dealt this worker when it shrank, taken up between solves; nothing
 * kept is trusted after (a period dealt anew was never solved here) */
export let dealt: Extract<ToDemand, { kind: "periods" }> | null = null;
export function putDealt(v: Extract<ToDemand, { kind: "periods" }> | null) { dealt = v; }
export let solvedOnce = false;
export function putSolvedOnce(v: boolean) { solvedOnce = v; }
export function deal() {
  mine = dealt!.periods;
  mkt = dealt!.markets ?? mine;
  shareMarkets = !!dealt!.share;
  groupMasks = (dealt!.groups ?? []).map((g) => g.reduce((m, q) => m | (1 << q), 0));
  dealt = null;
  held.clear();
  heldQ.clear();
}
/** `debugPanic` (dev server only): the next step of a solve panics */
export let panicInSolve = false;
export function putPanicInSolve(v: boolean) { panicInSolve = v; }
/** T-3781 `debugPanic` "stall" (dev server only): the next step of a solve waits forever, as a stuck period would */
export let stallInSolve = false;
export function putStallInSolve(v: boolean) { stallInSolve = v; }
/** T-2867: `debugPanic`'s `oom`: dies as a failed grow does, with the words of a real one */
export let oomPanic = false;
export function putOomPanic(v: boolean) { oomPanic = v; }
export function oomNow() {
  dead = true;
  let memBytes = 0;
  try { memBytes = wasm_memory_bytes(); } catch { /* the module has not started */ }
  sendMessage({ kind: "dead", error: "RuntimeError: unreachable executed", panic: "out of memory: 57318568 bytes could not be allocated", memBytes }); // i18n-ignore: diagnostics, not shown to players
}
/** `debugPanic` now: a panic swallowed (as a pack's rejection once swallowed one), then the next
 * call on the object finds its borrow held: the pair of errors T-1174 saw, in that order */
export function panicNow() {
  const a = cities.values().next().value ?? bare.values().next().value?.a;
  if (!a) throw new Error("no pack is open");
  try { a.debug_panic(); } catch { /* swallowed */ }
  a.info();
}
export function failed(err: unknown) {
  if (dead) return;
  if (isPanic(err)) died(err);
  else sendMessage({ kind: "failed", error: String(err) });
}

/** T-2729: the mean time of a unit of an edit's solve in each stage, ms, as the last solve that had
 * one found it (0: none yet) */
export const unitMsLast: [number, number] = [0, 0];
/** T-2729: an edit's solve counted in units of like work by stage, 0 the local solve of the zones it
 * touched and 1 the whole solve after: a unit is one period of a cluster's local solve (or local
 * refine), or one round of one period of a cluster's whole solve. Sent as `work` as each unit starts
 * and ends, with the mean unit time so far, so the page can move its bar through the unit in hand. */
export class Work {
  done: [number, number] = [0, 0];
  of: [number, number] = [0, 0];
  private ms: [number, number] = [0, 0];
  private stage: 0 | 1 = 0;
  private t0 = 0;
  /** T-3599: per stage, the expected ms (`passPrior`) of the units planned and not ended that have one,
   * and the size (populations solved) of those that have none */
  private left: [number, number] = [0, 0];
  private blind: [number, number] = [0, 0];
  /** the unit in hand's expected ms, null for none, and its size */
  private cur: number | null = null;
  private curSize = 0;
  /** this solve's units ended by stage, their ms and size: the blind ones' alone once one has ended, so
   * a unit with no expected ms is timed by its size */
  private sized: [number, number] = [0, 0];
  private sizedMs: [number, number] = [0, 0];
  private blindRan: [boolean, boolean] = [false, false];
  /** T-4343: the crowding rounds after the first, apart: the part of `blind` and `viewBlind` they are, the unit in hand being one, and
   * their own ms a population once one has ended (a round's pace is its own: New York's later rounds ran at 0.4 of the first) */
  private blindLate: [number, number] = [0, 0];
  private viewBlindLate: [number, number] = [0, 0];
  private curLate = false;
  private sizedLate: [number, number] = [0, 0];
  private sizedLateMs: [number, number] = [0, 0];
  /** this solve's units with an expected ms ended so far: their ms as run and as expected */
  private ran: [number, number] = [0, 0];
  private ranExp: [number, number] = [0, 0];
  private ranN: [number, number] = [0, 0];
  /** the same as `left` and `blind` for the units before the zone in view's figures are sent (`view`),
   * by stage, and whether the unit in hand is one */
  private viewLeft: [number, number] = [0, 0];
  private viewBlind: [number, number] = [0, 0];
  private curView = false;
  /** the local stage was dropped: every unit of the whole solve counts as before the view's figures */
  private viewAll = false;
  /** the whole solve's units by period: expected ms left, and ended so far as run and as expected (a
   * period's passes after a load can be off by a factor of three for that period alone); the unit in
   * hand's period, -1 for none or a unit of no one period */
  private leftQ = PERIODS.map(() => 0);
  private ranQ = PERIODS.map(() => 0);
  private expQ = PERIODS.map(() => 0);
  private nQ = PERIODS.map(() => 0);
  private curQ = -1;
  /** T-4361, T-4211: units not ended by stage (the unit in hand counts), and those before the view's figures; the time between a
   * unit's end and the next one's begin in the same stage (a cluster's set-up, the market between rounds), which no unit
   * counts: kept as a list per stage so a single outlier gap (e.g. a 2.6 s first-result pause) does not spike `gapLeft` */
  private nLeft: [number, number] = [0, 0];
  private viewNLeft: [number, number] = [0, 0];
  private gaps: [number[], number[]] = [[], []];
  private endedAt = -1;
  private endedStage = -1;
  constructor(readonly version: number) {}
  /** `exp`: the units' expected ms in all, null when they have none (negative units, `exp` too, take
   * back units planned that will not run); `q` the units' period; `size` each one's populations */
  plan(stage: 0 | 1, units: number, exp: number | null, view: boolean, q: number, size: number, late = false) {
    this.of[stage] += units;
    this.nLeft[stage] = Math.max(0, this.nLeft[stage] + units);
    if (view || (this.viewAll && stage === 1)) this.viewNLeft[stage] = Math.max(0, this.viewNLeft[stage] + units);
    if (exp === null) { this.blind[stage] += units * size; if (late) this.blindLate[stage] += units * size; } else this.left[stage] += exp;
    if (view || (this.viewAll && stage === 1)) { if (exp === null) { this.viewBlind[stage] += units * size; if (late) this.viewBlindLate[stage] += units * size; } else this.viewLeft[stage] += exp; }
    if (stage === 1 && q >= 0 && exp !== null) this.leftQ[q] += exp;
  }
  begin(stage: 0 | 1, exp: number | null, view: boolean, q: number, size: number, late = false) {
    this.stage = stage;
    this.cur = exp;
    this.curSize = size;
    this.curLate = late;
    this.curView = view || (this.viewAll && stage === 1);
    this.curQ = stage === 1 ? q : -1;
    this.t0 = performance.now();
    if (this.endedStage === stage) this.gaps[stage].push(Math.max(0, this.t0 - this.endedAt));
    this.send(true);
  }
  /** `ran`: false for a unit that turned out to have nothing to do, whose time says nothing of the pace */
  end(ran = true) {
    const s = this.stage, took = performance.now() - this.t0;
    if (ran) {
      this.ms[s] += took;
      unitMsLast[s] = this.ms[s] / ++this.done[s];
    } else this.done[s]++;
    if (ran && this.curSize > 0 && this.cur === null && this.curLate) {
      this.sizedLate[s] += this.curSize;
      this.sizedLateMs[s] += took;
    } else if (ran && this.curSize > 0 && (this.cur === null || !this.blindRan[s])) {
      if (this.cur === null && !this.blindRan[s]) { this.blindRan[s] = true; this.sized[s] = this.sizedMs[s] = 0; }
      this.sized[s] += this.curSize;
      this.sizedMs[s] += took;
    }
    if (this.cur === null) {
      this.blind[s] = Math.max(0, this.blind[s] - this.curSize);
      if (this.curView) this.viewBlind[s] = Math.max(0, this.viewBlind[s] - this.curSize);
      if (this.curLate) {
        this.blindLate[s] = Math.max(0, this.blindLate[s] - this.curSize);
        if (this.curView) this.viewBlindLate[s] = Math.max(0, this.viewBlindLate[s] - this.curSize);
      }
    } else {
      this.left[s] = Math.max(0, this.left[s] - this.cur);
      if (this.curView) this.viewLeft[s] = Math.max(0, this.viewLeft[s] - this.cur);
      if (ran) { this.ran[s] += took; this.ranExp[s] += this.cur; this.ranN[s]++; }
      const q = this.curQ;
      if (q >= 0) {
        this.leftQ[q] = Math.max(0, this.leftQ[q] - this.cur);
        if (ran) { this.ranQ[q] += took; this.expQ[q] += this.cur; this.nQ[q]++; }
      }
    }
    this.nLeft[s] = Math.max(0, this.nLeft[s] - 1);
    if (this.curView) this.viewNLeft[s] = Math.max(0, this.viewNLeft[s] - 1);
    this.endedAt = performance.now();
    this.endedStage = s;
    this.cur = null;
    this.curSize = 0;
    this.curLate = false;
    this.curView = false;
    this.curQ = -1;
    this.send(false);
  }
  /** the local stage stopped for the whole solve: its units left will not run (nor will the zone in
   * view's local result come: its figures are then the whole solve's) */
  dropLocal() {
    this.of[0] = this.done[0];
    this.left[0] = this.blind[0] = 0;
    this.nLeft[0] = 0;
    this.viewNLeft = [0, this.nLeft[1]];
    this.viewLeft = [0, this.left[1]];
    this.viewBlind = [0, this.blind[1]];
    this.viewAll = true;
    this.send(false);
  }
  send(busy: boolean) {
    // the gaps still to come: each unit after the one in hand at this stage's lower-median gap once two have been timed
    const gapOf = (g: number[]) => {
      if (g.length < 2) return 0;
      const s = g.slice().sort((a, b) => a - b);
      return s[(s.length - 1) >> 1];
    };
    const gapLeft = (n: [number, number], inHand: boolean) => [0, 1].map((s) => gapOf(this.gaps[s]) * Math.max(0, n[s] - (inHand && this.stage === s ? 1 : 0))) as [number, number];
    sendMessage({ kind: "work", version: this.version, stage: this.stage, busy, done: [...this.done], of: [...this.of], unitMs: [...unitMsLast], left: [...this.left], blind: [...this.blind], cur: busy ? this.cur : null, curSize: busy ? this.curSize : 0, sizeMs: [0, 1].map((s) => (this.sized[s] > 0 ? this.sizedMs[s] / this.sized[s] : 0)) as [number, number], blindLate: [...this.blindLate], viewBlindLate: [...this.viewBlindLate], curLate: busy && this.curLate, sizeMsLate: [0, 1].map((s) => (this.sizedLate[s] > 0 ? this.sizedLateMs[s] / this.sizedLate[s] : 0)) as [number, number], sizedLate: [...this.sizedLate], ran: [...this.ran], ranExp: [...this.ranExp], ranN: [...this.ranN], viewLeft: [...this.viewLeft], viewBlind: [...this.viewBlind], curView: busy && this.curView, leftQ: [...this.leftQ], ranQ: [...this.ranQ], expQ: [...this.expQ], nQ: [...this.nQ], curQ: busy ? this.curQ : -1, gapLeft: gapLeft(this.nLeft, busy), viewGapLeft: gapLeft(this.viewNLeft, busy && this.curView) });
  }
}
export let work: Work | null = null;
export function putWork(v: Work | null) { work = v; }

/** Yield to the event loop so a waiting message (a newer network) is delivered. */
export async function yieldNow(): Promise<void> {
  await new Promise<void>((resolve) => {
    const ch = new MessageChannel();
    ch.port1.onmessage = () => resolve();
    ch.port2.postMessage(0);
  });
}
