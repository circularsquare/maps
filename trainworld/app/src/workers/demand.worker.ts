// Shared-world demand worker (T-116/T-117). Owns the zones' local commutes and
// the separate regional market. Each assigned period
// advances all populations from one frozen total load vector at every crowding round.
// Network messages supersede work between populations; queries require the same
// version AND refinement round across all this worker's periods; one marked `wait` about a round
// not reached yet is answered when it is (T-327).
//
// Packs open as they arrive (T-149): `init` starts the WASM (and may carry packs), each `open`
// adds city packs or the regional market. A solve covers the cities open when it starts.
//
// One worker of the pool has no periods (`aux`, T-119): it only sets the network up. It is never
// busy, so the questions that need no period's result (the cells, a bubble's commuters by mode
// from the sums it is handed) are answered at once, not after a busy worker's current pass.
//
// T-325: the aux worker also holds the zones no station reaches, opened `bare`: their commute and
// everyday layers on an empty network, solved once for every period with no rail. Their bubbles
// and city figures come from there; no solve covers them, and no solving worker opens them, except
// on a phone (T-4103, `bareToo`), whose one solving worker is the aux worker too and answers between populations.
//
// T-301: `close` frees packs (and the market) the page no longer needs; one the solve in hand
// covers goes when that solve ends.

import init, { DemandApi, EverydayApi, IntercityApi, MarketPacks, airport_visitors, day_factors, demand_periods, everyday_warm_up, last_panic, release_skims, set_heap_step, trip_length_edges, wasm_heap_bytes, wasm_heap_peak, wasm_memory_bytes } from "../wasm/demand/sim"; // demand only (T-051)
import { shareCode } from "../game/corridorShares";
import { CITIES, REGISTRY, cityById, cityToMarket, cityToWorld, lonLatToCity, marketWorld, setWorldFrame, widenBox, worldToCity, worldToLonLat, zoneBox, type CityId } from "../game/cities";
import { loadAttractions, setAttractions, type Attraction } from "../game/attractions";
import { initWasm } from "./wasmInit";
import { EVERYDAY_KEYS, EVERYDAY_NAMES } from "../game/purposes";
import { PERIODS, TIMES_PER_STOP } from "../game/periods";
import { DEMAND_DAYS } from "../game/days";
import { curveKnots, scaledKnots, transferFare } from "../game/fareCurve";
import { countryFareScales, faresIn, marketFareFactors, roundedDefault } from "../game/fareDefault";
import { demandZones } from "../game/fareZones";
import { fareFactors, fareScale, fareWeight, marketFareWeight } from "../game/income";
import type { CorridorBook, CorridorRows } from "../game/demand";
import { ALL_PERIODS, arriveOf, comeMax, MARKET_POP, MARKET_QUERIES, MARKET_TRIP_LAYOUT, TRIP_LAYOUT, type SplitPlan, type QueryKind, type BareFigures, type ClusterFacts, type ExactParts, type SelSquares, type DemandNetwork, type FromDemand, type Heap, type MarketPack, type MarketRows, type OpenRejected, type ToDemand } from "./demandProtocol";
import { addIntercity } from "./demandSums";
import { CRUSH_SCALE, FARE_SCALE, LOAD_SCALE, addInto, stepOf, toF32 } from "./exactSum";
import { VIEW_TOLERANCE, sameView } from "./demandView";
import { cellBox, cityReach, clusterView, reachView, splitClusters, type Box, type Cluster, type PopView } from "./demandClusters";
import { ASIDE_MAX_ZONES, SNAP_MAX_BYTES, ShownPop, type AsideAnswer, type AsideRefusal, type AsideShown, type SnapFares, type SnapIds, type SnapOn, type SnapPeriod, type SnapPop, type Snapshot } from "./demandShown";

/** WASM started (and the market opened if `init` carried it): `open` and solves wait for this. */
let started = false;
/** init and open in arrival order, each after the one before (T-149: packs arrive one by one) */
let opening: Promise<void> = Promise.resolve();
let aux = false;
/** T-4103: a solving worker that is the aux worker too (a phone's pool): it holds the zones open bare */
let bareToo = false;
let warmed = false;
const cities = new Map<CityId, DemandApi>();
/** the cities the network in hand was set on (`current`'s job): only these answer queries */
let jobCities = new Set<CityId>();
const everyday = new Map<CityId, EverydayApi>();
/** T-377: the zones' market packs open here, and `intercity` the market composed of all of them
 * (composed again whenever one opens or closes); it answers every question's all-mode part */
let marketPacks: MarketPacks | null = null;
/** T-776: the world market's rows until `marketPacks` is made from them */
let marketRows: MarketRows | null = null;
/** T-279: the routed drives that came with them, and (T-4199) the corridor file */
let marketDrives: Uint8Array | null = null;
let corridorFile: Uint8Array | null = null;
/** T-4632: the border table `marketPacks` composes with (`DemandNetwork.borders`, "" for none), and the newest the page
 * sent, which a `marketPacks` made later takes before its first composition */
let bordersHeld = "", bordersWanted = "";
let intercity: IntercityApi | null = null;
/** T-409: the market's parts by `Cluster.marketKey`, one per cluster the market reaches, each on its
 * cluster's network alone (`IntercityApi.beside`). A part keeps the composition it was made from
 * while its key lasts (its zones' packs are in it); a part whose key is gone is reused for a new
 * key when it is of the newest composition, the rest are freed */
const marketParts = new Map<string, IntercityApi>();
/** the market's open 6 km zones' world ids and boxes (`IntercityApi.zone_boxes`), which its
 * clusters are joined by */
let marketZones: Float64Array | null = null;
let mine: number[] = [];
/** T-1607: the periods whose market this worker solves in a solve with the barrier, when `share`
 * (the pool sets some market apart from its period's cities, which stay in `mine`) */
let mkt: number[] = [];
let shareMarkets = false;
/** T-3373 B stage 2 (`init.exactSum`): sums across populations in whole steps (`exactSum.ts`); then every
 * partial another worker adds to (`inbox`, `sharedMkt`, `sharedTrail`, a part's `exact`) is a Float64Array.
 * `reverseSums` (dev): the populations of every such sum taken in reverse order, to show the order changes nothing */
let exactSums = false, reverseSums = false;
/** the periods the solve in hand has this worker solve anything of: `mine`, and with `share` `mkt` */
let units: number[] = [];
/** T-1607: the other side's loads of a shared period, by `${version}:${cluster}:${period}:${round}` */
/** another worker's partial sum: whole steps in an f64 under `exactSums` */
type PartSum = Float32Array | Float64Array;
const inbox = new Map<string, PartSum>();
/** T-3373 B: the market's zones its holder composed for a version (`zones`), for a worker holding no market */
const zonesIn = new Map<number, Float64Array>();
/** T-3373 B stage 6: other holders' `facts`, by `version:key:from` */
const factsIn = new Map<string, (ClusterFacts | null)[] | number>();
/** T-3373 B: each zone's everyday purposes in the solve in hand's plan (`SplitPlan.cities`), empty without one */
let planKinds = new Map<CityId, number>();
/** T-1607: market parts last solved sharing (their shared periods held by two workers) */
const sharedParts = new WeakSet<IntercityApi>();
let pending: Extract<ToDemand, { kind: "solve" }> | null = null;
let busy = false;
/** the version whose network `api` holds (queries about any other get nulls) */
let current = -1;
/** the round each of this worker's periods has reached; -1 before a result, -2 while a stage runs */
const roundsHeld: number[] = [];
/**
 * What `subSums` answers, taken the moment all this worker's periods have a round, per city and
 * round (T-119). The bubbles ask for it right after a round is published, when this worker is
 * already part way into the next one; the live state would be a mixture of two rounds by then, so
 * the answer is kept from when it was whole.
 */
const sumsByRound = new Map<string, { mask: number; sums: Float32Array; everyday: Float32Array | null }>();
type Sums = { mask: number; sums: Float32Array; everyday: Float32Array | null };
/** T-4265: per commute population, the first and the last version it was set on since its layout (station access, its
 * subzones) last changed: bubble sums of any version between map onto its cells as they are now */
const layoutSpan = new WeakMap<DemandApi, { from: number; to: number }>();
function layoutAt(a: DemandApi, version: number) {
  const s = layoutSpan.get(a);
  if (s && a.layout_kept()) s.to = version;
  else layoutSpan.set(a, { from: version, to: version });
}
/** T-1904: the kind of day the page shows and the zones whose bubbles it draws (`view`) */
let viewDay = 0;
let viewZones = new Set<CityId>();
/**
 * A city's bubble sums for `rounds` of a solve, kept for `subSums` and sent unasked with the last
 * round (`kept`: by day, already worked out). The day shown's always, since a day other than a
 * weekday is otherwise read from the live state, which is a round ahead by the time it is asked
 * (T-1904: the average day's bubbles waited a whole round, the cached result's for the final), and
 * T-4265: the page keeps a final's while a whole solve after an edit leaves no worker holding them.
 * The zones on screen the weekday's as well.
 */
function keepSums(version: number, rounds: number[], id: CityId, a: DemandApi, kept?: Map<number, Sums>, local?: true, quiet?: true) {
  for (const day of sumsDays(id)) {
    const k: Sums = kept?.get(day) ?? sumsNow(id, a, day);
    for (const r of rounds) sumsByRound.set(day === 0 ? `${id}:${r}` : `${id}:${r}:${day}`, k);
    if (quiet) continue;
    const copy = k.sums.slice();
    const extra = k.everyday?.slice() ?? null;
    sendMessage({ kind: "sums", version, round: rounds[rounds.length - 1], city: id, mask: k.mask, sums: copy, everyday: extra, ...(day ? { day } : {}), ...(local ? { local } : {}) }, [copy.buffer, ...(extra ? [extra.buffer] : [])]);
  }
}
/** the kinds of day a city's bubble sums are sent for (`keepSums`) */
const sumsDays = (id: CityId) => (viewDay !== 0 && viewZones.has(id) ? [0, viewDay] : [viewDay]);
/** a city's bubble sums on kind of day `day` as its populations stand */
function sumsNow(id: CityId, a: DemandApi, day: number): Sums {
  return day === 0 ? { mask: a.solved_mask(), sums: a.sub_sums(), everyday: everydayModes(everyday.get(id), 0) }
    : { mask: a.solved_mask(), sums: a.sub_sums_day(day), everyday: everydayModes(everyday.get(id), day) };
}
/** T-2215: six mode blocks per cell with the two No route blocks (trips no way serves, home end
 * and far end, T-2214) after them: the eight blocks every `cellModes`-like answer carries */
function withNone(modes: Float32Array, none: Float32Array): Float32Array {
  if (!modes.length) return modes;
  const n = modes.length / 6, out = new Float32Array(8 * n);
  out.set(modes);
  if (none.length === 2 * n) out.set(none, 6 * n);
  return out;
}
/** an everyday layer's legs per cell on a kind of day, eight blocks (`withNone`); null without one */
const everydayModes = (e: EverydayApi | undefined, day: number) => (e ? withNone(e.cell_modes_day(day), e.cell_unreach_day(-1, day)) : null);
/** the round the solve in hand is working on or last finished */
let stageRound = -1;
/** T-327: questions marked `wait` about a round (or version) this worker has not reached yet,
 * answered the moment it has, before it starts the next round */
let waiting: Query[] = [];
type Query = Exclude<ToDemand, { kind: "init" | "open" | "solve" | "go" | "whole" | "endLocal" | "close" | "corridorsAgain" | "rows" | "debugPanic" | "attractions" | "periods" | "first" | "view" | "loads" | "zones" | "facts" | "aside" }>;
/** T-327: the round every worker may start, by version and group (a solve marked `barrier` waits
 * for it) */
let go = { version: -1, group: 0, round: 0 };
const goAllows = (version: number, group: number, round: number) =>
  go.version > version || (go.version === version && (go.group > group || (go.group === group && go.round >= round)));
/** T-402: the solve in hand's dirty clusters by group: a solve with the barrier steps the zone in
 * view's cluster alone through its rounds first, then the rest together. `stageGroup` is the group
 * being solved; `ready` the clusters set up on the network in hand */
const groupOf = new Map<JobCluster, number>();
let stageGroup = 0;
const ready = new Set<JobCluster<Reader>>();
/** the group the city's cluster is solved in (undefined: kept, or in no cluster) */
const cityGroup = (city: CityId) => { const c = jobClusters.find((c) => c.cities.includes(city)); return c ? groupOf.get(c) : undefined; };
/** `day_factors()`, read once */
let dayTable: ReturnType<typeof day_factors> | null = null;
/** a paused round boundary's resume (a `go` or a newer network) */
let wake: (() => void) | null = null;
/** the questions whose answer reads the periods' state at a round (the others read none) */
const BY_ROUND = new Set<Query["kind"]>(["station", "flowRail", "purposes", "icSel", "icStation", "transfers", "trip", "icTrip", "tripLengths", "airLegs", "regLegs", "icEveryday", "icZone"]);
type Population = DemandApi | EverydayApi | IntercityApi;
/** T-4220: a population, or a stand-in for one frozen as on screen (`ShownPop`): what the calls reading figures take */
type Reader = Population | ShownPop;
/** T-4220: a population's kind, a stand-in's too */
const kindOf = (p: Reader): ShownPop["kind"] => (p instanceof ShownPop ? p.kind : p instanceof IntercityApi ? "market" : p instanceof EverydayApi ? "everyday" : "commute");
const isEveryday = (p: Reader): p is EverydayApi | ShownPop => kindOf(p) === "everyday";
/** T-1607: which of a cluster's populations a worker solves a period of: all, the cities' alone
 * (the market's in another worker) or the market's alone */
/** (T-3373 B "held": under `solve.split`, every population this worker holds, with the cluster's others elsewhere) */
type Side = "all" | "cities" | "market" | "held";
const onSide = (side: Side, a: Reader) => side === "all" || side === "held" || (side === "market") === (kindOf(a) === "market");
/** T-326: the network in hand's clusters, each with its populations (cities, their everyday
 * layers, the market: the order their loads are added in), and the whole network's route nodes */
/** `pops` in the order their figures are added up; `solveOrder` the same populations in the order
 * they are solved (it changes no figure; set up by kind, `setUpOrder`) */
/** `reuse`: this worker's periods (bit q) kept from the last solve, set when it is set up (T-124) */
/** `part`: the market's part for the cluster's network (T-409), among `pops` */
/** `views`: the network each population is set on (T-756: a city's stations within its reach, the
 * market's the cluster's) and its maps to the whole network's stations and route nodes */
/** (T-4220 `P` Reader: a cluster some of whose populations are stand-ins, for the readers alone: `figures`, `localSolve`) */
type JobCluster<P extends Reader = Population> = Cluster & { pops: P[]; solveOrder: P[]; reuse: number; part: IntercityApi | Extract<P, ShownPop> | null; views: Map<P, PopView> };
/** T-3373 B stage 6/8: a local solve's or refine's part in the exchange: the cluster's index, this worker's index,
 * per-period market holder (`marketAt`), workers solving locally (`locals`/`localsQ`), holders (`holders`/`holdersQ`),
 * per-population period ownership (`solvesQ`), whether the market's window opens, and the loads' tag */
interface HeldLocal {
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
interface Agreed { dirty: boolean; noise: boolean; kept: number; holders: number[]; edit?: { zones: CityId[]; window: boolean; locals: number[]; touchedLocals: number[]; intercity: boolean; whole: boolean; en: number }; refine?: { zones: CityId[]; locals: number[] } }
/** T-3373 B: this worker's sum and the other holders', each whole steps (exact sums), so in any order */
const heldSum = (own: PartSum, others: PartSum[]): Float32Array => {
  if (!(own instanceof Float64Array)) { const t = own.slice(); for (const o of others) for (let k = 0; k < t.length; k++) t[k] += o[k]; return asF32(t); }
  const t = own.slice();
  for (const o of others) addInto(t, o);
  return toF32(t);
};
const viewOf = (c: JobCluster<Reader>, p: Reader) => c.views.get(p)!;
/** T-1255: a population's boardings per period, on its own route nodes, from its last solve: the
 * free-flow pass's, and the last crowding round's before the cap. */
const boards = new WeakMap<Reader, { free: (Float32Array | undefined)[]; rounds: (Float32Array | undefined)[] }>();
const boardsOf = (p: Reader) => {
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
const trail = new WeakMap<Reader, (Float32Array | undefined)[][]>();
function keepTrail(p: Population, q: number, r: number) {
  let t = trail.get(p);
  if (!t) trail.set(p, (t = []));
  const seg = p.seg(q), board = p.board(q), alight = p.alight(q), nr = seg.length, v = new Float32Array(3 * nr);
  v.set(seg); v.set(board.subarray(0, nr), nr); v.set(alight.subarray(0, nr), 2 * nr);
  if (r === 0) t[q] = [];
  (t[q] ??= [])[r] = v;
}
/** T-3512: the trails of the periods in `mask` put back after `disturbed` dropped them (`saved`:
 * each population's trail before), for periods kept with their inputs unchanged */
function keepTrails(saved: Map<Population, (Float32Array | undefined)[][] | undefined>, mask: number) {
  if (!mask) return;
  for (const [p, was] of saved) {
    if (!was) continue;
    const t = trail.get(p) ?? [];
    for (let q = 0; q < PERIODS.length; q++) if (mask & (1 << q) && was[q] && !t[q]) t[q] = was[q];
    trail.set(p, t);
  }
}
/** T-3512: a population's ms over every round of each period's last whole solve here, its passes alone */
const passMs = new WeakMap<Population, number[]>();
/** T-3599: a population's ms of each period's pass in each round, as last solved whole here (a round
 * overwritten only by the same round, so a solve cut short leaves the others as they were) */
const passByRound = new WeakMap<Reader, number[][]>();
function addPass(p: Population, q: number, round: number, ms: number) {
  let v = passMs.get(p);
  if (!v) passMs.set(p, (v = []));
  v[q] = (round === 0 ? 0 : v[q] ?? 0) + ms;
  let b = passByRound.get(p);
  if (!b) passByRound.set(p, (b = []));
  (b[q] ??= [])[round] = ms;
}
/** T-3599: each crowding round's time over the round before's, roughly (notes/T-3599.md) */
const ROUND_DECAY = 0.75;
/** T-3599: the expected ms of round `round` of period q over `pops`, from their last passes; null when under
 * half have one. A population with none counts as nothing (after a load on the Asia save 2 of 213 had none,
 * or 212: then only the market, a small share, had one) */
function passPrior(pops: readonly Reader[], q: number, round: number | "all", rounds: number): number | null {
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
const LOCAL_SHARE_MAX = 0.35;
/** T-756: whole network route node -> a view's, or -1 (made when first asked) */
const nodeLocals = new WeakMap<PopView, Int32Array>();
function nodeLocal(v: PopView, nodes: number): Int32Array {
  let m = nodeLocals.get(v);
  if (!m) {
    m = new Int32Array(nodes).fill(-1);
    v.nodeGlobal.forEach((g, k) => (m![g] = k));
    nodeLocals.set(v, m);
  }
  return m;
}
let jobClusters: JobCluster[] = [];
let jobNodes = 0;
/** T-326: the cluster `sig` each population holds every one of this worker's periods solved for,
 * to the last round */
const held = new Map<Population, string>();
/** T-124: per population and period, the cluster's `psig` it holds that period solved for, to the
 * last round, in a solve where every population of the cluster solved it too */
const heldQ = new Map<Population, string[]>();
/** T-1609: a period solved alone against its cluster's frozen loads (`heldQ` psig plus this), which
 * a later solve may refine against again but never keeps as a whole solve's */
const LOCAL = "~local"; // i18n-ignore
/** T-3512: the periods of `periods` (bits) every population of c holds solved for c's `psig`, in a whole solve or a
 * local one (`LOCAL`); a stand-in from the snapshot (`ShownPop.psig`) */
function keptIn(c: JobCluster<Reader>, periods: readonly number[]): number {
  return periods.reduce((m, q) => (c.pops.every((p) => { const h = p instanceof ShownPop ? p.psig(q) : heldQ.get(p)?.[q]; return p.solved_mask() & (1 << q) && (h === c.psig[q] || h === c.psig[q] + LOCAL); }) ? m | (1 << q) : m), 0);
}
/** T-1609: per cluster `sig` and period, the last whole solve's loads before the capacity fit over
 * those after it, where they differ (route nodes of the whole network, the three blocks as `step`'s
 * totals): the frozen loads a local refine crowds on are the populations' capped loads times this */
const capRatio = new Map<string, ({ idx: Uint32Array; v: Float32Array } | null)[]>();
function keepCapRatio(sig: string, q: number, before: Float32Array, after: Float32Array) {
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
const heldOn = new WeakMap<Population, { sig: string; psig: string[]; shape: string; net: DemandNetwork }>();
/** T-3753: each city population's multiples of the curve as set (`countryFareScales`), the fares its riders pay */
const popScales = new WeakMap<Reader, { base: number; rate: number }>();
/** T-1862: the settle moves lines no edit touched by float noise (0.12 s and 0.08% seen, T-1850);
 * one train on a line of under 500 an hour is past 0.2%. Span is compared exactly */
const NOISE_RUN_S = 0.5;
const NOISE_TRAINS = 0.002;
/** T-1862: run times and trains an hour of `now` within noise of `was` (same shape), span and gaps (T-4514) the same */
function withinNoise(was: DemandNetwork, now: DemandNetwork): boolean {
  const s0 = was.span ?? new Float32Array(0), s1 = now.span ?? new Float32Array(0);
  if (was.times.length !== now.times.length || was.tph.length !== now.tph.length || s0.length !== s1.length) return false;
  for (let k = 0; k < s0.length; k++) if (s0[k] !== s1[k]) return false;
  const g0 = was.gaps ?? new Float32Array(0), g1 = now.gaps ?? new Float32Array(0);
  if (g0.length !== g1.length) return false;
  for (let k = 0; k < g0.length; k++) if (g0[k] !== g1[k]) return false;
  for (let k = 0; k < was.times.length; k++) if (!(Math.abs(was.times[k] - now.times[k]) <= NOISE_RUN_S)) return false;
  for (let k = 0; k < was.tph.length; k++) if (!(Math.abs(was.tph[k] - now.tph[k]) <= NOISE_TRAINS * Math.abs(was.tph[k]))) return false;
  return true;
}
/** T-1733: the page's `whole` for this version: the edit's local results are shown (and a moment
 * has passed for the next edit), so the whole solve may start */
let wholeGo = -1;
/** T-4220 stage 8: the last solve whose `whole` came as its plans came in (`early`): none of its local results is shown */
let wholeEarly = -1;
/** T-2188: the page's `endLocal` for this version: every worker's local stage is a city edit's, so each ends the
 * solve at its local results instead of waiting for `whole` */
let endLocalGo = -1;
/** T-1733: at most this long waiting for `whole` (a worker that never sends its local result) */
const WHOLE_WAIT_MS = 300_000;
/** T-1733: a route node with no counterpart in the network now (a write there is dropped) */
const NONE = 0xffffffff;
/** T-1733: the network the last solve started on, to map route nodes from it to the next one's */
type NetIds = { lines: string[]; stations: string[]; lineN: Uint32Array; stops: Uint32Array; tph: Float32Array; times: Float32Array };
let lastNet: NetIds | null = null;
/** T-2624: the network the solve before this one started on */
let netBefore: NetIds | null = null;
/**
 * T-2624: the periods of `mine` in the order a local solve takes them: those whose trains an hour changed on one of
 * `lines` (indices into `b`'s) since network `a`, then the rest, each in period order. An edit's trains can change
 * nothing at a level (a line at its most trains an hour at high demand: Seoul's Line 1a, 48 to 49 trains) and
 * those periods' figures then barely move, so they go last, and with the last message (`quiet`). Period order
 * where every period or none changed, or a line is new or its stops changed (every period changed).
 */
function localOrder(lines: ArrayLike<number>, a: NetIds | null, b: NetIds | null): { periods: number[]; quiet: Set<number> } {
  const none = { periods: mine, quiet: new Set<number>() };
  if (!a || !b) return none;
  const P = PERIODS.length, lineA = new Map(a.lines.map((id, l) => [id, l]));
  const offs = (n: Uint32Array) => { const o = [0]; for (const v of n) o.push(o[o.length - 1] + v); return o; };
  const oa = offs(a.lineN), ob = offs(b.lineN), moved = PERIODS.map(() => false);
  for (let i = 0; i < lines.length; i++) {
    const lb = lines[i], la = lineA.get(b.lines[lb]);
    if (la === undefined || a.lineN[la] !== b.lineN[lb]) return none;
    for (let k = 0; k < b.lineN[lb]; k++) if (a.stations[a.stops[oa[la] + k]] !== b.stations[b.stops[ob[lb] + k]]) return none;
    for (let q = 0; q < P; q++) { const x = a.tph[P * la + q], y = b.tph[P * lb + q]; if (!(Math.abs(x - y) <= NOISE_TRAINS * Math.abs(x))) moved[q] = true; }
  }
  const first = mine.filter((q) => moved[q]), rest = mine.filter((q) => !moved[q]);
  return first.length && rest.length ? { periods: [...first, ...rest], quiet: new Set(rest) } : none;
}
/** T-1735, T-4237: per population (a market part or a city), the network (`lastNet`) it holds solved, untouched since:
 * the baseline an edit's class is read against, whether or not its cluster has a market part */
const marketNet = new Map<Population, NetIds>();
/** T-2188: a network's fare settings the market prices by: the fares, and each line's own multiples and distance fare
 * and each station's fare zone, by id */
type FareOf = SnapFares;
function fareOf(n: DemandNetwork, ids: NetIds): FareOf {
  const lines = new Map<string, string>(), stations = new Map<string, number>();
  let o = 0;
  ids.lines.forEach((id, l) => { const k = 2 * o; lines.set(id, `${n.fareW?.[k] ?? 1},${n.baseW?.[k] ?? 1},${n.fzDist?.[k] ?? 0}`); o += n.lineN[l]; });
  if (n.fz) ids.stations.forEach((id, k) => stations.set(id, n.fz![k]));
  return { fare: JSON.stringify(n.fare), lines, stations };
}
/** T-2188: `b` prices a line or station both networks have otherwise than `a` (a fare edit) */
function faresMoved(a: FareOf, b: FareOf): boolean {
  if (a.fare !== b.fare) return true;
  for (const [id, v] of b.lines) { const w = a.lines.get(id); if (w !== undefined && w !== v) return true; }
  for (const [id, v] of b.stations) { const w = a.stations.get(id); if (w !== undefined && w !== v) return true; }
  return false;
}
/** T-2188: per population, the fare settings of the network it holds solved (`marketNet`'s) */
const marketFare = new Map<Population, FareOf>();
/** T-1733: the view each city population holds every one of its periods solved on, untouched since
 * (a population set on a network again is dropped from it) */
const cityOn = new Map<Population, PopView>();
/** T-1733: a market part's route nodes on the network now, for the network it holds solved, untouched
 * since; remapped as each solve starts */
const marketOn = new Map<IntercityApi, Uint32Array>();
/** T-1607, T-1733: the cities' side of a shared period keeps the market's last loads there (the other
 * worker's), whole-network route nodes, remapped as each solve starts */
const sharedMkt = new Map<IntercityApi, (PartSum | undefined)[]>();
/** T-1733: the same per round as each was priced on (`trail`), round 0 to the last */
const sharedTrail = new Map<IntercityApi, (PartSum[] | undefined)[]>();
/** T-1733: route node of network `a` -> route node of network `b` (-1: none), by line id and stop
 * station id (the k-th visit of a station on a run to the k-th) */
function nodeMap(a: NonNullable<typeof lastNet>, b: NonNullable<typeof lastNet>): Int32Array {
  const out = new Int32Array(2 * a.stops.length).fill(-1);
  const at = new Map<string, [number, number]>();
  let o = 0;
  b.lines.forEach((id, l) => { at.set(id, [o, b.lineN[l]]); o += b.lineN[l]; });
  let oa = 0;
  a.lines.forEach((id, l) => {
    const n = a.lineN[l], hit = at.get(id);
    if (hit) {
      const [ob, nb] = hit;
      for (let dir = 0; dir < 2; dir++) {
        const where = new Map<string, number>(), seen = new Map<string, number>();
        for (let j = 0; j < nb; j++) {
          const s = b.stations[b.stops[ob + (dir ? nb - 1 - j : j)]], k = seen.get(s) ?? 0;
          seen.set(s, k + 1);
          where.set(`${s}#${k}`, j);
        }
        seen.clear();
        for (let i = 0; i < n; i++) {
          const s = a.stations[a.stops[oa + (dir ? n - 1 - i : i)]], k = seen.get(s) ?? 0;
          seen.set(s, k + 1);
          const j = where.get(`${s}#${k}`);
          if (j !== undefined) out[2 * oa + dir * n + i] = 2 * ob + dir * nb + j;
        }
      }
    }
    oa += n;
  });
  return out;
}
/** T-1735: a window's reach by rail from the stations an edit changed, at most (`set_window`); the
 * stations it may hold bound it first on a big market */
const WINDOW_REACH_MIN = 180;
/** T-1735: the most of the market's searched stations a window holds, or `WINDOW_FLOOR` stations
 * (`set_window`). Its pass costs about that share of a whole pass, and the local solve two such
 * passes a period (all of Japan's new 675 km express at free flow: 83% of its market riders at 8%,
 * 88% at 10%); a search costs less on a smaller network, and China's longer trips come to an express
 * from further round its stops (a 2,400 km one: 22% of them at 9%, 89% at half its stations) */
const WINDOW_SHARE = 0.09;
const WINDOW_FLOOR = 800;
/** T-1735: an edit whose longest changed run (`editedStations`' `minutes`) is shorter leaves the
 * market frozen: a city line's market riders are a few percent of its riders (China's new metro
 * lines 1.5-2%), and the window's market set on the network was most of China's local solve.
 * T-3600: except a line switched on or off (`switched`), whose zones' pairs are solved in the window
 * with no reach beyond them: five Kaohsiung feeders switched on moved the intercity lines by 7-16% */
const WINDOW_EDIT_MIN = 20;
/** T-2188: an edit is an intercity one, its solve going on to the whole solve, when against the network the market
 * last solved on it changes the market's fares (`faresMoved`), switches a line on or off (`switched`), adds or drops a
 * stop on a run of `WINDOW_EDIT_MIN` or more, or moves a line's run time end to end by this many minutes or more (a
 * faster or slower line). A train-count
 * edit moves run times only here and there (dwell, trains on shared track): 0.2-1.5 minutes on the Asia save's lines,
 * which would otherwise open a window, and a whole solve, for a city line (notes/T-2188.md) */
const RUN_SHIFT_MIN = 3;
/** T-1735: the stations network `b` changed from `a` (a stop added or dropped there, or a hop's run
 * time changed, or, T-3600, every station of a line whose trains at some level went to or from none),
 * as masks over `b`'s and `a`'s stations; `map` is `nodeMap(a, b)`; `switched`: such a line.
 * `minutes`: the longest run between a line's first and last changed stops, the window's reach (a
 * pair goes out of its way for a new service only about as far as the service itself goes) */
function editedStations(a: NonNullable<typeof lastNet>, b: NonNullable<typeof lastNet>, map: Int32Array): { now: Uint8Array; was: Uint8Array; minutes: number; switched: boolean; stopMinutes: number; shift: number } {
  const now = new Uint8Array(b.stations.length), was = new Uint8Array(a.stations.length);
  const atB = new Map(b.stations.map((id, k) => [id, k]));
  const offs = (n: Uint32Array) => { const o = [0]; for (const v of n) o.push(o[o.length - 1] + v); return o; };
  const oa = offs(a.lineN), ob = offs(b.lineN);
  // a route node's stop, by its place in the line's two runs
  const stopOf = (n: Uint32Array, o: number[], l: number, k: number) => { const len = n[l], i = k - 2 * o[l]; return o[l] + (i < len ? i : 2 * len - 1 - i); };
  const lineOf = (o: number[], k: number) => { let lo = 0, hi = o.length - 2; while (lo < hi) { const m = (lo + hi + 1) >> 1; if (2 * o[m] <= k) lo = m; else hi = m - 1; } return lo; };
  const hit = new Uint8Array(2 * b.stops.length);
  // per line, the first and last stop changed (indices into `stops`), each network's
  const spanA = new Map<number, [number, number]>(), spanB = new Map<number, [number, number]>();
  // (T-2188: the same from stops added or dropped alone)
  const stopA = new Map<number, [number, number]>(), stopB = new Map<number, [number, number]>();
  const widen = (m: Map<number, [number, number]>, l: number, i: number) => { const s = m.get(l); m.set(l, s ? [Math.min(s[0], i), Math.max(s[1], i)] : [i, i]); };
  const mark = (stA: number, la: number, ia: number) => { was[stA] = 1; widen(spanA, la, ia); const k = atB.get(a.stations[stA]); if (k !== undefined) now[k] = 1; };
  for (let k = 0; k < map.length; k++) {
    const la = lineOf(oa, k), sa = a.stops[stopOf(a.lineN, oa, la, k)];
    if (map[k] < 0) { mark(sa, la, stopOf(a.lineN, oa, la, k)); widen(stopA, la, stopOf(a.lineN, oa, la, k)); continue; }
    hit[map[k]] = 1;
    const m = map[k], lb = lineOf(ob, m), ia = stopOf(a.lineN, oa, la, k), ib = stopOf(b.lineN, ob, lb, m);
    // this hop's run time past VIEW_TOLERANCE (trains an hour do not count, but for a line switched
    // on or off below: a train-count edit moves the market's riders by under 1% on lines, T-1650, and
    // an edit's knock-on trains on whole far lines would open a window for a city line)
    const off = (x: number, y: number, tol: number) => x !== y && Math.abs(x - y) > tol * Math.max(1, Math.abs(x));
    let changed = false;
    // (times: per line, two directions by five periods of a value per stop, T-3542)
    const ta = TIMES_PER_STOP * oa[la], tb = TIMES_PER_STOP * ob[lb], na = a.lineN[la], nb = b.lineN[lb];
    for (let r = 0; r < TIMES_PER_STOP && !changed; r++) changed = off(a.times[ta + r * na + (ia - oa[la])], b.times[tb + r * nb + (ib - ob[lb])], VIEW_TOLERANCE);
    if (changed) { mark(sa, la, ia); widen(spanB, lb, ib); }
  }
  for (let m = 0; m < hit.length; m++) if (!hit[m]) { const lb = lineOf(ob, m), ib = stopOf(b.lineN, ob, lb, m); now[b.stops[ib]] = 1; widen(spanB, lb, ib); widen(stopB, lb, ib); }
  // (run times are seconds, the first row each hop's on from its stop one way at the first period)
  const run = (n: NonNullable<typeof lastNet>, o: number[], spans: Map<number, [number, number]>) => {
    let most = 0;
    for (const [l, [i, j]] of spans) { let s = 0; for (let k = i; k < j; k++) s += n.times[TIMES_PER_STOP * o[l] + (k - o[l])] || 0; most = Math.max(most, s); }
    return most / 60;
  };
  // (tph: five periods per line, T-3542)
  const lineA = new Map(a.lines.map((id, l) => [id, l]));
  let switched = false;
  b.lines.forEach((id, lb) => {
    const la = lineA.get(id);
    if (la === undefined) return;
    let flip = false;
    for (let v = 0; v < PERIODS.length; v++) flip ||= a.tph[PERIODS.length * la + v] > 0 !== b.tph[PERIODS.length * lb + v] > 0;
    if (!flip) return;
    switched = true;
    for (let i = oa[la]; i < oa[la + 1]; i++) was[a.stops[i]] = 1;
    for (let i = ob[lb]; i < ob[lb + 1]; i++) now[b.stops[i]] = 1;
  });
  // T-2188: the most a line with the same stops moved its run time end to end, in any period and either way, minutes
  let shift = 0;
  b.lines.forEach((id, lb) => {
    const la = lineA.get(id);
    if (la === undefined || stopA.has(la) || stopB.has(lb) || a.lineN[la] !== b.lineN[lb]) return;
    const n = b.lineN[lb], ta = TIMES_PER_STOP * oa[la], tb = TIMES_PER_STOP * ob[lb];
    for (let r = 0; r < TIMES_PER_STOP; r++) {
      let sa = 0, sb = 0;
      for (let k = 0; k < n; k++) { sa += a.times[ta + r * n + k] || 0; sb += b.times[tb + r * n + k] || 0; }
      shift = Math.max(shift, Math.abs(sb - sa) / 60);
    }
  });
  return { now, was, minutes: Math.min(WINDOW_REACH_MIN, Math.max(run(a, oa, spanA), run(b, ob, spanB))), switched, stopMinutes: Math.max(run(a, oa, stopA), run(b, ob, stopB)), shift };
}
/** T-1733: carry the route-node state kept across solves (`marketOn`, `sharedMkt`, `capRatio`) to a
 * new network; without both networks' ids it is dropped */
function remapKept(next: NonNullable<typeof lastNet> | null) {
  const prev = lastNet;
  lastNet = next;
  netBefore = prev;
  if (!prev || !next) { marketOn.clear(); sharedMkt.clear(); sharedTrail.clear(); capRatio.clear(); marketNet.clear(); return; }
  const same = prev.lines.join("\n") === next.lines.join("\n") && prev.stations.join("\n") === next.stations.join("\n")
    && prev.lineN.length === next.lineN.length && prev.lineN.every((v, k) => v === next.lineN[k]) && prev.stops.length === next.stops.length && prev.stops.every((v, k) => v === next.stops[k]);
  if (same) return;
  const map = nodeMap(prev, next), N0 = map.length, N1 = 2 * next.stops.length;
  for (const [p, g] of marketOn) marketOn.set(p, g.map((v) => (v === NONE || map[v] < 0 ? NONE : map[v])));
  const move = (t: PartSum): PartSum => {
    const out = t instanceof Float64Array ? new Float64Array(3 * N1) : new Float32Array(3 * N1);
    for (let k = 0; k < N0; k++) { const m = map[k]; if (m >= 0) for (let b = 0; b < 3; b++) out[b * N1 + m] = t[b * N0 + k]; }
    return out;
  };
  for (const [p, list] of sharedMkt) sharedMkt.set(p, list.map((t) => t && move(t)));
  for (const [p, list] of sharedTrail) sharedTrail.set(p, list.map((rs) => rs?.map(move)));
  for (const [sig, list] of capRatio) capRatio.set(sig, list.map((r) => {
    if (!r) return r;
    const idx: number[] = [], v: number[] = [];
    for (let i = 0; i < r.idx.length; i++) { const b = Math.floor(r.idx[i] / N0), m = map[r.idx[i] % N0]; if (m >= 0) { idx.push(b * N1 + m); v.push(r.v[i]); } }
    return idx.length ? { idx: Uint32Array.from(idx), v: Float32Array.from(v) } : null;
  }));
}
/** T-1733: a population set on a network again no longer holds what it solved */
function disturbed(p: Population) {
  cityOn.delete(p);
  heldOn.delete(p);
  trail.delete(p);
  marketNet.delete(p);
  marketFare.delete(p);
  shownIntact.delete(p);
  if (p instanceof IntercityApi) { marketOn.delete(p); sharedMkt.delete(p); sharedTrail.delete(p); windowShown.delete(p); }
}
/** T-4220: per population whose figures are the ones on screen (its result sent, nothing set up since), the cluster it
 * was solved in */
type ShownIn = { zones: CityId[]; marketKey: string };
const shownIntact = new WeakMap<Population, ShownIn>();
/** T-4220: a market part's T-1735 window shown with its cluster's last local result (per period, the window's pairs'
 * new loads less their old as `marketBlocks` gives them), on network `ids`; a result of the cluster shown without one
 * drops it */
const windowShown = new WeakMap<IntercityApi, { ids: NetIds; delta: (Float32Array[] | undefined)[] }>();
/**
 * T-4220: copies of what this worker holds of the populations of `cs` whose figures are on screen, each period it holds,
 * with their buffers to transfer. Copies only: `keepTrails` puts a kept period's trail back and later solves read
 * `boardsOf`. Past `SNAP_MAX_BYTES` it stops (`over`, `bytes` where it stopped).
 */
function snapPops(cs: JobCluster[]): { pops: SnapPop[]; transfer: ArrayBuffer[]; bytes: number; over: boolean } {
  const pops: SnapPop[] = [], transfer: ArrayBuffer[] = [], copies = new Map<object, object>();
  let bytes = 0;
  // (an array that does not own its whole buffer, as one over the WASM memory would, is never transferred)
  const dup = <T extends Float32Array | Float64Array | Uint32Array | Int32Array | Uint8Array>(a: T): T => own(a.slice() as T);
  const own = <T extends Float32Array | Float64Array | Uint32Array | Int32Array | Uint8Array>(a: T): T => {
    if (a.byteLength !== a.buffer.byteLength) return dup(a);
    bytes += a.byteLength;
    transfer.push(a.buffer as ArrayBuffer);
    return a;
  };
  // (a view, or a network's ids, copied once: its populations share the copy)
  const once = <T extends object>(o: T, copy: (o: T) => T): T => { let c = copies.get(o) as T | undefined; if (!c) copies.set(o, (c = copy(o))); return c; };
  const viewCopy = (v: PopView): PopView => ({
    net: Object.fromEntries(Object.entries(v.net).map(([k, x]) => [k, ArrayBuffer.isView(x) ? dup(x as Float32Array) : x])) as PopView["net"],
    stLocal: dup(v.stLocal), nodeGlobal: dup(v.nodeGlobal), pads: dup(v.pads),
  });
  const idsCopy = (ids: NetIds): SnapIds => ({ ...ids, lineN: dup(ids.lineN), stops: dup(ids.stops), tph: dup(ids.tph), times: dup(ids.times) });
  for (const c of cs) for (const p of c.pops) {
    const shown = shownIntact.get(p), m = p.solved_mask();
    if (!shown || !m) continue;
    const market = p instanceof IntercityApi, fares = marketFare.get(p), on: SnapOn = { zones: shown.zones, marketKey: shown.marketKey, ...(fares ? { fares } : {}) };
    if (market) {
      const g = marketOn.get(p);
      if (!g || !lastNet) continue;
      on.nodes = dup(g);
      on.ids = once(lastNet, idsCopy);
    } else {
      const v = cityOn.get(p);
      if (!v) continue;
      on.view = once(v, viewCopy);
    }
    const win = market ? windowShown.get(p) : undefined, b = boards.get(p), t = trail.get(p), pass = passByRound.get(p), h = heldQ.get(p);
    const periods = PERIODS.map((_, q): SnapPeriod | null => {
      if (!(m & (1 << q))) return null;
      const free = b?.free[q], rounds = b?.rounds[q], d = win?.delta[q];
      return {
        on, psig: h?.[q] ?? "", trail: (t?.[q] ?? []).map((v) => v && dup(v)), free: free ? dup(free) : null, rounds: rounds ? dup(rounds) : null,
        seg: own(p.seg(q)), board: own(p.board(q)), alight: own(p.alight(q)), loadOfCrush: own(p.load_of_crush(q)), fareX: own(p.fare_extra(q)),
        baseX: own(p.base_extra(q)), xferIn: own(p.transfers_in(q)), summary: own(p.summary(q)), pass: pass?.[q]?.slice() ?? [],
        ...(p instanceof EverydayApi ? { kinds: own(p.kind_totals(q)), partLoads: own(p.part_loads(q)) } : {}),
        ...(p instanceof IntercityApi ? { commute: own(p.commute_loads(q)), everyday: own(p.everyday_loads(q)), lean: own(p.lean_loads(q)) } : {}),
        ...(d ? { delta: { ids: once(win!.ids, idsCopy), blocks: d.map(dup) } } : {}),
      };
    });
    if (market) pops.push({ kind: "market", key: shown.marketKey, periods });
    else {
      const zone = c.cities.find((id) => cities.get(id) === p || everyday.get(id) === p)!, sc = popScales.get(p);
      pops.push({ kind: p instanceof EverydayApi ? "everyday" : "commute", key: zone, ...(sc ? { scales: { ...sc } } : {}), ...(p instanceof EverydayApi ? { purposes: p.purpose_count() } : {}), periods });
    }
    if (bytes > SNAP_MAX_BYTES) return { pops: [], transfer: [], bytes, over: true };
  }
  return { pops, transfer, bytes, over: false };
}
/**
 * T-4220 stage 2: a stand-in for a population snapshot `p` holds, for a cluster's readers. Its trail, boardings, fare
 * multiples and passes go where those look for a population's (`trail`, `boards`, `popScales`, `passByRound`, all weak);
 * `keptOf` reads its period signatures from it (`psig`). Never put in a strong map of the worker's (`held`, `heldQ`,
 * `cityOn`, `marketOn`), which outlive a job.
 */
function standIn(p: SnapPop): ShownPop {
  const s = new ShownPop(p), t: (Float32Array | undefined)[][] = [], b = boardsOf(s), pass: number[][] = [];
  p.periods.forEach((at, q) => {
    if (!at) return;
    t[q] = at.trail;
    b.free[q] = at.free ?? undefined;
    b.rounds[q] = at.rounds ?? undefined;
    if (at.pass.length) pass[q] = at.pass;
  });
  trail.set(s, t);
  passByRound.set(s, pass);
  if (p.scales) popScales.set(s, p.scales);
  return s;
}
/** T-4220 stage 3: the snapshot of the figures on screen the last side job was planned against, each population's
 * stand-in by `kind:key`, made once per generation the page sends (`holdSnap`) */
let asideSnap: { gen: number; shown: AsideShown; stand: Map<string, ShownPop> } | null = null;
/** T-4220: the snapshot a message carries (an `aside`'s or a side job's), held as it comes: the page counts it sent */
function holdSnap(gen: number, shown: AsideShown) {
  asideSnap = { gen, shown, stand: new Map(shown.pops.map((p) => [`${p.kind}:${p.key}`, standIn(p)])) };
}
/** T-4220 stage 3: a cluster of the side job's network, every population its stand-in on its view of that network, and
 * `fresh` those whose view is not their shown one's (in `zones`): stage 4 solves the real ones of those in the periods
 * `solve`, crowded on the others' trails, and reads every stand-in in the periods `keep` (bits) */
type AsideCluster = { c: JobCluster<ShownPop>; fresh: ShownPop[]; zones: CityId[]; keep: number; solve: number[]; ms: number | null };
const EVERY_PERIOD = PERIODS.map((_, q) => q);

/**
 * T-4220 stage 3: the side job's plan for network `msg.net` against the figures on screen (notes/T-4220.md, "The pick"
 * 4 and 7). The network's clusters are made as the main pool makes them, from the snapshot's zones in its order, its
 * market zones and flags, and the page's `rounds` (all in `psig`); each population is its stand-in, a city's on its view
 * of the network, the market's on its route nodes carried there (`nodeMap`, as `remapKept`). Fresh: a city population
 * whose view is not `sameView` its shown one. Kept: a period every population holds for the cluster's `psig`, over every
 * period (one focus worker solves them all). Refused: see `AsideRefusal`, the fare and cluster tests over every cluster,
 * those with nothing fresh too. Reads none of this worker's solve state; sets the frame, as `run` does.
 */
function planAside(msg: Extract<ToDemand, { kind: "aside" }>): { answer: AsideAnswer; clusters: AsideCluster[] } {
  const t0 = performance.now();
  const no = (refused: AsideRefusal, why: string) => ({ answer: { refused, why, fresh: [], clusters: [], periods: [], ms: null, planMs: performance.now() - t0 }, clusters: [] });
  const snap = asideSnap;
  if (!snap || snap.gen !== msg.gen) return no("snapshot", `generation ${msg.gen} not held`); // i18n-ignore
  const { shown, stand } = snap;
  // (the main pool's solve of this network covers other zones: a line into a new zone, which it solves with the barrier)
  const was = new Set(shown.zones.map((z) => z.id)), now = new Set(msg.cities);
  const opened = msg.cities.filter((id) => !was.has(id)), closed = [...was].filter((id) => !now.has(id));
  if (opened.length || closed.length) return no("zones", [opened.length ? `opened ${opened.join(",")}` : "", closed.length ? `closed ${closed.join(",")}` : ""].filter(Boolean).join("; "));
  const n = msg.net;
  setWorldFrame(n.frame);
  const ids: NetIds = { lines: msg.ids.lines, stations: msg.ids.stations, lineN: n.lineN, stops: n.stops, tph: n.tph, times: n.times };
  const { flags } = shown, zoneOf = new Map(shown.zones.map((z) => [z.id, z]));
  const split = splitClusters(n, shown.zones.map(({ id, box }) => ({ id, box })), shown.marketZones, msg.rounds, flags.whole, flags.oneMarket);
  const maps = new Map<SnapIds, Int32Array>();
  // (every cluster, those with nothing fresh too: the fare and cluster checks below take them all, since a fare edit, or
  // one that joins or splits clusters, may move no view past `sameView`'s tolerances)
  const all: (AsideCluster & { missing: string[] })[] = [];
  for (const c of split) {
    const whole = clusterView(c), pops: ShownPop[] = [], views = new Map<ShownPop, PopView>(), missing: string[] = [];
    // (every population the main pool's cluster has, in its `pops` order: the figures add up in it)
    const take = (key: string) => { const s = stand.get(key); if (s) pops.push(s); else missing.push(key); return s; };
    for (const id of c.cities) {
      const s = take(`commute:${id}`);
      if (s) views.set(s, flags.wide || flags.whole ? whole : reachView(n, c, cityReach(n, id, zoneOf.get(id)!.box)));
    }
    for (const z of shown.zones) {
      if (!z.day || !c.cities.includes(z.id)) continue;
      const s = take(`everyday:${z.id}`), a = stand.get(`commute:${z.id}`);
      if (s && a) views.set(s, views.get(a)!);
    }
    const part = c.market ? take(`market:${c.marketKey}`) ?? null : null;
    if (part?.on?.nodes && part.on.ids) {
      let m = maps.get(part.on.ids);
      if (!m) maps.set(part.on.ids, (m = nodeMap(part.on.ids, ids)));
      const map = m;
      views.set(part, { ...whole, nodeGlobal: part.on.nodes.map((v) => (v === NONE || map[v] < 0 ? NONE : map[v])), pads: new Uint32Array(0) });
    } else if (part) missing.push("the market's periods solved on different networks"); // i18n-ignore
    // (a city whose periods were solved on views that differ, `on` null, is fresh: in a period kept, `psig` says its
    // inputs there are as they were, so its figures there still stand)
    const fresh = pops.filter((p) => p !== part && (!p.on?.view || !views.has(p) || !sameView(p.on.view, views.get(p)!)));
    all.push({ c: { ...c, pops, solveOrder: pops.slice(), reuse: 0, part, views }, fresh, zones: c.cities.filter((id) => fresh.some((p) => p.key === id)), keep: 0, solve: [], ms: null, missing });
  }
  const who = (p: ShownPop) => (p.kind === "market" ? "the market" : `${p.kind} ${p.key}`); // i18n-ignore
  // fares first: an edit of them touches every population, so it reads as that rather than as what follows from it.
  // Against what stays frozen, as the main pool's local stage tests: the market part, else a city not touched
  let fareNow: FareOf | undefined;
  for (const { c, fresh } of all) {
    const kept = (c.part instanceof ShownPop ? c.part : null) ?? c.pops.find((p) => !fresh.includes(p));
    if (!kept) continue; // (nothing frozen: the cluster is solved whole)
    const f = kept.on?.fares;
    if (!f || faresMoved(f, (fareNow ??= fareOf(n, ids)))) return no("fares", f ? `moved since ${who(kept)} was solved` : `none held for ${who(kept)}`); // i18n-ignore
  }
  const out = all.filter((a) => a.fresh.length);
  const freshZones = [...new Set(out.flatMap((a) => a.zones))].sort((x, y) => CITY_ORDER.get(x)! - CITY_ORDER.get(y)!);
  if (freshZones.length > ASIDE_MAX_ZONES) return no("many", `${freshZones.length} zones fresh: ${freshZones.slice(0, 8).join(",")}`); // i18n-ignore
  for (const a of all) {
    const { c } = a;
    if (a.missing.length) return no("partial", `${a.missing.slice(0, 3).join(", ")} not held`); // i18n-ignore
    for (const p of c.pops) {
      if (a.fresh.includes(p)) continue;
      if (!p.on) return no("partial", `${who(p)}: its periods solved on different networks`); // i18n-ignore
      if (p.on.zones.join() !== c.cities.join() || p.on.marketKey !== c.marketKey) return no("clusters", `${who(p)} solved with ${p.on.zones.join(",")}${p.on.marketKey !== c.marketKey ? " and another market key" : ""}, now with ${c.cities.join(",")}`); // i18n-ignore
    }
  }
  // T-4220 stage 4: an intercity edit, as the main pool's local stage classes one against the network the market part last
  // solved on (`editOf`, T-2188): its local result there opens a window on the market (T-1735), which a side job keeps
  // frozen (T-3600: lines moved by 7-16% without one)
  for (const { c } of out) {
    const on = c.part instanceof ShownPop ? c.part.on : null;
    if (!on?.ids) continue;
    const ed = editedStations(on.ids, ids, maps.get(on.ids) ?? nodeMap(on.ids, ids));
    if (ed.switched || ed.stopMinutes >= WINDOW_EDIT_MIN || ed.shift >= RUN_SHIFT_MIN) return no("intercity", ed.switched ? "a line switched on or off" : ed.stopMinutes >= WINDOW_EDIT_MIN ? `a stop added or dropped on a run of ${Math.round(ed.stopMinutes)} min` : `a line's run ${ed.shift.toFixed(1)} min longer or shorter`); // i18n-ignore
  }
  for (const a of out) {
    const { c } = a, frozen = c.pops.filter((p) => !a.fresh.includes(p));
    a.keep = msg.fresh ? 0 : keptIn(c, EVERY_PERIOD);
    a.solve = EVERY_PERIOD.filter((q) => !(a.keep & (1 << q)));
    // (a frozen population's loads as each round was priced on, never the ended loads: T-1733's 6-16%)
    for (const q of a.solve) for (const p of frozen) {
      const t = trail.get(p)?.[q], nr = viewOf(c, p).nodeGlobal.length;
      for (let r = 0; r <= msg.rounds; r++) if (t?.[r]?.length !== 3 * nr) return no("trail", `${who(p)} has no full trail of period ${q}`); // i18n-ignore
    }
    a.ms = a.solve.reduce<number | null>((sum, q) => { const m = passPrior(a.fresh, q, "all", msg.rounds); return sum === null || m === null ? null : sum + m; }, 0);
  }
  const answer: AsideAnswer = {
    fresh: freshZones.map((id) => ({ id, level: zoneOf.get(id)!.level })),
    clusters: out.map((a) => ({ zones: a.c.cities, fresh: a.zones, keep: a.keep, solve: a.solve, ms: a.ms })),
    periods: EVERY_PERIOD.filter((q) => out.some((a) => a.solve.includes(q))),
    ms: out.reduce<number | null>((sum, a) => (sum === null || a.ms === null ? null : sum + a.ms), 0),
    planMs: performance.now() - t0,
  };
  return { answer, clusters: out.map(({ missing: _, ...a }) => a) };
}
const boxes = new Map<CityId, Box>();
/** T-3373 B: the boxes of the city packs in `cityInfo`, for the page to send to workers not holding them */
function boxesOf(cityInfo: Record<CityId, number[]>): { boxes: Record<CityId, Box>; kinds: Record<CityId, number> } {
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
interface Version { clusters: JobCluster[]; stations: number; railed: boolean; nodes: number; rounds: number; markets: number[]; split?: { market: boolean } }
const maskOf = (qs: number[]) => qs.reduce((m, q) => m | (1 << q), 0);
const versions = new Map<number, Version>();
const KEEP_VERSIONS = 6;
/** every population of the cluster holds its network solved to the last round */
const isHeld = (c: JobCluster) => c.pops.length > 0 && c.pops.every((p) => held.get(p) === c.sig);
/** T-325, the aux worker: each solving worker's periods as a bit mask, in worker order */
let groupMasks: number[] = [];
/** T-325, the aux worker: zones open bare, apart from `cities` (a solve never covers these) */
const bare = new Map<CityId, { a: DemandApi; e: EverydayApi | null; figures: BareFigures }>();

function sendMessage(msg: FromDemand, transfer: Transferable[] = []) {
  postMessage(msg, { transfer });
}

/**
 * T-1174: a Rust panic (or an allocation the memory cannot grow for) aborts the WASM call as a trap,
 * never unwinding it, so the borrow wasm-bindgen took on the object stays held and every later call
 * on it throws "recursive use of an object". No call here awaits inside WASM, so two calls never
 * overlap: that error always means an earlier call aborted. The instance is then not to be trusted
 * (its allocator may be mid-change too): the worker stops and the page replaces it.
 */
let dead = false;
function isPanic(err: unknown): boolean {
  return err instanceof WebAssembly.RuntimeError || (err instanceof Error && /recursive use of an object|null pointer passed to rust|attempted to take ownership of Rust value/.test(err.message));
}
function died(err: unknown) {
  if (dead) return;
  dead = true;
  let panic = "", memBytes = 0;
  try { panic = last_panic(); memBytes = wasm_memory_bytes(); } catch { /* the instance is past reading */ }
  sendMessage({ kind: "dead", error: String(err), panic, memBytes });
}
/** T-1205: `done`'s peak is its solve's (reset as each job starts) */
const heap = (): Heap => [wasm_heap_bytes(), wasm_heap_peak(false)];
/** T-1205: the periods the pool dealt this worker when it shrank, taken up between solves; nothing
 * kept is trusted after (a period dealt anew was never solved here) */
let dealt: Extract<ToDemand, { kind: "periods" }> | null = null;
let solvedOnce = false;
function deal() {
  mine = dealt!.periods;
  mkt = dealt!.markets ?? mine;
  shareMarkets = !!dealt!.share;
  groupMasks = (dealt!.groups ?? []).map((g) => g.reduce((m, q) => m | (1 << q), 0));
  dealt = null;
  held.clear();
  heldQ.clear();
}
/** `debugPanic` (dev server only): the next step of a solve panics */
let panicInSolve = false;
/** T-3781 `debugPanic` "stall" (dev server only): the next step of a solve waits forever, as a stuck period would */
let stallInSolve = false;
/** T-2867: `debugPanic`'s `oom`: dies as a failed grow does, with the words of a real one */
let oomPanic = false;
function oomNow() {
  dead = true;
  let memBytes = 0;
  try { memBytes = wasm_memory_bytes(); } catch { /* the module has not started */ }
  sendMessage({ kind: "dead", error: "RuntimeError: unreachable executed", panic: "out of memory: 57318568 bytes could not be allocated", memBytes }); // i18n-ignore: diagnostics, not shown to players
}
/** `debugPanic` now: a panic swallowed (as a pack's rejection once swallowed one), then the next
 * call on the object finds its borrow held: the pair of errors T-1174 saw, in that order */
function panicNow() {
  const a = cities.values().next().value ?? bare.values().next().value?.a;
  if (!a) throw new Error("no pack is open");
  try { a.debug_panic(); } catch { /* swallowed */ }
  a.info();
}
/** A panic ends the worker (`died`); any other error is `failed`, as before. */
function failed(err: unknown) {
  if (dead) return;
  if (isPanic(err)) died(err);
  else sendMessage({ kind: "failed", error: String(err) });
}

/** T-2729: the mean time of a unit of an edit's solve in each stage, ms, as the last solve that had
 * one found it (0: none yet) */
const unitMsLast: [number, number] = [0, 0];
/** T-2729: an edit's solve counted in units of like work by stage, 0 the local solve of the zones it
 * touched and 1 the whole solve after: a unit is one period of a cluster's local solve (or local
 * refine), or one round of one period of a cluster's whole solve. Sent as `work` as each unit starts
 * and ends, with the mean unit time so far, so the page can move its bar through the unit in hand. */
class Work {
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
  /** T-4361: units not ended by stage (the unit in hand counts), and those before the view's figures; the time between a
   * unit's end and the next one's begin in the same stage (a cluster's set-up, the market between rounds), which no unit
   * counts: their sum and number, and when and in which stage the last unit ended */
  private nLeft: [number, number] = [0, 0];
  private viewNLeft: [number, number] = [0, 0];
  private gapSum: [number, number] = [0, 0];
  private gapN: [number, number] = [0, 0];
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
    if (this.endedStage === stage) { this.gapSum[stage] += this.t0 - this.endedAt; this.gapN[stage]++; }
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
    // the gaps still to come: each unit after the one in hand at this stage's mean gap so far
    const gapLeft = (n: [number, number], inHand: boolean) => [0, 1].map((s) => (this.gapN[s] > 0 ? (this.gapSum[s] / this.gapN[s]) * Math.max(0, n[s] - (inHand && this.stage === s ? 1 : 0)) : 0)) as [number, number];
    sendMessage({ kind: "work", version: this.version, stage: this.stage, busy, done: [...this.done], of: [...this.of], unitMs: [...unitMsLast], left: [...this.left], blind: [...this.blind], cur: busy ? this.cur : null, curSize: busy ? this.curSize : 0, sizeMs: [0, 1].map((s) => (this.sized[s] > 0 ? this.sizedMs[s] / this.sized[s] : 0)) as [number, number], blindLate: [...this.blindLate], viewBlindLate: [...this.viewBlindLate], curLate: busy && this.curLate, sizeMsLate: [0, 1].map((s) => (this.sizedLate[s] > 0 ? this.sizedLateMs[s] / this.sizedLate[s] : 0)) as [number, number], sizedLate: [...this.sizedLate], ran: [...this.ran], ranExp: [...this.ranExp], ranN: [...this.ranN], viewLeft: [...this.viewLeft], viewBlind: [...this.viewBlind], curView: busy && this.curView, leftQ: [...this.leftQ], ranQ: [...this.ranQ], expQ: [...this.expQ], nQ: [...this.nQ], curQ: busy ? this.curQ : -1, gapLeft: gapLeft(this.nLeft, busy), viewGapLeft: gapLeft(this.viewNLeft, busy && this.curView) });
  }
}
let work: Work | null = null;

/** Yield to the event loop so a waiting message (a newer network) is delivered. */
async function yieldNow(): Promise<void> {
  await new Promise<void>((resolve) => {
    const ch = new MessageChannel();
    ch.port1.onmessage = () => resolve();
    ch.port2.postMessage(0);
  });
}

/**
 * Open city packs and, on a solving worker, the regional market. Returns each opened city's info
 * (DemandApi.info(), with its everyday purposes folded into its trips and walk share). Any pack
 * carrying the everyday arrays gets the layer (every registered city since T-142); a pack
 * without them stays commute-only.
 */
function openPacks(packs: { id: CityId; header: string; bin: ArrayBuffer; level?: number }[], market: MarketPack[] | undefined, isBare = false, rejected: OpenRejected[] = []) {
  // T-492: a pack that does not open is left out and reported; the pool carries on
  const reject = (id: CityId, isMarket: boolean, err: unknown) => rejected.push({ id, market: isMarket, error: String(err) });
  for (const pack of packs) {
    try {
      if (isBare) {
        if (!bare.has(pack.id)) bare.set(pack.id, openBare(pack));
        continue;
      }
      const level = aux ? 0 : pack.level ?? 0;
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
  if (market?.length && !aux) {
    if (!marketPacks) {
      if (!marketRows) {
        for (const m of market) reject(m.id, true, "the market's rows have not arrived"); // i18n-ignore
        return opened(packs, isBare, rejected);
      }
      marketPacks = new MarketPacks(marketWorld(typeof marketRows === "string" ? marketRows : new TextDecoder().decode(marketRows)));
      try {
        if (marketDrives) marketPacks.set_drives(marketDrives);
      } catch (err) {
        if (isPanic(err)) throw err;
        console.warn("market drives:", err); // the rule's drives everywhere
      }
      if (corridorFile) marketPacks.set_corridors(corridorFile);
      if (bordersWanted) marketPacks.set_borders(bordersWanted);
      bordersHeld = bordersWanted;
      marketRows = marketDrives = corridorFile = null;
    }
    const have = new Set(marketPacks.places());
    const added: CityId[] = [];
    for (const m of market) {
      closeLater.markets.delete(m.id);
      if (have.has(MARKET_OF[m.id])) continue;
      try {
        // T-180: the page sends the pack's bytes; decoding here keeps it off the main thread
        marketPacks.add(typeof m.pack === "string" ? m.pack : new TextDecoder().decode(m.pack));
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
        // composing checks each pack against the registry's row for its zone (the zone count) and
        // names no pack: the ones just added are taken out again, the market stays as it was
        for (const id of added) { marketPacks.remove(MARKET_OF[id]); reject(id, true, err); }
        recompose();
      }
    }
  }
  return opened(packs, isBare, rejected);
}

/** A city's commutes and, on a solving worker, its everyday layer, at `level` (T-1222). */
function openCity(pack: { id: CityId; header: string; bin: ArrayBuffer }, level: number) {
  const bin = new Uint8Array(pack.bin);
  const a = DemandApi.at_level(pack.header, bin, level);
  // T-399: the everyday layer shares the commutes' cells, zones, gravity and routes
  let e: EverydayApi | null = null;
  try {
    if (!aux && hasEveryday(pack.header)) e = EverydayApi.beside_with(a, pack.header, bin, attractionsIn(pack.id));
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

/** Each city pack that opened, with its figures (`info`). */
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

/** T-263: the world's attractions, loaded with the WASM */
let attractions: Attraction[] = [];
/** T-4696: the page's list, when it comes (`init`'s `attractionsFollow`) */
let attractionsArrive: (rows: Attraction[]) => void = () => {};
const attractionsSent = new Promise<Attraction[]>((r) => { attractionsArrive = r; });
/** The attractions in or near a zone's box, as `EverydayApi.beside_with` takes them: x, y in the
 * pack's frame and visitors a year (the layer keeps those within reach of one of its cells). */
function attractionsIn(id: CityId): Float32Array {
  const [w, s, e, n] = widenBox(zoneBox(cityById(id)), 1000);
  const out: number[] = [];
  for (const t of attractions) {
    if (t.lng < w || t.lng > e || t.lat < s || t.lat > n) continue;
    const { x, y } = lonLatToCity(t.lng, t.lat, id);
    out.push(x, y, t.visitors);
  }
  return Float32Array.from(out);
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
  const a = new DemandApi(pack.header, bin);
  let e: EverydayApi | null = null;
  try {
    e = hasEveryday(pack.header) ? EverydayApi.beside_with(a, pack.header, bin, attractionsIn(pack.id)) : null;
    return solveBare(a, e);
  } catch (err) {
    e?.free();
    a.free();
    throw err;
  }
}

/** A zone's everyday layer's figures of a period (`EverydayApi.summary`) added into its commutes'
 * (`DemandApi.summary`), in the slots that add up across populations */
function addSummary(s: number[], v: ArrayLike<number>) {
  for (const k of [1, 2, 3, 5, 10, 11, 12, 13]) s[k] += v[k] ?? 0;
}

function solveBare(a: DemandApi, e: EverydayApi | null) {
  const f0 = new Float32Array(0), u0 = new Uint32Array(0);
  a.set_network(f0, u0, u0, f0, f0, f0);
  e?.set_network(f0, u0, u0, f0, f0, f0);
  const keys = ["work", ...EVERYDAY_KEYS.slice(0, Math.min(EVERYDAY_KEYS.length, e?.purpose_count() ?? 0))];
  const figures: BareFigures = { summary: [], parts: [], keys };
  for (let q = 0; q < PERIODS.length; q++) {
    a.solve(q);
    e?.solve(q);
    const own = Array.from(a.summary(q)), s = own.slice();
    const v = e?.summary(q);
    if (v) addSummary(s, v);
    const p = new Array(3 * keys.length).fill(0);
    for (let k = 0; k < 3; k++) p[k] = own[1 + k] ?? 0;
    const kt = e?.kind_totals(q);
    if (kt) for (let k = 0; k < Math.min(kt.length, 3 * (keys.length - 1)); k++) p[3 + k] = kt[k];
    figures.summary.push(s);
    figures.parts.push(p);
  }
  return { a, e, figures };
}

/** T-301: closes of packs the solve in hand covers, applied once it has ended */
const closeLater = { ids: new Set<CityId>(), markets: new Set<CityId>() };

/** T-377: the market of every open market pack, in place of the last. That one is freed unless a
 * part still holds it (its zones' packs are in it; it carries on until its key goes). T-1198: freed
 * before the new one is composed, so its space (about 450 MB with the world's 2,567 places) takes the
 * new one rather than the worker's memory growing by a second; and a part composed of the same packs
 * (a selected zone's market opened, then closed) serves again, composing nothing. */
function recompose() {
  const old = intercity;
  marketZones = null;
  // (T-4632: a part composed under another border table is another market)
  const places = marketPacks?.places().join(",") ?? "";
  const key = places && (bordersHeld ? `${places}|${bordersHeld}` : places);
  if (old && ![...marketParts.values()].includes(old)) { intercity = null; forget([old]); }
  const same = key ? [...marketParts.values()].find((p) => composedOf.get(p) === key) : undefined;
  intercity = same ?? (key ? marketPacks!.market() : null);
  if (intercity && !same) composedOf.set(intercity, key);
  // T-4199: a corridor file that was given and not used: the corridors were worked out here, slower
  const cs = marketPacks?.corridors_state() ?? 0;
  // (T-4632: not while a border table is set, `FILE_BORDERS`: the file is the world's without one)
  if (cs > 1 && cs !== FILE_BORDERS && !corridorsWarned) {
    corridorsWarned = true;
    console.warn(`market corridor file not used (${["", "", "other rows or drives", "another sim build", "unreadable", "samples differ"][cs]}): tools/corridor_file.mjs makes it again`); // i18n-ignore
  }
}
let corridorsWarned = false;
/** sim corridor_file.rs `FILE_BORDERS` */
const FILE_BORDERS = 6;
/** T-1198: the market packs (places, in order) each composition and its parts were made of */
const composedOf = new WeakMap<IntercityApi, string>();

/** T-301: take populations out of every kept network's clusters, then free them. */
function forget(pops: Population[]) {
  const gone = new Set(pops);
  for (const cs of [jobClusters, ...[...versions.values()].map((v) => v.clusters)]) for (const c of cs) {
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
  if (!marketPacks) return;
  let changed = false;
  for (const id of ids) changed = marketPacks.remove(MARKET_OF[id]) || changed;
  if (!changed) return;
  if (marketPacks.places().length) return recompose();
  const parts = [...new Set([...(intercity ? [intercity] : []), ...marketParts.values()])];
  marketParts.clear();
  intercity = null;
  marketZones = null;
  forget(parts);
}

function closePacks(msg: Extract<ToDemand, { kind: "close" }>) {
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
    if (msg.markets?.length) { if (busy) for (const id of msg.markets) closeLater.markets.add(id); else dropMarkets(msg.markets); }
  }
  sendMessage({ kind: "closed", memBytes: wasm_memory_bytes(), heap: heap() });
}

function closeDeferred() {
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
const openQueue: { msg: Extract<ToDemand, { kind: "open" }>; epoch: number }[] = [];
let closeEpoch = 0;

function openQueued(epoch: number): Promise<void> {
  // a macrotask, so the opens already posted are delivered and join this one; T-1533: not while a
  // rough solve of the zone in view runs
  return new Promise<void>((r) => setTimeout(r, 0)).then(() => roughRun ?? undefined).then(() => {
    let first = openQueue[0];
    // taken up by an earlier batch, or after a close that comes before it in the chain
    if (!first || first.epoch !== epoch) return;
    // T-1533: city packs before market packs: a rough solve needs no market, and composing a big
    // game's market (hundreds of packs) holds the worker up for a minute
    if (!first.msg.packs.length && !aux) {
      let j = openQueue.findIndex((q) => q.epoch === epoch && q.msg.packs.length > 0 && !!q.msg.first);
      if (j < 0) j = openQueue.findIndex((q) => q.epoch === epoch && q.msg.packs.length > 0);
      if (j > 0) { openQueue.unshift(...openQueue.splice(j, 1)); first = openQueue[0]; }
    }
    const isBare = !!first.msg.bare && (aux || bareToo);
    // T-1533: only market packs open together (one composition for them all); a city pack opens on
    // its own, so the zone in view's, moved ahead (`first`), waits for one pack at most
    let n = 1;
    while (!aux && !first.msg.packs.length && n < openQueue.length && openQueue[n].epoch === epoch && !openQueue[n].msg.packs.length) n++;
    const batch = openQueue.splice(0, n).map((q) => q.msg);
    if (!started || dead) return;
    try {
      const t0 = performance.now();
      for (const m of batch) if (m.rows && !marketPacks) [marketRows, marketDrives, corridorFile, bordersWanted] = [m.rows, m.drives ?? null, m.corridors ?? null, m.borders ?? bordersWanted];
      const packs = batch.flatMap((m) => m.packs), market = batch.flatMap((m) => m.intercity ?? []);
      const rejected: OpenRejected[] = [];
      const cityInfo = openPacks(packs, market, isBare, rejected);
      const openMs = performance.now() - t0;
      const warmMs = warmUp();
      const figures = isBare ? Object.fromEntries(packs.filter(({ id }) => bare.has(id)).map(({ id }) => [id, bare.get(id)!.figures])) : undefined;
      const markets = market.map((m) => m.id).filter((id) => !rejected.some((r) => r.market && r.id === id));
      sendMessage({ kind: "opened", cityInfo, ...(isBare || aux ? {} : boxesOf(cityInfo)), markets, openMs, warmMs, memBytes: wasm_memory_bytes(), heap: heap(), ...(figures ? { bare: figures } : {}), ...(rejected.length ? { rejected } : {}) });
    } catch (err) {
      failed(err);
    }
    startRough();
  });
}

/** T-1533: a rough solve of the zone in view running; the opens waiting wait for it */
let roughRun: Promise<void> | null = null;
let roughEnd: (() => void) | null = null;
function setRough(on: boolean) {
  if (on && !roughRun) roughRun = new Promise<void>((r) => (roughEnd = r));
  else if (!on && roughRun) { roughEnd?.(); roughRun = roughEnd = null; }
}
const roughReady = (job: Extract<ToDemand, { kind: "solve" }>) => !!job.only?.every((id) => cities.has(id));
/** A rough solve starts as soon as its zones are open here, ahead of the opens still waiting. */
function startRough() {
  if (pending?.only && started && !busy && !dead && roughReady(pending)) void run();
}

/** Warm-up solves on the first city a worker opens, so V8 has optimised the kernel before the first real one. */
function warmUp(): number {
  if (warmed || !cities.size) return 0;
  warmed = true;
  return [...cities.values()].reduce((sum, a) => sum + a.warm_up(), 0);
}

onmessage = (e: MessageEvent<ToDemand>) => {
  const msg = e.data;
  if (dead) return;
  if (msg.kind === "init") {
    opening = opening.then(async () => {
      try {
        const t0 = performance.now();
        [, attractions] = await Promise.all([initWasm(() => init(), "demand worker"), msg.attractionsFollow ? attractionsSent : loadAttractions()]); // i18n-ignore
        if (msg.heapStep) set_heap_step(msg.heapStep);
        const t1 = performance.now();
        aux = !!msg.aux;
        bareToo = !!msg.bareToo;
        mine = msg.periods;
        mkt = msg.markets ?? mine;
        shareMarkets = !!msg.share;
        exactSums = !!msg.exactSum;
        reverseSums = !!msg.reverseSums;
        groupMasks = (msg.groups ?? []).map((g) => g.reduce((m, q) => m | (1 << q), 0));
        // T-173: one worker opens a small synthetic everyday layer first, so the browser has
        // optimised that code before the real cities open in every worker at once
        // (150: 22,500 cells, 900 zones; about 150 ms, mostly while the packs download)
        const everydayWarmMs = msg.warmEveryday ? everyday_warm_up(150) : 0;
        if (msg.rows && !marketPacks) marketRows = msg.rows;
        const cityInfo = openPacks(msg.packs, msg.intercity);
        const t2 = performance.now();
        const warmMs = warmUp() + everydayWarmMs;
        started = true;
        sendMessage({ kind: "ready", cityInfo, wasmMs: t1 - t0, openMs: t2 - t1, warmMs, periods: Array.from(demand_periods()), days: Array.from(day_factors()), airportVisitors: airport_visitors(), memBytes: wasm_memory_bytes(), heap: heap() });
      } catch (err) {
        failed(err);
      }
    });
  } else if (msg.kind === "open") {
    // T-149: packs arrive one by one, the viewed city's first; a worker busy solving opens them
    // between populations (its job keeps the cities it started with); T-889: those waiting together
    // open together
    const epoch = closeEpoch;
    // T-1533: the zone in view's pack goes ahead of the opens waiting since the last close
    let at = openQueue.length;
    if (msg.first) while (at > 0 && openQueue[at - 1].epoch === epoch && !openQueue[at - 1].msg.first) at--;
    openQueue.splice(at, 0, { msg, epoch });
    opening = opening.then(() => openQueued(epoch));
  } else if (msg.kind === "close") {
    closeEpoch++;
    // in the opening chain, so a close and a reopen of the same pack keep their order
    opening = opening.then(() => {
      if (!started || dead) return;
      try { closePacks(msg); } catch (err) { failed(err); }
    });
  } else if (msg.kind === "solve") {
    // (T-4220: a side job's snapshot is held as it comes, though a newer job may supersede the side job)
    if (msg.aside?.shown) holdSnap(msg.aside.gen, msg.aside.shown);
    const job = msg.aside?.shown ? { ...msg, aside: { gen: msg.aside.gen, cities: msg.aside.cities } } : msg;
    // (T-4297: a side job this supersedes before it began still answers, so the page is not left waiting for it)
    if (pending?.aside) sendMessage({ kind: "asideDone", version: pending.version, gen: pending.aside.gen, plan: { fresh: [], clusters: [], periods: [], ms: null, planMs: 0 }, ms: 0, stale: true });
    // (a `freshParts` not yet taken up carries over to the solve that supersedes it)
    pending = pending?.freshParts && !job.freshParts ? { ...job, freshParts: true } : job;
    if (!msg.aside) bordersWanted = msg.net.borders ?? "";
    wake?.();
    if (msg.only) startRough();
    else void opening.then(() => { if (started && !busy) run(); });
  } else if (msg.kind === "whole") {
    wholeGo = Math.max(wholeGo, msg.version);
    if (msg.early) wholeEarly = Math.max(wholeEarly, msg.version);
    wake?.();
  } else if (msg.kind === "endLocal") {
    endLocalGo = Math.max(endLocalGo, msg.version);
    wake?.();
  } else if (msg.kind === "go") {
    const group = msg.group ?? 0;
    if (!goAllows(msg.version, group, msg.round)) go = { version: msg.version, group, round: msg.round };
    wake?.();
  } else if (msg.kind === "view") {
    viewDay = msg.day;
    viewZones = new Set(msg.zones);
  } else if (msg.kind === "first") {
    const i = openQueue.findIndex((q) => q.msg.packs.some((p) => p.id === msg.id));
    if (i > 0) {
      const [e] = openQueue.splice(i, 1);
      e.msg.first = true;
      let at = i;
      while (at > 0 && openQueue[at - 1].epoch === e.epoch && !openQueue[at - 1].msg.first) at--;
      openQueue.splice(at, 0, e);
    }
  } else if (msg.kind === "corridorsAgain") {
    sentTables.clear();
    tableAsked = true;
  } else if (msg.kind === "rows") {
    // T-2136: answered whatever is being solved (the rows depend on no network, period or round)
    let rows: CorridorRows | null = null;
    try { rows = started && !dead ? rowsFor(msg.key, msg.place) : null; } catch (err) { console.error("demand rows:", err); }
    const r = rows;
    postMessage({ kind: "rows", id: msg.id, rows: r } satisfies FromDemand, { transfer: r ? [r.at, r.from, r.to, r.longer, r.commute, r.air, r.car].map((a) => a.buffer as ArrayBuffer) : [] });
  } else if (msg.kind === "periods") {
    dealt = msg;
    if (!busy) deal();
  } else if (msg.kind === "loads") {
    inbox.set(`${msg.version}:${msg.cluster}:${msg.period}:${msg.round}${msg.from === undefined ? "" : `:${msg.from}`}${msg.tag ? `:${msg.tag}` : ""}`, msg.loads);
    wake?.();
  } else if (msg.kind === "facts") {
    factsIn.set(`${msg.version}:${msg.key}:${msg.from}`, msg.data);
    for (const k of [...factsIn.keys()]) if (Number(k.slice(0, k.indexOf(":"))) < msg.version) factsIn.delete(k);
    wake?.();
  } else if (msg.kind === "aside") {
    // T-4220 stage 3: planned at once, between a solve's populations if one runs here (it reads none of its state)
    let plan: AsideAnswer;
    try {
      if (msg.shown) holdSnap(msg.gen, msg.shown);
      plan = planAside(msg).answer;
    } catch (err) { failed(err); return; }
    sendMessage({ kind: "asidePlan", version: msg.version, gen: msg.gen, plan });
  } else if (msg.kind === "zones") {
    zonesIn.set(msg.version, msg.zones);
    for (const v of zonesIn.keys()) if (v < msg.version) zonesIn.delete(v);
    wake?.();
  } else if (msg.kind === "attractions") {
    setAttractions(msg.rows);
    attractionsArrive(msg.rows);
  } else if (msg.kind === "debugPanic") {
    if (!import.meta.env.DEV) return;
    oomPanic = !!msg.oom;
    if (msg.when === "stall") stallInSolve = true;
    else if (msg.when === "solve") panicInSolve = true;
    else if (oomPanic) oomNow();
    else try { panicNow(); } catch (err) { failed(err); }
  } else {
    query(msg);
  }
};

/**
 * Each local cell's 600 m square (the longer-trip market's endpoint sites are built from the same
 * cells, pipeline/intercity.py), and the commuters living and working in each square, so a
 * selection of cells can be turned into the share of every square it holds (T-118). Built once
 * per city on the first longer-trip query.
 */
interface Squares {
  key: Int32Array;
  total: Map<number, [number, number]>;
}
const SQUARE_M = 600, KEY_SPAN = 4096, KEY_OFFSET = 2048;
const squares = new Map<CityId, Squares>();
function squaresOf(id: CityId, a: DemandApi): Squares {
  let s = squares.get(id);
  if (s) return s;
  const xy = a.cell_xy(), w = a.cell_commuters(), n = xy.length / 2;
  const key = new Int32Array(n), total = new Map<number, [number, number]>();
  for (let c = 0; c < n; c++) {
    const p = cityToMarket(xy[2 * c], xy[2 * c + 1], id);
    const k = (Math.floor(p.x / SQUARE_M) + KEY_OFFSET) * KEY_SPAN + Math.floor(p.y / SQUARE_M) + KEY_OFFSET;
    key[c] = k;
    const t = total.get(k) ?? [0, 0];
    t[0] += w[c]; t[1] += w[n + c];
    total.set(k, t);
  }
  squares.set(id, (s = { key, total }));
  return s;
}
/** T-3503: every cell's 600 m square (an index into `xy`, the squares' centres in market metres) and
 * its share of the square at each end (`share`: home end, then destination end), as
 * `selectionSquares` with every cell picked; a square with no weight at an end shares it evenly. */
function zoneSquares(id: CityId, a: DemandApi) {
  const s = squaresOf(id, a), n = s.key.length, w = a.cell_commuters();
  const at = new Map<number, number>(), keys: number[] = [], cnt: number[] = [];
  const sq = new Uint32Array(n);
  for (let c = 0; c < n; c++) {
    let i = at.get(s.key[c]);
    if (i === undefined) at.set(s.key[c], (i = keys.length)), keys.push(s.key[c]), cnt.push(0);
    sq[c] = i;
    cnt[i]++;
  }
  const share = new Float32Array(2 * n);
  for (let end = 0; end < 2; end++)
    for (let c = 0; c < n; c++) {
      const tot = s.total.get(s.key[c])![end];
      share[end * n + c] = tot > 0 ? w[end * n + c] / tot : 1 / cnt[sq[c]];
    }
  const xy = new Float32Array(2 * keys.length);
  keys.forEach((k, i) => {
    xy[2 * i] = (Math.floor(k / KEY_SPAN) - KEY_OFFSET + 0.5) * SQUARE_M;
    xy[2 * i + 1] = ((k % KEY_SPAN) - KEY_OFFSET + 0.5) * SQUARE_M;
  });
  return { xy, sq, share };
}
/** T-3503: a market's all-mode legs at a zone's squares (`zone_legs_day`), which need no network:
 * kept per market composition, zone, day, periods and kinds. */
const baseKept = new WeakMap<IntercityApi, Map<string, Float64Array>>();
const BASE_KEPT_BYTES = 12e6;
function baseLegs(m: IntercityApi, city: CityId, place: number, xy: Float32Array, day: number, mask: number, kinds: number): Float64Array {
  let kept = baseKept.get(m);
  if (!kept) baseKept.set(m, (kept = new Map()));
  const key = `${city}:${day}:${mask}:${kinds}:${xy.length}`;
  let v = kept.get(key);
  if (!v) {
    v = m.zone_legs_day(place, xy, day, mask, kinds, false);
    kept.set(key, v);
    // at most BASE_KEPT_BYTES a market (New York's every kind is about 2 MB), the oldest out first
    let bytes = 0;
    for (const x of kept.values()) bytes += x.byteLength;
    for (const [k, x] of kept) {
      if (bytes <= BASE_KEPT_BYTES || k === key) break;
      kept.delete(k);
      bytes -= x.byteLength;
    }
  }
  return v;
}
const AIRPORT_KIND = EVERYDAY_KEYS.indexOf("airport");
/** A selection's squares: their centres (world metres) and the share of each that is selected; at
 * the activity end with the zone's everyday layer `e`, T-3500: every square holding airport
 * terminals (cells with airport legs at that end) with their legs and the selected part. */
function selectionSquares(id: CityId, a: DemandApi, end: number, cells: Uint32Array, e?: EverydayApi, day = 0): SelSquares {
  const s = squaresOf(id, a), n = s.key.length;
  const w = a.cell_commuters();
  const picked = new Map<number, number>();
  for (const c of cells) if (c < n) picked.set(s.key[c], (picked.get(s.key[c]) ?? 0) + w[end * n + c]);
  const xy = new Float32Array(2 * picked.size), share = new Float32Array(picked.size);
  const centre = (k: number, out: Float32Array, at: number) => {
    out[at] = (Math.floor(k / KEY_SPAN) - KEY_OFFSET + 0.5) * SQUARE_M;
    out[at + 1] = ((k % KEY_SPAN) - KEY_OFFSET + 0.5) * SQUARE_M;
  };
  let i = 0;
  for (const [k, sel] of picked) {
    const tot = s.total.get(k)![end];
    centre(k, xy, 2 * i);
    share[i] = tot > 0 ? Math.min(1, sel / tot) : 1;
    i++;
  }
  if (end !== 1 || !e || AIRPORT_KIND < 0 || AIRPORT_KIND >= e.purpose_count()) return { xy, share };
  const m = e.cell_modes_of_day_terminals(AIRPORT_KIND, day);
  if (m.length !== 8 * n) return { xy, share };
  const chosen = new Set(cells);
  const by = new Map<number, [number, number]>();
  for (let c = 0; c < n; c++) {
    const v = m[3 * n + c] + m[4 * n + c] + m[5 * n + c];
    if (!(v > 0)) continue;
    const t = by.get(s.key[c]) ?? by.set(s.key[c], [0, 0]).get(s.key[c])!;
    t[0] += v;
    if (chosen.has(c)) t[1] += v;
  }
  const air = new Float32Array(4 * by.size);
  i = 0;
  for (const [k, [tot, sel]] of by) {
    centre(k, air, 4 * i);
    air[4 * i + 2] = tot;
    air[4 * i + 3] = sel;
    i++;
  }
  return { xy, share, air };
}
/** A zone's place in the world market (T-377: every zone has one). */
const MARKET_OF: Record<CityId, number> = Object.fromEntries(CITIES.map(c => [c.id, c.place]));
const CITY_ORDER = new Map(CITIES.map((c, i) => [c.id, i]));

/** The demand views' queries (T-078). They run between periods, never inside a solve. */
function query(msg: Query) {
  // (T-1533: and the bubbles' sums read from the live state: a weekend's, one purpose's)
  // (T-3373 B: and the squares of a selection of a zone this worker solves, `bareSquares` from a solving worker)
  const byRound = BY_ROUND.has(msg.kind) || msg.kind === "purposeModes" || (msg.kind === "subSums" && ((msg as { day?: number }).day ?? 0) !== 0) || (msg.kind === "bareSquares" && !bare.has(msg.city));
  if ((msg as { wait?: boolean }).wait && msg.kind !== "cells" && byRound && !aux) {
    const { version, round } = msg;
    // T-402: a zone in a later group of the solve in hand waits for that group's round
    const g = version === current ? cityGroup(msg.city) ?? stageGroup : stageGroup;
    const behind = version > current || (version === current && busy && (g > stageGroup || (g === stageGroup && (stageRound < round || (stageRound === round && !units.every((q) => roundsHeld[q] === round))))));
    if (behind) return void waiting.push(msg);
  }
  // A city the network in hand was not set on (opened since, T-149) answers as if not opened.
  // (cells: a zone open bare answers too, T-325)
  // T-392: the city's cluster in the network asked about; while this worker holds it solved to the
  // last round, it answers for that network at once, whatever it is solving meanwhile
  const at = msg.kind === "cells" ? undefined : versions.get(msg.version);
  const cl = at?.clusters.find((c) => c.cities.includes(msg.city));
  const kept = !!cl && isHeld(cl);
  const own = msg.kind === "cells" ? undefined : jobCities.has(msg.city) || cl ? cities.get(msg.city) : undefined;
  // T-4063: the zone reopened at another level since that network (`openPacks`) leaves the cluster without the
  // population it solved, and the one open now has no view on it: answered as not open, never read through `viewOf`
  const a = msg.kind === "cells" ? cities.get(msg.city) ?? bare.get(msg.city)?.a : own && cl && !cl.views.has(own) ? undefined : own;
  type WithoutCity<T> = T extends {city: CityId} ? Omit<T, "city"> : T;
  // T-285: when the question was taken up (epoch ms) and how long it took, for ?debug=1's timings
  const qStart = performance.timeOrigin + performance.now();
  const sendMessage = (reply: WithoutCity<FromDemand>, transfer: Transferable[] = []) => {
    postMessage({ ...reply, city: msg.city, qStart, qMs: performance.timeOrigin + performance.now() - qStart, ...(split ? { pops: popsOf(reply), ...(reply.kind === "transfers" ? { of: [...covers.of], popMasks: Object.fromEntries(covers.masks) } : {}) } : {}) }, { transfer });
  };
  // T-3373 B: about a split solve, the populations the answer covers (demandProtocol `MARKET_POP`): the zone asked
  // about or the market, once answered; transfers' every one this worker added, and every one of the clusters
  // holding a route node asked about (`covers`, `of`, and per-population masks for copied units)
  const split = at?.split;
  const covers = { pops: new Set<string>(), of: new Set<string>(), masks: new Map<string, number>(), mask: ALL_PERIODS };
  const popsOf = (r: WithoutCity<FromDemand>): string[] => {
    if (r.kind === "transfers") return r.pairs ? [...covers.pops] : [];
    const answered = "mask" in r ? r.mask !== 0 : r.kind === "flows" ? !!r.packed : r.kind === "bareSquares" ? !!r.xy : false;
    if (!answered) return [];
    if (MARKET_QUERIES.has(r.kind as QueryKind)) return split?.market ? [MARKET_POP] : [];
    return cities.has(msg.city) ? [msg.city] : [];
  };
  // T-402: the rounds this worker holds are its group's; a cluster of another group has none of them
  const atRound = (c: JobCluster | undefined) => msg.kind !== "cells" && msg.version === current && (!c || (groupOf.get(c) ?? stageGroup) === stageGroup) && units.every(q => roundsHeld[q] === msg.round);
  const live = !!a && msg.kind !== "cells" && (atRound(cl) || (kept && msg.round === at!.rounds));
  // (T-3373 B: under the split, for a worker that may hold nothing of the zone asked about's cluster, the market's
  // holder or a worker adding its own populations' transfers: the version's last round, or the round in hand; each
  // cluster then answers only if it holds that round, `transfersAt`, `clusterLive`)
  const netLive = !!at?.split && msg.kind !== "cells" && (msg.round === at.rounds || (msg.version === current && units.every((q) => roundsHeld[q] === msg.round)));
  // the network's subzones, whatever round (cellModes, flows)
  const sameNet = msg.kind !== "cells" && ((msg.version === current && (!cl || !groupOf.has(cl) || ready.has(cl))) || kept);
  // the regional market's state at the round asked about (its clusters may not be the city's):
  // every part of it for a selection, the station's own for a station
  const clusterLive = (c: JobCluster) => msg.kind !== "cells" && (atRound(c) || (isHeld(c) && msg.round === at!.rounds));
  const mcs = at?.clusters.filter((c) => c.part) ?? [];
  const marketLive = mcs.length > 0 && mcs.every(clusterLive);
  // T-260, T-464: the day asked about (0 weekday, 1 Saturday, 2 Sunday, 3 average); every answer weighs its periods by it
  const day = (msg as { day?: number }).day ?? 0;
  try {
    if (msg.kind === "cells") {
      // not open here (a focus change raced the client's wait): an empty answer, never a pool failure
      if (!a) return sendMessage({ kind: "cells", id: msg.id, xy: new Float32Array(0), h3: new BigUint64Array(0), zone: new Uint32Array(0), zoneXY: new Float32Array(1) });
      setWorldFrame(msg.frame);
      const xy = a.cell_xy(), h3 = a.cell_h3(), zone = a.cell_zone(), zoneXY = a.zone_xy();
      for (let k = 0; k < xy.length; k += 2) {
        const p = cityToWorld(xy[k], xy[k + 1], msg.city); xy[k] = p.x; xy[k + 1] = p.y;
      }
      for (let k = 1; k < zoneXY.length; k += 2) {
        const p = cityToWorld(zoneXY[k], zoneXY[k + 1], msg.city); zoneXY[k] = p.x; zoneXY[k + 1] = p.y;
      }
      sendMessage({ kind: "cells", id: msg.id, xy, h3, zone, zoneXY }, [xy.buffer, h3.buffer, zone.buffer, zoneXY.buffer]);
    } else if (msg.kind === "subSums" && day !== 0) {
      // T-260: a weekend's sums are not kept per round (nobody asks while the weekday shows); they
      // are worked out from the state now, so only while every period holds the round asked about
      // (T-1904: or from the copy kept for the zones on screen when the round was whole)
      const copy = a && msg.version === current ? sumsByRound.get(`${msg.city}:${msg.round}:${day}`) : undefined;
      const sums = copy ? copy.sums.slice() : live ? a!.sub_sums_day(day) : null;
      const extra = copy ? copy.everyday?.slice() ?? null : live ? everydayModes(everyday.get(msg.city), day) : null;
      sendMessage({ kind: "subSums", id: msg.id, version: msg.version, mask: copy ? copy.mask : live ? a!.solved_mask() : 0, sums, everyday: extra }, [...(sums ? [sums.buffer] : []), ...(extra ? [extra.buffer] : [])]);
    } else if (msg.kind === "subSums") {
      // from the copy taken when the round was whole, not from the state now (see sumsByRound)
      // (or, for a cluster held to its last round, from its state, which has not moved since)
      const copy = a && msg.version === current ? sumsByRound.get(`${msg.city}:${msg.round}`) : undefined;
      const sums = copy ? copy.sums.slice() : live ? a!.sub_sums() : null;
      const extra = copy ? copy.everyday?.slice() ?? null : live ? everydayModes(everyday.get(msg.city), 0) : null;
      sendMessage({ kind: "subSums", id: msg.id, version: msg.version, mask: copy ? copy.mask : live ? a!.solved_mask() : 0, sums, everyday: extra }, [...(sums ? [sums.buffer] : []), ...(extra ? [extra.buffer] : [])]);
    } else if (msg.kind === "cellModes") {
      // reads the network's subzones and the sums it is given, not any period's state, so it holds
      // for the version whatever round this worker is in (T-4265: or for an older version whose subzones these are: the
      // figures on screen, from the sums the page kept, while a whole solve after an edit runs)
      const span = a ? layoutSpan.get(a) : undefined;
      const subs = sameNet || (!!span && span.from <= msg.version && msg.version <= span.to);
      const modes = a && subs ? withNone(a.cell_modes_day(msg.sums, day), a.cell_unreach_day(msg.sums, day)) : null;
      sendMessage({ kind: "cellModes", id: msg.id, version: msg.version, modes: modes && modes.length ? modes : null }, modes ? [modes.buffer] : []);
    } else if (msg.kind === "station") {
      const packed = live ? stationRiders(at!, cl, a!, msg.station, day) : null;
      sendMessage({ kind: "station", id: msg.id, version: msg.version, mask: live ? a!.solved_mask() : 0, packed: packed && packed.length ? packed : null }, packed ? [packed.buffer] : []);
    } else if (msg.kind === "flowRail") {
      const sums = live ? a!.flow_rail_day(msg.end, msg.cells, day) : null;
      // empty is a real answer on a network with no running line (no subzones, T-099)
      sendMessage({ kind: "flowRail", id: msg.id, version: msg.version, mask: live ? a!.solved_mask() : 0, sums }, sums ? [sums.buffer] : []);
    } else if (msg.kind === "purposes") {
      const work = live ? a!.purpose_timing_day(msg.end, msg.cells, day) : null;
      const layer = live ? everyday.get(msg.city) : undefined;
      // T-285: packed, only the far cells the selection's samples reach (demandProtocol `everyday`)
      const extra = layer?.selection_sparse_day(msg.end, msg.cells, day) ?? null;
      const names = EVERYDAY_NAMES.slice(0, layer?.purpose_count() ?? 0);
      sendMessage({ kind: "purposes", id: msg.id, version: msg.version, mask: live ? a!.solved_mask() : 0, work, everyday: extra, names }, [...(work ? [work.buffer] : []), ...(extra ? [extra.buffer] : [])]);
    } else if (msg.kind === "flows") {
      // reads the network's subzones and the sums it is given, not any period's state (as cellModes)
      const packed = a && sameNet ? a.flows_day(msg.end, msg.cells, msg.sums, day) : null;
      sendMessage({ kind: "flows", id: msg.id, version: msg.version, packed: packed && packed.length ? packed : null }, packed ? [packed.buffer] : []);
    } else if (msg.kind === "icSel") {
      // T-336: a zone open bare in the aux worker comes with its squares (this worker does not hold
      // the zone)
      const ok = marketLive && (!!msg.sq || !!a) && !!intercity;
      const sq = !ok ? null : msg.sq ?? selectionSquares(msg.city, a!, msg.end, msg.cells, everyday.get(msg.city), day);
      // T-409, T-377: the all-mode trips and the zones once, from the market of every open pack,
      // then every part's rail
      let packed: Float64Array | null = null;
      if (sq) {
        const place = MARKET_OF[msg.city];
        // (T-2747: packed, only the far zones the selection reaches)
        const air = sq.air ?? new Float32Array(0);
        packed = intercity!.selection_all_day(place, sq.xy, sq.share, air, day, maskOf(at?.markets ?? mine));
        for (const c of mcs) packed = addIntercity("icSel", packed, c.part!.selection_rail_day(place, sq.xy, sq.share, air, day), REGISTRY.market.places.length);
      }
      const mask = ok ? mcs.reduce((m, c) => m & c.part!.solved_mask(), ALL_PERIODS) : 0;
      sendMessage({ kind: "icSel", id: msg.id, version: msg.version, mask, packed }, packed ? [packed.buffer] : []);
    } else if (msg.kind === "icStation") {
      const sc = mcs.find((c) => (c.stLocal[msg.station] ?? -1) >= 0);
      const ok = (live || netLive) && (!sc || clusterLive(sc)) && !!intercity;
      const packed = ok ? (marketStationFlows(at!, sc, intercity!, msg.station, day)) : null;
      sendMessage({ kind: "icStation", id: msg.id, version: msg.version, mask: ok ? (sc?.part ?? intercity!).solved_mask() : 0, packed: packed && packed.length ? packed : null }, packed ? [packed.buffer] : []);
    } else if (msg.kind === "purposeModes") {
      // one everyday purpose's legs (T-158); a city without that purpose answers empty, not null
      const layer = live ? everyday.get(msg.city) : undefined;
      const modes = !live ? null : layer && msg.purpose < layer.purpose_count() ? (msg.terminals ? layer.cell_modes_of_day_terminals(msg.purpose, day) : withNone(layer.cell_modes_of_day(msg.purpose, day), layer.cell_unreach_day(msg.purpose, day))) : new Float32Array(0);
      sendMessage({ kind: "purposeModes", id: msg.id, version: msg.version, mask: live ? a!.solved_mask() : 0, modes }, modes ? [modes.buffer] : []);
    } else if (msg.kind === "transfers") {
      if (split) {
        // T-3373 B: every population this worker holds, whether or not it holds the zone asked about
        const pairs = netLive ? transfersAt(at!, msg.version === current && units.every(q => roundsHeld[q] === msg.round), msg.nodes, day, covers) : null;
        sendMessage({ kind: "transfers", id: msg.id, version: msg.version, mask: pairs ? covers.mask : 0, pairs }, pairs ? [pairs.buffer] : []);
      } else {
        const pairs = live ? transfersAt(at!, msg.version === current && units.every(q => roundsHeld[q] === msg.round), msg.nodes, day) : null;
        sendMessage({ kind: "transfers", id: msg.id, version: msg.version, mask: live ? a!.solved_mask() : 0, pairs }, pairs ? [pairs.buffer] : []);
      }
    } else if (msg.kind === "trip") {
      // T-195: the trip as a commute, or as an everyday purpose (T-586), each period this worker
      // holds; the cells back in world metres
      // (T-979: a zone open bare is answered by the aux worker's copy, every period solved on no network)
      // (T-4103: in a solving worker that is the aux worker too, a zone it does not solve)
      const b = aux || (bareToo && !live) ? bare.get(msg.city) : undefined;
      const api = b ? b.a : live ? a! : null;
      const answers: Float64Array[] = [], periods: number[] = [];
      if (api) {
        const o = worldToCity(msg.from[0], msg.from[1], msg.city), d = worldToCity(msg.to[0], msg.to[1], msg.city);
        const c = b ? undefined : cl;
        const k = msg.purpose ?? -1, layer = b ? b.e : everyday.get(msg.city);
        const qs = b ? PERIODS.map((_, i) => i) : split ? mine.filter((q) => (api.solved_mask() & (1 << q)) !== 0) : mine;
        for (const q of qs) {
          const v = k < 0 ? api.trip(q, o.x, o.y, d.x, d.y) : layer && k < layer.purpose_count() ? layer.trip(k, q, o.x, o.y, d.x, d.y) : new Float64Array(35);
          if (v[0] === 1) {
            const p0 = cityToWorld(v[27], v[28], msg.city), p1 = cityToWorld(v[29], v[30], msg.city);
            v[27] = p0.x; v[28] = p0.y; v[29] = p1.x; v[30] = p1.y;
            if (c) tripNodesGlobal(v, viewOf(c, api).nodeGlobal, TRIP_NODES);
          }
          answers.push(v);
          periods.push(q);
        }
      }
      sendMessage({ kind: "trip", id: msg.id, version: msg.version, mask: api ? api.solved_mask() : 0, periods, answers: api ? answers : null }, answers.map((v) => v.buffer));
    } else if (msg.kind === "icTrip") {
      // T-866: each period from the market part with the most rail (each part's rail is its own
      // network's); with no part, an answer with no rail (T-3632: why 6), and with parts but none
      // that solved the period, one the client reads as not answered (7)
      const ok = marketLive || (mcs.length === 0 && !!intercity && (live || netLive));
      // T-885: a near place or 6 km zone instead of cells
      const near = ok ? msg.near : undefined;
      const sq = !ok || near ? null : msg.sq ?? (a ? selectionSquares(msg.city, a, msg.end, msg.cells) : null);
      const go = !!near || !!sq;
      const answers: Float64Array[] = [], periods: number[] = [];
      if (go) {
        const place = MARKET_OF[msg.city];
        for (const q of at?.markets ?? mine) {
          let best: Float64Array | null = null;
          for (const c of mcs) {
            const v = near ? c.part!.market_trip_between(q, day, near.place, near.gid, msg.end, msg.far, msg.farGid) : c.part!.market_trip(q, day, place, sq!.xy, sq!.share, msg.end, msg.far, msg.farGid);
            if (v[0] !== 1) continue;
            if (!best || v[3] + v[20] + v[23] > best[3] + best[20] + best[23]) { tripNodesGlobal(v, viewOf(c, c.part!).nodeGlobal, MARKET_TRIP_NODES); best = v; }
          }
          if (!best) { best = new Float64Array(MARKET_TRIP_LAYOUT.HEAD); best[0] = 1; best[14] = mcs.length ? 7 : 6; best[13] = 1; best[6] = best[7] = best[24] = best[25] = best[26] = -1; }
          answers.push(best);
          periods.push(q);
        }
      }
      const mask = !go ? 0 : mcs.length ? mcs.reduce((m, c) => m & c.part!.solved_mask(), ALL_PERIODS) : maskOf(at?.markets ?? mine);
      sendMessage({ kind: "icTrip", id: msg.id, version: msg.version, mask, periods, answers: go ? answers : null }, answers.map((v) => v.buffer));
    } else if (msg.kind === "bare") {
      // T-325: no network in it, so any version and round; the everyday legs per solving worker's
      // periods, as each would have sent them, so the main thread adds them up as it does those
      const b = bare.get(msg.city);
      const f0 = new Float32Array(0);
      const commute = !b ? null : msg.purpose < 0 ? withNone(b.a.cell_modes_day(f0, day), b.a.cell_unreach_day(f0, day)) : f0;
      const e = msg.purpose === -2 ? null : b?.e;
      const has = !!e && msg.purpose < e.purpose_count();
      // each part its own buffer, even empty: every one is transferred
      const parts = !e ? [] : groupMasks.map((m) => has ? (msg.terminals ? e.cell_modes_of_mask_day_terminals(msg.purpose, m, day) : withNone(msg.purpose === -1 ? e.cell_modes_mask_day(m, day) : e.cell_modes_of_mask_day(msg.purpose, m, day), e.cell_unreach_mask_day(msg.purpose, m, day))) : new Float32Array(0));
      sendMessage({ kind: "bare", id: msg.id, commute, masks: parts.length ? groupMasks : [], parts }, [...(commute ? [commute.buffer] : []), ...parts.map((p) => p.buffer)]);
    } else if (msg.kind === "bareFlows") {
      // T-336: a bare zone's selection with no rail: the commuters' far end as `flows` gives it
      // (no subzones, so no rail sums), and per solving worker's periods what its `purposes` would
      const b = bare.get(msg.city);
      const packed = b ? b.a.flows_day(msg.end, msg.cells, new Float32Array(0), day) : null;
      const work = b ? groupMasks.map((m) => b.a.purpose_timing_mask_day(msg.end, msg.cells, m, day)) : [];
      const e = b?.e;
      const extra = e ? groupMasks.map((m) => e.selection_sparse_mask_day(msg.end, msg.cells, m, day)) : [];
      const names = EVERYDAY_NAMES.slice(0, e?.purpose_count() ?? 0);
      const out = packed && packed.length ? packed : null;
      sendMessage({ kind: "bareFlows", id: msg.id, packed: out, masks: b ? groupMasks : [], work, everyday: extra, names }, [...(out ? [out.buffer] : []), ...work.map((v) => v.buffer), ...extra.map((v) => v.buffer)]);
    } else if (msg.kind === "bareSquares") {
      // T-336: the solving workers hold the market but not the zone: its squares come from here
      // (T-3373 B: under the split, a zone this worker solves, for the market's holder: at the round asked about, as
      // its everyday layer's airport legs come from it)
      const b = bare.get(msg.city);
      const sq = b ? selectionSquares(msg.city, b.a, msg.end, msg.cells, b.e ?? undefined, day) : split && live ? selectionSquares(msg.city, a!, msg.end, msg.cells, everyday.get(msg.city), day) : null;
      sendMessage({ kind: "bareSquares", id: msg.id, xy: sq?.xy ?? null, share: sq?.share ?? null, ...(sq?.air ? { air: sq.air } : {}) });
    } else if (msg.kind === "airLegs") {
      // T-3500: as `icSel`: the all-mode legs from the market of every open pack over this worker's
      // periods, then every part's rail; with no part (no station reaches across a zone line) the
      // legs alone
      const place = MARKET_OF[msg.city];
      const ok = !!intercity && !!at && place !== undefined && place >= 0 && (mcs.length === 0 || marketLive);
      const all = maskOf(at?.markets ?? mine);
      const legs = (end: number, xy: Float32Array, w: Float32Array) => {
        const v = intercity!.airport_legs_day(place, end, xy, w, day, all, false);
        for (const c of mcs) {
          const r = c.part!.airport_legs_day(place, end, xy, w, day, c.part!.solved_mask(), true);
          for (let k = 0; k < v.length; k++) v[k] += r[k];
        }
        return v;
      };
      const legs0 = ok ? legs(0, msg.xy0, msg.w0) : null, legs1 = ok ? legs(1, msg.xy1, msg.w1) : null;
      const mask = !ok ? 0 : mcs.length ? mcs.reduce((m, c) => m & c.part!.solved_mask(), ALL_PERIODS) : all;
      sendMessage({ kind: "airLegs", id: msg.id, version: msg.version, mask, legs0, legs1 }, [...(legs0 ? [legs0.buffer] : []), ...(legs1 ? [legs1.buffer] : [])]);
    } else if (msg.kind === "zoneSquares") {
      // T-3503: a solving worker's copy of the zone, or the aux worker's of a zone open bare
      const za = cities.get(msg.city) ?? bare.get(msg.city)?.a;
      const r = za ? zoneSquares(msg.city, za) : null;
      sendMessage({ kind: "zoneSquares", id: msg.id, xy: r?.xy ?? null, sq: r?.sq ?? null, share: r?.share ?? null }, r ? [r.xy.buffer, r.sq.buffer, r.share.buffer] : []);
    } else if (msg.kind === "regLegs") {
      // T-3503: as `airLegs`: the all-mode legs from the market of every open pack over this
      // worker's periods (kept: they need no network), then every part's rail
      const place = MARKET_OF[msg.city];
      const ok = !!intercity && !!at && place !== undefined && place >= 0 && (mcs.length === 0 || marketLive);
      const all = maskOf(at?.markets ?? mine);
      let legs: Float64Array | null = null;
      if (ok) {
        legs = baseLegs(intercity!, msg.city, place, msg.xy, day, all, msg.kinds).slice();
        for (const c of mcs) {
          const r = c.part!.zone_legs_day(place, msg.xy, day, c.part!.solved_mask(), msg.kinds, true);
          for (let k = 0; k < legs.length; k++) if (k % 4) legs[k] += r[k];
        }
      } else if (!intercity || place === undefined || place < 0) legs = new Float64Array(0); // none: no market, or a zone outside it
      const mask = !ok ? 0 : mcs.length ? mcs.reduce((m, c) => m & c.part!.solved_mask(), ALL_PERIODS) : all;
      sendMessage({ kind: "regLegs", id: msg.id, version: msg.version, mask, legs }, legs ? [legs.buffer] : []);
    } else if (msg.kind === "icEveryday") {
      // T-4610: the market parts' answers over this worker's periods, each part's rail added
      const ok = marketLive;
      const periods = at?.markets ?? mine;
      const legs = ok ? everydayPartners(mcs.map((c) => c.part!), periods, msg.place) : null;
      const mask = !ok ? 0 : mcs.reduce((m, c) => m & c.part!.solved_mask(), maskOf(periods));
      sendMessage({ kind: "icEveryday", id: msg.id, version: msg.version, mask, legs }, legs ? [legs.buffer] : []);
    } else if (msg.kind === "icZone") {
      // T-4753: a zone's position is the same in every part
      const periods = at?.markets ?? mine;
      const zone = marketLive ? mcs[0].part!.zone_near(msg.place, msg.x, msg.y, msg.max) : null;
      const mask = !zone ? 0 : split ? ALL_PERIODS : mcs.reduce((m, c) => m & c.part!.solved_mask(), maskOf(periods));
      sendMessage({ kind: "icZone", id: msg.id, version: msg.version, mask, zone }, zone ? [zone.buffer] : []);
    } else if (msg.kind === "tripLengths") {
      // T-2365: a zone open bare from the aux worker's copy, its periods solved on no network
      const b = msg.bare ? bare.get(msg.city) : undefined;
      const ok = msg.bare ? !!b : live;
      const api = b ? b.a : a, layer = b ? b.e : everyday.get(msg.city);
      const mask = !ok ? 0 : b ? (1 << PERIODS.length) - 1 : a!.solved_mask();
      const commute = ok ? api!.trip_lengths_day(day, mask) : null;
      const ev = ok && layer ? layer.trip_lengths_day(day, mask) : null;
      const kinds = ok && layer ? layer.trip_lengths_kinds_day(day, mask) : null;
      sendMessage({ kind: "tripLengths", id: msg.id, version: msg.version, mask, edges: trip_length_edges(), commute, everyday: ev, kinds }, [...(commute ? [commute.buffer] : []), ...(ev ? [ev.buffer] : []), ...(kinds ? [kinds.buffer] : [])]);
    }
  } catch (err) {
    // a failed query answers with nothing; the pool itself carries on (after a panic, with this
    // worker replaced)
    if (isPanic(err)) return died(err);
    console.error("demand query:", err);
    if (msg.kind === "subSums" || msg.kind === "station") sendMessage({ kind: msg.kind, id: msg.id, version: msg.version, mask: 0, ...(msg.kind === "subSums" ? { sums: null, everyday: null } : { packed: null }) } as FromDemand);
    else if (msg.kind === "purposes") sendMessage({kind: "purposes", id: msg.id, version: msg.version, mask: 0, work: null, everyday: null, names: []});
    else if (msg.kind === "cellModes") sendMessage({ kind: "cellModes", id: msg.id, version: msg.version, modes: null });
    else if (msg.kind === "flowRail") sendMessage({ kind: "flowRail", id: msg.id, version: msg.version, mask: 0, sums: null });
    else if (msg.kind === "flows") sendMessage({ kind: "flows", id: msg.id, version: msg.version, packed: null });
    else if (msg.kind === "icSel" || msg.kind === "icStation") sendMessage({ kind: msg.kind, id: msg.id, version: msg.version, mask: 0, packed: null });
    else if (msg.kind === "purposeModes") sendMessage({ kind: "purposeModes", id: msg.id, version: msg.version, mask: 0, modes: null });
    else if (msg.kind === "transfers") sendMessage({ kind: "transfers", id: msg.id, version: msg.version, mask: 0, pairs: null });
    else if (msg.kind === "trip") sendMessage({ kind: "trip", id: msg.id, version: msg.version, mask: 0, periods: [], answers: null });
    else if (msg.kind === "icTrip") sendMessage({ kind: "icTrip", id: msg.id, version: msg.version, mask: 0, periods: [], answers: null });
    else if (msg.kind === "bare") sendMessage({ kind: "bare", id: msg.id, commute: null, masks: [], parts: [] });
    else if (msg.kind === "bareFlows") sendMessage({ kind: "bareFlows", id: msg.id, packed: null, masks: [], work: [], everyday: [], names: [] });
    else if (msg.kind === "bareSquares") sendMessage({ kind: "bareSquares", id: msg.id, xy: null, share: null });
    else if (msg.kind === "airLegs") sendMessage({ kind: "airLegs", id: msg.id, version: msg.version, mask: 0, legs0: null, legs1: null });
    else if (msg.kind === "zoneSquares") sendMessage({ kind: "zoneSquares", id: msg.id, xy: null, sq: null, share: null });
    else if (msg.kind === "regLegs") sendMessage({ kind: "regLegs", id: msg.id, version: msg.version, mask: 0, legs: null });
    else if (msg.kind === "icEveryday") sendMessage({ kind: "icEveryday", id: msg.id, version: msg.version, mask: 0, legs: null });
    else if (msg.kind === "icZone") sendMessage({ kind: "icZone", id: msg.id, version: msg.version, mask: 0, zone: null });
    else if (msg.kind === "tripLengths") sendMessage({ kind: "tripLengths", id: msg.id, version: msg.version, mask: 0, edges: new Float32Array(0), commute: null, everyday: null, kinds: null });
  }
}

/** T-327: ask the waiting questions again; those still ahead of this worker wait on. */
function answerWaiting() {
  const w = waiting;
  waiting = [];
  for (const m of w) query(m);
}

/**
 * Transfers with either end at one of `nodes` (T-176): every population of the job, every period
 * this worker holds, each (arriving, leaving) route node pair once. Asked for one station complex
 * on selection, so the answer is a few thousand numbers, never the whole network's. T-3373 B, with `exactSums`:
 * in whole steps in an f64, by route node pair, so the page's sum over workers is the same however they hold the
 * populations (the clock's platform crowds read it).
 */
function transfersAt(at: Version, allLive: boolean, nodes: Uint32Array, day: number, covers?: { pops: Set<string>; of: Set<string>; masks: Map<string, number>; mask: number }): Float32Array | Float64Array {
  const sum = new Map<number, number>(), jobNodes = at.nodes;
  // (T-3373 B `covers`: the populations added here, and every one of the clusters holding an asked node, added here
  // or not; a cluster's market part as `market:k`, the clusters split alike in every worker)
  const asked = covers ? new Set(nodes) : null;
  at.clusters.forEach((c, k) => {
    if (covers && c.nodeGlobal.some((g) => asked!.has(g))) {
      for (const id of c.cities) covers.of.add(id);
      if (c.market) covers.of.add(`${MARKET_POP}:${k}`);
    }
    // T-392: a cluster mid-solve has no figures for this network yet (T-402: nor one of a later group)
    if (!isHeld(c) && !(allLive && (groupOf.get(c) ?? stageGroup) === stageGroup)) return;
    if (covers) {
      for (const id of c.cities) { const p = cities.get(id); if (p && c.pops.includes(p)) { covers.pops.add(id); covers.masks.set(id, p.solved_mask()); } }
      if (c.part && c.pops.includes(c.part)) { const mk = `${MARKET_POP}:${k}`; covers.pops.add(mk); covers.masks.set(mk, c.part.solved_mask()); }
      for (const p of c.pops) covers.mask &= p.solved_mask();
    }
    for (const p of c.pops) {
      const view = viewOf(c, p), local = nodeLocal(view, jobNodes);
      const sel = new Uint8Array(view.nodeGlobal.length);
      let any = false;
      for (const r of nodes) {
        const l = r < jobNodes ? local[r] : -1;
        if (l >= 0) (sel[l] = 1), (any = true);
      }
      if (!any) continue;
      const v = p.transfers_day(sel, day);
      for (let k = 0; k + 2 < v.length; k += 3) {
        const key = view.nodeGlobal[v[k]] * jobNodes + view.nodeGlobal[v[k + 1]];
        sum.set(key, (sum.get(key) ?? 0) + (exactSums ? stepOf(v[k + 2]) : v[k + 2]));
      }
    }
  });
  const out = exactSums ? new Float64Array(3 * sum.size) : new Float32Array(3 * sum.size);
  let o = 0;
  for (const [key, riders] of exactSums ? [...sum].sort((x, y) => x[0] - y[0]) : sum) {
    out[o++] = Math.floor(key / jobNodes); out[o++] = key % jobNodes; out[o++] = riders;
  }
  return out;
}

/**
 * T-326: a station's riders from one city, on its own network (T-756). A station outside it
 * gets the answer a population set on the whole network gives for a station it cannot reach: no
 * riders, every zone listed (`DemandApi.station_riders_day`).
 */
function stationRiders(at: Version, c: JobCluster | undefined, a: DemandApi, station: number, day: number): Float32Array {
  const view = c?.views.get(a);
  const ls = view && view.net.lineN.length ? view.stLocal[station] ?? -1 : -1;
  if (ls >= 0) return a.station_riders_day(ls, day);
  return at.railed && station < at.stations ? new Float32Array(4 + 2 * a.info()[1]) : new Float32Array(0);
}
/** The same for the market's longer trips (`IntercityApi.station_flows_day`), from the part of
 * the station's cluster `c` (T-409); `m` answers for a station in no market cluster. */
function marketStationFlows(at: Version, c: JobCluster | undefined, m: IntercityApi, station: number, day: number): Float64Array {
  const ls = c ? c.stLocal[station] ?? -1 : -1;
  if (ls >= 0) return c!.part!.station_flows_day(ls, day);
  return station < at.stations ? m.no_station_flows() : new Float64Array(0);
}

/**
 * T-1008, T-2136: the market's corridor table (the pairs with longer trips or commutes, which depend on
 * neither the period nor the network; most of the market's place pairs have none) is held whole by
 * no one. The page gets its book once per key (game/demand.ts `CorridorBook`: the rows' count, a key
 * of all of it, each place's sums for the city view), asks a solving worker for a few places' rows
 * when a view needs them (`rowsFor`, from the WASM's own figures), and each period's rail comes by
 * corridor with its two places and share flying (`railMemo`). It was 118 MB on the page and as much
 * again to make in a worker on the New York save (8.5M rows in 2026-11, growing with the square of the
 * places). T-1204: the parts and compositions of one world share their corridors (`corridors_id`),
 * so its rows are worked out once for them all; T-1354: the book is made again for each composition
 * (`composedOf`), since its shares flying and on two lands are the open packs', so it never depends on
 * the order packs arrived in. T-2485: only the worker holding period 0's market sends it, any worker
 * once the page asks again (`corridorsAgain`).
 */
interface Book { id: number; comp: string | undefined; key: string; n: number; totals: Float64Array; own: Float64Array; apart: Float64Array }
let madeBook: Book | null = null;
const sentTables = new Set<string>();
/** the page asked for the books again (`corridorsAgain`): the next result with a market sends its own */
let tableAsked = false;
const sendsTable = (q: number) => tableAsked || (q === 0 && mkt.includes(0));
function corridorBook(p: IntercityApi): Book {
  const id = p.corridors_id(), comp = composedOf.get(p);
  if (madeBook?.id === id && madeBook.comp === comp) return madeBook;
  const np = REGISTRY.market.places.length;
  const s = p.table_summary(np);
  // (T-3509: the own rows' longer trips rounded to 32 bits, as the rows and the page's old table hold them)
  // (T-2216: each place's share of its own row between zones on two lands comes after, for the city view's No route)
  const own = s.slice(2 + 3 * np, 2 + 5 * np);
  for (let i = 0; i < own.length; i += 2) own[i] = Math.fround(own[i]);
  madeBook = { id, comp, key: `${s[0]}:${(s[1] >>> 0).toString(36)}`, n: s[0], totals: s.slice(2, 2 + 3 * np), own, apart: s.slice(2 + 5 * np, 2 + 6 * np) };
  railMemo.clear();
  return madeBook;
}
/** each corridor with rail under the book in hand: its two places and share flying (`shareCode`), or
 * null for one that is no table row (no trips, no commutes), which the page never counted */
const railMemo = new Map<number, [number, number, number] | null>();

/** T-2136: the table rows touching `place` (game/demand.ts `CorridorRows`), from the market whose
 * book has `key`; null when this worker holds no such market (not open yet, or another). */
function rowsFor(key: string, place: number): CorridorRows | null {
  const b = madeBook;
  if (b?.key !== key) return null;
  const p = [intercity, ...marketParts.values()].find((x) => x && x.corridors_id() === b.id && composedOf.get(x) === b.comp);
  if (!p) return null;
  const v = p.place_rows(Uint32Array.of(place)), n = v.length / 7;
  const r: CorridorRows = { key, n, at: new Uint32Array(n), from: new Uint32Array(n), to: new Uint32Array(n), longer: new Float32Array(n), commute: new Float64Array(n), air: new Uint16Array(n), car: new Uint16Array(n) };
  for (let k = 0; k < n; k++) {
    r.at[k] = v[7 * k]; r.from[k] = v[7 * k + 1]; r.to[k] = v[7 * k + 2]; r.longer[k] = v[7 * k + 3]; r.commute[k] = v[7 * k + 4];
    r.air[k] = shareCode(v[7 * k + 5]); r.car[k] = shareCode(v[7 * k + 6]);
  }
  return r;
}

/** T-1008: period `q`'s corridor figures over the market's parts: the book, the period's shares
 * (the first part's that solved it; the trips are the same in every part) and the table rows with
 * rail, each part's own network's added up, by corridor ascending, six numbers each (corridor, rail
 * trips, commute rail legs, its two places, its share flying as a `shareCode`). */
function marketCorridors(parts: IntercityApi[], q: number) {
  if (!parts.length) return null;
  const made = corridorBook(parts[0]);
  let shares: number[] = [];
  const rail = new Map<number, [number, number]>();
  for (const p of parts) {
    const s = p.corridor_shares(q);
    if (!s.length) continue;
    if (!shares.length) shares = Array.from(s);
    const v = p.corridor_rail(q);
    for (let i = 0; i < v.length; i += 3) {
      const r = rail.get(v[i]);
      if (r) { r[0] += v[i + 1]; r[1] += v[i + 2]; } else rail.set(v[i], [v[i + 1], v[i + 2]]);
    }
  }
  const fresh = [...rail.keys()].filter((c) => !railMemo.has(c));
  if (fresh.length) {
    const at = parts[0].rows_at(Uint32Array.from(fresh));
    fresh.forEach((c, k) => railMemo.set(c, Number.isNaN(at[6 * k + 2]) ? null : [at[6 * k], at[6 * k + 1], shareCode(at[6 * k + 4])]));
  }
  const rows = [...rail.keys()].filter((c) => railMemo.get(c)).sort((a, b) => a - b);
  const out = new Float64Array(6 * rows.length);
  rows.forEach((c, k) => { const [r, cm] = rail.get(c)!, [a, b, air] = railMemo.get(c)!; out.set([c, r, cm, a, b, air], 6 * k); });
  let book: CorridorBook | undefined;
  if (!sentTables.has(made.key) && sendsTable(q)) {
    book = { key: made.key, n: made.n, totals: made.totals.slice(), own: made.own.slice(), apart: made.apart.slice() };
    sentTables.add(made.key);
    tableAsked = false;
  }
  return { corridorKey: made.key, corridorBook: book, corridorShares: shares.length >= 2 ? [shares[0], shares[1]] as [number, number] : undefined, corridorRail: out };
}

/**
 * T-4192: the market's parts with the one that answers what needs no network first. A part keeps the composition it
 * was made from while its key lasts, so parts can hold fewer packs than the market of every open pack (`intercity`),
 * which is what a reload composes every part from: a part of that composition goes first, else `intercity` itself,
 * answering as on no network (`bare`: no rail of its own, solved or not).
 */
function newestFirst(parts: IntercityApi[]): { parts: IntercityApi[]; bare: IntercityApi | null } {
  const comp = intercity && composedOf.get(intercity);
  if (!parts.length || !comp) return { parts, bare: null };
  const k = parts.findIndex((p) => composedOf.get(p) === comp);
  if (k === 0) return { parts, bare: null };
  if (k > 0) return { parts: [parts[k], ...parts.slice(0, k), ...parts.slice(k + 1)], bare: null };
  return { parts: [intercity!, ...parts], bare: intercity };
}
/**
 * T-409: the market's figures in period q over its parts (`jobClusters` order). Each part's rail
 * is its own network's; the trips, pairs and corridor trips need no network, so they are taken once,
 * from the newest composition (`newestFirst`). One part gives its own figures as they are.
 */
function marketFigures(held: IntercityApi[], q: number) {
  const { parts, bare } = newestFirst(held);
  const of = (read: (p: IntercityApi) => Float64Array, rail: (i: number) => boolean) => {
    let out: number[] = [];
    for (const p of parts) {
      const v = read(p);
      if (!v.length) continue;
      if (!out.length) out = Array.from(v);
      else for (let i = 0; i < v.length; i++) if (rail(i)) out[i] += v[i];
    }
    return out;
  };
  // round, trips, rail, 0, ms, pairs, segments over seats, then the worst loads: the largest part's;
  // then the fare sensitivity (T-1300)
  const summary = of((p) => (p === bare ? p.bare_summary(q) : p.summary(q)), (i) => i === 2 || i === 4 || i === 6 || i >= 10);
  if (bare && summary.length) summary[0] = held.map((p) => p.summary(q)).find((v) => v.length)?.[0] ?? 0;
  if (parts.length > 1 && summary.length) for (const i of [7, 8, 9]) summary[i] = Math.max(...held.map((p) => p.summary(q)[i] ?? 0));
  // the longer trips, the commutes, the everyday pairs (T-1175), then (T-1229) the pairs by purpose,
  // four each: only the rail is a part's own
  const partSummary = (p: IntercityApi) => (p === bare ? p.bare_part_summary(q) : p.part_summary(q));
  const ps = of(partSummary, (i) => (i < 6 ? i % 2 === 1 : i >= 8 && (i - 8) % 4 === 1));
  // T-1175: the everyday pairs' walkers are every pair's with no rail (the first part's) less
  // those each part's rail takes (its own with no rail less its own), in all and for each purpose
  if (parts.length > 1 && ps.length >= 7) {
    const each = parts.map(partSummary).filter((v) => v.length >= 7);
    for (const [at, base] of [[6, 7], ...Array.from({ length: Math.max(0, (ps.length - 8) >> 2) }, (_, k) => [8 + 4 * k + 2, 8 + 4 * k + 3])]) {
      const b = each[0][base] ?? each[0][at];
      ps[at] = Math.max(0, b - each.reduce((s, v) => s + ((v[base] ?? b) - v[at]), 0));
    }
    if (summary.length) summary[3] = ps[6];
  }
  return {
    summary,
    parts: ps,
    ...marketCorridors(parts, q),
    // T-378: the same in every part
    elsewhere: parts.length ? Array.from(parts[0].elsewhere(q)) : [],
    everydayPlaces: everydayPlaces(parts, bare, q),
  };
}
/** T-3503: the everyday outings across a zone line by place in period q over the market's parts,
 * five numbers a place with any (place, legs, rail legs, walking legs, no-way legs): the legs and the walking
 * with no rail the same in every part, the rail each part's own and the walkers each part's rail takes. */
function everydayPlaces(parts: IntercityApi[], bare: IntercityApi | null, q: number): number[] {
  const out: number[] = [];
  for (const [p, [legs, rail, walk, , apart, apartRail]] of mergedEveryday(parts.map((p) => (p === bare ? p.bare_everyday_place_legs(q) : p.everyday_place_legs(q))))) out.push(p, legs, rail, Math.max(0, walk), Math.max(0, apart - apartRail));
  return out;
}
/** Each part's `everyday_place_legs` (or `everyday_partner_legs`) answer for one period as one by place: legs, rail, walking, walking with no
 * rail, then (T-2216) the legs between two lands and each part's rail on them. */
function mergedEveryday(answers: ArrayLike<number>[]): Map<number, [number, number, number, number, number, number]> {
  const by = new Map<number, [number, number, number, number, number, number]>();
  for (const v of answers) {
    for (let i = 0; i + 6 < v.length; i += 7) {
      const e = by.get(v[i]);
      if (!e) by.set(v[i], [v[i + 1], v[i + 2], v[i + 3], v[i + 4], v[i + 5], v[i + 6]]);
      else { e[1] += v[i + 2]; e[2] -= v[i + 4] - v[i + 3]; e[5] += v[i + 6]; }
    }
  }
  return by;
}
/** T-4610: one place's everyday outings across its lines over `periods`, by partner place: four numbers each
 * (place, legs, rail legs, walking legs), each part's rail added as `everydayPlaces` does. */
function everydayPartners(held: IntercityApi[], periods: number[], place: number): Float64Array {
  const by = new Map<number, [number, number, number]>();
  const { parts, bare } = newestFirst(held);
  for (const q of periods) {
    for (const [p, [legs, rail, walk]] of mergedEveryday(parts.map((x) => (x === bare ? x.bare_everyday_partner_legs(q, place) : x.everyday_partner_legs(q, place))))) {
      const e = by.get(p) ?? by.set(p, [0, 0, 0]).get(p)!;
      e[0] += legs; e[1] += rail; e[2] += Math.max(0, walk);
    }
  }
  return Float64Array.from([...by].flatMap(([p, v]) => [p, ...v]));
}
/** Where a trip answer's pair and route counts sit (`count`, the routes' next), and its pairs' two
 * route nodes (`node`): `DemandApi.trip`'s (trip.rs) and `IntercityApi.market_trip`'s (market_trip.rs). */
const TRIP_NODES = { ...TRIP_LAYOUT, count: 24, node: 2 };
const MARKET_TRIP_NODES = { ...MARKET_TRIP_LAYOUT, LEG_LEN: TRIP_LAYOUT.LEG_LEN, count: 11, node: 0 };
/** A trip answer's route nodes from its cluster's network to the whole network's, the ones the
 * client reads: each pair's two, then each route's legs' boarding and alighting. */
function tripNodesGlobal(v: Float64Array, nodeGlobal: Uint32Array, { HEAD, PAIR_LEN, LEG_LEN, count, node }: Record<keyof typeof TRIP_NODES, number>) {
  const g = (i: number) => { if (v[i] >= 0) v[i] = nodeGlobal[v[i]]; };
  const np = v[count], nr = v[count + 1];
  for (let k = 0; k < np; k++) { g(HEAD + k * PAIR_LEN + node); g(HEAD + k * PAIR_LEN + node + 1); }
  let o = HEAD + np * PAIR_LEN;
  for (let k = 0; k < nr; k++) {
    const n = v[o + 2];
    o += 3;
    for (let i = 0; i < n; i++, o += LEG_LEN) { g(o + 1); g(o + 2); }
  }
}

/**
 * A period's `seg`, `board` and `alight` split by trip purpose (T-158, demandProtocol `parts`):
 * work is every city's commutes, then the everyday layer's purposes, then the regional market's
 * longer trips. They add up to the result's totals; crowding is never split. Each cluster's route
 * nodes go to their place in the whole network's (T-326).
 */
/** a new sum of `n` values across populations: f64 whole steps under `exactSums`, else f32 */
const newSum = (n: number): PartSum => (exactSums ? new Float64Array(n) : new Float32Array(n));
/** a term of such a sum */
const termOf = (x: number, scale = LOAD_SCALE) => (exactSums ? stepOf(x, scale) : x);
/** the order such a sum takes `xs` in */
const inOrder = <T>(xs: readonly T[]): readonly T[] => (reverseSums ? xs.slice().reverse() : xs);
/** a sum as the kernel and the results take it: rounded to f32 once */
const asF32 = (a: PartSum): Float32Array => (a instanceof Float32Array ? a : toF32(a));

/** T-4220: per zone of clusters `cs`, its commutes (`a`) and everyday layer (`e`) among their populations: its own, or
 * its stand-ins where it is frozen aside */
function zonePops(cs: readonly JobCluster<Reader>[]): Map<CityId, { a?: Reader; e?: EverydayApi | ShownPop }> {
  const out = new Map<CityId, { a?: Reader; e?: EverydayApi | ShownPop }>();
  for (const c of cs) {
    const has = new Set<Reader>(c.pops);
    for (const id of c.cities) {
      const a = cities.get(id), e = everyday.get(id);
      out.set(id, { ...(a && has.has(a) ? { a } : {}), ...(e && has.has(e) ? { e } : {}) });
    }
    for (const p of c.pops) {
      if (!(p instanceof ShownPop) || p.kind === "market") continue;
      const id = p.key as CityId, z = out.get(id) ?? {};
      if (p.kind === "commute") z.a = p; else z.e = p;
      out.set(id, z);
    }
  }
  return out;
}

function purposeParts(q: number, nr: number, clusters: readonly JobCluster<Reader>[], regional: boolean, pick: (a: Reader) => boolean = () => true) {
  const days = clusters.flatMap((c) => c.pops.filter(isEveryday));
  // (T-3373 B: under the split, the purposes of the clusters' zones other workers hold too, so every part has the
  // blocks one worker holding them all would, and the market's outings go to them the same way)
  const elsewhere = clusters.flatMap((c) => c.cities.map((id) => planKinds.get(id) ?? 0));
  const kinds = Math.min(EVERYDAY_KEYS.length, Math.max(0, ...days.map((e) => e.purpose_count()), ...elsewhere));
  const keys: string[] = ["work", ...EVERYDAY_KEYS.slice(0, kinds)];
  if (regional) keys.push("longer");
  const seg = newSum(keys.length * nr), board = newSum(keys.length * nr), alight = newSum(keys.length * nr);
  // T-1373: the market's longer trips times their lean (`IntercityApi.lean_loads`), seg, board and
  // alight one after another
  let lean: PartSum | undefined;
  for (const c of inOrder(clusters)) {
    // T-756: each population's route nodes go through its own view
    let map = c.nodeGlobal, m = map.length;
    const to = (p: Reader) => { map = viewOf(c, p).nodeGlobal; m = map.length; };
    const add = (out: PartSum, at: number, v: ArrayLike<number>, from = 0) => {
      if (v.length < from + m) return; // nothing solved for this population (no network)
      for (let r = 0; r < m; r++) out[at * nr + map[r]] += termOf(v[from + r]);
    };
    for (const a of inOrder(c.pops)) if (kindOf(a) === "commute" && pick(a)) { to(a); add(seg, 0, a.seg(q)); add(board, 0, a.board(q)); add(alight, 0, a.alight(q)); }
    for (const e of inOrder(c.pops)) {
      if (!isEveryday(e) || !pick(e)) continue;
      to(e);
      const v = e.part_loads(q), k1 = Math.min(kinds, e.purpose_count());
      if (v.length !== 3 * e.purpose_count() * m) continue;
      for (let k = 0; k < k1; k++) { add(seg, 1 + k, v, 3 * k * m); add(board, 1 + k, v, (3 * k + 1) * m); add(alight, 1 + k, v, (3 * k + 2) * m); }
    }
    if (regional && c.part && pick(c.part)) {
      const at = keys.length - 1, part = c.part;
      to(part);
      add(seg, at, part.seg(q)); add(board, at, part.board(q)); add(alight, at, part.alight(q));
      // T-276: the regional layer's commutes between zones are work: moved from longer trips to it
      const v = part.commute_loads(q);
      const move = (v: Float32Array, from: number, to: number) => {
        for (let r = 0; r < m; r++) {
          const g = map[r], s = termOf(v[from + r]), b = termOf(v[from + m + r]), a = termOf(v[from + 2 * m + r]);
          seg[to * nr + g] += s; seg[at * nr + g] -= s;
          board[to * nr + g] += b; board[at * nr + g] -= b;
          alight[to * nr + g] += a; alight[at * nr + g] -= a;
        }
      };
      if (v.length === 3 * m) move(v, 0, 0);
      // T-1175: its everyday outings across a zone line are their purposes', a block each
      const e = part.everyday_loads(q);
      if (e.length && e.length % (3 * m) === 0) for (let k = 0; k < Math.min(kinds, e.length / (3 * m)); k++) move(e, 3 * k * m, 1 + k);
      const l = part.lean_loads(q);
      if (l.length === 3 * m) {
        lean ??= newSum(3 * nr);
        for (let k = 0; k < 3; k++) for (let r = 0; r < m; r++) lean[k * nr + map[r]] += termOf(l[k * m + r]);
      }
    }
  }
  return { keys, seg, board, alight, ...(lean ? { lean } : {}) };
}

/**
 * T-409: a market part for every market cluster's key: the part that had the key, else one of the
 * newest composition whose key is gone (set up afresh), the composed market itself first, else a
 * new one beside it. Parts left over are freed (never the composed market itself).
 */
function assignParts(regional: IntercityApi, split: Cluster[]) {
  const keys = [...new Set(split.filter((c) => c.market).map((c) => c.marketKey))];
  const spare = [...marketParts].filter(([k]) => !keys.includes(k)).map(([k, p]) => (marketParts.delete(k), p));
  const used = new Set(marketParts.values());
  const usable = spare.filter((p) => p !== regional && regional.same_market(p));
  if (!used.has(regional)) usable.unshift(regional);
  for (const k of keys) {
    if (marketParts.has(k)) continue;
    let p = usable.shift();
    if (!p) { p = regional.beside(); composedOf.set(p, composedOf.get(regional) ?? ""); }
    marketParts.set(k, p);
    used.add(p);
  }
  for (const p of new Set(spare)) {
    if (used.has(p) || p === regional) continue;
    held.delete(p);
    heldQ.delete(p);
    p.free();
  }
}

/** T-4220: what a job's set-up, readers and local solve (`jobTools`) take of it */
interface JobCtx {
  version: number;
  rounds: number;
  n: DemandNetwork;
  /** the network's route nodes (2 x its stops): the whole network's sums are this long */
  nodes: number;
  exactMarket?: boolean;
  nearChunks?: boolean;
  /** set_network's ms since a result last carried them */
  setupMs: number;
  /** periods solved, for `done` */
  periodsSolved: number;
  /** T-3373 B stage 8: whether this worker solves period `q` of population `a` under a split plan with copies */
  solvesQ?: (a: Reader, q: number) => boolean;
}
/** T-4220: what a solve's local stage books: the periods it keeps (`keptOf` as the populations stand once set up), and
 * its T-2729 units' expected ms and whether they come before the zone in view's figures */
interface LocalBooks {
  keptOf: (c: JobCluster<Reader>) => number;
  localExp: (c: JobCluster<Reader>, fresh: readonly Reader[], q: number) => number | null;
  inView: (c: JobCluster<Reader>, stage: 0 | 1) => boolean;
}
/** `localSolve`'s options (its comment). With `books`, a solve's local stage, which counts its units (`work`) and marks
 * the cluster set up (`ready`); with `keep` instead, a side job's (T-4220): the periods (bits) every population keeps
 * as shown, nothing booked */
type LocalOpts = {
  ratioSig?: string;
  shared?: (PartSum | undefined)[];
  win?: { sub: IntercityApi; less: (q: number) => Float32Array | null };
  stage?: 0 | 1;
  done?: (q: number, last: boolean) => void;
  periods?: readonly number[];
  hl?: HeldLocal;
} & ({ books: LocalBooks; keep?: undefined } | { books?: undefined; keep: number });

/**
 * T-4220 stage 4: a job's set-up of populations on its network, the readers of a cluster's figures and the local solve,
 * made for each solve by `run` and for each side job by `sideJob`. They read the job only through `ctx`; the worker
 * state they write is that of the populations they set up and solve.
 */
function jobTools(ctx: JobCtx) {
  // (the job's own route nodes: a side job's network is not the solve in hand's)
  const { n } = ctx, jobNodes = ctx.nodes;
  // the cities' commutes, then their everyday layers, then the market, each in `solveOrder`'s order: the
  // set-up order moves each worker's first solve in WASM by seconds (T-405, T-414), and this one was measured
  const setUpOrder = (pops: Population[]) => [...pops.filter((p) => p instanceof DemandApi), ...pops.filter((p) => p instanceof EverydayApi), ...pops.filter((p) => !(p instanceof DemandApi) && !(p instanceof EverydayApi))];
  const setUpPops = (c: JobCluster<Reader>, pops: Population[], beside?: { sub: IntercityApi; part: IntercityApi }) => {
    for (const p of pops) {
      const m = viewOf(c, p).net;
      held.delete(p);
      disturbed(p);
      p.set_complexes(m.complex);
      p.set_upgrades(m.ups ?? new Uint8Array(0));
      // T-2926, before set_network. Unguarded so a population type without the setter fails the typecheck (T-3909, T-3919)
      p.set_tram_lines(m.tram ?? new Uint8Array(0));
      p.set_stairs(m.pierLines ?? new Uint8Array(0), m.streetStops ?? new Uint8Array(0)); // T-3888, before set_network
      p.set_passages(m.passages ?? new Uint32Array(0));
      p.set_apart(m.apart ?? new Uint32Array(0)); // T-4048
      p.set_span(m.span ?? new Float32Array(0));
      p.set_gaps(m.gaps ?? new Float32Array(0)); // T-4514, before set_network
      p.set_back_stops(m.back ?? new Uint32Array(0)); // T-3348, before set_network          // T-1277: riders weigh fares by their country's income and pay the curve times its scale;
      // the market takes the curve as set, at `marketFareWeight` (T-2670, T-3239: its route
      // search charges that), and (T-1286) each trip's at its origin's scale over its default's
      let scale = 1, rounded: ReturnType<typeof roundedDefault> = null;
      if (p instanceof IntercityApi) {
        p.set_fare_weight(marketFareWeight(m.fare.scales));
        // T-3766: with fares by city, a city with a multiple of its own weighs at its own
        if (m.fare.byCity) { const fx = marketFareFactors(m.fare); p.set_fare_factors_by(JSON.stringify(fx.byCountry), JSON.stringify(fx.byZone)); }
        else p.set_fare_factors(JSON.stringify(fareFactors(m.fare.scales)));
        p.set_sampled(!ctx.exactMarket);
        p.set_far_chunks(!ctx.nearChunks);
        // T-377: the market takes stations as longitude and latitude, each zone in its own frame
        const ll = new Float64Array(m.stXY.length);
        for (let k = 0; k < ll.length; k += 2) [ll[k], ll[k + 1]] = worldToLonLat(m.stXY[k], m.stXY[k + 1]);
        // T-1464: the bus corridors' stretches, as the stations
        const cxy = m.catchXY ?? new Float32Array(0), cll = new Float64Array(cxy.length);
        for (let k = 0; k < cll.length; k += 2) [cll[k], cll[k + 1]] = worldToLonLat(cxy[k], cxy[k + 1]);
        p.set_bus_ll(m.catchN ?? new Uint32Array(0), cll);
        ctx.setupMs += beside && p === beside.sub ? p.set_network_ll_beside(beside.part, ll, m.lineN, m.stops, m.times, m.tph, m.cars) : p.set_network_ll(ll, m.lineN, m.stops, m.times, m.tph, m.cars);
      } else {
        if (p instanceof DemandApi) p.set_chunked(!ctx.exactMarket);
        const city = c.cities.find((id) => cities.get(id) === p || everyday.get(id) === p)!;
        const country = cityById(city).country;
        p.set_fare_weight(fareWeight(country));
        // T-3766: its own city's multiple with fares by city (`faresIn`), else its country's
        const here = faresIn(m.fare, city);
        scale = fareScale(country, here.scales);
        rounded = roundedDefault(here, country); // T-1662
        popScales.set(p, countryFareScales(country, here));
        const xy = m.stXY.slice();
        for (let k = 0; k < xy.length; k += 2) {
          const w = worldToCity(xy[k], xy[k + 1], city);
          xy[k] = w.x; xy[k + 1] = w.y;
        }
        const cxy = m.catchXY ? m.catchXY.slice() : new Float32Array(0);
        for (let k = 0; k < cxy.length; k += 2) {
          const w = worldToCity(cxy[k], cxy[k + 1], city);
          cxy[k] = w.x; cxy[k + 1] = w.y;
        }
        p.set_bus(m.catchN ?? new Uint32Array(0), cxy);
        ctx.setupMs += p.set_network(xy, m.lineN, m.stops, m.times, m.tph, m.cars);
        if (p instanceof DemandApi) layoutAt(p, ctx.version);
        p.set_ferry(m.ferry ?? new Uint8Array(0)); // T-2196, T-3892: the outings' fans and the commute's
      }
      p.set_fares(rounded ? rounded.base : m.fare.base * scale, rounded ? rounded.perKm : m.fare.perKm * scale, m.hopKm);
      p.set_fare_mul(m.fareW ?? new Float32Array(0));
      p.set_base_mul(m.baseW ?? new Float32Array(0)); // T-3578
      p.set_fare_curve(rounded ? curveKnots(rounded) : scaledKnots(m.fare, scale));
      // T-3740: a city's at its country's multiple of the curve, as its extras are charged (`popScales`); the
      // market's as set
      const fz = demandZones(m.fare, m.fz, p instanceof IntercityApi ? 1 : popScales.get(p)?.rate ?? scale, { dist: m.fzDist, passOff: m.fzPassOff, pass: m.fzPass });
      p.set_fare_zones(fz.st, fz.off, fz.usd, fz.dist, fz.passOff, fz.pass);
      // T-1801: the market's trips change lines free (its fares weigh by income group)
      if (!(p instanceof IntercityApi)) p.set_transfer_fare(Math.min(transferFare(m.fare) * scale, rounded ? rounded.base : m.fare.base * scale)); // T-3689: never above the base fare charged
    }
  };
  // the clusters' loads, all their populations', per route node of the whole network
  // (`pick`: only those populations, T-1607; `market`: the market's times this per route node, T-3748)
  // `fare`: the values are a fare extra, in the population's own dollars (a city's: the curve at its country's
  // multiple, `popScales`; the market's: the curve as set). T-3753: each route node's is charged at the multiple
  // of the stop it leaves (`fare.at`, absent: all 1), the base's or the rate's (`fare.of`)
  const sumAll = (cs: JobCluster<Reader>[], read: (a: Reader) => Float32Array, out: PartSum = newSum(jobNodes), at = 0, pick?: (a: Reader) => boolean, fare?: { at?: Float32Array; of: "base" | "rate" }, step?: number): PartSum => {
    const scale = step ?? (fare ? FARE_SCALE : LOAD_SCALE);
    for (const c of inOrder(cs)) {
      for (const a of inOrder(c.pops)) {
        if (pick && !pick(a)) continue;
        const map = viewOf(c, a).nodeGlobal, v = read(a);
        const own = fare && kindOf(a) !== "market" ? popScales.get(a)?.[fare.of] ?? 1 : 1, s = fare?.at;
        if (s || own !== 1) {
          // a stop in the population's own country adds its value as it is (f32 multiples, so compared as f32)
          const o = Math.fround(own);
          for (let k = 0; k < map.length; k++) { const x = s ? s[map[k]] : 1; out[at + map[k]] += termOf(x === o ? v[k] ?? 0 : (v[k] ?? 0) * x / own, scale); }
        } else for (let k = 0; k < map.length; k++) out[at + map[k]] += termOf(v[k] ?? 0, scale);
      }
    }
    return out;
  };
  // the cluster's loads on a population's own route nodes; at a pad, the riders aboard as
  // its boardings (`PopView.pads`)
  const ownOfIn = (c: JobCluster<Reader>, a: Reader, total: PartSum) => {
    const N = jobNodes, { nodeGlobal: map, pads } = viewOf(c, a), nr = map.length, own = new Float32Array(3 * nr);
    for (let k = 0; k < nr; k++) { const g = map[k]; own[k] = total[g]; own[nr + k] = total[N + g]; own[2 * nr + k] = total[2 * N + g]; }
    for (const k of pads) { own[nr + k] = own[k]; own[2 * nr + k] = 0; }
    return own;
  };
  // T-1255: per route node of the whole network, the riders coming to the platforms of clusters
  // `cs` in period q: the free-flow pass's boardings, at least the rounds' (before the cap)
  const comeRaw = (cs: JobCluster<Reader>[], q: number, pick?: (a: Reader) => boolean): [PartSum, PartSum] =>
    [sumAll(cs, (a) => boardsOf(a).free[q] ?? a.board(q), undefined, 0, pick), sumAll(cs, (a) => boardsOf(a).rounds[q] ?? a.board(q), undefined, 0, pick)];
  const comeOf = (cs: JobCluster<Reader>[], q: number, pick?: (a: Reader) => boolean): Float32Array => { const [f, r] = comeRaw(cs, q, pick); return comeMax(asF32(f), asF32(r)); };
  // T-1530: the transfers in at each route node of the whole network, every kind of day: a
  // population's weekday figures times the factor its `transfers_day` scales its pairs by
  const xferDays = (cs: JobCluster<Reader>[], q: number, pick?: (a: Reader) => boolean): PartSum => {
    const N = jobNodes, D = DEMAND_DAYS.length, out = newSum(D * N);
    const table = dayTable ??= day_factors(), K = 2 + EVERYDAY_KEYS.length, P = PERIODS.length;
    const f = (day: number, p: number) => (day === 0 ? 1 : table[(day * K + p) * P + q] ?? 1);
    for (const c of inOrder(cs))
      for (const a of inOrder(c.pops)) {
        if (pick && !pick(a)) continue;
        const v = a.transfers_in(q);
        if (!v.length) continue;
        const map = viewOf(c, a).nodeGlobal;
        const kinds = isEveryday(a) ? a.kind_totals(q) : null, kind = kindOf(a);
        for (let day = 0; day < D; day++) {
          let k = 1;
          if (kind === "commute") k = f(day, 0);
          else if (kind === "market") k = f(day, K - 1);
          else if (kinds && day !== 0) {
            // the purposes' transfers are kept together: their rail riders' mean factor
            let rail = 0, weighted = 0;
            for (let i = 0; 3 * i + 1 < kinds.length; i++) { rail += kinds[3 * i + 1]; weighted += kinds[3 * i + 1] * f(day, 1 + i); }
            k = rail > 0 ? weighted / rail : 0;
          }
          for (let j = 0, o = day * N; j < map.length; j++) out[o + map[j]] += termOf(v[j] * k);
        }
      }
    return out;
  };
  // period q's figures over the clusters `cs` (all of them for a result), as the state stands.
  // `part` (T-1543): this worker's part of the period's origins, its market left out of a period
  // it does not hold (`noMarket`)
  // (T-1607 `part.side`: one side of a shared period, its populations alone, with the boardings
  // `arrive` is worked out from)
  // (T-1733 `extra`: loads to add, three blocks as `step`'s totals: a shared period's market loads,
  // which the other worker holds, all counted as longer trips)
  // (T-1735 `delta`: loads to add by purpose, `marketBlocks`' blocks: a window's pairs' new loads
  // less their old)
  const figures =(q: number, round: number, ms: number, cs: JobCluster<Reader>[], part?: { at: [number, number]; noMarket: boolean; side?: Side }, extra?: PartSum, delta?: Float32Array[]) => {
    const side = part?.side, basePick = side ? (a: Reader) => onSide(side, a) : undefined;
    const pick = ctx.solvesQ ? (a: Reader) => (!basePick || basePick(a)) && ctx.solvesQ!(a, q) : basePick;
    // (T-4220: each zone's populations as the clusters hold them, its stand-ins' where it is frozen aside)
    const zp = zonePops(cs);
    // in the job's order (the registry's): the summary adds the cities up in it
    const ids = side === "market" ? [] : [...zp].filter(([, z]) => z.a && (!pick || pick(z.a))).map(([id]) => id).sort((x, y) => CITY_ORDER.get(x)! - CITY_ORDER.get(y)!);
    // the market's figures are all its parts' as they stand, whichever clusters are asked for
    // (T-4220: none where its part is a stand-in, which holds no corridors; its loads still go in by purpose)
    const hasMarket = cs.some((c) => !!c.part && (!pick || pick(c.part)));
    const market = hasMarket && !part?.noMarket && !cs.some((c) => c.part instanceof ShownPop) ? marketFigures(jobClusters.flatMap((c) => c.part ? [c.part] : []), q) : null;
    const seg = sumAll(cs, a => a.seg(q), undefined, 0, pick), board = sumAll(cs, a => a.board(q), undefined, 0, pick), alight = sumAll(cs, a => a.alight(q), undefined, 0, pick), loadOfCrush = sumAll(cs, a => a.load_of_crush(q), undefined, 0, pick, undefined, CRUSH_SCALE), fareX = sumAll(cs, a => a.fare_extra(q), undefined, 0, pick, { at: n.fareS, of: "rate" }), baseX = sumAll(cs, a => a.base_extra(q), undefined, 0, pick, { at: n.baseS, of: "base" }), xferIn = xferDays(cs, q, pick);
    if (extra) for (let k = 0; k < jobNodes; k++) { seg[k] += extra[k]; board[k] += extra[jobNodes + k]; alight[k] += extra[2 * jobNodes + k]; }
    // (less a window's old loads, which can pass a node's own)
    if (delta?.[0]) { const d = delta[0]; for (let k = 0; k < jobNodes; k++) { seg[k] = Math.max(0, seg[k] + termOf(d[k])); board[k] = Math.max(0, board[k] + termOf(d[jobNodes + k])); alight[k] = Math.max(0, alight[k] + termOf(d[2 * jobNodes + k])); } }
    const [free, rounds] = comeRaw(cs, q, pick);
    const come: [Float32Array, Float32Array] | undefined = side ? [asF32(free.slice()), asF32(rounds.slice())] : undefined;
    const board32 = asF32(board), rounds32 = asF32(rounds);
    const arrive = arriveOf(comeMax(asF32(free.slice()), rounds32), rounds32, board32);
    const citySummary = Object.fromEntries(ids.map((id) => [id, Array.from(zp.get(id)!.a!.summary(q))])) as Record<CityId, number[]>;
    for (const id of ids) { const e = zp.get(id)!.e; if (e) addSummary(citySummary[id], e.summary(q)); }
    const intercitySummary = market ? market.summary : [];
    const summary = [round, 0, 0, 0, ms, 0, 0, 0, 0, 0];
    for (const v of inOrder([...ids.map((id) => citySummary[id]), intercitySummary])) for (const k of [1, 2, 3, 5]) summary[k] += termOf(v[k] ?? 0);
    // T-1300: rail trips per curve dollar dearer on every fare, local and the market's (each
    // population's per perceived minute, summary slot 10, times its minutes a curve dollar), and
    // how far the trips' sensitivity reaches as against their riders: the sensitivity-weighted
    // mean km over the rider-weighted one (slots 11 and 12)
    const perDollar = (id: CityId) => { const c = cityById(id).country; return fareWeight(c) * fareScale(c, faresIn(n.fare, id).scales); };
    const reach = (d: number, dKm: number, rail: number, km: number) => (d < 0 && km > 0 && rail > 0 ? (dKm / d) / (km / rail) : 1);
    const ls = inOrder(ids).reduce((a, id) => {
      const v = citySummary[id], w = perDollar(id);
      return [a[0] + termOf((v[10] ?? 0) * w), a[1] + termOf((v[11] ?? 0) * w), a[2] + termOf(v[2] ?? 0), a[3] + termOf(v[12] ?? 0)];
    }, [0, 0, 0, 0]);
    const im = intercitySummary;
    const fareSense: [number, number, number, number] = [ls[0], (im[10] ?? 0) * marketFareWeight(n.fare.scales), reach(ls[0], ls[1], ls[2], ls[3]), reach(im[10] ?? 0, im[11] ?? 0, im[2] ?? 0, im[12] ?? 0)];
    const parts = purposeParts(q, jobNodes, cs, hasMarket, pick);
    if (extra && hasMarket) {
      const at = (parts.keys.length - 1) * jobNodes;
      for (let k = 0; k < jobNodes; k++) { parts.seg[at + k] += extra[k]; parts.board[at + k] += extra[jobNodes + k]; parts.alight[at + k] += extra[2 * jobNodes + k]; }
    }
    // (the commutes to work, each everyday purpose to its own, the rest to the longer trips, as `purposeParts`)
    if (delta?.[0] && hasMarket) {
      const N = jobNodes, [all, com, ...ev] = delta, last = parts.keys.length - 1, kinds = Math.min(ev.length, last - 1);
      const into = [parts.seg, parts.board, parts.alight];
      // (each part held at 0 or more, as the totals above: T-3600, a line switched off read -1,042 riders)
      for (let b = 0; b < 3; b++) for (let k = 0; k < N; k++) {
        const to = into[b];
        let rest = termOf(all[b * N + k]);
        if (com) { const x = termOf(com[b * N + k]); to[k] = Math.max(0, to[k] + x); rest -= x; }
        for (let i = 0; i < kinds; i++) { const j = (1 + i) * N + k, x = termOf(ev[i][b * N + k]); to[j] = Math.max(0, to[j] + x); rest -= x; }
        to[last * N + k] = Math.max(0, to[last * N + k] + rest);
      }
    }
    // T-260: each city's trips, rail and walked trips by purpose, `parts.keys` order less the
    // market, so the main thread can work out a weekend's mode split
    const local = parts.keys.length - (hasMarket ? 1 : 0);
    const cityParts = Object.fromEntries(ids.map((id) => {
      const v = new Array(3 * local).fill(0), s = zp.get(id)!.a!.summary(q);
      for (let k = 0; k < 3; k++) v[k] = s[1 + k] ?? 0;
      const e = zp.get(id)!.e?.kind_totals(q);
      if (e) for (let k = 0; k < Math.min(e.length, 3 * (local - 1)); k++) v[3 + k] = e[k];
      return [id, v];
    })) as Record<CityId, number[]>;
    // T-3373 B stage 2: a part (added to the others' on the page) carries its sums unrounded as well
    const exact: ExactParts | undefined = part && seg instanceof Float64Array ? {
      seg, board: board as Float64Array, alight: alight as Float64Array, loadOfCrush: loadOfCrush as Float64Array, fareX: fareX as Float64Array, baseX: baseX as Float64Array, xferIn: xferIn as Float64Array,
      ...(side ? { come: [free as Float64Array, rounds as Float64Array] as [Float64Array, Float64Array] } : {}),
      parts: { seg: parts.seg as Float64Array, board: parts.board as Float64Array, alight: parts.alight as Float64Array, ...(parts.lean ? { lean: parts.lean as Float64Array } : {}) },
    } : undefined;
    const parts32 = { keys: parts.keys, seg: asF32(parts.seg), board: asF32(parts.board), alight: asF32(parts.alight), ...(parts.lean ? { lean: asF32(parts.lean) } : {}) };
    const [seg32, alight32, crush32, fareX32, baseX32, xferIn32] = [seg, alight, loadOfCrush, fareX, baseX, xferIn].map(asF32);
    const msg = { version: ctx.version, period: q, summary, fareSense, citySummary, cityParts, intercitySummary, intercityParts: market ? market.parts : [], corridorKey: market?.corridorKey, corridorBook: market?.corridorBook, corridorShares: market?.corridorShares, corridorRail: market?.corridorRail, elsewhere: market?.elsewhere, everydayPlaces: market?.everydayPlaces, seg: seg32, board: board32, alight: alight32, arrive, loadOfCrush: crush32, fareX: fareX32, baseX: baseX32, xferIn: xferIn32, parts: parts32, ms, setupMs: ctx.setupMs, memBytes: wasm_memory_bytes(), ...(part ? { part: part.at, fareRaw: ls as [number, number, number, number] } : {}), ...(come ? { come } : {}), ...(exact ? { exact } : {}) };
    const ex = exact ? [exact.seg, exact.board, exact.alight, exact.loadOfCrush, exact.fareX, exact.baseX, exact.xferIn, ...(exact.come ?? []), exact.parts.seg, exact.parts.board, exact.parts.alight, ...(exact.parts.lean ? [exact.parts.lean] : [])].map((a) => a.buffer as ArrayBuffer) : [];
    const big = [...(come ? come.map((a) => a.buffer) : []), market?.corridorRail?.buffer, market?.corridorBook?.totals.buffer, market?.corridorBook?.own.buffer, market?.corridorBook?.apart.buffer, ...ex].filter((b): b is ArrayBuffer => !!b);
    return { msg, transfer: [seg32.buffer, board32.buffer, alight32.buffer, arrive.buffer, crush32.buffer, fareX32.buffer, baseX32.buffer, xferIn32.buffer, parts32.seg.buffer, parts32.board.buffer, parts32.alight.buffer, ...(parts32.lean ? [parts32.lean.buffer] : []), ...big] };
  };
  const sharedOf = (c: JobCluster<Reader>, q: number, shared?: (PartSum | undefined)[]) => (c.part && !(c.part.solved_mask() & (1 << q)) ? shared?.[q] : undefined);
  // T-1735: population a's period-q loads added to `out` (three blocks per route node of the whole network)
  const addOwn = (c: JobCluster<Reader>, a: Reader, q: number, out: PartSum) => {
    const N = jobNodes, map = viewOf(c, a).nodeGlobal, s = a.seg(q), b = a.board(q), l = a.alight(q);
    const t = out instanceof Float64Array ? termOf : (x: number) => x;
    for (let k = 0; k < map.length; k++) { const g = map[k]; out[g] += t(s[k]); out[N + g] += t(b[k]); out[2 * N + g] += t(l[k]); }
  };
  // T-1609: the populations `fresh` of cluster c solved alone, each of this worker's periods
  // through every round, crowding on the other populations' loads (T-1733: round by round as
  // their last solve was priced, `trail`) plus their own, then held to the trains' room
  // as `step` holds them. The others keep their figures: the result is theirs with the fresh
  // populations' in place of the ones they replace. False if a newer network came.
  // (T-1733: `ratioSig` the cluster the frozen populations last solved; `shared` a shared period's
  // market loads, for a period the market part here does not hold)
  // (T-1735 `win`: the market's pairs with an end in a window solved too, `sub` set on the
  // network as the cluster's market and solved, in the periods `less` gives, in one pass at the
  // crowding of the touched cities' last round; the result's market less `less(q)`, the window's
  // pairs' old loads, plus `sub`'s)
  // (`stage`: the T-2729 work stage its periods count in)
  // (T-2624 `done`: called as each period solved ends, `last` for the last of them; `periods`: the periods'
  // order, `mine` by default: periods share no rider, so the order changes no figure)
  // (T-3373 B `hl`: under the split, the cluster's other holders' loads added in: those solving locally too
  // (`locals`) send theirs each round as they solve, the frozen ones theirs at once (`sendFrozen`); and the
  // market's holder sends the window's final, whose loads it alone holds)
  const localSolve = async (c: JobCluster<Reader>, fresh: Population[], o: LocalOpts): Promise<boolean | null> => {
    const { ratioSig = c.sig, shared, win, stage = 1, done, periods = mine, hl } = o;
    const N = jobNodes, isFresh = (a: Reader): a is Population => (fresh as readonly Reader[]).includes(a), order = c.solveOrder.filter(isFresh);
    const trails = new Map(order.map((p) => [p, trail.get(p)]));
    setUpPops(c, setUpOrder(win ? [...order, win.sub] : order), win && c.part instanceof IntercityApi ? { sub: win.sub, part: c.part } : undefined);
    const keep = o.books ? o.books.keptOf(c) : o.keep;
    keepTrails(trails, keep);
    for (const p of win ? [...fresh, win.sub] : fresh) {
      const m = p.solved_mask(), h = p === win?.sub ? undefined : heldQ.get(p);
      for (let q = 0; q < PERIODS.length; q++) if (m & (1 << q) && !(keep & (1 << q)) && (!hl || p === win?.sub || hl.solvesQ(p, q))) p.forget_period(q);
      heldQ.set(p, PERIODS.map((_, q) => (keep & (1 << q) && h?.[q]) || ""));
    }
    c.reuse = 0;
    if (o.books) ready.add(c);
    const activePeriods = periods.filter((q) => !(keep & (1 << q)) && (!hl || hl.localsQ(q).includes(hl.me)));
    const lastQ = activePeriods[activePeriods.length - 1];
    const tell = (q: number, round: number, t: PartSum, tag: "local" | "refine" | "come" | "window") => {
      const peers = hl ? hl.localsQ(q).filter((w) => w !== hl.me) : [];
      if (peers.length) sendMessage({ kind: "loads", version: ctx.version, cluster: hl!.idx, period: q, round, side: "held", loads: t, from: hl!.me, to: peers, tag }, [t.buffer]);
    };
    const stopped = () => !!pending || (stage === 0 && wholeGo >= ctx.version);
    // every other holder's (null: stopped)
    const heard = async (q: number, round: number, tag: "local" | "refine" | "come" | "window", ws?: number[]): Promise<PartSum[] | null> => {
      const list = ws ?? (hl ? hl.holdersQ(q).filter((w) => w !== hl.me) : []);
      const out: PartSum[] = [];
      for (const j of list) {
        const key = `${ctx.version}:${hl!.idx}:${q}:${round}:${j}:${tag}`;
        while (!inbox.has(key) && !stopped()) {
          await new Promise<void>((res) => (wake = res));
          wake = null;
        }
        if (stopped()) return null;
        out.push(inbox.get(key)!);
      }
      return out;
    };
    const halt = () => {
      if (pending) return false;
      if (o.books) work?.dropLocal();
      return null;
    };
    for (const q of activePeriods) {
      if (stage === 0 && wholeGo >= ctx.version) {
        if (o.books) work?.dropLocal();
        return null;
      }
      const hereQ = (a: Reader) => !hl || hl.solvesQ(a, q);
      const isFreshQ = (a: Reader): a is Population => isFresh(a) && hereQ(a);
      const orderQ = order.filter(hereQ);
      const freshQ = fresh.filter(hereQ);
      if (o.books) work?.begin(stage, o.books.localExp(c, freshQ, q), o.books.inView(c, stage), q, freshQ.length || 1);
      const sh = sharedOf(c, q, shared), shTrail = sh && c.part instanceof IntercityApi ? sharedTrail.get(c.part)?.[q] : undefined;
      // the others' loads as each round was priced on (`trail`), when every one holds them;
      // else as they ended, before the cap (`capRatio`)
      const others = c.pops.filter((a) => hereQ(a) && !isFresh(a) && !(sh && a === c.part));
      const trails = others.map((a) => trail.get(a)?.[q]);
      const onTrail = trails.every((t, i) => {
        const nr = viewOf(c, others[i]).nodeGlobal.length;
        for (let r = 0; r <= ctx.rounds; r++) if (t?.[r]?.length !== 3 * nr) return false;
        return true;
      });
      if (import.meta.env.DEV) console.info(`T3512 v${ctx.version} local period ${q}: ${onTrail ? "on the trail" : "no full trail, the ended loads"}`); // i18n-ignore
      // (T-3373 B: under the split the holders agreed only where every one is on the trail, `trailMask`)
      if (hl && !onTrail) throw new Error("split local solve off the trail");
      let ended: PartSum | null = null;
      if (!onTrail) {
        const frozen = newSum(3 * N), notFresh = (a: Reader) => hereQ(a) && !isFresh(a);
        sumAll([c], (a) => a.seg(q), frozen, 0, notFresh); sumAll([c], (a) => a.board(q), frozen, N, notFresh); sumAll([c], (a) => a.alight(q), frozen, 2 * N, notFresh);
        const r = capRatio.get(ratioSig)?.[q];
        if (r) for (let i = 0; i < r.idx.length; i++) frozen[r.idx[i]] = exactSums ? stepOf(frozen[r.idx[i]] * r.v[i]) : frozen[r.idx[i]] * r.v[i];
        ended = frozen;
      }
      const frozenAt = (round: number): PartSum => {
        const out = ended ? ended.slice() : newSum(3 * N);
        if (!ended) inOrder(others.map((a, i) => [a, i] as const)).forEach(([a, i]) => {
          const v = trails[i]![round]!, map = viewOf(c, a).nodeGlobal, nr = map.length;
          for (let b = 0; b < 3; b++) for (let k = 0; k < nr; k++) if (map[k] !== NONE) out[b * N + map[k]] += termOf(v[b * nr + k]);
        });
        const m = sh && (shTrail?.[round] ?? sh);
        if (m) for (let k = 0; k < out.length; k++) out[k] += m[k];
        return out;
      };
      // this worker's own populations' loads after `round`
      const ownAt = (round: number) => {
        const t = frozenAt(round);
        sumAll([c], (a) => a.seg(q), t, 0, isFreshQ); sumAll([c], (a) => a.board(q), t, N, isFreshQ); sumAll([c], (a) => a.alight(q), t, 2 * N, isFreshQ);
        return t;
      };
      // the cluster's (T-3373 B: every holder's, exact steps added in any order); null: stopped
      const total = async (round: number): Promise<PartSum | null> => {
        const t = ownAt(round);
        if (!hl) return t;
        const o = await heard(q, round, hl.tag);
        if (!o) return null;
        for (const v of o) addInto(t as Float64Array, v as Float64Array);
        return t;
      };
      for (let round = 0; round <= ctx.rounds; round++) {
        // T-4433: each crowding round prices a new graph, so the round before's skims serve nobody now (each about 40 MB
        // on the real New York save; the other paths free them after every round too)
        if (round > 0) release_skims();
        const tt = round > 0 ? await total(round - 1) : null;
        if (round > 0 && !tt) return halt();
        const t = tt && asF32(tt);
        if (t) for (const a of freshQ) keepTrail(a, q, round - 1);
        for (const a of orderQ) {
          if (t === null) a.solve(q);
          else if (!a.crowd_with_external(q, ownOfIn(c, a, t))) throw new Error("local crowding layout disagrees");
          await yieldNow();
          if (pending) return false;
          // T-3512: `whole` came while this worker still solves locally (another worker went
          // straight to the whole solve), so its local result can never be shown: stop here
          if (stage === 0 && wholeGo >= ctx.version) {
            if (o.books) work?.dropLocal();
            return null;
          }
        }
        if (t === null) for (const a of freshQ) { const b = boardsOf(a); b.free[q] = a.board(q); b.rounds[q] = undefined; }
        if (hl) tell(q, round, ownAt(round), hl.tag);
      }
      let final = ctx.rounds > 0 ? await total(ctx.rounds) : null;
      if (ctx.rounds > 0 && !final) return halt();
      // T-1735: the window's pairs at the crowding the cities ended on (their old loads standing
      // in for their own), then swapped for their old loads in the totals the cap takes
      const less = (!hl || (c.part && hereQ(c.part))) ? (win?.less(q) ?? null) : null, sub = less ? win!.sub : null;
      if (sub) {
        const at = final ?? (await total(0));
        if (!at) return halt();
        if (!sub.solve_crowded(q, ownOfIn(c, sub, at))) throw new Error("window crowding layout disagrees");
        await yieldNow();
        if (pending) return false;
        const b = boardsOf(sub);
        b.free[q] = b.rounds[q] = sub.board(q);
        if (final) {
          for (let k = 0; k < final.length; k++) final[k] -= termOf(less![k]);
          addOwn(c, sub, q, final);
          // (the window's old loads, from one pass at the last crowding, can pass a node's frozen ones)
          for (let k = 0; k < final.length; k++) if (final[k] < 0) final[k] = 0;
        }
      }
      // (T-3373 B: the market's holder sends the window's final to the others solving, or none for this period)
      if (hl?.window && final) {
        const mAt = hl.marketAt(q);
        if (mAt === hl.me) tell(q, ctx.rounds, sub ? final.slice() : newSum(0), "window");
        else if (mAt !== null && hl.holdersQ(q).includes(mAt)) {
          const m = await heard(q, ctx.rounds, "window", [mAt]);
          if (!m) return halt();
          if (m[0]?.length) final = m[0];
        }
      }
      if (final) {
        for (const a of freshQ) { boardsOf(a).rounds[q] = a.board(q); keepTrail(a, q, ctx.rounds); }
        let come: Float32Array;
        if (!hl) come = comeOf([c], q);
        else {
          // (every holder's riders coming, free flow then the last round, as `step`'s held side adds them)
          const [f, r] = comeRaw([c], q, hereQ), both = newSum(2 * N);
          both.set(f); both.set(r, N);
          tell(q, ctx.rounds, both, "come");
          const o = await heard(q, ctx.rounds, "come");
          if (!o) return halt();
          come = comeMax(heldSum(f, o.map((v) => v.subarray(0, N))), heldSum(r, o.map((v) => v.subarray(N, 2 * N))));
        }
        for (const a of sub ? [...orderQ, sub] : orderQ) {
          const own = ownOfIn(c, a, final), { nodeGlobal: map, pads } = viewOf(c, a), nr = map.length, four = new Float32Array(4 * nr);
          four.set(own);
          for (let k = 0; k < nr; k++) four[3 * nr + k] = Math.max(come[map[k]], own[nr + k]);
          for (const k of pads) four[3 * nr + k] = own[nr + k];
          if (!a.cap_with_external(q, four)) throw new Error("local capacity layout disagrees");
        }
      }
      release_skims();
      ctx.periodsSolved++;
      if (o.books) work?.end();
      done?.(q, q === lastQ);
    }
    return true;
  };
  return { setUpOrder, setUpPops, sumAll, ownOfIn, comeRaw, comeOf, xferDays, figures, sharedOf, addOwn, localSolve };
}

/** T-4220 stage 4: the zones a side job solves here (`sideJob`) */
let asideCities = new Set<CityId>();
/** a zone the job in hand solves: a close of it, or an open at another level, waits for the job to end */
const inHand = (id: CityId) => busy && (jobCities.has(id) || asideCities.has(id));

/** T-4220 stage 4: the T-1735 window a market stand-in's period q was shown with (`ShownPop.delta`), each block carried
 * from the network it was solved on to `ids`' route nodes (3 x `nodes`), as `figures` adds one; none without */
function windowOn(p: ShownPop | null, q: number, ids: NetIds, nodes: number, maps: Map<SnapIds, Int32Array>): Float32Array[] | undefined {
  const d = p?.delta(q);
  if (!d) return undefined;
  let map = maps.get(d.ids);
  if (!map) maps.set(d.ids, (map = nodeMap(d.ids, ids)));
  const m = map, N0 = m.length;
  return d.blocks.map((b) => {
    const out = new Float32Array(3 * nodes);
    for (let k = 0; k < N0; k++) if (m[k] >= 0) for (let i = 0; i < 3; i++) out[i * nodes + m[k]] = b[i * N0 + k];
    return out;
  });
}

type SolveJob = Extract<ToDemand, { kind: "solve" }>;
/**
 * T-4220 stage 4 (notes/T-4220.md, "The pick" 4): a side job. The network's clusters as `planAside` makes them against the
 * figures on screen; in each with a fresh zone, this worker's populations of those zones (open at the level the
 * snapshot's solve held them) set on the network and solved in the periods to solve, crowded round by round on the
 * stand-ins' trails (`localSolve`), each period's figures sent as it ends, then those of each period every population
 * keeps as shown, from the stand-ins alone: all as `result`s with `cluster.aside`, any market window shown with them
 * added. Then the fresh zones' bubble sums where every period was solved (elsewhere they stay as shown), and `asideDone`.
 * It reads nothing of this worker's own solves, and leaves its populations of the fresh zones holding nothing a later job
 * keeps.
 */
async function sideJob(job: SolveJob & { aside: NonNullable<SolveJob["aside"]> }): Promise<void> {
  const t0 = performance.now(), { version, rounds, net: n, aside } = job;
  const end = (plan: AsideAnswer, more: { stale?: true; sums?: CityId[] } = {}) => sendMessage({ kind: "asideDone", version, gen: aside.gen, plan, ms: performance.now() - t0, ...more });
  if (!job.ids) throw new Error("a side job needs the network's ids"); // i18n-ignore
  const { answer, clusters } = planAside({ kind: "aside", version, net: n, ids: job.ids, rounds, cities: aside.cities, gen: aside.gen, ...(job.fresh ? { fresh: true } : {}) });
  if (answer.refused) return end(answer);
  const level = new Map(answer.fresh.map((z) => [z.id, z.level])), real = new Map<ShownPop, Population>();
  for (const a of clusters) for (const s of a.fresh) {
    const p = s.kind === "commute" ? cities.get(s.key) : everyday.get(s.key);
    if (!p || cities.get(s.key)?.level() !== level.get(s.key)) return end({ ...answer, refused: "open", why: `${s.kind} ${s.key} not open here at level ${level.get(s.key)}` }); // i18n-ignore
    real.set(s, p);
  }
  const ctx: JobCtx = { version, rounds, n, nodes: 2 * n.stops.length, exactMarket: job.exactMarket, nearChunks: job.nearChunks, setupMs: 0, periodsSolved: 0 };
  const { figures, localSolve } = jobTools(ctx);
  const ids: NetIds = { lines: job.ids.lines, stations: job.ids.stations, lineN: n.lineN, stops: n.stops, tph: n.tph, times: n.times };
  const maps = new Map<SnapIds, Int32Array>(), sums: CityId[] = [];
  asideCities = new Set(level.keys());
  try {
    for (const a of clusters) {
      // (each fresh stand-in swapped in place for this worker's population: the figures add up in `pops`' order)
      const swap = (p: ShownPop): Reader => real.get(p) ?? p;
      const mixed: JobCluster<Reader> = { ...a.c, pops: a.c.pops.map(swap), solveOrder: a.c.solveOrder.map(swap), views: new Map([...a.c.views].map(([p, v]) => [swap(p), v])) };
      const part = a.c.part instanceof ShownPop ? a.c.part : null;
      const send = (q: number, c: JobCluster<Reader>) => {
        const { msg, transfer } = figures(q, rounds, 0, [c], undefined, undefined, windowOn(part, q, ids, ctx.nodes, maps));
        sendMessage({ kind: "result", ...msg, cluster: { cities: a.zones, market: false, lines: a.c.lines.slice(), local: true, aside: true } }, transfer);
      };
      const fresh = a.fresh.map((s) => real.get(s)!);
      if (a.solve.length && !(await localSolve(mixed, fresh, { keep: a.keep, periods: a.solve, done: (q) => send(q, mixed) }))) return end(answer, { stale: true });
      for (const q of EVERY_PERIOD) if (a.keep & (1 << q)) send(q, a.c);
      // (`sub_sums` covers the periods a population holds solved: with some kept, they are the snapshot's, not here)
      if (a.keep) continue;
      for (const id of a.zones) {
        for (const day of sumsDays(id)) {
          const k = sumsNow(id, cities.get(id)!, day), copy = k.sums.slice(), extra = k.everyday?.slice() ?? null;
          sendMessage({ kind: "sums", version, round: rounds, city: id, mask: k.mask, sums: copy, everyday: extra, ...(day ? { day } : {}), aside: true }, [copy.buffer, ...(extra ? [extra.buffer] : [])]);
        }
        sums.push(id);
      }
    }
  } finally {
    asideCities = new Set();
    // (solved against stand-ins: never a period a later set-up keeps, nor a cluster a question reads)
    for (const p of real.values()) { held.delete(p); heldQ.delete(p); disturbed(p); }
  }
  end(answer, { sums });
}

async function run() {
  busy = true;
  try {
    while (pending && started && !dead) {
      // T-1533: a rough solve waits until its zones are open here (`startRough`)
      if (pending.only && !roughReady(pending)) break;
      setRough(!!pending.only);
      closeDeferred();
      if (dealt) deal();
      wasm_heap_peak(true);
      let job = pending;
      pending = null;
      // T-4220 stage 4: a side job solves none of this worker's own clusters (`sideJob`); none of what follows is its
      const side = job.aside;
      if (side) {
        if (job.freshParts) freshCarry = true;
        await sideJob({ ...job, aside: side });
        continue;
      }
      // T-3373 B: under the split no T-1543 parts or free-flow previews; a rough solve is whole (stage 4). Stage 6:
      // what is kept, and an edit's local solve, the holders decide together (`agree`)
      if (job.split) job = { ...job, part: undefined, noPreview: true, ...(job.only ? { barrier: true, fresh: true } : {}) };
      const sp = job.split ?? null;
      planKinds = new Map((sp?.cities ?? []).map((c) => [c.id, c.kinds]));
      // (a worker's fresh market parts are for the next whole solve, not a rough one)
      if (job.only && job.freshParts) { freshCarry = true; job = { ...job, freshParts: false }; }
      else if (!job.only && freshCarry) { freshCarry = false; job = { ...job, freshParts: true }; }
      const n = job.net;
      remapKept(job.ids ? { lines: job.ids.lines, stations: job.ids.stations, lineN: n.lineN, stops: n.stops, tph: n.tph, times: n.times } : null);
      setWorldFrame(n.frame);
      // (T-4220: what this job's set-up, readers and local solve take of it, `jobTools`)
      const ctx: JobCtx = { version: job.version, rounds: job.rounds, n, nodes: 2 * n.stops.length, exactMarket: job.exactMarket, nearChunks: job.nearChunks, setupMs: 0, periodsSolved: 0 };
      // the cities open now: a pack opened during this job waits for the next one (T-149)
      // in the registry's order, not the order the packs happened to open in: the figures are added
      // up in it, so the same network gives the same figures to the bit however the packs arrived
      const byRegistry = <T,>(list: [CityId, T][]) => list.sort((x, y) => CITY_ORDER.get(x[0])! - CITY_ORDER.get(y[0])!);
      // T-1533: a rough solve covers its zones alone
      const only = job.only ? new Set(job.only) : null;
      // (T-3373 B: under the split, the zones the solve covers that this worker solves at least one period of)
      const allP = PERIODS.map((_, q) => q);
      const citySolverOf = (c: SplitPlan["cities"][number]) => c.solver ?? allP.map(() => c.by);
      const mSolver = sp && sp.market !== null ? (sp.marketSolver ?? allP.map(() => sp.market!)) : null;
      const mineSp = sp ? new Set(sp.cities.filter((c) => citySolverOf(c).includes(sp.me)).map((c) => c.id)) : null;
      const jobLocal = byRegistry([...cities].filter(([id]) => (!only || only.has(id)) && (!mineSp || mineSp.has(id))));
      const jobEveryday = byRegistry([...everyday].filter(([id]) => cities.has(id) && (!only || only.has(id)) && (!mineSp || mineSp.has(id))));
      jobCities = new Set(jobLocal.map(([id]) => id));
      // T-1174: after a worker is replaced, every worker composes its market afresh from the packs
      // open now, as the replacement did, so all hold the same market and corridor table
      // (T-1205: not in a worker started since, whose one composition is already from every pack open:
      // a second, fresh corridors and all, left a replacement's memory about 30% above its need)
      // T-4632: another border table: every market part made afresh under it, whatever the worker solved before. Read
      // from the job's network, so a job superseded or a rough one in between cannot lose it.
      const borders = job.net.borders ?? "";
      const newBorders = !!marketPacks && !only && borders !== bordersHeld;
      if (newBorders) {
        marketPacks!.set_borders(borders || "{}");
        bordersHeld = borders;
        job = { ...job, freshParts: true };
      }
      if (job.freshParts && marketPacks && (solvedOnce || newBorders) && !only) {
        const old = [...new Set([...marketParts.values(), ...(intercity ? [intercity] : [])])];
        marketParts.clear();
        intercity = null;
        marketZones = null;
        forget(old);
        marketPacks.forget_corridors();
        recompose();
      }
      const regional = only || (sp && (!mSolver || !mSolver.includes(sp.me))) ? null : intercity;
      // T-1607: in a solve with the barrier the pool may set a period's market apart from its
      // cities (`mkt`, `mine`): each side solves its populations from the same summed loads, the
      // two trading their loads every round through the page, so the figures are one worker's
      const sharing = !sp && shareMarkets && !!job.barrier && !only && !!regional;
      const marketQs = sharing ? mkt : mine;
      units = [...new Set([...mine, ...marketQs])].sort((a, b) => a - b);
      for (const k of [...inbox.keys()]) if (Number(k.slice(0, k.indexOf(":"))) < job.version) inbox.delete(k);
      // T-326: each cluster on its own network; one this worker has solved on the same network
      // keeps its populations' results, untouched
      for (const [id, a] of jobLocal) if (!boxes.has(id)) boxes.set(id, cellBox(a.cell_xy()));
      if (regional && !marketZones) marketZones = regional.zone_boxes();
      // T-3373 B: under the split every worker joins clusters from every zone the solve covers and the market's zones
      // as its holder composed them, so all split alike; the holder sends them, the others wait for them
      let zones = regional ? marketZones : null;
      if (sp && sp.market !== null && sp.market === sp.me) {
        const z = (marketZones ?? new Float64Array(0)).slice();
        sendMessage({ kind: "zones", version: job.version, zones: z }, [z.buffer]);
      } else if (sp && sp.market !== null && !regional) {
        while (!zonesIn.has(job.version) && !pending) {
          await new Promise<void>((res) => (wake = res));
          wake = null;
        }
        if (pending) continue;
        const z = zonesIn.get(job.version)!;
        zones = z.length ? z : null;
      }
      const clusterCities = sp ? sp.cities.map((c) => ({ id: c.id, box: (cities.has(c.id) ? boxes.get(c.id) : c.box) ?? null })) : jobLocal.map(([id]) => ({ id, box: boxes.get(id) ?? null }));
      const split = splitClusters(n, clusterCities, zones, job.rounds, job.whole, job.oneMarket);
      if (regional) assignParts(regional, split);
      const partOf = (c: Cluster) => (c.market && regional ? [marketParts.get(c.marketKey)!] : []);
      jobClusters = split.map((c) => ({ ...c, part: partOf(c)[0] ?? null, pops: [
        ...c.cities.filter((id) => jobCities.has(id)).map((id) => cities.get(id)!),
        ...jobEveryday.filter(([id]) => c.cities.includes(id)).map(([, e]) => e),
        ...partOf(c),
      ], solveOrder: [
        // the order the packs opened in (the viewed zone's first; in registry order the real save's
        // first solve on each worker is ~1 s slower in WASM, T-405), each zone's everyday layer right
        // after its commutes: they share a graph, so the everyday searches only what the commutes'
        // table lacks even when the skim cache keeps neither (`with_skims`' spare, T-4057)
        ...[...cities.keys()].filter((id) => c.cities.includes(id) && jobCities.has(id)).flatMap((id) => [cities.get(id)!, ...(everyday.has(id) ? [everyday.get(id)!] : [])]),
        ...partOf(c),
      ], reuse: 0, views: new Map<Population, PopView>() }));
      // T-756: a city's layers solve on the stations within its reach (`?perfOff=reach`: on its
      // whole cluster); the market's longer trips on the whole cluster
      for (const c of jobClusters) {
        const whole = clusterView(c);
        for (const id of c.cities) {
          if (!jobCities.has(id)) continue;
          const v = job.wide || job.whole ? whole : reachView(n, c, cityReach(n, id, boxes.get(id) ?? null));
          c.views.set(cities.get(id)!, v);
          const e = everyday.get(id);
          if (e && c.pops.includes(e)) c.views.set(e, v);
        }
        if (c.part) c.views.set(c.part, whole);
      }
      // T-3373 B stage 3/8: under the split, per-population period ownership and per-period cluster solvers
      const solverByCity = sp ? new Map(sp.cities.map((c) => [c.id, citySolverOf(c)])) : null;
      const popMask = new Map<Reader, number>();
      if (sp) {
        for (const c of sp.cities) {
          const sv = solverByCity!.get(c.id)!;
          const m = sv.reduce((b, w, q) => (w === sp.me ? b | (1 << q) : b), 0);
          const a = cities.get(c.id), e = everyday.get(c.id);
          if (a) popMask.set(a, m);
          if (e) popMask.set(e, m);
        }
        if (mSolver) {
          const mM = mSolver.reduce((b, w, q) => (w === sp.me ? b | (1 << q) : b), 0);
          for (const c of jobClusters) if (c.part) popMask.set(c.part, mM);
        }
      }
      const solvesQ = (a: Reader, q: number) => !sp || ((popMask.get(a) ?? 0) & (1 << q)) !== 0;
      if (sp) ctx.solvesQ = solvesQ;
      const maskOfPop = (p: Population) => (sp ? (popMask.get(p) ?? 0) : maskOf(mine));
      const solversOf = (c: JobCluster, q: number): number[] => {
        if (!sp) return [];
        const hs = new Set<number>();
        for (const id of c.cities) { const w = solverByCity!.get(id)?.[q]; if (w !== undefined) hs.add(w); }
        if (c.market && mSolver) hs.add(mSolver[q]);
        return [...hs].sort((a, b) => a - b);
      };
      const othersOf = (c: JobCluster, q: number): number[] => {
        if (!sp) return [];
        const hs = solversOf(c, q);
        return hs.includes(sp.me) ? hs.filter((w) => w !== sp.me) : [];
      };
      const allOthersOf = (c: JobCluster): number[] => {
        if (!sp) return [];
        const hs = new Set<number>();
        for (const id of c.cities) for (const w of solverByCity!.get(id) ?? []) hs.add(w);
        if (c.market && mSolver) for (const w of mSolver) hs.add(w);
        hs.delete(sp.me);
        return [...hs].sort((a, b) => a - b);
      };
      const activeQ = (q: number): number[] => {
        if (!sp) return [];
        const hs = new Set<number>();
        for (const c of sp.cities) hs.add(solverByCity!.get(c.id)![q]);
        if (mSolver) hs.add(mSolver[q]);
        const list = [...hs].sort((a, b) => a - b);
        return list.length ? list : [sp.active[0]];
      };
      const spPart = (q: number) => {
        if (!sp) return undefined;
        const aq = activeQ(q);
        return aq.length > 1 ? { at: [aq.indexOf(sp.me), aq.length] as [number, number], noMarket: !(regional && mSolver?.[q] === sp.me), side: "held" as Side } : undefined;
      };
      // (T-2188: the idle refresh's, every cluster holding a period from a local solve; this network's fare settings, made once)
      const localHeld = (c: JobCluster) => c.pops.some((p) => units.some((q) => solvesQ(p, q) && heldQ.get(p)?.[q]?.endsWith(LOCAL)));
      let fareNow: FareOf | undefined;
      const holdNet = (p: Population) => { const net = lastNet as NetIds | null; if (net) { marketNet.set(p, net); marketFare.set(p, fareNow ??= fareOf(n, net)); } };
      // T-1862: a cluster whose populations hold it whole-solved on the same shape, its run times and
      // trains an hour within noise of those it was solved on, is re-keyed to this network unsolved
      // (one last solved sharing stays dirty below, kept apart by T-1733's path with nothing fresh)
      const noisy = !job.exactKeep && !job.fresh && !job.freshParts && !sharing && !only && mine.length > 0;
      const near = new Map<DemandNetwork, boolean>();
      const noiseOk = (c: JobCluster) => {
        const was = c.pops.length ? held.get(c.pops[0]) : undefined;
        if (was === undefined || was === c.sig) return false;
        const all = maskOf(mine), allMask = maskOf(allP), sh = c.part ? sharedMkt.get(c.part) : undefined;
        return c.pops.every((p) => {
          const on = heldOn.get(p), h = heldQ.get(p), m = p.solved_mask(), needM = sp ? maskOfPop(p) : all;
          if (!on || held.get(p) !== was || on.sig !== was || on.shape !== c.shape) return false;
          if (!mine.every((q) => !solvesQ(p, q) || h?.[q] === on.psig[q])) return false;
          if (sp ? (m & allMask) !== needM : p === c.part ? !mine.every((q) => m & (1 << q) || sh?.[q]) : (m & needM) !== needM) return false;
          if (!near.has(on.net)) near.set(on.net, withinNoise(on.net, c.net));
          return near.get(on.net)!;
        });
      };
      // T-3512: this worker's periods every population of c holds from c's last solve on these inputs: a local solve
      // keeps them as they are, and the whole solve after it keeps those held from a whole solve (setUp's test; T-2188:
      // one held from a local solve, `LOCAL`, it solves; T-3373 B: under the split, those every holder keeps)
      let agreed: Map<JobCluster, Agreed> | null = null;
      const keptSp = (c: JobCluster) => {
        let mask = maskOf(mine);
        for (const p of c.pops) {
          const m = p.solved_mask(), h = heldQ.get(p);
          for (const q of mine) {
            if (!solvesQ(p, q)) continue;
            if (!(m & (1 << q)) || (h?.[q] !== c.psig[q] && h?.[q] !== c.psig[q] + LOCAL)) mask &= ~(1 << q);
          }
        }
        return mask;
      };
      const keptOf = (c: JobCluster<Reader>) => (job.fresh ? 0 : agreed?.get(c as JobCluster)?.kept ?? (sp ? keptSp(c as JobCluster) : keptIn(c, mine)));
      const citiesOf = (c: JobCluster, f: Population[]) => c.cities.filter((id) => f.includes(cities.get(id)!) || (everyday.has(id) && f.includes(everyday.get(id)!)));
      // T-1733: a city population holding every period solved on the view it has now
      const intact = (c: JobCluster, p: Population) => { const needM = maskOfPop(p); return cityOn.has(p) && (p.solved_mask() & needM) === needM && sameView(cityOn.get(p)!, viewOf(c, p)); };
      const localable = !job.barrier && !job.fresh && !only && mine.length > 0;
      // T-3373 B stage 6: under the split no holder decides alone what a cluster keeps or solves locally, since one
      // holder solving a period the others keep would wait on loads never sent. Each says what it holds (`factsOf`),
      // every holder hears every other, and all decide alike from the same list (`decide`)
      let agreedEnds = false;
      if (sp && !only) {
        // (the periods whose populations each hold a full trail, the frozen loads a local solve crowds on; the
        // market part's on its old route nodes, as the local solve reads it)
        const trailMask = (c: JobCluster, pops: Population[]) => mine.reduce((m, q) => (pops.every((p) => {
          if (!solvesQ(p, q)) return true;
          const t = trail.get(p)?.[q], nr = (p === c.part ? marketOn.get(c.part) : undefined)?.length ?? viewOf(c, p).nodeGlobal.length;
          for (let r = 0; r <= job.rounds; r++) if (t?.[r]?.length !== 3 * nr) return false;
          return true;
        }) ? m | (1 << q) : m), 0);
        const msOf = (pops: Population[]) => PERIODS.map((_, q) => { let s = 0; for (const p of pops) { if (!solvesQ(p, q)) continue; const v = passMs.get(p)?.[q]; if (v === undefined) return -1; s += v; } return s; });
        const allMask = maskOf(allP);
        const factsOf = (c: JobCluster): ClusterFacts | null => {
          if (!c.pops.length) return null;
          // (T-3373 B stage 8: a re-deal that adds or drops periods for a population must run setUp to solve gained periods and forget dropped ones)
          const f: ClusterFacts = { pops: c.pops.length, part: !!c.part, same: c.pops.every((p) => held.get(p) === c.sig && (p.solved_mask() & allMask) === maskOfPop(p)) && !(job.refresh && localHeld(c)), noise: noisy && !job.refresh && noiseOk(c), kept: keptOf(c) };
          if (!localable) return f;
          const rf = c.pops.filter((p) => held.get(p) !== c.sig);
          const frozen = c.pops.every((p) => { const needM = maskOfPop(p); return rf.includes(p) || ((p.solved_mask() & needM) === needM && mine.every((q) => { if (!solvesQ(p, q)) return true; const h = heldQ.get(p)?.[q]; return h === c.psig[q] || h === c.psig[q] + LOCAL; })); });
          f.refine = { zones: citiesOf(c, rf), n: rf.length, market: rf.some((p) => p instanceof IntercityApi), frozen, trail: trailMask(c, c.pops.filter((p) => !rf.includes(p))) };
          if (!job.refresh) {
            const fresh = c.pops.filter((p) => !(p instanceof IntercityApi) && !intact(c, p));
            const g = c.part ? marketOn.get(c.part) : undefined, mNeed = c.part ? maskOfPop(c.part) : 0, ok = !c.part || (!!g && (c.part.solved_mask() & mNeed) === mNeed);
            const kept = c.part ?? c.pops.find((p) => !fresh.includes(p));
            const base = kept && lastNet ? marketNet.get(kept) : undefined;
            const ed = base ? editedStations(base, lastNet!, nodeMap(base, lastNet!)) : null;
            const fares = kept ? (!marketFare.has(kept) || faresMoved(marketFare.get(kept)!, fareNow ??= fareOf(n, lastNet!))) : undefined;
            const intercity = kept ? (fares || (!!ed && (ed.switched || ed.stopMinutes >= WINDOW_EDIT_MIN || ed.shift >= RUN_SHIFT_MIN))) : undefined;
            f.edit = { zones: citiesOf(c, fresh), n: fresh.length, ok, ms: msOf(fresh), all: msOf(c.pops), trail: trailMask(c, c.pops.filter((p) => !fresh.includes(p))), window: !!c.part && ok && !!ed && (ed.minutes >= WINDOW_EDIT_MIN || ed.switched), ...(intercity !== undefined ? { intercity } : {}) };
          }
          return f;
        };
        const shareMax = job.localShare?.[0] ?? LOCAL_SHARE_MAX;
        const decide = (c: JobCluster, list: [number, ClusterFacts][]): Agreed => {
          const all = maskOf(mine);
          if (!list.length) return { dirty: false, noise: false, kept: 0, holders: [] };
          const holders = list.map(([w]) => w), same = list.every(([, f]) => f.same), noise = !same && list.every(([, f]) => f.noise);
          const kept = list.reduce((m, [, f]) => m & f.kept, all), need = all & ~kept;
          const out: Agreed = { dirty: !same && !noise, noise, kept, holders };
          if (!out.dirty || !list.every(([, f]) => f.refine)) return out;
          const zones = (get: (f: ClusterFacts) => CityId[]) => { const s = new Set(list.flatMap(([, f]) => get(f))); return c.cities.filter((id) => s.has(id)); };
          const pops = list.reduce((s, [, f]) => s + f.pops, 0);
          // T-1609: only zones opened again at another level, the rest frozen: those refined alone
          const rn = list.reduce((s, [, f]) => s + f.refine!.n, 0);
          if (rn > 0 && rn < pops && list.every(([, f]) => !f.refine!.market && f.refine!.frozen && (f.refine!.trail & need) === need)) {
            out.refine = { zones: zones((f) => f.refine!.zones), locals: list.filter(([, f]) => f.refine!.n > 0).map(([w]) => w) };
            return out;
          }
          if (!list.every(([, f]) => f.edit)) return out;
          // T-1733: the touched zones solved locally first, unless they took 35% or more of the cluster's changed
          // periods' passes in its last whole solve (T-3512; T-2188: a city edit keeps its local solve regardless)
          const en = list.reduce((s, [, f]) => s + f.edit!.n, 0), hasPart = list.some(([, f]) => f.part);
          if ((!hasPart && en >= pops) || !list.every(([, f]) => f.edit!.ok && (f.edit!.trail & need) === need)) return out;
          let fr = 0, al = 0, known = true;
          for (const q of mine) if (need & (1 << q)) for (const [, f] of list) { const a = f.edit!.ms[q], b = f.edit!.all[q]; if (a < 0 || b < 0) known = false; fr += a; al += b; }
          const share = !known ? -1 : al > 0 ? fr / al : 0;
          const mHolder = hasPart ? list.find(([, f]) => f.part) : list.find(([, f]) => f.edit!.intercity !== undefined);
          const intercity = mHolder?.[1].edit?.intercity ?? true;
          const whole = share >= shareMax;
          if (import.meta.env.DEV) console.info(`T3373 v${job.version} split: ${en} of ${pops} populations touched, ${Math.round(100 * share)}% of the cluster's passes${whole ? ", solved whole at once unless a city edit" : ""}`); // i18n-ignore
          const touchedLocals = list.filter(([, f]) => f.edit!.n > 0).map(([w]) => w);
          out.edit = { zones: zones((f) => f.edit!.zones), window: list.some(([, f]) => f.edit!.window), locals: list.filter(([, f]) => f.edit!.n > 0 || f.edit!.window).map(([w]) => w), touchedLocals, intercity, whole, en };
          return out;
        };
        const own = jobClusters.map(factsOf);
        if (sp.active.includes(sp.me)) sendMessage({ kind: "facts", version: job.version, key: "pre", from: sp.me, data: own });
        const got = new Map<number, (ClusterFacts | null)[]>(sp.active.includes(sp.me) ? [[sp.me, own]] : []);
        for (const j of sp.active) {
          if (j === sp.me) continue;
          const k = `${job.version}:pre:${j}`;
          while (!factsIn.has(k) && !pending) {
            await new Promise<void>((res) => (wake = res));
            wake = null;
          }
          if (pending) break;
          got.set(j, factsIn.get(k) as (ClusterFacts | null)[]);
        }
        if (pending) continue;
        const ws = [...got.keys()].sort((a, b) => a - b);
        agreed = new Map(jobClusters.map((c, i) => [c, decide(c, ws.flatMap((w) => { const f = got.get(w)![i]; return f ? [[w, f] as [number, ClusterFacts]] : []; }))]));
        const editAgreed = [...agreed.values()].filter((a) => a.edit);
        agreedEnds = editAgreed.length > 0 && editAgreed.every((a) => !a.edit!.intercity);
        if (agreedEnds) {
          for (const a of editAgreed) { a.edit!.window = false; a.edit!.locals = a.edit!.touchedLocals; }
        } else {
          for (const a of editAgreed) if (!a.edit!.en || a.edit!.whole) delete a.edit;
        }
      }
      let noiseKept = 0;
      if (noisy) {
        for (const c of jobClusters) {
          if (!(agreed ? agreed.get(c)!.noise && c.pops.length > 0 : noiseOk(c))) continue;
          const was = held.get(c.pops[0])!;
          for (const p of c.pops) {
            held.set(p, c.sig);
            const h = heldQ.get(p)!, on = heldOn.get(p)!;
            for (const q of units) h[q] = c.psig[q];
            on.sig = c.sig;
            on.psig = c.psig;
          }
          const r = capRatio.get(was);
          if (r) { capRatio.delete(was); capRatio.set(c.sig, r); }
          noiseKept++;
        }
        if (import.meta.env.DEV && noiseKept) console.info(`T1862 v${job.version}: ${noiseKept} clusters kept within noise of the network they solved on`);
      }
      // (sharing, every market cluster is solved, since both sides of a period must step it; and
      // not sharing, every one last solved sharing, whose shared periods are held apart)
      // (T-2188: the idle refresh's, every cluster holding a period from a local solve)
      const dirty = agreed ? jobClusters.filter((c) => agreed!.get(c)!.dirty) : sp ? jobClusters.slice() : jobClusters.filter((c) => (!!c.part && (sharing || sharedParts.has(c.part))) || c.pops.some((p) => held.get(p) !== c.sig) || (!!job.refresh && localHeld(c)));
      // which of a cluster's populations this worker solves period q of
      const sideOf = (c: JobCluster, q: number): Side | null => {
        if (sp) return !c.pops.some((p) => solvesQ(p, q)) ? null : othersOf(c, q).length ? "held" : "all";
        const ci = mine.includes(q), mk = marketQs.includes(q);
        if (!c.part) return ci ? "all" : null;
        return ci && mk ? "all" : ci ? "cities" : mk ? "market" : null;
      };
      const shared = (q: number) => mine.includes(q) !== marketQs.includes(q);
      // the other side's loads of a shared period after round r (null: a newer network came)
      const partner = async (c: JobCluster, q: number, r: number): Promise<PartSum | null> => {
        const key = `${job.version}:${jobClusters.indexOf(c)}:${q}:${r}`;
        while (!inbox.has(key) && !pending) {
          await new Promise<void>((res) => (wake = res));
          wake = null;
        }
        return pending ? null : inbox.get(key)!;
      };
      // T-3373 B: every other holder's loads of cluster c's period q after round r (null: a newer network came)
      const partners = async (c: JobCluster, q: number, r: number): Promise<PartSum[] | null> => {
        const out: PartSum[] = [];
        for (const j of othersOf(c, q)) {
          const key = `${job.version}:${jobClusters.indexOf(c)}:${q}:${r}:${j}`;
          while (!inbox.has(key) && !pending) {
            await new Promise<void>((res) => (wake = res));
            wake = null;
          }
          if (pending) return null;
          out.push(inbox.get(key)!);
        }
        return out;
      };
      // T-393: the cluster of the city in view first; T-2453: then those of `next`, in its order;
      // T-2459: `next`'s first when the zone in view is solved elsewhere
      const own = job.first ? [job.first] : [];
      const firsts = job.barrier && job.focused ? [...(job.next ?? []), ...own] : [...own, ...(job.next ?? [])];
      const rank = (c: JobCluster) => { const k = firsts.findIndex((id) => c.cities.includes(id)); return k < 0 ? firsts.length : k; };
      if (firsts.length) dirty.sort((a, b) => rank(a) - rank(b));
      // T-3512: the share of c's changed periods' passes that `fresh` took in c's last whole solve here (-1: not known)
      const freshShare = (c: JobCluster, fresh: Population[]) => {
        const kept = keptOf(c);
        let f = 0, all = 0;
        for (const q of mine) {
          if (kept & (1 << q)) continue;
          for (const p of c.pops) {
            const ms = passMs.get(p)?.[q];
            if (ms === undefined) return -1;
            all += ms;
            if (fresh.includes(p)) f += ms;
          }
        }
        return all > 0 ? f / all : 0;
      };
      // T-392: after an edit (no barrier) the clusters are solved one after another, each to its last
      // round, and each but the last is sent as a cluster result the moment it is done; then the
      // solve's results. With the barrier (the shown estimates step through the rounds) they all go
      // round by round together, in groups (T-402): the first ranked cluster alone first, sent as
      // cluster results round by round, then the rest, whose results are the solve's.
      // T-1609: a cluster whose network is the one its populations hold solved, and whose only new
      // populations are zones opened again at another level (`fresh`), solves those alone against
      // the others' loads frozen from the last solve (`localSolve`)
      // (T-3373 B: under the split, as the holders agreed; a holder with none of its own refines nothing, `fresh` empty)
      const localOf = new Map<JobCluster, Population[]>();
      if (agreed) {
        for (const c of dirty) if (c.pops.length && agreed.get(c)!.refine) localOf.set(c, c.pops.filter((p) => held.get(p) !== c.sig));
      } else if (localable) {
        const all = maskOf(mine);
        for (const c of dirty) {
          // T-1733: a cluster last solved with its market set apart (T-1607) is kept that way: its
          // market's shared periods are the other worker's, their loads here in `sharedMkt`; one
          // dirty only for that solves nothing
          const apart = !!c.part && sharedParts.has(c.part), sh = c.part ? sharedMkt.get(c.part) : undefined;
          const fresh = c.pops.filter((p) => held.get(p) !== c.sig);
          if ((!fresh.length && !apart) || fresh.length === c.pops.length || fresh.some((p) => p instanceof IntercityApi)) continue;
          const holds = (p: Population) => (p === c.part ? mine.every((q) => p.solved_mask() & (1 << q) || sh?.[q]) : (p.solved_mask() & all) === all);
          const frozen = c.pops.every((p) => fresh.includes(p) || (holds(p) && mine.every((q) => { const h = heldQ.get(p)?.[q]; return h === c.psig[q] || h === c.psig[q] + LOCAL; })));
          if (frozen) localOf.set(c, fresh);
        }
        // (kept apart only if every such cluster is: one solved whole joins its market's periods
        // back to its cities' worker, and the results below then split no period)
        if (jobClusters.some((c) => c.part && sharedParts.has(c.part) && !localOf.has(c))) for (const c of [...localOf.keys()]) if (c.part && sharedParts.has(c.part)) localOf.delete(c);
      }
      // T-1733: the periods split between workers by T-1607 that stay split in this solve: this
      // worker's cities' periods whose market is the other's (`cq`), and the markets it holds of the
      // other's periods (`mq`); their results go as the two sides' parts
      const apartKept = !job.barrier && shareMarkets && [...localOf.keys()].some((c) => c.part && sharedParts.has(c.part));
      const cq = apartKept ? mine.filter((q) => !mkt.includes(q)) : [], mq = apartKept ? mkt.filter((q) => !mine.includes(q)) : [];
      // T-1733: after an edit, a cluster whose market part and untouched cities still hold what they
      // last solved (the cities on the same inputs, `sameView`) first solves only the cities the edit
      // touched against those frozen loads; that result is sent, then the cluster is solved whole
      // as usual. `market`: the part's route nodes on this network; `sig`: the cluster it last solved
      // (T-1735 `ed`: the stations changed since what stays frozen last solved; `window`: the market part the local solve
      // opens a window beside, its route nodes here and the window's reach, or none; T-2188 `intercity`: `RUN_SHIFT_MIN`;
      // `whole`: T-3512's share)
      // (T-3373 B: under the split, as the holders agreed; a holder none of whose own the edit touched sends its frozen
      // loads to those solving and its part of the result, `fresh` empty)
      const editOf = new Map<JobCluster, { fresh: Population[]; market: Uint32Array | null; sig: string | undefined; ed: ReturnType<typeof editedStations> | null; window: { part: IntercityApi; market: Uint32Array; ed: ReturnType<typeof editedStations>; reach: number } | null; intercity: boolean; fares: boolean; whole: boolean }>();
      if (agreed) {
        for (const c of dirty) {
          const ae = agreed.get(c)!.edit;
          if (!c.pops.length || !ae) continue;
          const fresh = c.pops.filter((p) => !(p instanceof IntercityApi) && !intact(c, p));
          const market = c.part ? marketOn.get(c.part)! : null;
          const kept = c.part ?? c.pops.find((p) => !fresh.includes(p)) ?? c.pops[0];
          const base = lastNet ? marketNet.get(kept) : undefined;
          const ed = base ? editedStations(base, lastNet!, nodeMap(base, lastNet!)) : null;
          const reach = ed && ed.minutes >= WINDOW_EDIT_MIN ? ed.minutes : 0;
          const win = ae.window && c.part && market && ed && (reach > 0 || ed.switched) ? { part: c.part, market, ed, reach } : null;
          editOf.set(c, { fresh, market, sig: held.get(kept), ed, window: win, intercity: ae.intercity, fares: false, whole: ae.whole });
        }
      } else if (localable && !job.refresh) {
        for (const c of dirty) {
          if (localOf.has(c)) continue;
          let market: Uint32Array | null = null;
          if (c.part) {
            const g = marketOn.get(c.part), m = c.part.solved_mask(), sh = sharedMkt.get(c.part);
            if (!g || !mine.every((q) => m & (1 << q) || sh?.[q])) continue;
            market = g;
          }
          const fresh = c.pops.filter((p) => !(p instanceof IntercityApi) && !intact(c, p));
          // (something must stay frozen: the market part, or a city; on all of Japan the cities are a fifth of a solve)
          // (T-2188: none touched past `sameView`'s tolerance, as more trains on a line at its most trains an hour: kept
          // here only for a city edit, below, which then ends with nothing solved)
          if ((!fresh.length && c.pops.every((p) => held.get(p) === c.sig)) || (!c.part && fresh.length === c.pops.length)) continue;
          const share = freshShare(c, fresh), shareMax = job.localShare?.[job.part?.[0] ?? 0] ?? LOCAL_SHARE_MAX;
          const kept = c.part ?? c.pops.find((p) => !fresh.includes(p))!;
          // T-4237: against the network what stays frozen last solved on: the market part's, else a kept city's
          const base = lastNet ? marketNet.get(kept) : undefined;
          const ed = base ? editedStations(base, lastNet!, nodeMap(base, lastNet!)) : null;
          const reach = ed && ed.minutes >= WINDOW_EDIT_MIN ? ed.minutes : 0;
          const fares = !marketFare.has(kept) || faresMoved(marketFare.get(kept)!, fareNow ??= fareOf(n, lastNet!));
          const intercity = fares || (!!ed && (ed.switched || ed.stopMinutes >= WINDOW_EDIT_MIN || ed.shift >= RUN_SHIFT_MIN));
          // (T-2188: a city edit's local result is its final, so it keeps its local solve however much of the cluster
          // it touches; an intercity edit's whole solve follows, so it goes there at once as T-3512 has it, below)
          if (import.meta.env.DEV) console.info(`T3512 v${job.version} periods ${mine.join(",")} kept ${keptOf(c).toString(2)}: ${fresh.length} of ${c.pops.length} populations touched, ${Math.round(100 * share)}% of the cluster's passes${share >= shareMax ? ", solved whole at once unless a city edit" : ""}`); // i18n-ignore
          // (a window holds the market's pairs, so a cluster with no market part opens none, though its edit is read
          // against a kept city: as with intercity trips off, T-4367)
          const win = c.part && market && ed && (reach > 0 || ed.switched) ? { part: c.part, market, ed, reach } : null;
          editOf.set(c, { fresh, market, sig: held.get(kept), ed, window: win, intercity, fares, whole: share >= shareMax });
        }
      }
      // T-2188: a city edit (no edited cluster here an intercity one) may end at its local result, the market left
      // frozen (no window: the result ends as the populations hold it): the page's `endLocal` once every solving
      // worker says so (`plan.final`), its clusters then holding it, with no whole solve; an intercity edit, or one
      // whose cluster was last solved with its market set apart (T-1607, which its whole solve joins back), goes on to
      // the whole solve as before
      const ends = agreed ? agreedEnds : editOf.size > 0 && [...editOf].every(([c, e]) => !e.intercity && !(c.part && sharedParts.has(c.part)));
      if (!agreed && !ends) for (const [c, e] of editOf) if (!e.fresh.length || e.whole) editOf.delete(c);
      // (T-3373 B: the clusters solved locally first, every holder's alike, this worker holding some of them or not)
      const editN = agreed ? dirty.filter((c) => agreed!.get(c)!.edit).length : editOf.size;
      // i18n-ignore
      if (import.meta.env.DEV && editOf.size) console.info(`T2188 v${job.version} ${ends ? "a city edit" : "an intercity edit"}: ${[...editOf].map(([c, e]) => `fares ${e.fares}, switched ${!!e.ed?.switched}, stops ${Math.round(e.ed?.stopMinutes ?? 0)} min, shift ${(e.ed?.shift ?? 0).toFixed(2)} min${c.part && sharedParts.has(c.part) ? ", market set apart" : ""}`).join("; ")}`);
      const early = job.barrier ? [] : dirty;
      // T-2188: each edited cluster's periods the local solve kept (`keptOf` as it started)
      const localKeep = new Map<JobCluster, number>();
      // (T-2045: not in a solve of `only` zones, whose clusters are all the zone in view's)
      const ahead = job.barrier && !job.whole && !only && dirty.length > 1 && rank(dirty[0]) < firsts.length;
      // T-2045: the lines a solve of `only` zones gives figures, so the page puts in only those
      const onlyLines = only ? () => ({ onlyLines: Uint32Array.from(new Set(jobClusters.flatMap((c) => [...c.lines]))) }) : () => ({});
      const groups = !job.barrier ? [] : ahead ? [[dirty[0]], dirty.slice(1)] : [dirty];
      groupOf.clear();
      ready.clear();
      for (const c of early) groupOf.set(c, 0);
      groups.forEach((cs, g) => { for (const c of cs) groupOf.set(c, g); });
      stageGroup = 0;
      let periodsKept = 0;
      const { setUpOrder, setUpPops, sumAll, ownOfIn, comeRaw, comeOf, figures, sharedOf, addOwn, localSolve } = jobTools(ctx);
      const setUp = (c: JobCluster) => {
        const trails = new Map(c.solveOrder.map((p) => [p, trail.get(p)]));
        setUpPops(c, setUpOrder(c.solveOrder));
        // T-124: a period is kept only if every population kept it (its inputs are unchanged: the
        // Rust side) and each holds it from a whole solve of this cluster's period (`psig`): the
        // crowding is the whole cluster's
        // T-1607: a period this worker does not solve a population's side of is held by another
        // worker (or by none): dropped, so no answer counts it twice. A shared period is never
        // kept, since one side always lacks it here
        for (const p of c.pops) {
          const own = sp ? allP.filter((q) => solvesQ(p, q)) : (p instanceof IntercityApi ? marketQs : mine), m = p.solved_mask();
          for (let q = 0; q < PERIODS.length; q++) if (m & (1 << q) && !own.includes(q)) p.forget_period(q);
        }
        if (c.part) sharedParts.delete(c.part);
        let reuse = job.fresh ? 0 : maskOf(units);
        for (const p of c.pops) {
          const m = p.solved_mask(), h = heldQ.get(p);
          for (const q of units) {
            if (!solvesQ(p, q)) continue;
            if (!(m & (1 << q)) || h?.[q] !== c.psig[q]) reuse &= ~(1 << q);
          }
        }
        for (const p of c.pops) {
          const h = heldQ.get(p) ?? [];
          for (const q of units) if (!solvesQ(p, q) || !(reuse & (1 << q))) h[q] = "";
          heldQ.set(p, h);
        }
        c.reuse = reuse;
        // T-3512: a kept period's trail holds as it did, for the next edit's local solve
        keepTrails(trails, reuse);
        ready.add(c);
        for (const q of units) if (sideOf(c, q)) { if (reuse & (1 << q)) periodsKept++; else ctx.periodsSolved++; }
      };
      // T-3373 B stage 6: a period set-up kept (`reuse`, T-124) stays kept only where every holder of the cluster kept
      // it, since its crowding is all of theirs: one holder kept and another not, both solve it again
      const agreeKeep = async (cs: JobCluster[]): Promise<boolean> => {
        if (!sp) return true;
        const ours = cs.filter((c) => c.pops.length && allOthersOf(c).length);
        for (const c of ours) sendMessage({ kind: "facts", version: job.version, key: `keep:${jobClusters.indexOf(c)}`, from: sp.me, to: allOthersOf(c), data: c.reuse });
        for (const c of ours) {
          let m = c.reuse;
          for (const j of allOthersOf(c)) {
            const k = `${job.version}:keep:${jobClusters.indexOf(c)}:${j}`;
            while (!factsIn.has(k) && !pending) {
              await new Promise<void>((res) => (wake = res));
              wake = null;
            }
            if (pending) return false;
            m &= factsIn.get(k) as number;
          }
          const lost = c.reuse & ~m;
          if (!lost) continue;
          for (const p of c.pops) { const h = heldQ.get(p)!; for (const q of units) if (solvesQ(p, q) && (lost & (1 << q))) h[q] = ""; }
          c.reuse = m;
          for (const q of units) if (sideOf(c, q) && (lost & (1 << q))) { periodsKept--; ctx.periodsSolved++; }
        }
        return true;
      };
      // T-4220: the cluster a population's figures on screen were solved in, one object per cluster
      const shownOf = new Map<JobCluster, ShownIn>();
      const inOf = (c: JobCluster) => { let s = shownOf.get(c); if (!s) shownOf.set(c, (s = { zones: c.cities, marketKey: c.marketKey })); return s; };
      const solved =(c: JobCluster) => {
        const shown = inOf(c);
        for (const p of c.pops) {
          shownIntact.set(p, shown);
          held.set(p, c.sig);
          const h = heldQ.get(p)!;
          for (const q of units) if (solvesQ(p, q)) h[q] = c.psig[q];
          heldOn.set(p, { sig: c.sig, psig: c.psig, shape: c.shape, net: c.net });
          if (p instanceof IntercityApi) marketOn.set(p, viewOf(c, p).nodeGlobal);
          else cityOn.set(p, viewOf(c, p));
          holdNet(p);
        }
        if (sharing && c.part) sharedParts.add(c.part);
      };
      jobNodes = 2 * n.stops.length;
      versions.set(job.version, { clusters: jobClusters, stations: n.stXY.length / 2, railed: n.stXY.length > 0 && n.lineN.length > 0, nodes: jobNodes, rounds: job.rounds, markets: sp && mSolver ? allP.filter((q) => mSolver[q] === sp.me) : marketQs, ...(sp ? { split: { market: !!regional } } : {}) });
      for (const v of versions.keys()) if (versions.size > KEEP_VERSIONS && v !== job.version) versions.delete(v);
      // (T-3373 B: under the split, every holder's, as agreed)
      const freshCities = (c: JobCluster) => agreed?.get(c)?.refine?.zones ?? citiesOf(c, localOf.get(c)!);
      const refined = (c: JobCluster) => (agreed ? !!agreed.get(c)!.refine : localOf.has(c));
      const edited = (c: JobCluster) => (agreed ? !!agreed.get(c)!.edit : editOf.has(c));
      sendMessage({ kind: "plan", version: job.version, solving: dirty.map((c) => (refined(c) ? freshCities(c) : c.cities)), kept: jobClusters.filter((c) => !dirty.includes(c)).flatMap((c) => c.cities), ...(ahead ? { ahead: dirty[0].cities } : {}), local: editN, ...(ends ? { final: true } : {}) });
      // T-2729: an edit's solve's units, as the loops below make them; a cluster's kept periods come
      // off as it is set up
      // T-3876: a barrier solve (a load's) is timed too: its units are a cluster's round of a period, and
      // the zone in view's figures come with the ahead group, else with the last round of the whole solve
      work = new Work(job.version);
      // T-3599: each unit's expected ms, worked out as planned (the whole solve's passes replace the
      // priors as it goes): a local solve's period, or a round of a period of a cluster solved whole
      const exps = new Map<JobCluster<Reader>, Map<string, number | null>>();
      const expOf = (c: JobCluster<Reader>, key: string, f: () => number | null) => {
        let m = exps.get(c);
        if (!m) exps.set(c, (m = new Map()));
        if (!m.has(key)) m.set(key, f());
        return m.get(key)!;
      };
      const localExp = (c: JobCluster<Reader>, fresh: readonly Reader[], q: number) => expOf(c, `l${q}`, () => passPrior(fresh, q, "all", job.rounds));
      // (the zone in view's cluster solved whole shows its free flow first, its round 0 split between the
      // workers by origins, `splitRound`, the market alone solved in this worker's own periods: those
      // periods' round 0 then leave the market out)
      const splits = !job.exact0 && !!job.part && job.part[1] > 1 && mine.length > 0;
      const previews = (c: JobCluster) => splits && job.rounds > 0 && c === early[0] && !!job.first && c.cities.includes(job.first) && !editOf.has(c) && !localOf.has(c);
      const roundExp = (c: JobCluster, q: number, r: number) => expOf(c, `${q}:${r}`, () => passPrior(r === 0 && previews(c) ? c.pops.filter((p) => p !== c.part) : c.pops, q, r, job.rounds));
      // (a part of period 0's origins, timed by this worker's own periods' passes: it may hold no pass of period 0)
      const splitExp = (c: JobCluster) => expOf(c, "split", () => {
        const cityPops = c.pops.filter((p) => !(p instanceof IntercityApi));
        let own = 0, market = 0;
        for (const q of mine) { const m = passPrior(cityPops, q, 0, job.rounds); if (m === null) return null; own += m / mine.length; }
        if (c.part) for (const q of mine) { const m = passPrior([c.part], q, 0, job.rounds); if (m === null) return null; market += m; }
        return own / job.part![1] + market;
      });
      // (a unit's size, to time it by when it has no expected ms: its populations, each later round less as
      // the crowding settles, 26, 21, 16 and 11 s a round on the Asia save's big cluster)
      const roundSize = (c: JobCluster, r: number) => c.pops.length * ROUND_DECAY ** r;
      const splitSize = (c: JobCluster) => c.pops.filter((p) => !(p instanceof IntercityApi)).length / job.part![1] + (c.part ? mine.length : 0);
      // T-3599: the units before the zone in view's figures go: its cluster's local result when the edit
      // touched it (the local stage up to that cluster), else that cluster's whole result after the local stage
      const firstAt = job.first ? early.findIndex((c) => c.cities.includes(job.first!)) : -1;
      const firstEdit = firstAt >= 0 ? editOf.get(early[firstAt]) : undefined;
      const viewLocal = firstAt >= 0 && (agreed ? !!agreed.get(early[firstAt])?.edit?.zones.includes(job.first!) : !!firstEdit && citiesOf(early[firstAt], firstEdit.fresh).includes(job.first!));
      const inView = (c: JobCluster<Reader>, stage: 0 | 1) => firstAt >= 0 && (stage === 0 ? !viewLocal || early.findIndex((x) => x === c) <= firstAt : !viewLocal && early.findIndex((x) => x === c) <= firstAt);
      // (T-4220: what the local solve books of this solve, which a side job's keeps none of)
      const books: LocalBooks = { keptOf, localExp, inView };
      const groupView = (g: number) => !ahead || g === 0;
      const planWhole = (c: JobCluster) => { for (const q of mine) for (let r = 0; r <= job.rounds; r++) work!.plan(1, 1, roundExp(c, q, r), inView(c, 1), q, roundSize(c, r)); };
      // (a load's rounds on the real North America save took 50, 46, 46 and 43 s: a flat decay, not the edits' 0.75)
      // (T-4343: a later round took 0.4 of the first on New York, 0.26 on all-China and 0.8 on Japan, flat across the rounds: the page sends this browser's last ratio)
      const later = job.later ?? 0.5;
      const sizeB = (c: JobCluster, r: number) => c.pops.length * (r === 0 ? 1 : later);
      if (work && job.barrier) {
        groups.forEach((late, g) => { for (const c of late) for (const q of units) for (let r = 0; r <= job.rounds; r++) work!.plan(1, 1, roundExp(c, q, r), groupView(g), q, sizeB(c, r), r > 0); });
        work.send(false);
      }
      if (work && !job.barrier) {
        for (const c of early) {
          // (T-3373 B: under the split, the clusters this worker holds some of; a local solve only where it solves locally)
          if (sp && !c.pops.length) continue;
          const e = editOf.get(c), fresh = localOf.get(c), v0 = inView(c, 0), v1 = inView(c, 1);
          const solves = (l?: { locals: number[] }) => !sp || !!l?.locals.includes(sp.me);
          if (e && (sp ? solves(agreed?.get(c)?.edit) : e.fresh.length > 0)) { const k = keptOf(c); for (const q of mine) if (!(k & (1 << q))) work.plan(0, 1, localExp(c, e.fresh, q), v0, -1, e.fresh.length || 1); }
          if (fresh) { const k = keptOf(c); if (fresh.length) for (const q of mine) if (!(k & (1 << q))) work.plan(1, 1, localExp(c, fresh, q), v1, q, fresh.length); }
          else if (!(e && ends)) {
            if (previews(c)) work.plan(1, 1, splitExp(c), v1, -1, splitSize(c));
            planWhole(c);
          }
        }
        work.send(false);
        if (import.meta.env.DEV) console.info(`T3599 v${job.version} periods ${mine.join(",")}: ${early.map((c) => `${c.cities.length} zones, ${c.pops.filter((p) => mine.some((q) => passByRound.get(p)?.[q])).length} of ${c.pops.length} populations with a pass${c.part ? `, market ${mine.some((q) => passByRound.get(c.part!)?.[q]) ? "with" : "without"}` : ""}`).join("; ")}`); // i18n-ignore
      }
      current = job.version;
      roundsHeld.fill(-1);
      // T-1609: in a solve where every cluster solved is a local refine, a zone it does not solve
      // keeps the last solve's bubbles' sums (working out all of China's took 5-6 s)
      const keptSums = new Map<CityId, Map<number, Sums>>();
      // (T-2188: so does an edit's that ends at its local result, its touched zones solved)
      if (dirty.length && dirty.every((c) => refined(c) || (ends && edited(c)))) {
        const fresh = new Set([...dirty.filter(refined).flatMap(freshCities), ...(ends ? dirty.filter(edited).flatMap((c) => agreed ? agreed.get(c)!.edit!.zones : citiesOf(c, editOf.get(c)!.fresh)) : [])]);
        for (const [id] of jobLocal) {
          if (fresh.has(id)) continue;
          const k = new Map<number, Sums>();
          for (const day of new Set([0, viewDay])) { const s = sumsByRound.get(day === 0 ? `${id}:${job.rounds}` : `${id}:${job.rounds}:${day}`); if (s) k.set(day, s); }
          if (k.size) keptSums.set(id, k);
        }
      }
      sumsByRound.clear();
      stageRound = -1;
      answerWaiting(); // an older version's get nulls; this one's wait on
      let stale = false;
      // T-1607: a shared period's sums as one worker adds them: the cities' (every population
      // before the market), then the market's, which is one population, so the bits are the same
      // (under `exactSums` both are whole steps, added in either order)
      const bothSides = (side: Side, own: PartSum, other: PartSum): Float32Array => {
        if (own instanceof Float64Array) return toF32(addInto(own.slice(), other));
        const [t, m] = side === "cities" ? [own, other] : [other.slice(), own];
        for (let k = 0; k < t.length; k++) t[k] += m[k];
        return asF32(t);
      };
      // One round of period q for the cluster. Periods are independent. Every population of a
      // cluster advances from one frozen load vector of the whole cluster, never from whichever
      // population happened to run first. False if a newer network came meanwhile.
      const step = async (c: JobCluster, round: number, q: number, skip?: Set<Population>): Promise<boolean> => {
        // the cluster's segment loads, boardings and alightings per route node: the crowding and
        // the waits for full trains (T-188) the round is solved with
        const N = jobNodes;
        // T-1607: the populations this worker solves of a shared period, and the other side's loads
        const side = sideOf(c, q) ?? "all", here = (a: Reader) => onSide(side, a) && solvesQ(a, q);
        const ownLoads = (): PartSum => {
          const t = newSum(3 * N);
          sumAll([c], a => a.seg(q), t, 0, here); sumAll([c], a => a.board(q), t, N, here); sumAll([c], a => a.alight(q), t, 2 * N, here);
          return t;
        };
        // the loads after round r: this worker's own once it has finished r
        const loads = async (r: number): Promise<Float32Array | null> => {
          if (side === "all") return asF32(ownLoads());
          if (side === "held") {
            const others = await partners(c, q, r);
            return others && heldSum(ownLoads(), others);
          }
          const other = await partner(c, q, r);
          return other && bothSides(side, ownLoads(), other);
        };
        const ownOf = (a: Population, total: Float32Array) => ownOfIn(c, a, total);
        const total = round > 0 ? await loads(round - 1) : null;
        if (round > 0 && !total) return false;
        if (total) for (const a of c.pops) if (here(a)) keepTrail(a, q, round - 1);
        for (const a of c.solveOrder) {
          if (import.meta.env.DEV && panicInSolve && a instanceof DemandApi) { panicInSolve = false; if (oomPanic) { oomNow(); return false; } a.debug_panic(); }
          if (import.meta.env.DEV && stallInSolve) { stallInSolve = false; await new Promise<never>(() => {}); }
          if (!here(a) || (total === null && skip?.has(a))) continue;
          const t1 = performance.now();
          if (total === null) a.solve(q);
          else if (!a.crowd_with_external(q, ownOf(a, total))) throw new Error("shared crowding layout disagrees");
          addPass(a, q, round, performance.now() - t1);
          // a population's pass is up to a second of one call: let a waiting query or a newer
          // network in between
          await yieldNow();
          if (pending) return false;
        }
        // T-1255: the free-flow pass's boardings, the riders who would come if the trains had room
        if (total === null) for (const a of c.pops) { if (!here(a)) continue; const b = boardsOf(a); b.free[q] = a.board(q); b.rounds[q] = undefined; }
        if (side === "held") {
          const t = ownLoads();
          sendMessage({ kind: "loads", version: job.version, cluster: jobClusters.indexOf(c), period: q, round, side, loads: t, from: sp!.me, to: othersOf(c, q) }, [t.buffer]);
        } else if (side !== "all") {
          const t = ownLoads();
          sendMessage({ kind: "loads", version: job.version, cluster: jobClusters.indexOf(c), period: q, round, side, loads: t }, [t.buffer]);
        }
        if (round === job.rounds && round > 0) {
          // T-1070, T-1255: the final loads, every population's, held to the riders the trains take
          // within the wait for a train with room, with everyone who comes to the platforms
          const final = await loads(round);
          if (!final) return false;
          for (const a of c.pops) if (here(a)) { boardsOf(a).rounds[q] = a.board(q); keepTrail(a, q, round); }
          let come: Float32Array;
          if (side === "all") come = comeOf([c], q, here);
          else if (side === "held") {
            // (every other holder's boardings of the free flow and of this round, as its loads sent them)
            const [free, rounds] = comeRaw([c], q, here), f0 = await partners(c, q, 0), fr = await partners(c, q, round);
            if (!f0 || !fr) return false;
            come = comeMax(heldSum(free, f0.map((v) => v.subarray(N, 2 * N))), heldSum(rounds, fr.map((v) => v.subarray(N, 2 * N))));
          } else {
            // (the other side's boardings of the free flow and of this round, as its loads sent them)
            const [free, rounds] = comeRaw([c], q, here), f0 = (await partner(c, q, 0))!, fr = (await partner(c, q, round))!;
            come = comeMax(bothSides(side, free, f0.subarray(N, 2 * N)), bothSides(side, rounds, fr.subarray(N, 2 * N)));
          }
          for (const a of c.solveOrder) {
            if (!here(a)) continue;
            const own = ownOf(a, final), { nodeGlobal: map, pads } = viewOf(c, a), nr = map.length, four = new Float32Array(4 * nr);
            four.set(own);
            for (let k = 0; k < nr; k++) four[3 * nr + k] = Math.max(come[map[k]], own[nr + k]);
            for (const k of pads) four[3 * nr + k] = own[nr + k];
            if (!a.cap_with_external(q, four)) throw new Error("shared capacity layout disagrees");
          }
          if (side === "all") keepCapRatio(c.sig, q, final, asF32(ownLoads()));
        }
        return true;
      };
      // T-1538: period `to`'s first figures estimated from `from`'s free flow, a few ms a population
      // (`DemandApi::estimate`); the market, which has none, is solved, and goes in `done` so the
      // step that solves `to` later skips it. False if a population could not estimate.
      const estimate = (c: JobCluster, from: number, to: number, done: Set<Population>): boolean => {
        for (const a of c.solveOrder) {
          if (a instanceof IntercityApi) { a.solve(to); done.add(a); }
          else if (!a.estimate(from, to)) return false;
        }
        for (const a of c.pops) { const b = boardsOf(a); b.free[to] = a.board(to); b.rounds[to] = undefined; }
        return true;
      };
      let estimated = false;
      // T-1543: a free-flow round shown before it is solved (a rough solve's, the zone in view's
      // preview after an edit) is one period solved in parts of its origins, a part in each solving
      // worker, every period estimated from it and the parts added up on the page. Each worker
      // then solves its own periods as before, so nothing after the shown round changes.
      const share = !job.exact0 && job.part && job.part[1] > 1 && mine.length ? job.part : null;
      const SPLIT_FROM = 0;
      // The parts' round for clusters `cs`, sent as results (with `cluster` when given). Null when
      // not possible here (a period kept, a population that cannot estimate), false if a newer
      // network came. The market is solved whole in this worker's own periods only (`done`: the
      // periods whose market is solved, for the round's own step to skip). `sums`: the cities whose
      // bubbles' sums go with it.
      const splitRound = async (cs: JobCluster[], cluster: JobCluster | null, sums: [CityId, DemandApi][], done?: Map<number, Set<Population>>, figCs = cs): Promise<boolean | null> => {
        if (!share || cs.some((c) => c.reuse)) return null;
        const t0 = performance.now();
        const own = (a: Population): a is DemandApi | EverydayApi => !(a instanceof IntercityApi);
        const all = PERIODS.map((_, q) => q);
        // the populations' own periods are solved whole next; the others go
        const drop = () => {
          for (const c of cs) for (const a of c.pops) {
            if (!own(a)) continue;
            a.set_part(0, 1);
            for (const q of all) if (!mine.includes(q)) { a.forget_period(q); boardsOf(a).free[q] = undefined; }
          }
        };
        let ok = true;
        try {
          for (const c of cs) for (const a of c.solveOrder) {
            if (!own(a)) continue;
            a.set_part(share[0], share[1]);
            a.solve(SPLIT_FROM);
            await yieldNow();
            if (pending) return false;
          }
          for (const c of cs) for (const a of c.solveOrder) for (let q = 0; q < PERIODS.length && ok; q++) if (own(a) && q !== SPLIT_FROM) ok = a.estimate(SPLIT_FROM, q);
          if (!ok) return null;
          for (const c of cs) {
            if (!c.part) continue;
            for (const q of mine) {
              c.part.solve(q);
              if (done) { const d = done.get(q) ?? new Set<Population>(); d.add(c.part); done.set(q, d); }
              await yieldNow();
              if (pending) return false;
            }
          }
        } finally {
          // (a part of the origins is never left in a population; on success the figures are read first)
          if (!ok || pending) drop();
        }
        for (const c of cs) for (const a of c.pops) { const b = boardsOf(a); for (const q of all) { b.free[q] = a.board(q); b.rounds[q] = undefined; } }
        for (const [id, a] of sums) keepSums(job.version, [0], id, a);
        const ms = performance.now() - t0;
        for (const q of all) {
          const { msg, transfer } = figures(q, 0, ms, figCs, { at: share, noMarket: !mine.includes(q) });
          sendMessage({ kind: "result", ...msg, ...(cluster ? { cluster: { cities: cluster.cities, market: cluster.market, lines: cluster.lines.slice() } } : onlyLines()) }, transfer);
        }
        drop();
        return true;
      };
      // T-1735: blocks of three per route node `map` gives (NONE: dropped) onto the whole network's
      const toWhole = (v: ArrayLike<number>, map: Uint32Array): Float32Array[] => {
        const N = jobNodes, m = map.length, out: Float32Array[] = [];
        // (a view with no route nodes, as after its cluster's last line goes, carries nothing; its
        // zero stride would loop until the worker's heap ran out, T-2071)
        if (m === 0) return out;
        for (let at = 0; at + 3 * m <= v.length; at += 3 * m) {
          const t = new Float32Array(3 * N);
          for (let b = 0; b < 3; b++) for (let k = 0; k < m; k++) if (map[k] !== NONE) t[b * N + map[k]] += v[at + b * m + k];
          out.push(t);
        }
        return out;
      };
      // T-1735: a market population's loads in `window_loads`' blocks: every pair's, the commutes', each everyday purpose's
      const marketBlocks = (c: JobCluster, a: IntercityApi, q: number): Float32Array[] => {
        const map = viewOf(c, a).nodeGlobal, all = new Float32Array(3 * jobNodes);
        addOwn(c, a, q, all);
        return [all, toWhole(a.commute_loads(q), map)[0] ?? new Float32Array(3 * jobNodes), ...toWhole(a.everyday_loads(q), map)];
      };
      // T-3373 B stage 6/8: a holder whose populations in period q are all frozen sends its frozen loads and riders
      // coming for those periods to the holders solving period q locally
      const sendFrozen = (c: JobCluster, hl: HeldLocal) => {
        const N = jobNodes, keep = keptOf(c);
        for (const q of mine) {
          if (keep & (1 << q)) continue;
          if (!hl.holdersQ(q).includes(sp!.me) || hl.localsQ(q).includes(sp!.me)) continue;
          const to = hl.localsQ(q).filter((w) => w !== sp!.me);
          if (!to.length) continue;
          const hereQ = (a: Reader) => solvesQ(a, q);
          for (let r = 0; r <= job.rounds; r++) {
            const out = newSum(3 * N);
            for (const a of c.pops) {
              if (!hereQ(a)) continue;
              const v = trail.get(a)![q]![r]!, map = viewOf(c, a).nodeGlobal, nr = map.length;
              for (let b = 0; b < 3; b++) for (let k = 0; k < nr; k++) if (map[k] !== NONE) out[b * N + map[k]] += termOf(v[b * nr + k]);
            }
            sendMessage({ kind: "loads", version: job.version, cluster: hl.idx, period: q, round: r, side: "held", loads: out, from: sp!.me, to, tag: hl.tag }, [out.buffer]);
          }
          const [f, r] = comeRaw([c], q, hereQ), both = newSum(2 * N);
          both.set(f); both.set(r, N);
          sendMessage({ kind: "loads", version: job.version, cluster: hl.idx, period: q, round: job.rounds, side: "held", loads: both, from: sp!.me, to, tag: "come" }, [both.buffer]);
        }
      };
      // T-3373 B stage 6/8: cluster c's per-period holders and local solvers, as agreed (`agreed`), for `localSolve`
      const heldLocal = (c: JobCluster, tag: "local" | "refine"): HeldLocal | undefined => {
        const a = agreed?.get(c), l = tag === "local" ? a?.edit : a?.refine;
        if (!a || !l) return undefined;
        const localZones = new Set(l.zones), hasWin = tag === "local" && !!a.edit?.window;
        const localsQ = (q: number) => {
          const hs = new Set<number>();
          for (const id of localZones) { const w = solverByCity!.get(id)?.[q]; if (w !== undefined) hs.add(w); }
          if (hasWin && mSolver) hs.add(mSolver[q]);
          return [...hs].sort((x, y) => x - y);
        };
        return { idx: jobClusters.indexOf(c), me: sp!.me, market: sp!.market, marketAt: (q) => mSolver?.[q] ?? null, locals: l.locals, localsQ, holders: a.holders, holdersQ: (q) => solversOf(c, q), solvesQ, window: hasWin, tag };
      };
      // T-3373 B: a holder's part of cluster c's period-q result, which the page adds to the other holders' (none where
      // it holds the cluster's period q alone)
      const heldPart = (c: JobCluster, q: number) => {
        if (!sp) return undefined;
        const hs = solversOf(c, q);
        return hs.length > 1 ? { at: [hs.indexOf(sp.me), hs.length] as [number, number], noMarket: !(regional && mSolver?.[q] === sp.me), side: "held" as Side } : undefined;
      };
      // (T-4220 stage 8: each local stage's touched populations as they held the figures on screen, below)
      const befores: { fresh: Population[]; part: JobCluster["part"]; win: ReturnType<typeof windowShown.get>; snap: ReturnType<typeof snapPops>; ms: number; shown?: boolean }[] = [];
      // T-1733: every edited cluster's touched cities first, the zone in view's cluster first
      // (`early`'s order), each sent as a local cluster result; the market part read through its
      // route nodes on this network (`marketOn`) meanwhile
      for (const c of early) {
        const e = editOf.get(c);
        if (!e) continue;
        // (T-3373 B: under the split, every holder's touched zones, and this holder's part)
        const hl = heldLocal(c, "local");
        if (hl ? !hl.locals.length : !e.fresh.length) { localKeep.set(c, keptOf(c)); continue; }
        const t0 = performance.now(), whole = c.part ? viewOf(c, c.part) : null, shared = c.part ? sharedMkt.get(c.part) : undefined;
        // T-4220 stage 8: with several solving workers this local result may never be shown (`whole` sent as the plans came
        // in, `wholeEarly`), and the set-up below puts the touched populations on this network: what they hold of the
        // figures on screen is copied first. With one solving worker it is always shown
        let before: (typeof befores)[number] | undefined;
        if (job.snap && mine.length < PERIODS.length) befores.push(before = { fresh: e.fresh, part: c.part, win: c.part ? windowShown.get(c.part) : undefined, snap: snapPops([{ ...c, pops: e.fresh }]), ms: performance.now() - t0 });
        if (c.part && e.market) c.views.set(c.part, { ...whole!, nodeGlobal: e.market, pads: new Uint32Array(0) });
        // T-1735: the market's pairs with an end in a zone a station changed since the market's last
        // whole solve serves, solved with the touched cities on the window's stations alone; the
        // frozen market less those pairs' old loads (`less`)
        // (`whole` is the window's part's view: `w.part` is `c.part`)
        const part = c.part, w = ends ? null : e.window, sub = w ? w.part.beside() : null;
        const lessOf = new Map<number, Float32Array[]>();
        if (w && sub) {
          c.views.set(sub, whole!);
          sub.set_window(w.ed.now, w.part.zones_at(w.ed.was), w.reach, WINDOW_SHARE, WINDOW_FLOOR);
        }
        const win = w && sub ? {
          sub,
          less: (q: number) => {
            if (!(w.part.solved_mask() & (1 << q))) return null;
            const zones = sub.window_zones();
            if (!zones.length) return null;
            const blocks = toWhole(w.part.window_loads(q, zones), w.market);
            if (!blocks.length) return null;
            lessOf.set(q, blocks);
            return blocks[0];
          },
        } : undefined;
        const own = citiesOf(c, e.fresh), touched = hl ? agreed!.get(c)!.edit!.zones : own, sent = new Set<number>(), deltas: (Float32Array[] | undefined)[] = [];
        const send = (q: number) => {
          sent.add(q);
          const less = lessOf.get(q);
          const delta = sub && less ? marketBlocks(c, sub, q).map((v, i) => { const t = v.slice(), l = less[i]; if (l) for (let k = 0; k < t.length; k++) t[k] -= l[k]; return t; }) : undefined;
          deltas[q] = delta;
          if (import.meta.env.DEV && delta) { let a = 0, b = 0; for (let k = jobNodes; k < 2 * jobNodes; k++) { a += less![0][k]; b += delta[0][k] + less![0][k]; } console.info(`T1735 v${job.version} period ${q}: the window's pairs board ${Math.round(b)} on the new network, ${Math.round(a)} on the old`); }
          const { msg, transfer } = figures(q, job.rounds, 0, [c], heldPart(c, q), sharedOf(c, q, shared), delta);
          sendMessage({ kind: "result", ...msg, cluster: { cities: touched, market: false, lines: c.lines.slice(), local: true } }, transfer);
        };
        try {
          localKeep.set(c, keptOf(c));
          // (T-3373 B: for any period where this worker's populations are all frozen, send frozen loads and its part)
          if (hl) {
            sendFrozen(c, hl);
            for (const q of mine) if (hl.holdersQ(q).includes(sp!.me) && !hl.localsQ(q).includes(sp!.me)) send(q);
            if (!mine.some((q) => hl.localsQ(q).includes(sp!.me))) continue;
          }
          // T-2624: each period's result as it ends, but the last, which goes after the zones' bubbles below
          const lo = job.oneSend ? null : localOrder(c.lines, netBefore, lastNet);
          const ok = lo ? await localSolve(c, e.fresh, { ratioSig: e.sig, shared, win, stage: 0, done: (q, last) => { if (!last && !lo.quiet.has(q)) send(q); }, periods: lo.periods, books, hl }) : await localSolve(c, e.fresh, { ratioSig: e.sig, shared, win, stage: 0, books, hl });
          if (ok === null) {
            if (import.meta.env.DEV) console.info(`T3512 v${job.version} local solve stopped for the whole solve after ${Math.round(performance.now() - t0)} ms`); // i18n-ignore
            break;
          }
          if (!ok) { stale = true; break; }
          for (const p of e.fresh) { cityOn.set(p, viewOf(c, p)); if (c.part) holdNet(p); } // (T-4237: with no market part the baseline stays at the last whole solve)
          // T-2532: the touched zones' bubbles from this result, ahead of it, as a round's go ahead of
          // its last result; the whole solve's of the same round replace them
          for (const id of own) keepSums(job.version, [job.rounds], id, cities.get(id)!, undefined, true);
          for (const q of mine) if ((!hl || hl.localsQ(q).includes(sp!.me)) && !sent.has(q)) send(q);
          // T-4220: the touched populations' figures are the ones on screen now, the market's with this window or none
          // (unless `whole` came first: another worker went straight to the whole solve, so this result is never shown)
          if (wholeGo < job.version) {
            for (const p of e.fresh) shownIntact.set(p, inOf(c));
            if (before) before.shown = true;
            if (part) { if (deltas.some(Boolean)) windowShown.set(part, { ids: lastNet!, delta: deltas }); else windowShown.delete(part); }
          }
          // i18n-ignore
          if (import.meta.env.DEV) console.info(`T1733 v${job.version} local solve of ${touched.length} zones (${touched.slice(0, 8).join(",")}) of ${c.cities.length} after an edit${sub ? `, the market's pairs of ${sub.window_zones().length} of its zones` : ""}: ${Math.round(performance.now() - t0)} ms`);
        } finally {
          if (whole) c.views.set(c.part!, whole);
          if (sub) { c.views.delete(sub); held.delete(sub); heldQ.delete(sub); disturbed(sub); sub.free(); }
        }
      }
      // T-1733: the whole solve sets every population on the new network, after which no later edit
      // can be solved locally until it ends. So it waits for the page's `whole`: every worker's local
      // result is in, and a moment has passed for the next edit (stations built, then the line)
      if (editN && !stale) {
        const until = performance.now() + WHOLE_WAIT_MS;
        while (!pending && wholeGo < job.version && !(ends && endLocalGo >= job.version) && performance.now() < until) await new Promise<void>((r) => { wake = r; setTimeout(r, until - performance.now()); });
        wake = null;
        if (pending) stale = true;
      }
      // T-4220 stage 8: `whole` came as the plans came in (a worker solves nothing locally, T-1733), so no local result of
      // this solve is shown, though one here may have ended before it came: the touched populations are not the figures on
      // screen, and what they held of those before the local stage goes to the page in their place. The same for a
      // cluster whose local result was never shown (stopped for a `whole` that came after the first cluster's result, or
      // ended after it). A newer edit already waiting (`stale`): nothing is sent, but what was marked as shown is not
      for (const b of befores) {
        const never = wholeEarly >= job.version || (!b.shown && wholeGo >= job.version);
        if (!never) continue;
        for (const p of b.fresh) shownIntact.delete(p);
        if (stale) continue;
        if (b.part) { if (b.win) windowShown.set(b.part, b.win); else windowShown.delete(b.part); }
        const s = b.snap, snap: Snapshot = { pops: s.pops, periods: mine.slice(), bytes: s.bytes, ms: b.ms, again: true, ...(s.over ? { over: true } : {}) };
        if (s.pops.length || s.over) sendMessage({ kind: "shown", version: job.version, snap }, s.transfer);
      }
      // (the copies, sent or not, are not held through the whole solve)
      if (import.meta.env.DEV && befores.length) console.info(`T4220 v${job.version} copies of the touched populations: ${befores.reduce((t, b) => t + b.ms, 0).toFixed(0)} ms, ${(befores.reduce((t, b) => t + b.snap.bytes, 0) / 1e6).toFixed(1)} MB`); // i18n-ignore
      befores.length = 0;
      // T-2188: a city edit's solve ends here: each edited cluster holds its local result as solved on this network
      // (`held`, so a question about it is answered), each population its periods solved locally as `LOCAL` (a
      // later local solve takes them as they are, the idle refresh's whole solve solves them again), and the market
      // part is read through the route nodes it was solved on, carried to this network (`marketOn`), as the local
      // solve read it. The lie: until a whole solve, the untouched cities and the market keep the loads they last
      // solved, so they do not answer the edit's crowding, and the market keeps its routes (DECISIONS)
      const endHere = ends && !stale && wholeGo < job.version && endLocalGo >= job.version;
      if (endHere) for (const [c, e] of editOf) {
        const keep = localKeep.get(c) ?? 0;
        for (const p of c.pops) {
          held.set(p, c.sig);
          const h = heldQ.get(p) ?? [];
          for (const q of mine) if (solvesQ(p, q) && !(keep & (1 << q))) h[q] = c.psig[q] + LOCAL;
          heldQ.set(p, h);
        }
        const r = e.sig === undefined ? undefined : capRatio.get(e.sig);
        if (r) capRatio.set(c.sig, r);
        if (c.part && e.market) c.views.set(c.part, { ...viewOf(c, c.part), nodeGlobal: e.market, pads: new Uint32Array(0) });
      }
      else if (ends && !stale) {
        // (`whole` came instead, as when another worker solves nothing locally: as before T-2188)
        keptSums.clear();
        if (work) { for (const c of early) if (editOf.has(c)) planWhole(c); work.send(false); }
      }
      // T-4220: what this worker holds of the figures on screen (an edit's local results included), before the whole
      // solve's first set-up puts any of it on this network, for an edit made meanwhile to be solved aside against
      // (false past the cap: the page then holds none, so no cluster is sent again)
      const sendShown = (cs: JobCluster[], again: boolean): boolean => {
        const t0 = performance.now(), s = snapPops(cs), mz = !again && !s.over && zones ? zones.slice() : null;
        const snap: Snapshot = { pops: s.pops, periods: mine.slice(), bytes: s.bytes, ms: 0, ...(s.over ? { over: true } : {}), ...(again ? { again } : {
          zones: jobLocal.map(([id, a]) => ({ id, box: boxes.get(id) ?? null, level: a.level(), day: everyday.has(id) })), marketZones: mz, flags: { whole: !!job.whole, oneMarket: !!job.oneMarket, wide: !!job.wide },
        }) };
        snap.ms = performance.now() - t0;
        sendMessage({ kind: "shown", version: job.version, snap }, mz ? [...s.transfer, mz.buffer as ArrayBuffer] : s.transfer);
        return !s.over;
      };
      // (with nothing dirty here too: the refresh solves again only the clusters holding a local period, which are by worker,
      // so another worker may set up whole what this one holds as shown, and a side job needs every period)
      const snapping = !!job.snap && !stale && mine.length > 0 && (!early.length || early.some((c) => !localOf.has(c) && !(endHere && editOf.has(c)))) && sendShown(jobClusters, false);
      for (const c of early) {
        if (stale) break;
        // (T-2188: its local results went as they landed; the last one's figures go with the solve's, below)
        if (endHere && editOf.has(c)) { if (c === early[early.length - 1]) break; continue; }
        // (T-3373 B: a cluster this worker holds none of is its holders' alone)
        if (sp && !c.pops.length) continue;
        const fresh = localOf.get(c);
        if (fresh) {
          const t0 = performance.now(), shared = c.part ? sharedMkt.get(c.part) : undefined, hl = heldLocal(c, "refine");
          if (hl) sendFrozen(c, hl);
          if ((!hl || mine.some((q) => hl.localsQ(q).includes(sp!.me))) && fresh.length && !(await localSolve(c, fresh, { ratioSig: c.sig, shared, books, hl }))) { stale = true; break; }
          if (c.part) windowShown.delete(c.part); // (T-4220: its result shown with no window)
          for (const p of c.pops) {
            held.set(p, c.sig);
            if (!fresh.includes(p)) continue;
            cityOn.set(p, viewOf(c, p));
            shownIntact.set(p, inOf(c));
            holdNet(p);
            const h = heldQ.get(p)!;
            for (const q of mine) if (solvesQ(p, q)) h[q] = c.psig[q] + LOCAL;
          }
          if (import.meta.env.DEV) console.info(`T1609 local refine of ${freshCities(c).join(",")} in a cluster of ${c.cities.length} zones: ${Math.round(performance.now() - t0)} ms`);
          if (c === early[early.length - 1]) break;
          // (a period whose market is the other worker's: its loads added, the market's own figures
          // left as shown)
          for (const q of mine) {
            if (sp && !solversOf(c, q).includes(sp.me)) continue;
            const extra = sharedOf(c, q, shared);
            const { msg, transfer } = figures(q, job.rounds, 0, [c], heldPart(c, q), extra);
            sendMessage({ kind: "result", ...msg, cluster: { cities: c.cities, market: c.market && !(c.part && sharedParts.has(c.part)), lines: c.lines.slice() } }, transfer);
          }
          if (snapping) sendShown([c], true);
          continue;
        }
        setUp(c);
        if (!(await agreeKeep([c]))) { stale = true; break; }
        if (work) for (const q of mine) if (c.reuse & (1 << q)) for (let r = 0; r <= job.rounds; r++) { const x = roundExp(c, q, r); work.plan(1, -1, x === null ? null : -x, inView(c, 1), q, roundSize(c, r)); }
        // T-1533: the zone in view's cluster's free-flow figures at once, for the lines new since
        // the shown result (T-324), rather than at the cluster's last round
        // (T-1733: none after its local result)
        const preview = job.rounds > 0 && c === early[0] && !!job.first && c.cities.includes(job.first) && !editOf.has(c) && !job.noPreview;
        const sendPreview = () => {
          for (const q of mine) {
            const { msg, transfer } = figures(q, 0, 0, [c]);
            sendMessage({ kind: "result", ...msg, cluster: { cities: c.cities, market: c.market, lines: c.lines.slice() } }, transfer);
          }
        };
        // T-2624: the zone in view's cluster after an edit goes period after period, each period's final sent as it
        // lands (periods share no rider, so its figures are the same as round after round); the preview as before
        const ahead = mine.filter((q) => !(c.reuse & (1 << q)) && sideOf(c, q) !== null);
        const byPeriod = !job.roundFirst && c === early[0] && job.rounds > 0 && ahead.length > 1;
        const sentQ = new Set<number>();
        if (byPeriod) {
          const done = new Map<number, Set<Population>>();
          let previewed = false, parted = false;
          if (preview) {
            const timed = !!work && previews(c);
            if (timed) work!.begin(1, splitExp(c), inView(c, 1), -1, splitSize(c));
            const r = await splitRound([c], c, [], done);
            if (r === false) stale = true;
            if (timed) work!.end(r !== null);
            previewed = parted = !!r;
          }
          // (a period's own free flow, as `sendPreview` sends every period's after the round: the page takes it
          // for a period whose parts did not all come)
          const sendOwn = (qs: number[]) => {
            for (const q of qs) {
              const { msg, transfer } = figures(q, 0, 0, [c]);
              sendMessage({ kind: "result", ...msg, cluster: { cities: c.cities, market: c.market, lines: c.lines.slice() } }, transfer);
            }
          };
          for (let i = 0; i < ahead.length && !stale; i++) {
            const q = ahead[i];
            for (let round = 0; round <= job.rounds; round++) {
              await yieldNow();
              work?.begin(1, roundExp(c, q, round), inView(c, 1), q, roundSize(c, round));
              if (pending || !(await step(c, round, q, round === 0 ? done.get(q) : undefined))) { stale = true; break; }
              work?.end();
              release_skims();
              if (round > 0 || !preview) continue;
              // T-1538: the other periods estimated from the first one's free flow, as round after round
              if (i === 0 && !previewed && !job.exact0) {
                const rest = ahead.slice(1);
                if (rest.every((r) => { const d = new Set<Population>(); done.set(r, d); return estimate(c, q, r, d); })) { sendPreview(); previewed = true; continue; }
              }
              if (parted || !previewed) sendOwn(i === 0 ? [q, ...mine.filter((k) => !ahead.includes(k))] : [q]);
            }
            if (stale) break;
            // (the last goes with the cluster's other figures below, or with the solve's)
            if (i === ahead.length - 1) continue;
            const { msg, transfer } = figures(q, job.rounds, 0, [c], heldPart(c, q));
            sendMessage({ kind: "result", ...msg, cluster: { cities: c.cities, market: c.market, lines: c.lines.slice(), step: true } }, transfer);
            sentQ.add(q);
          }
        }
        for (let round = 0; round <= job.rounds && !stale && !byPeriod; round++) {
          let previewed = false, parted = false;
          const done = new Map<number, Set<Population>>();
          if (preview && round === 0) {
            const timed = !!work && previews(c);
            if (timed) work!.begin(1, splitExp(c), inView(c, 1), -1, splitSize(c));
            const r = await splitRound([c], c, [], done);
            if (r === false) { stale = true; break; }
            if (timed) work!.end(r !== null);
            previewed = parted = !!r;
          }
          const todo = mine.filter((q) => !(c.reuse & (1 << q)) && sideOf(c, q) !== null);
          for (const q of todo) {
            await yieldNow();
            work?.begin(1, roundExp(c, q, round), inView(c, 1), q, roundSize(c, round));
            if (pending || !(await step(c, round, q, done.get(q)))) { stale = true; break; }
            work?.end();
            release_skims();
            // T-1538: the other periods estimated from the first one's free flow, so the preview
            // goes now; they are solved after it, replacing the estimates
            if (preview && round === 0 && !previewed && !job.exact0 && todo.length > 1) {
              const rest = todo.filter((r) => r !== q);
              if (rest.every((r) => { const d = new Set<Population>(); done.set(r, d); return estimate(c, q, r, d); })) { sendPreview(); previewed = true; }
            }
          }
          // (after the parts, this worker's own periods too: the page takes them for any period whose
          // parts did not all come, as when another worker kept a period and sent no part)
          if (!stale && round === 0 && preview && (!previewed || parted)) sendPreview();
        }
        if (stale) break;
        solved(c);
        // the last one's figures go with the solve's results, below
        if (c === early[early.length - 1]) break;
        for (const q of mine) {
          if (sentQ.has(q) || (sp && !solversOf(c, q).includes(sp.me))) continue;
          const { msg, transfer } = figures(q, job.rounds, 0, [c], heldPart(c, q));
          sendMessage({ kind: "result", ...msg, cluster: { cities: c.cities, market: c.market, lines: c.lines.slice() } }, transfer);
        }
        if (snapping) sendShown([c], true);
      }
      if (!stale && !job.barrier) {
        // Every cluster is solved to its last round, so the solve's result for every round is its
        // final figures, worked out once: after an edit only the final is shown, and a line new
        // since the shown result takes these at round 0 (T-324).
        stageRound = job.rounds;
        for (const q of mine) roundsHeld[q] = job.rounds;
        // T-4051: the zones on screen's bubble sums go ahead of the results, the others after them, so the final
        // does not wait for zones nobody is looking at (a big save's took a worker seconds; a query meanwhile is
        // answered once they are kept, from the same state)
        const rounds = Array.from({ length: job.rounds + 1 }, (_, r) => r);
        const offScreen = mine.length ? jobLocal.filter(([id]) => !viewZones.has(id)) : [];
        if (mine.length) {
          for (const [id, a] of jobLocal) if (viewZones.has(id)) keepSums(job.version, rounds, id, a, keptSums.get(id));
        }
        answerWaiting();
        // (T-3373 B: under the split each worker solving period q sends its part, the page adds them)
        for (const q of sp && !sp.active.includes(sp.me) ? [] : [...mine, ...mq]) {
          if (sp && !activeQ(q).includes(sp.me)) continue;
          const t0 = performance.now();
          // (T-1733: a period kept split, as the barrier's solve sent it, T-1607)
          const split = spPart(q) ?? (cq.includes(q) || mq.includes(q) ? { at: (mine.includes(q) ? [0, 2] : [1, 2]) as [number, number], noMarket: mine.includes(q), side: (mine.includes(q) ? "cities" : "market") as Side } : undefined);
          const { msg } = figures(q, job.rounds, 0, jobClusters, split);
          msg.ms = msg.summary[4] = performance.now() - t0;
          for (let r = 0; r <= job.rounds; r++) {
            const lean = msg.parts.lean?.slice();
            const m = { ...msg, summary: [r, ...msg.summary.slice(1)], seg: msg.seg.slice(), board: msg.board.slice(), alight: msg.alight.slice(), arrive: msg.arrive.slice(), loadOfCrush: msg.loadOfCrush.slice(), parts: { keys: msg.parts.keys, seg: msg.parts.seg.slice(), board: msg.parts.board.slice(), alight: msg.parts.alight.slice(), ...(lean ? { lean } : {}) }, setupMs: r === 0 ? ctx.setupMs : 0 };
            sendMessage({ kind: "result", ...m }, [m.seg.buffer, m.board.buffer, m.alight.buffer, m.arrive.buffer, m.loadOfCrush.buffer, m.parts.seg.buffer, m.parts.board.buffer, m.parts.alight.buffer, ...(lean ? [lean.buffer] : [])]);
          }
        }
        ctx.setupMs = 0;
        for (const [id, a] of offScreen) keepSums(job.version, rounds, id, a, keptSums.get(id), undefined, true);
      }
      // with the barrier only: without it the results were sent just above
      for (let g = 0; g < groups.length && !stale; g++) {
        const late = groups[g];
        // a group solved ahead sends its cluster's figures alone; the last group's results are the
        // solve's, with the groups before it held at their last round
        const alone = g < groups.length - 1 ? late[0] : null;
        const sumsFor = jobLocal.filter(([id]) => alone ? alone.cities.includes(id) : !groups.slice(0, g).some((cs) => cs.some((c) => c.cities.includes(id))));
        stageGroup = g;
        stageRound = -1;
        roundsHeld.fill(-1);
        for (const c of late) setUp(c);
        if (!(await agreeKeep(late))) { stale = true; break; }
        if (work) for (const c of late) for (const q of units) if (c.reuse & (1 << q) || !sideOf(c, q)) for (let r = 0; r <= job.rounds; r++) { const x = roundExp(c, q, r); work.plan(1, -1, x === null ? null : -x, groupView(g), q, sizeB(c, r), r > 0); }
        for (let round = 0; round <= job.rounds && !stale; round++) {
          // T-327: a worker ahead holds its last round until every worker has finished it
          while (round > 0 && units.length && !pending && !goAllows(job.version, g, round)) {
            await new Promise<void>((r) => (wake = r));
            wake = null;
          }
          if (pending) { stale = true; break; }
          // T-1543: a rough solve's free flow in parts first; the opens waiting go on once it is out,
          // and this worker's own round 0 follows (its results only stand in for missing parts)
          let parted = false;
          if (round === 0 && only) {
            const r = await splitRound(late, alone, sumsFor, undefined, alone ? [alone] : jobClusters);
            if (r === false) { stale = true; break; }
            parted = !!r;
            if (parted) setRough(false);
          }
          stageRound = round;
          for (const q of units) {
            await yieldNow();
            if (pending) { stale = true; break; }
            const t0 = performance.now();
            // The period is part way between rounds until every population has had it; a query in
            // between (the yields below) must not read it.
            roundsHeld[q] = -2;
            sendMessage({ kind: "unit", version: job.version, round, period: q });
            // T-1538: a rough solve's free flow is the worker's first period alone, its others
            // estimated from it
            const from = mine.find((r) => !(late.some((c) => c.reuse & (1 << r))));
            const est = round === 0 && !!only && !job.exact0 && from !== undefined && from !== q;
            for (const c of late) {
              if (c.reuse & (1 << q) || !sideOf(c, q)) continue;
              if (est && estimate(c, from, q, new Set())) { estimated = true; work?.begin(1, roundExp(c, q, round), groupView(g), q, sizeB(c, round), round > 0); work?.end(false); continue; }
              work?.begin(1, roundExp(c, q, round), groupView(g), q, sizeB(c, round), round > 0);
              if (!(await step(c, round, q))) { stale = true; break; }
              work?.end();
            }
            release_skims();
            if (stale) break;
            roundsHeld[q] = round;
            // (after the parts, round 0's sums are theirs: every worker's must be of the same kind)
            let offScreen: typeof sumsFor = [];
            if (q === mine[mine.length - 1] && !parted) {
              // sent unasked, ahead of this round's last result: the client holds every worker's by
              // the time it publishes the round, and the bubbles need no query to a worker that is
              // busy with the next round
              // T-2596: before the last round only the zones on screen (82 zones' took a worker 4 s a round)
              // T-4051: at the last round, when no unit of it follows, the zones off screen go after the result
              const after = round === job.rounds && q === units[units.length - 1] && !(sp && !sp.active.includes(sp.me));
              const kept = round < job.rounds || after ? sumsFor.filter(([id]) => viewZones.has(id)) : sumsFor;
              // (T-3493: a zone off screen's are kept here for a question, not sent: the page asks for them when it shows the zone)
              if (after) offScreen = sumsFor.filter(([id]) => !viewZones.has(id));
              for (const [id, a] of kept) keepSums(job.version, [round], id, a, undefined, undefined, viewZones.has(id) ? undefined : true);
            }
            // (T-3373 B: under the split each worker solving period q sends its part, the page adds them)
            const spSend = !sp || (sp.active.includes(sp.me) && (alone ? solversOf(alone, q).includes(sp.me) : activeQ(q).includes(sp.me)));
            if (!spSend) { if (q === units[units.length - 1]) answerWaiting(); continue; }
            const partQ = alone ? heldPart(alone, q) : spPart(q);
            const { msg, transfer } = figures(q, round, performance.now() - t0, alone ? [alone] : jobClusters, partQ ?? (sharing && shared(q) ? { at: mine.includes(q) ? [0, 2] : [1, 2], noMarket: mine.includes(q), side: mine.includes(q) ? "cities" : "market" } : undefined));
            // T-327: ahead of the result, so the client holds every worker's answer for a round by
            // the time it publishes that round
            if (q === units[units.length - 1]) answerWaiting();
            if (alone) sendMessage({ kind: "result", ...msg, cluster: { cities: alone.cities, market: alone.market, lines: alone.lines.slice() } }, transfer);
            else {
              sendMessage({ kind: "result", ...msg, ...onlyLines() }, transfer);
              ctx.setupMs = 0;
            }
            for (const [id, a] of offScreen) keepSums(job.version, [round], id, a, undefined, undefined, true);
          }
          // T-1533: a rough solve's estimate is out: the opens waiting go on between its populations
          if (only && round === 0) setRough(false);
        }
        // (a rough solve from estimates is never kept for a whole solve to reuse; T-2045: in the focus
        // pool, which has no whole solve, it is, so a zone's questions are answered after the next)
        if (!stale && (!estimated || job.keep)) for (const c of late) solved(c);
      }
      if (!stale) {
        solvedOnce = true;
        for (const c of jobClusters) if (c.part) windowShown.delete(c.part); // (T-4220: the final shows no window)
        // T-1733: a shared period's market loads from the other side, for a local solve after an edit
        if (sharing) jobClusters.forEach((c, i) => {
          if (!c.part || !dirty.includes(c)) return;
          for (const q of mine) {
            const t = shared(q) ? inbox.get(`${job.version}:${i}:${q}:${job.rounds}`) : undefined;
            if (!t) continue;
            const list = sharedMkt.get(c.part) ?? [];
            list[q] = t.slice();
            sharedMkt.set(c.part, list);
            const rounds: PartSum[] = [];
            for (let r = 0; r <= job.rounds; r++) { const v = inbox.get(`${job.version}:${i}:${q}:${r}`); if (v) rounds.push(v.slice()); }
            const trails = sharedTrail.get(c.part) ?? [];
            trails[q] = rounds.length === job.rounds + 1 ? rounds : undefined;
            sharedTrail.set(c.part, trails);
          }
        });
        if (work && import.meta.env.DEV) console.info(`T2729 v${job.version} units ${work.done.join("+")} of ${work.of.join("+")}, ${unitMsLast.map((v) => Math.round(v)).join(" and ")} ms each`); // i18n-ignore
        work = null;
        let unitMs: Record<string, number[]> | undefined;
        if (sp && !only) {
          unitMs = {};
          for (const [id, a] of jobLocal) {
            const e = everyday.get(id);
            const row = allP.map((q) => (solvesQ(a, q) ? (passMs.get(a)?.[q] ?? 0) + (e ? passMs.get(e)?.[q] ?? 0 : 0) : -1));
            if (row.some((v) => v >= 0)) unitMs[id] = row;
          }
          if (regional && mSolver) {
            const row = allP.map((q) => {
              if (mSolver[q] !== sp.me) return -1;
              let s = 0;
              for (const c of jobClusters) if (c.part) s += passMs.get(c.part)?.[q] ?? 0;
              return s;
            });
            if (row.some((v) => v >= 0)) unitMs[MARKET_POP] = row;
          }
        }
        sendMessage({ kind: "done", version: job.version, memBytes: wasm_memory_bytes(), heap: heap(), clusters: [jobClusters.length - dirty.length, dirty.length], periods: [periodsKept, ctx.periodsSolved], ...(dirty.some(refined) ? { local: dirty.filter(refined).flatMap(freshCities) } : {}), ...(jobClusters.some(localHeld) ? { localHeld: true } : {}), ...(unitMs ? { unitMs } : {}) });
      }
    }
  } catch (err) {
    failed(err);
  }
  busy = false;
  setRough(false);
  if (!dead) closeDeferred();
}
let freshCarry = false;
