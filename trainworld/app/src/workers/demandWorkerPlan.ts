// Job preparation, split agreement, dirty/local/edit planning and work-unit booking for the demand worker (T-2374).

import { DemandApi, IntercityApi } from "../wasm/demand/sim";
import { setWorldFrame, type CityId } from "../game/cities";
import { PERIODS } from "../game/periods";
import { EARLY_ROUND, type ClusterFacts, type DemandNetwork, type SplitPlan } from "./demandProtocol";
import { sameView } from "./demandView";
import { cellBox, cityReach, clusterView, reachView, splitClusters, type Cluster, type PopView } from "./demandClusters";
import { editedStations, fareOf, faresMoved, lastNet, nodeMap, remapKept, RUN_SHIFT_MIN, WINDOW_EDIT_MIN, withinNoise } from "./demandWorkerNet";
import { dropSpareParts, forget, recompose } from "./demandWorkerPacks";
import { assignParts } from "./demandWorkerMarket";
import { answerWaiting } from "./demandWorkerQuery";
import { jobTools, type JobCtx, type LocalBooks } from "./demandWorkerTools";
import { bordersHeld, boxes, capRatio, cities, CITY_ORDER, cityOn, everyday, factsIn, freshCarry, groupOf, held, heldOn, heldQ, inbox, intercity, jobClusters, keptIn, LOCAL, LOCAL_SHARE_MAX, marketFare, marketNet, marketOn, marketPacks, marketParts, marketZones, maskOf, mine, mkt, passByRound, passMs, passPrior, pending, putBordersHeld, putCurrent, putFreshCarry, putIntercity, putJobCities, putJobClusters, putJobNodes, putMarketZones, putPlanKinds, putStageGroup, putStageRound, putUnits, putWake, putWork, ready, ROUND_DECAY, roundsHeld, sendMessage, sharedMkt, sharedParts, shareMarkets, solvedOnce, sumsByRound, trail, units, versions, viewDay, viewOf, work, Work, zonesIn, KEEP_VERSIONS, type Agreed, type FareOf, type JobCluster, type Population, type Reader, type ShownIn, type Side, type SolveJob, type Sums } from "./demandWorkerState";

export type EditInfo = {
  fresh: Population[];
  market: Uint32Array | null;
  sig: string | undefined;
  ed: ReturnType<typeof editedStations> | null;
  window: { part: IntercityApi; market: Uint32Array; ed: ReturnType<typeof editedStations>; reach: number } | null;
  intercity: boolean;
  fares: boolean;
  whole: boolean;
  /** T-4640: solved old-composition market part frozen through the local stage while the window runs on `c.part` */
  prev?: IntercityApi;
};

export interface PreparedJob {
  job: SolveJob;
  sp: SplitPlan | null;
  n: DemandNetwork;
  ctx: JobCtx;
  only: Set<CityId> | null;
  allP: number[];
  mSolver: number[] | null;
  jobLocal: [CityId, DemandApi][];
  regional: IntercityApi | null;
  sharing: boolean;
  marketQs: number[];
  zones: Float64Array | null;
  solverByCity: Map<CityId, number[]> | null;
  solvesQ: (a: Reader, q: number) => boolean;
  maskOfPop: (p: Population) => number;
  solversOf: (c: JobCluster, q: number) => number[];
  othersOf: (c: JobCluster, q: number) => number[];
  allOthersOf: (c: JobCluster) => number[];
  activeQ: (q: number) => number[];
  spPart: (q: number) => { at: [number, number]; noMarket: boolean; side: Side } | undefined;
  localHeld: (c: JobCluster) => boolean;
  holdNet: (p: Population) => void;
  getFareNow: () => FareOf;
  tools: ReturnType<typeof jobTools>;
  prevOf: Map<JobCluster, IntercityApi>;
  aliasPopMask: (from: Population, to: Population) => void;
  unaliasPopMask: (p: Population) => void;
}

export interface PlannedJob extends PreparedJob {
  agreed: Map<JobCluster, Agreed> | null;
  keptOf: (c: JobCluster<Reader>) => number;
  citiesOf: (c: JobCluster, f: Population[]) => CityId[];
  dirty: JobCluster[];
  sideOf: (c: JobCluster, q: number) => Side | null;
  shared: (q: number) => boolean;
  localOf: Map<JobCluster, Population[]>;
  cq: number[];
  mq: number[];
  editOf: Map<JobCluster, EditInfo>;
  ends: boolean;
  editN: number;
  early: JobCluster[];
  localKeep: Map<JobCluster, number>;
  ahead: boolean;
  onlyLines: () => { onlyLines?: Uint32Array };
  groups: JobCluster[][];
  freshCities: (c: JobCluster) => CityId[];
  refined: (c: JobCluster) => boolean;
  edited: (c: JobCluster) => boolean;
}

export interface RunState extends PlannedJob {
  periodsKept: number;
  stale: boolean;
  estimated: boolean;
  endHere: boolean;
  snapping: boolean;
  shownOf: Map<JobCluster, ShownIn>;
  inOf: (c: JobCluster) => ShownIn;
  localExp: (c: JobCluster<Reader>, fresh: readonly Reader[], q: number) => number | null;
  previews: (c: JobCluster) => boolean;
  roundExp: (c: JobCluster, q: number, r: number) => number | null;
  splitExp: (c: JobCluster) => number | null;
  roundSize: (c: JobCluster, r: number) => number;
  splitSize: (c: JobCluster) => number;
  inView: (c: JobCluster<Reader>, stage: 0 | 1) => boolean;
  books: LocalBooks;
  groupView: (g: number) => boolean;
  planWhole: (c: JobCluster) => void;
  sizeB: (c: JobCluster, r: number) => number;
  keptSums: Map<CityId, Map<number, Sums>>;
  share: [number, number] | null;
}

export async function prepareJob(rawJob: SolveJob): Promise<PreparedJob | null> {
  let job = rawJob;
  // T-3373 B: under the split no T-1543 parts or free-flow previews; a rough solve is whole (stage 4). Stage 6:
  // what is kept, and an edit's local solve, the holders decide together (`agree`)
  if (job.split) job = { ...job, part: undefined, noPreview: true, ...(job.only ? { barrier: true, fresh: true } : {}) };
  const sp = job.split ?? null;
  putPlanKinds(new Map((sp?.cities ?? []).map((c) => [c.id, c.kinds])));
  // (a worker's fresh market parts are for the next whole solve, not a rough one)
  if (job.only && job.freshParts) { putFreshCarry(true); job = { ...job, freshParts: false }; }
  else if (!job.only && freshCarry) { putFreshCarry(false); job = { ...job, freshParts: true }; }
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
  const jc = new Set(jobLocal.map(([id]) => id));
  putJobCities(jc);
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
    putBordersHeld(borders);
    job = { ...job, freshParts: true };
  }
  if (job.freshParts && marketPacks && (solvedOnce || newBorders) && !only) {
    dropSpareParts();
    const old = [...new Set([...marketParts.values(), ...(intercity ? [intercity] : [])])];
    marketParts.clear();
    putIntercity(null);
    putMarketZones(null);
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
  putUnits([...new Set([...mine, ...marketQs])].sort((a, b) => a - b));
  for (const k of [...inbox.keys()]) if (Number(k.slice(0, k.indexOf(":"))) < job.version) inbox.delete(k);
  // T-326: each cluster on its own network; one this worker has solved on the same network
  // keeps its populations' results, untouched
  for (const [id, a] of jobLocal) if (!boxes.has(id)) boxes.set(id, cellBox(a.cell_xy()));
  if (regional && !marketZones) putMarketZones(regional.zone_boxes());
  // T-3373 B: under the split every worker joins clusters from every zone the solve covers and the market's zones
  // as its holder composed them, so all split alike; the holder sends them, the others wait for them
  let zones = regional ? marketZones : null;
  if (sp && sp.market !== null && sp.market === sp.me) {
    const z = (marketZones ?? new Float64Array(0)).slice();
    sendMessage({ kind: "zones", version: job.version, zones: z }, [z.buffer]);
  } else if (sp && sp.market !== null && !regional) {
    while (!zonesIn.has(job.version) && !pending) {
      await new Promise<void>((res) => putWake(res));
      putWake(null);
    }
    if (pending) return null;
    const z = zonesIn.get(job.version)!;
    zones = z.length ? z : null;
  }
  const clusterCities = sp ? sp.cities.map((c) => ({ id: c.id, box: (cities.has(c.id) ? boxes.get(c.id) : c.box) ?? null })) : jobLocal.map(([id]) => ({ id, box: boxes.get(id) ?? null }));
  const split = splitClusters(n, clusterCities, zones, job.rounds, job.whole, job.oneMarket);
  const keepSpare = !job.barrier && !job.fresh && !job.freshParts && !job.refresh && !only;
  const prevByKey = regional ? assignParts(regional, split, keepSpare) : new Map<string, IntercityApi>();
  const partOf = (c: Cluster) => (c.market && regional ? [marketParts.get(c.marketKey)!] : []);
  const jClusters: JobCluster[] = split.map((c) => ({ ...c, part: partOf(c)[0] ?? null, pops: [
    ...c.cities.filter((id) => jc.has(id)).map((id) => cities.get(id)!),
    ...jobEveryday.filter(([id]) => c.cities.includes(id)).map(([, e]) => e),
    ...partOf(c),
  ], solveOrder: [
    // the order the packs opened in (the viewed zone's first; in registry order the real save's
    // first solve on each worker is ~1 s slower in WASM, T-405), each zone's everyday layer right
    // after its commutes: they share a graph, so the everyday searches only what the commutes'
    // table lacks even when the skim cache keeps neither (`with_skims`' spare, T-4057)
    ...[...cities.keys()].filter((id) => c.cities.includes(id) && jc.has(id)).flatMap((id) => [cities.get(id)!, ...(everyday.has(id) ? [everyday.get(id)!] : [])]),
    ...partOf(c),
  ], reuse: 0, views: new Map<Population, PopView>() }));
  putJobClusters(jClusters);
  const prevOf = new Map<JobCluster, IntercityApi>();
  for (const c of jClusters) { const prev = c.part ? prevByKey.get(c.marketKey) : undefined; if (prev) prevOf.set(c, prev); }
  // T-756: a city's layers solve on the stations within its reach (`?perfOff=reach`: on its
  // whole cluster); the market's longer trips on the whole cluster
  for (const c of jClusters) {
    const whole = clusterView(c);
    for (const id of c.cities) {
      if (!jc.has(id)) continue;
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
      for (const c of jClusters) if (c.part) popMask.set(c.part, mM);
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
  const getFareNow = () => (fareNow ??= fareOf(n, lastNet!));
  const holdNet = (p: Population) => { const net = lastNet; if (net) { marketNet.set(p, net); marketFare.set(p, getFareNow()); } };
  const aliasPopMask = (from: Population, to: Population) => { if (sp && popMask.has(from)) popMask.set(to, popMask.get(from)!); };
  const unaliasPopMask = (p: Population) => { if (sp) popMask.delete(p); };
  const tools = jobTools(ctx);
  return { job, sp, n, ctx, only, allP, mSolver, jobLocal, regional, sharing, marketQs, zones, solverByCity, solvesQ, maskOfPop, solversOf, othersOf, allOthersOf, activeQ, spPart, localHeld, holdNet, getFareNow, tools, prevOf, aliasPopMask, unaliasPopMask };
}

/** T-3373 B stage 6: under the split no holder decides alone what a cluster keeps or solves locally, since one
 * holder solving a period the others keep would wait on loads never sent. Each says what it holds (`factsOf`),
 * every holder hears every other, and all decide alike from the same list (`decide`). */
async function agreeSplit(
  r: PreparedJob,
  noisy: boolean,
  noiseOk: (c: JobCluster) => boolean,
  keptOf: (c: JobCluster<Reader>) => number,
  citiesOf: (c: JobCluster, f: Population[]) => CityId[],
  intact: (c: JobCluster, p: Population) => boolean,
  localable: boolean,
): Promise<{ agreed: Map<JobCluster, Agreed>; agreedEnds: boolean } | null> {
  const { job, sp, allP, solvesQ, maskOfPop, localHeld, getFareNow, prevOf } = r;
  // (the periods whose populations each hold a full trail, the frozen loads a local solve crowds on; the
  // market part's on its old route nodes, as the local solve reads it)
  const trailMask = (c: JobCluster, pops: Population[]) => {
    const mPart = prevOf.get(c) ?? c.part;
    return mine.reduce((m, q) => (pops.every((p) => {
      if (!solvesQ(p, q)) return true;
      const tp = p === c.part ? mPart! : p;
      const t = trail.get(tp)?.[q], nr = (p === c.part ? marketOn.get(mPart!) : undefined)?.length ?? viewOf(c, p).nodeGlobal.length;
      for (let round = 0; round <= job.rounds; round++) if (t?.[round]?.length !== 3 * nr) return false;
      return true;
    }) ? m | (1 << q) : m), 0);
  };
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
      const prev = prevOf.get(c), mPart = prev ?? c.part;
      const g = mPart ? marketOn.get(mPart) : undefined, mNeed = c.part ? maskOfPop(c.part) : 0, ok = !mPart || (!!g && (mPart.solved_mask() & mNeed) === mNeed);
      const kept = mPart ?? c.pops.find((p) => !fresh.includes(p));
      const base = kept && lastNet ? marketNet.get(kept) : undefined;
      const ed = base ? editedStations(base, lastNet!, nodeMap(base, lastNet!)) : null;
      const fares = kept ? (!marketFare.has(kept) || faresMoved(marketFare.get(kept)!, getFareNow())) : undefined;
      const intercity = kept ? (!!prev || fares || (!!ed && (ed.switched || ed.stopMinutes >= WINDOW_EDIT_MIN || ed.shift >= RUN_SHIFT_MIN))) : undefined;
      f.edit = { zones: citiesOf(c, fresh), n: fresh.length, ok, ms: msOf(fresh), all: msOf(c.pops), trail: trailMask(c, c.pops.filter((p) => !fresh.includes(p))), window: !!mPart && ok && !!ed && (!!prev || ed.minutes >= WINDOW_EDIT_MIN || ed.switched), ...(intercity !== undefined ? { intercity } : {}) };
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
    // T-1609: only zones opened again at another level (at most half the cluster's populations, leaving at least one city frozen), the rest frozen: those refined alone
    const rn = list.reduce((s, [, f]) => s + f.refine!.n, 0), rz = zones((f) => f.refine!.zones);
    if (rn > 0 && 2 * rn <= pops && rz.length < c.cities.length && list.every(([, f]) => !f.refine!.market && f.refine!.frozen && (f.refine!.trail & need) === need)) {
      out.refine = { zones: rz, locals: list.filter(([, f]) => f.refine!.n > 0).map(([w]) => w) };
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
  if (sp!.active.includes(sp!.me)) sendMessage({ kind: "facts", version: job.version, key: "pre", from: sp!.me, data: own });
  const got = new Map<number, (ClusterFacts | null)[]>(sp!.active.includes(sp!.me) ? [[sp!.me, own]] : []);
  for (const j of sp!.active) {
    if (j === sp!.me) continue;
    const k = `${job.version}:pre:${j}`;
    while (!factsIn.has(k) && !pending) {
      await new Promise<void>((res) => putWake(res));
      putWake(null);
    }
    if (pending) return null;
    got.set(j, factsIn.get(k) as (ClusterFacts | null)[]);
  }
  const ws = [...got.keys()].sort((a, b) => a - b);
  const agreed = new Map(jobClusters.map((c, i) => [c, decide(c, ws.flatMap((w) => { const f = got.get(w)![i]; return f ? [[w, f] as [number, ClusterFacts]] : []; }))]));
  const editAgreed = [...agreed.values()].filter((a) => a.edit);
  const agreedEnds = editAgreed.length > 0 && editAgreed.every((a) => !a.edit!.intercity);
  if (agreedEnds) {
    for (const a of editAgreed) { a.edit!.window = false; a.edit!.locals = a.edit!.touchedLocals; }
  } else {
    for (const a of editAgreed) if (!a.edit!.en || a.edit!.whole) delete a.edit;
  }
  return { agreed, agreedEnds };
}

export async function planJob(r: PreparedJob): Promise<PlannedJob | null> {
  const { job, sp, only, allP, sharing, marketQs, solvesQ, maskOfPop, othersOf, localHeld, getFareNow, prevOf } = r;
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
  let agreedEnds = false;
  if (sp && !only) {
    const res = await agreeSplit(r, noisy, noiseOk, keptOf, citiesOf, intact, localable);
    if (!res) return null;
    agreed = res.agreed;
    agreedEnds = res.agreedEnds;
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
      const ratio = capRatio.get(was);
      if (ratio) { capRatio.delete(was); capRatio.set(c.sig, ratio); }
      noiseKept++;
    }
    if (import.meta.env.DEV && noiseKept) console.info(`T1862 v${job.version}: ${noiseKept} clusters kept within noise of the network they solved on`);
  }
  // (sharing, every market cluster is solved, since both sides of a period must step it; and
  // not sharing, every one last solved sharing, whose shared periods are held apart)
  // (T-2188: the idle refresh's, every cluster holding a period from a local solve)
  const dirty = agreed ? jobClusters.filter((c) => agreed!.get(c)!.dirty) : sp ? jobClusters.slice() : jobClusters.filter((c) => (!!c.part && (sharing || sharedParts.has(c.part))) || c.pops.some((p) => held.get(p) !== c.sig) || (!!job.refresh && localHeld(c)));
  const sideOf = (c: JobCluster, q: number): Side | null => {
    if (sp) return !c.pops.some((p) => solvesQ(p, q)) ? null : othersOf(c, q).length ? "held" : "all";
    const ci = mine.includes(q), mk = marketQs.includes(q);
    if (!c.part) return ci ? "all" : null;
    return ci && mk ? "all" : ci ? "cities" : mk ? "market" : null;
  };
  const shared = (q: number) => mine.includes(q) !== marketQs.includes(q);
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
      if ((!fresh.length && !apart) || (fresh.length > 0 && (2 * fresh.length > c.pops.length || citiesOf(c, fresh).length >= c.cities.length)) || fresh.some((p) => p instanceof IntercityApi)) continue;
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
  const editOf = new Map<JobCluster, EditInfo>();
  if (agreed) {
    for (const c of dirty) {
      const ae = agreed.get(c)!.edit;
      if (!c.pops.length || !ae) continue;
      const fresh = c.pops.filter((p) => !(p instanceof IntercityApi) && !intact(c, p));
      const prev = prevOf.get(c), mPart = prev ?? c.part;
      const market = mPart ? marketOn.get(mPart)! : null;
      const kept = mPart ?? c.pops.find((p) => !fresh.includes(p)) ?? c.pops[0];
      const base = lastNet ? marketNet.get(kept) : undefined;
      const ed = base ? editedStations(base, lastNet!, nodeMap(base, lastNet!)) : null;
      const reach = ed && ed.minutes >= WINDOW_EDIT_MIN ? ed.minutes : 0;
      const win = ae.window && mPart && market && ed && (!!prev || reach > 0 || ed.switched) ? { part: mPart, market, ed, reach } : null;
      editOf.set(c, { fresh, market, sig: held.get(kept), ed, window: win, intercity: ae.intercity, fares: false, whole: ae.whole, ...(prev ? { prev } : {}) });
    }
  } else if (localable && !job.refresh) {
    for (const c of dirty) {
      if (localOf.has(c)) continue;
      const prev = prevOf.get(c), mPart = prev ?? c.part;
      let market: Uint32Array | null = null;
      if (mPart) {
        const g = marketOn.get(mPart), m = mPart.solved_mask(), sh = sharedMkt.get(mPart);
        if (!g || !mine.every((q) => m & (1 << q) || sh?.[q])) continue;
        market = g;
      }
      const fresh = c.pops.filter((p) => !(p instanceof IntercityApi) && !intact(c, p));
      // (something must stay frozen: the market part, or a city; on all of Japan the cities are a fifth of a solve)
      // (T-2188: none touched past `sameView`'s tolerance, as more trains on a line at its most trains an hour: kept
      // here only for a city edit, below, which then ends with nothing solved)
      if ((!fresh.length && c.pops.every((p) => held.get(p) === c.sig)) || (!mPart && fresh.length === c.pops.length)) continue;
      const share = freshShare(c, fresh), shareMax = job.localShare?.[job.part?.[0] ?? 0] ?? LOCAL_SHARE_MAX;
      const kept = mPart ?? c.pops.find((p) => !fresh.includes(p))!;
      // T-4237: against the network what stays frozen last solved on: the market part's, else a kept city's
      const base = lastNet ? marketNet.get(kept) : undefined;
      const ed = base ? editedStations(base, lastNet!, nodeMap(base, lastNet!)) : null;
      const reach = ed && ed.minutes >= WINDOW_EDIT_MIN ? ed.minutes : 0;
      const fares = !marketFare.has(kept) || faresMoved(marketFare.get(kept)!, getFareNow());
      const intercity = !!prev || fares || (!!ed && (ed.switched || ed.stopMinutes >= WINDOW_EDIT_MIN || ed.shift >= RUN_SHIFT_MIN));
      // (T-2188: a city edit's local result is its final, so it keeps its local solve however much of the cluster
      // it touches; an intercity edit's whole solve follows, so it goes there at once as T-3512 has it, below)
      if (import.meta.env.DEV) console.info(`T3512 v${job.version} periods ${mine.join(",")} kept ${keptOf(c).toString(2)}: ${fresh.length} of ${c.pops.length} populations touched, ${Math.round(100 * share)}% of the cluster's passes${share >= shareMax ? ", solved whole at once unless a city edit" : ""}`); // i18n-ignore
      // (a window holds the market's pairs, so a cluster with no market part opens none, though its edit is read
      // against a kept city: as with intercity trips off, T-4367)
      const win = mPart && market && ed && (!!prev || reach > 0 || ed.switched) ? { part: mPart, market, ed, reach } : null;
      editOf.set(c, { fresh, market, sig: held.get(kept), ed, window: win, intercity, fares, whole: share >= shareMax, ...(prev ? { prev } : {}) });
    }
  }
  // T-2188: a city edit (no edited cluster here an intercity one) may end at its local result, the market left
  // frozen (no window: the result ends as the populations hold it): the page's `endLocal` once every solving
  // worker says so (`plan.final`), its clusters then holding it, with no whole solve; an intercity edit, or one
  // whose cluster was last solved with its market set apart (T-1607, which its whole solve joins back), goes on to
  // the whole solve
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
  const ahead = !!(job.barrier && !job.whole && !only && dirty.length > 1 && rank(dirty[0]) < firsts.length);
  // T-2045: the lines a solve of `only` zones gives figures, so the page puts in only those
  const onlyLines = only ? () => ({ onlyLines: Uint32Array.from(new Set(jobClusters.flatMap((c) => [...c.lines]))) }) : () => ({});
  const groups = !job.barrier ? [] : ahead ? [[dirty[0]], dirty.slice(1)] : [dirty];
  groupOf.clear();
  ready.clear();
  for (const c of early) groupOf.set(c, 0);
  groups.forEach((cs, g) => { for (const c of cs) groupOf.set(c, g); });
  putStageGroup(0);
  // (T-3373 B: under the split, every holder's, as agreed)
  const freshCities = (c: JobCluster) => agreed?.get(c)?.refine?.zones ?? citiesOf(c, localOf.get(c)!);
  const refined = (c: JobCluster) => (agreed ? !!agreed.get(c)!.refine : localOf.has(c));
  const edited = (c: JobCluster) => (agreed ? !!agreed.get(c)!.edit : editOf.has(c));
  return { ...r, agreed, keptOf, citiesOf, dirty, sideOf, shared, localOf, cq, mq, editOf, ends, editN, early, localKeep, ahead, onlyLines, groups, freshCities, refined, edited };
}

export function setupWork(r: PlannedJob): RunState {
  const { job, sp, n, allP, mSolver, jobLocal, regional, marketQs, agreed, keptOf, citiesOf, dirty, localOf, editOf, ends, editN, early, ahead, groups, freshCities, refined, edited } = r;
  // T-4220: the cluster a population's figures on screen were solved in, one object per cluster
  const shownOf = new Map<JobCluster, ShownIn>();
  const inOf = (c: JobCluster) => { let s = shownOf.get(c); if (!s) shownOf.set(c, (s = { zones: c.cities, marketKey: c.marketKey })); return s; };
  const nodes = 2 * n.stops.length;
  putJobNodes(nodes);
  versions.set(job.version, { clusters: jobClusters, stations: n.stXY.length / 2, railed: n.stXY.length > 0 && n.lineN.length > 0, nodes, rounds: job.rounds, markets: sp && mSolver ? allP.filter((q) => mSolver[q] === sp.me) : marketQs, ...(sp ? { split: { market: !!regional } } : {}) });
  for (const v of versions.keys()) if (versions.size > KEEP_VERSIONS && v !== job.version) versions.delete(v);
  sendMessage({ kind: "plan", version: job.version, solving: dirty.map((c) => (refined(c) ? freshCities(c) : c.cities)), kept: jobClusters.filter((c) => !dirty.includes(c)).flatMap((c) => c.cities), ...(ahead ? { ahead: dirty[0].cities } : {}), local: editN, ...(ends ? { final: true } : {}) });
  // T-2729: an edit's solve's units, as the loops below make them; a cluster's kept periods come
  // off as it is set up
  // T-3876: a barrier solve (a load's) is timed too: its units are a cluster's round of a period, and
  // the zone in view's figures come with the ahead group, else with the last round of the whole solve
  putWork(new Work(job.version));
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
  const roundExp = (c: JobCluster, q: number, round: number) => expOf(c, `${q}:${round}`, () => passPrior(round === 0 && previews(c) ? c.pops.filter((p) => p !== c.part) : c.pops, q, round, job.rounds));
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
  const roundSize = (c: JobCluster, round: number) => c.pops.length * ROUND_DECAY ** round;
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
  const planWhole = (c: JobCluster) => { for (const q of mine) for (let round = 0; round <= job.rounds; round++) work!.plan(1, 1, roundExp(c, q, round), inView(c, 1), q, roundSize(c, round)); };
  // (T-4343, T-4211: the later crowding rounds average `later` of the first round's time, decaying by ROUND_DECAY each round
  // as crowding settles — NYC 1 worker: 37, 27.5, 18 s against 55 s for round 0; normalized so the total late size keeps `later`'s scale)
  const later = job.later ?? 0.5;
  let decayMean = 1;
  if (job.rounds > 0) { let s = 0; for (let i = 0; i < job.rounds; i++) s += ROUND_DECAY ** i; decayMean = s / job.rounds; }
  const sizeB = (c: JobCluster, round: number) => c.pops.length * (round === 0 ? 1 : (later * ROUND_DECAY ** (round - 1)) / decayMean);
  if (work && job.barrier) {
    groups.forEach((late, g) => { for (const c of late) for (const q of units) for (let round = 0; round <= job.rounds; round++) work!.plan(1, 1, roundExp(c, q, round), groupView(g), q, sizeB(c, round), round > 0); });
    work.send(false);
  }
  if (work && !job.barrier) {
    for (const c of early) {
      // (T-3373 B: under the split, the clusters this worker holds some of; a local solve only where it solves locally)
      if (sp && !c.pops.length) continue;
      const e = editOf.get(c), fresh = localOf.get(c), v0 = inView(c, 0), v1 = inView(c, 1);
      const solves = (l?: { locals: number[] }) => !sp || !!l?.locals.includes(sp.me);
      if (e && (sp ? solves(agreed?.get(c)?.edit) : e.fresh.length > 0)) {
        const k = keptOf(c), sz = e.fresh.length || 1;
        for (const q of mine) if (!(k & (1 << q))) {
          const exp = localExp(c, e.fresh, q);
          if (job.rounds > EARLY_ROUND) {
            const f = (EARLY_ROUND + 1) / (job.rounds + 1);
            work.plan(0, 1, exp === null ? null : exp * f, v0, -1, sz * f);
            work.plan(0, 1, exp === null ? null : exp * (1 - f), v0, -1, sz * (1 - f));
          } else work.plan(0, 1, exp, v0, -1, sz);
        }
      }
      if (fresh) { const k = keptOf(c); if (fresh.length) for (const q of mine) if (!(k & (1 << q))) work.plan(1, 1, localExp(c, fresh, q), v1, q, fresh.length); }
      else if (!(e && ends)) {
        if (previews(c)) work.plan(1, 1, splitExp(c), v1, -1, splitSize(c));
        planWhole(c);
      }
    }
    work.send(false);
    if (import.meta.env.DEV) console.info(`T3599 v${job.version} periods ${mine.join(",")}: ${early.map((c) => `${c.cities.length} zones, ${c.pops.filter((p) => mine.some((q) => passByRound.get(p)?.[q])).length} of ${c.pops.length} populations with a pass${c.part ? `, market ${mine.some((q) => passByRound.get(c.part!)?.[q]) ? "with" : "without"}` : ""}`).join("; ")}`); // i18n-ignore
  }
  putCurrent(job.version);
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
  putStageRound(-1);
  answerWaiting(); // an older version's get nulls; this one's wait on
  const share = !job.exact0 && job.part && job.part[1] > 1 && mine.length ? job.part : null;
  return { ...r, periodsKept: 0, stale: false, estimated: false, endHere: false, snapping: false, shownOf, inOf, localExp, previews, roundExp, splitExp, roundSize, splitSize, inView, books, groupView, planWhole, sizeB, keptSums, share };
}
