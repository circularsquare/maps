// Main solve loop and execution phases (local edit, non-barrier whole, barrier groups) for the demand worker (T-2374).

import { DemandApi, EverydayApi, IntercityApi, release_skims, wasm_heap_peak, wasm_memory_bytes } from "../wasm/demand/sim";
import type { CityId } from "../game/cities";
import { PERIODS } from "../game/periods";
import { comeMax, EARLY_ROUND, MARKET_POP } from "./demandProtocol";
import { addInto, toF32 } from "./exactSum";
import type { Snapshot } from "./demandShown";
import { disturbed, lastNet, localOrder, netBefore, NONE, WINDOW_FLOOR, WINDOW_SHARE } from "./demandWorkerNet";
import { closeDeferred, dropSpareParts, roughReady, setRough } from "./demandWorkerPacks";
import { answerWaiting } from "./demandWorkerQuery";
import { sideJob, snapPops } from "./demandWorkerAside";
import { planJob, prepareJob, setupWork, type RunState } from "./demandWorkerPlan";
import { layoutKeep } from "./demandLayoutSpan";
import { capOr, crowdOr, isBadLoad, type RefusalInfo } from "./crowdRefusal";
import { addPass, asF32, boardsOf, boxes, capRatio, cities, cityOn, dead, deal, everyday, factsIn, failed, goAllows, heap, held, heldOn, heldQ, holdFinal, heldSum, inbox, keepCapRatio, keepSums, keepTrail, keepTrails, LOCAL, marketOn, marketSt, maskOf, newSum, noteRecovered, onSide, oomNow, passMs, ready, roundsHeld, sendMessage, sharedMkt, sharedParts, sharedTrail, shownIntact, state, trail, unitMsLast, viewOf, waitWake, WHOLE_WAIT_MS, windowShown, yieldNow, type HeldLocal, type JobCluster, type PartSum, type Population, type Reader, type Side } from "./demandWorkerState";

function setUp(r: RunState, c: JobCluster) {
  const { job, sp, ctx, allP, marketQs, solvesQ, sideOf, tools: { setUpOrder, setUpPops } } = r;
  const trails = new Map(c.solveOrder.map((p) => [p, trail.get(p)]));
  setUpPops(c, setUpOrder(c.solveOrder));
  // T-124: a period is kept only if every population kept it (its inputs are unchanged: the
  // Rust side) and each holds it from a whole solve of this cluster's period (`psig`): the
  // crowding is the whole cluster's
  // T-1607: a period this worker does not solve a population's side of is held by another
  // worker (or by none): dropped, so no answer counts it twice. A shared period is never
  // kept, since one side always lacks it here
  for (const p of c.pops) {
    const own = sp ? allP.filter((q) => solvesQ(p, q)) : (p instanceof IntercityApi ? marketQs : state.mine), m = p.solved_mask();
    for (let q = 0; q < PERIODS.length; q++) if (m & (1 << q) && !own.includes(q)) p.forget_period(q);
  }
  if (c.part) sharedParts.delete(c.part);
  let reuse = job.fresh ? 0 : maskOf(state.units);
  for (const p of c.pops) {
    const m = p.solved_mask(), h = heldQ.get(p);
    for (const q of state.units) {
      if (!solvesQ(p, q)) continue;
      if (!(m & (1 << q)) || h?.[q] !== c.psig[q]) reuse &= ~(1 << q);
    }
  }
  for (const p of c.pops) {
    const h = heldQ.get(p) ?? [];
    for (const q of state.units) if (!solvesQ(p, q) || !(reuse & (1 << q))) h[q] = "";
    heldQ.set(p, h);
  }
  c.reuse = reuse;
  // T-3512: a kept period's trail holds as it did, for the next edit's local solve
  keepTrails(trails, reuse);
  ready.add(c);
  for (const q of state.units) if (sideOf(c, q)) { if (reuse & (1 << q)) r.periodsKept++; else ctx.periodsSolved++; }
}

// T-3373 B stage 6: a period set-up kept (`reuse`, T-124) stays kept only where every holder of the cluster kept
// it, since its crowding is all of theirs: one holder kept and another not, both solve it again
async function agreeKeep(r: RunState, cs: JobCluster[]): Promise<boolean> {
  const { job, sp, ctx, solvesQ, allOthersOf, sideOf } = r;
  if (!sp) return true;
  const ours = cs.filter((c) => c.pops.length && allOthersOf(c).length);
  for (const c of ours) sendMessage({ kind: "facts", version: job.version, key: `keep:${state.jobClusters.indexOf(c)}`, from: sp.me, to: allOthersOf(c), data: c.reuse });
  for (const c of ours) {
    let m = c.reuse;
    for (const j of allOthersOf(c)) {
      const k = `${job.version}:keep:${state.jobClusters.indexOf(c)}:${j}`;
      while (!factsIn.has(k) && !state.pending) await waitWake();
      if (state.pending) return false;
      m &= factsIn.get(k) as number;
    }
    const lost = c.reuse & ~m;
    if (!lost) continue;
    for (const p of c.pops) { const h = heldQ.get(p)!; for (const q of state.units) if (solvesQ(p, q) && (lost & (1 << q))) h[q] = ""; }
    c.reuse = m;
    for (const q of state.units) if (sideOf(c, q) && (lost & (1 << q))) { r.periodsKept--; ctx.periodsSolved++; }
  }
  return true;
}

function solved(r: RunState, c: JobCluster) {
  const { sharing, solvesQ, holdNet, inOf } = r;
  const shown = inOf(c);
  for (const p of c.pops) {
    shownIntact.set(p, shown);
    holdFinal(p, c.sig);
    const h = heldQ.get(p)!;
    for (const q of state.units) if (solvesQ(p, q)) h[q] = c.psig[q];
    heldOn.set(p, { sig: c.sig, psig: c.psig, shape: c.shape, net: c.net });
    if (p instanceof IntercityApi) { const v = viewOf(c, p); marketOn.set(p, v.nodeGlobal); marketSt.set(p, { stLocal: v.stLocal, n: v.net.stXY.length / 2 }); }
    else cityOn.set(p, viewOf(c, p));
    holdNet(p);
  }
  if (sharing && c.part) sharedParts.add(c.part);
}

// the other side's loads of a shared period after round r (null: a newer network came)
async function partner(r: RunState, c: JobCluster, q: number, round: number): Promise<PartSum | null> {
  const key = `${r.job.version}:${state.jobClusters.indexOf(c)}:${q}:${round}`;
  while (!inbox.has(key) && !state.pending) await waitWake();
  return state.pending ? null : inbox.get(key)!;
}

// T-3373 B: every other holder's loads of cluster c's period q after round r (null: a newer network came)
async function partners(r: RunState, c: JobCluster, q: number, round: number): Promise<PartSum[] | null> {
  const out: PartSum[] = [];
  for (const j of r.othersOf(c, q)) {
    const key = `${r.job.version}:${state.jobClusters.indexOf(c)}:${q}:${round}:${j}`;
    while (!inbox.has(key) && !state.pending) await waitWake();
    if (state.pending) return null;
    out.push(inbox.get(key)!);
  }
  return out;
}

// T-1607: a shared period's sums as one worker adds them: the cities' (every population
// before the market), then the market's, which is one population, so the bits are the same
// (under `exactSums` both are whole steps, added in either order)
function bothSides(side: Side, own: PartSum, other: PartSum): Float32Array {
  if (own instanceof Float64Array) return toF32(addInto(own.slice(), other));
  const [t, m] = side === "cities" ? [own, other] : [other.slice(), own];
  for (let k = 0; k < t.length; k++) t[k] += m[k];
  return asF32(t);
}

// One round of period q for the cluster. Periods are independent. Every population of a
// cluster advances from one frozen load vector of the whole cluster, never from whichever
// population happened to run first. False if a newer network came meanwhile.
async function step(r: RunState, c: JobCluster, round: number, q: number, skip?: Set<Population>): Promise<boolean> {
  const { job, sp, solvesQ, othersOf, sideOf, tools: { sumAll, ownOfIn, comeRaw, comeOf } } = r;
  // the cluster's segment loads, boardings and alightings per route node: the crowding and
  // the waits for full trains (T-188) the round is solved with
  const N = state.jobNodes;
  // T-1607: the populations this worker solves of a shared period, and the other side's loads
  const side = sideOf(c, q) ?? "all", here = (a: Reader) => onSide(side, a) && solvesQ(a, q);
  const ownLoads = (): PartSum => {
    const t = newSum(3 * N);
    sumAll([c], a => a.seg(q), t, 0, here); sumAll([c], a => a.board(q), t, N, here); sumAll([c], a => a.alight(q), t, 2 * N, here);
    return t;
  };
  const loads = async (rd: number): Promise<Float32Array | null> => {
    if (side === "all") return asF32(ownLoads());
    if (side === "held") {
      const others = await partners(r, c, q, rd);
      return others && heldSum(ownLoads(), others);
    }
    const other = await partner(r, c, q, rd);
    return other && bothSides(side, ownLoads(), other);
  };
  const ownOf = (a: Population, total: Float32Array) => ownOfIn(c, a, total);
  const sourceOf = (rd: number, a: Population, k: number): string => {
    const suffix = side === "held" ? ", split" : side !== "all" ? ", shared" : "";
    const { nodeGlobal: map, pads } = viewOf(c, a), nr = map.length;
    if (nr === 0) return `unknown source${suffix}`;
    const b = Math.floor(k / nr), loc = k % nr, g = map[loc];
    const effB = b === 1 && pads.includes(loc) ? 0 : b;
    const gIdx = effB * N + g;
    if (isBadLoad(ownLoads()[gIdx])) return `own loads${suffix}`;
    const cIdx = state.jobClusters.indexOf(c);
    if (side === "held") {
      for (const j of othersOf(c, q)) {
        const peer = inbox.get(`${job.version}:${cIdx}:${q}:${rd}:${j}`);
        if (peer && isBadLoad(peer[gIdx])) return "peer worker, split";
      }
    } else if (side !== "all") {
      const peer = inbox.get(`${job.version}:${cIdx}:${q}:${rd}`);
      if (peer && isBadLoad(peer[gIdx])) return "peer worker, shared";
    }
    return `unknown source${suffix}`;
  };
  const total = round > 0 ? await loads(round - 1) : null;
  if (round > 0 && !total) return false;
  if (total) for (const a of c.pops) if (here(a)) keepTrail(a, q, round - 1);
  for (const a of c.solveOrder) {
    if (import.meta.env.DEV && state.panicInSolve && a instanceof DemandApi) { state.panicInSolve = false; if (state.oomPanic) { oomNow(); return false; } a.debug_panic(); }
    if (import.meta.env.DEV && state.stallInSolve) { state.stallInSolve = false; await new Promise<never>(() => {}); }
    if (!here(a) || (total === null && skip?.has(a))) continue;
    const t1 = performance.now();
    if (total === null) a.solve(q);
    else {
      let info: RefusalInfo | undefined;
      const rec = crowdOr(a, q, ownOf(a, total), "whole", (k) => sourceOf(round - 1, a, k), (d) => { info = d; });
      if (rec) noteRecovered(rec, { ...info, version: job.version, period: q, round });
    }
    addPass(a, q, round, performance.now() - t1);
    // a population's pass is up to a second of one call: let a waiting query or a newer
    // network in between
    await yieldNow();
    if (state.pending) return false;
  }
  // T-1255: the free-flow pass's boardings, the riders who would come if the trains had room
  if (total === null) for (const a of c.pops) { if (!here(a)) continue; const b = boardsOf(a); b.free[q] = a.board(q); b.rounds[q] = undefined; }
  if (side === "held") {
    const t = ownLoads();
    sendMessage({ kind: "loads", version: job.version, cluster: state.jobClusters.indexOf(c), period: q, round, side, loads: t, from: sp!.me, to: othersOf(c, q) }, [t.buffer]);
  } else if (side !== "all") {
    const t = ownLoads();
    sendMessage({ kind: "loads", version: job.version, cluster: state.jobClusters.indexOf(c), period: q, round, side, loads: t }, [t.buffer]);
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
      const [free, rounds] = comeRaw([c], q, here), f0 = await partners(r, c, q, 0), fr = await partners(r, c, q, round);
      if (!f0 || !fr) return false;
      come = comeMax(heldSum(free, f0.map((v) => v.subarray(N, 2 * N))), heldSum(rounds, fr.map((v) => v.subarray(N, 2 * N))));
    } else {
      // (the other side's boardings of the free flow and of this round, as its loads sent them)
      const [free, rounds] = comeRaw([c], q, here), f0 = (await partner(r, c, q, 0))!, fr = (await partner(r, c, q, round))!;
      come = comeMax(bothSides(side, free, f0.subarray(N, 2 * N)), bothSides(side, rounds, fr.subarray(N, 2 * N)));
    }
    for (const a of c.solveOrder) {
      if (!here(a)) continue;
      const own = ownOf(a, final), { nodeGlobal: map, pads } = viewOf(c, a), nr = map.length, four = new Float32Array(4 * nr);
      four.set(own);
      for (let k = 0; k < nr; k++) four[3 * nr + k] = Math.max(come[map[k]], own[nr + k]);
      for (const k of pads) four[3 * nr + k] = own[nr + k];
      let info: RefusalInfo | undefined;
      const rec = capOr(a, q, four, "whole", (k) => {
        if (nr > 0 && k >= 3 * nr) {
          const loc = k - 3 * nr, g = map[loc];
          const suffix = side === "held" ? ", split" : side !== "all" ? ", shared" : "";
          if (!pads.includes(loc) && isBadLoad(come[g])) return `coming riders${suffix}`;
          return sourceOf(round, a, nr + loc);
        }
        return sourceOf(round, a, k);
      }, (d) => { info = d; });
      if (rec) noteRecovered(rec, { ...info, version: job.version, period: q, round });
    }
    if (side === "all") keepCapRatio(c.sig, q, final, asF32(ownLoads()));
  }
  return true;
}

// T-1538: period `to`'s first figures estimated from `from`'s free flow, a few ms a population
// (`DemandApi::estimate`); the market, which has none, is solved, and goes in `done` so the
// step that solves `to` later skips it. False if a population could not estimate.
function estimate(c: JobCluster, from: number, to: number, done: Set<Population>): boolean {
  for (const a of c.solveOrder) {
    if (a instanceof IntercityApi) { a.solve(to); done.add(a); }
    else if (!a.estimate(from, to)) return false;
  }
  for (const a of c.pops) { const b = boardsOf(a); b.free[to] = a.board(to); b.rounds[to] = undefined; }
  return true;
}

const SPLIT_FROM = 0;
// The parts' round for clusters `cs`, sent as results (with `cluster` when given). Null when
// not possible here (a period kept, a population that cannot estimate), false if a newer
// network came. The market is solved whole in this worker's own periods only (`done`: the
// periods whose market is solved, for the round's own step to skip). `sums`: the cities whose
// bubbles' sums go with it.
async function splitRound(r: RunState, cs: JobCluster[], cluster: JobCluster | null, sums: [CityId, DemandApi][], done?: Map<number, Set<Population>>, figCs = cs): Promise<boolean | null> {
  const { job, share, onlyLines, tools: { figures } } = r;
  if (!share || cs.some((c) => c.reuse)) return null;
  const t0 = performance.now();
  const own = (a: Population): a is DemandApi | EverydayApi => !(a instanceof IntercityApi);
  const all = PERIODS.map((_, q) => q);
  // the populations' own periods are solved whole next; the others go
  const drop = () => {
    for (const c of cs) for (const a of c.pops) {
      if (!own(a)) continue;
      a.set_part(0, 1);
      for (const q of all) if (!state.mine.includes(q)) { a.forget_period(q); boardsOf(a).free[q] = undefined; }
    }
  };
  let ok = true;
  try {
    for (const c of cs) for (const a of c.solveOrder) {
      if (!own(a)) continue;
      a.set_part(share[0], share[1]);
      a.solve(SPLIT_FROM);
      await yieldNow();
      if (state.pending) return false;
    }
    for (const c of cs) for (const a of c.solveOrder) for (let q = 0; q < PERIODS.length && ok; q++) if (own(a) && q !== SPLIT_FROM) ok = a.estimate(SPLIT_FROM, q);
    if (!ok) return null;
    for (const c of cs) {
      if (!c.part) continue;
      for (const q of state.mine) {
        c.part.solve(q);
        if (done) { const d = done.get(q) ?? new Set<Population>(); d.add(c.part); done.set(q, d); }
        await yieldNow();
        if (state.pending) return false;
      }
    }
  } finally {
    // (a part of the origins is never left in a population; on success the figures are read first)
    if (!ok || state.pending) drop();
  }
  for (const c of cs) for (const a of c.pops) { const b = boardsOf(a); for (const q of all) { b.free[q] = a.board(q); b.rounds[q] = undefined; } }
  for (const [id, a] of sums) keepSums(job.version, [0], id, a);
  const ms = performance.now() - t0;
  for (const q of all) {
    const { msg, transfer } = figures(q, 0, ms, figCs, { at: share, noMarket: !state.mine.includes(q) });
    sendMessage({ kind: "result", ...msg, ...(cluster ? { cluster: { cities: cluster.cities, market: cluster.market, lines: cluster.lines.slice() } } : onlyLines()) }, transfer);
  }
  drop();
  return true;
}

// T-1735: blocks of three per route node `map` gives (NONE: dropped) onto the whole network's
function toWhole(v: ArrayLike<number>, map: Uint32Array): Float32Array[] {
  const N = state.jobNodes, m = map.length, out: Float32Array[] = [];
  // (a view with no route nodes, as after its cluster's last line goes, carries nothing; its
  // zero stride would loop until the worker's heap ran out, T-2071)
  if (m === 0) return out;
  for (let at = 0; at + 3 * m <= v.length; at += 3 * m) {
    const t = new Float32Array(3 * N);
    for (let b = 0; b < 3; b++) for (let k = 0; k < m; k++) if (map[k] !== NONE) t[b * N + map[k]] += v[at + b * m + k];
    out.push(t);
  }
  return out;
}

// T-1735: a market population's loads in `window_loads`' blocks: every pair's, the commutes', each everyday purpose's
function marketBlocks(r: RunState, c: JobCluster, a: IntercityApi, q: number): Float32Array[] {
  const map = viewOf(c, a).nodeGlobal, all = new Float32Array(3 * state.jobNodes);
  r.tools.addOwn(c, a, q, all);
  return [all, toWhole(a.commute_loads(q), map)[0] ?? new Float32Array(3 * state.jobNodes), ...toWhole(a.everyday_loads(q), map)];
}

// T-3373 B stage 6/8: a holder whose populations in period q are all frozen sends its frozen loads and riders
// coming for those periods to the holders solving period q locally
function sendFrozen(r: RunState, c: JobCluster, hl: HeldLocal, ratioSig: string | undefined) {
  const { job, sp, solvesQ, keptOf, tools: { comeRaw, frozenLoads } } = r;
  const N = state.jobNodes, keep = keptOf(c);
  for (const q of state.mine) {
    if (keep & (1 << q)) continue;
    if (!hl.holdersQ(q).includes(sp!.me) || hl.localsQ(q).includes(sp!.me)) continue;
    const to = hl.localsQ(q).filter((w) => w !== sp!.me);
    if (!to.length) continue;
    const hereQ = (a: Reader) => solvesQ(a, q);
    const frozen = frozenLoads(c, c.pops.filter(hereQ), q, ratioSig);
    if (import.meta.env.DEV) console.assert(frozen.onTrail, "split local solve off the trail");
    for (let round = 0; round <= job.rounds; round++) {
      const out = frozen.at(round);
      sendMessage({ kind: "loads", version: job.version, cluster: hl.idx, period: q, round, side: "held", loads: out, from: sp!.me, to, tag: hl.tag }, [out.buffer]);
    }
    const [f, rd] = comeRaw([c], q, hereQ), both = newSum(2 * N);
    both.set(f); both.set(rd, N);
    sendMessage({ kind: "loads", version: job.version, cluster: hl.idx, period: q, round: job.rounds, side: "held", loads: both, from: sp!.me, to, tag: "come" }, [both.buffer]);
  }
}

// T-3373 B stage 6/8: cluster c's per-period holders and local solvers, as agreed (`agreed`), for `localSolve`
function heldLocal(r: RunState, c: JobCluster, tag: "local" | "refine"): HeldLocal | undefined {
  const { sp, mSolver, solverByCity, solvesQ, solversOf, agreed } = r;
  const a = agreed?.get(c), l = tag === "local" ? a?.edit : a?.refine;
  if (!a || !l) return undefined;
  const localZones = new Set(l.zones), hasWin = tag === "local" && !!a.edit?.window;
  const localsQ = (q: number) => {
    const hs = new Set<number>();
    for (const id of localZones) { const w = solverByCity!.get(id)?.[q]; if (w !== undefined) hs.add(w); }
    if (hasWin && mSolver) hs.add(mSolver[q]);
    return [...hs].sort((x, y) => x - y);
  };
  return { idx: state.jobClusters.indexOf(c), me: sp!.me, market: sp!.market, marketAt: (q) => mSolver?.[q] ?? null, locals: l.locals, localsQ, holders: a.holders, holdersQ: (q) => solversOf(c, q), solvesQ, window: hasWin, tag };
}

// T-3373 B: a holder's part of cluster c's period-q result, which the page adds to the other holders' (none where
// it holds the cluster's period q alone)
function heldPart(r: RunState, c: JobCluster, q: number) {
  const { sp, mSolver, regional, solversOf } = r;
  if (!sp) return undefined;
  const hs = solversOf(c, q);
  return hs.length > 1 ? { at: [hs.indexOf(sp.me), hs.length] as [number, number], noMarket: !(regional && mSolver?.[q] === sp.me), side: "held" as Side } : undefined;
}

// T-4220: what this worker holds of the figures on screen (an edit's local results included), before the whole
// solve's first set-up puts any of it on this network, for an edit made meanwhile to be solved aside against
// (false past the cap: the page then holds none, so no cluster is sent again)
function sendShown(r: RunState, cs: JobCluster[], again: boolean): boolean {
  const { job, jobLocal, zones } = r;
  const t0 = performance.now(), s = snapPops(cs), mz = !again && !s.over && zones ? zones.slice() : null;
  const snap: Snapshot = { pops: s.pops, periods: state.mine.slice(), bytes: s.bytes, ms: 0, ...(s.over ? { over: true } : {}), ...(again ? { again } : {
    zones: jobLocal.map(([id, a]) => ({ id, box: boxes.get(id) ?? null, level: a.level(), day: everyday.has(id) })), marketZones: mz, flags: { whole: !!job.whole, oneMarket: !!job.oneMarket, wide: !!job.wide },
  }) };
  snap.ms = performance.now() - t0;
  sendMessage({ kind: "shown", version: job.version, snap }, mz ? [...s.transfer, mz.buffer as ArrayBuffer] : s.transfer);
  return !s.over;
}

// T-4640: map a whole-network station mask onto a cluster's local station numbering (`stLocal`)
function localStationMask(mask: Uint8Array, stLocal: Int32Array, count: number): Uint8Array {
  const out = new Uint8Array(count);
  for (let i = 0; i < mask.length && i < stLocal.length; i++) {
    if (mask[i]) { const l = stLocal[i]; if (l >= 0 && l < count) out[l] = 1; }
  }
  return out;
}

async function runEditLocal(r: RunState) {
  const { job, sp, solvesQ, holdNet, aliasPopMask, unaliasPopMask, agreed, keptOf, citiesOf, localOf, editOf, ends, editN, early, localKeep, inOf, books, planWhole, keptSums, tools: { figures, sharedOf, localSolve } } = r;
  // (T-4220 stage 8: each local stage's touched populations as they held the figures on screen, below)
  const befores: { fresh: Population[]; part: JobCluster["part"]; win: ReturnType<typeof windowShown.get>; snap: ReturnType<typeof snapPops>; ms: number; shown?: boolean }[] = [];
  // T-1733: every edited cluster's touched cities first, the zone in view's cluster first
  // (`early`'s order), each sent as a local cluster result; the market part read through its
  // route nodes on this network (`marketOn`) meanwhile
  for (const c of early) {
    const e = editOf.get(c);
    if (!e) continue;
    // (T-3373 B: under the split, every holder's touched zones, and this holder's part)
    const hl = heldLocal(r, c, "local");
    if (hl ? !hl.locals.length : !e.fresh.length) { localKeep.set(c, keptOf(c)); continue; }
    const t0 = performance.now();
    const newPart = c.part, prevPart = e.prev ?? null, mPart = prevPart ?? newPart;
    const shared = mPart ? sharedMkt.get(mPart) : undefined;
    // T-4220 stage 8: with several solving workers this local result may never be shown (`whole` sent as the plans came
    // in, `wholeEarly`), and the set-up below puts the touched populations on this network: what they hold of the
    // figures on screen is copied first. With one solving worker it is always shown
    let before: (typeof befores)[number] | undefined;
    if (job.snap && state.mine.length < PERIODS.length) befores.push(before = { fresh: e.fresh, part: prevPart ? null : newPart, win: newPart && !prevPart ? windowShown.get(newPart) : undefined, snap: snapPops([{ ...c, pops: e.fresh }]), ms: performance.now() - t0 });
    // T-4640: after a recompose, temporarily swap `c.part`/`c.pops` to the solved old-composition part so frozen
    // trails, loads and figures read it while the T-1735 window (`sub`) runs on the new composition (`newPart`).
    const swapPop = (from: IntercityApi, to: IntercityApi) => {
      c.part = to;
      const i = c.pops.indexOf(from);
      if (i >= 0) c.pops[i] = to;
    };
    if (prevPart && newPart) {
      swapPop(newPart, prevPart);
      aliasPopMask(newPart, prevPart);
    }
    // T-1735: the market's pairs with an end in a zone a station changed since the market's last
    // whole solve serves, solved with the touched cities on the window's stations alone; the
    // frozen market less those pairs' old loads (`less`)
    const part = mPart, w = ends ? null : e.window, sub = w && newPart ? newPart.beside() : null;
    const lessOf = new Map<number, Float32Array[]>();
    const cross = !!(w && sub && !sub.same_market(w.part));
    let newBoxes: Float64Array | null = null, oldIdxOfGid: Map<number, number> | null = null;
    if (w && sub) {
      const nowMask = localStationMask(w.ed.now, c.stLocal, c.net.stXY.length / 2);
      const wasSt = marketSt.get(w.part);
      const wasMask = wasSt ? localStationMask(w.ed.was, wasSt.stLocal, wasSt.n) : w.ed.was;
      let wasZones = w.part.zones_at(wasMask);
      // T-4640: zone indices differ between compositions; translate through each 6 km zone's global id (`zone_boxes`)
      if (cross) {
        const oldBoxes = w.part.zone_boxes();
        newBoxes = sub.zone_boxes();
        const newIdxOfGid = new Map<number, number>();
        for (let z = 0; z * 5 < newBoxes.length; z++) newIdxOfGid.set(newBoxes[5 * z], z);
        oldIdxOfGid = new Map<number, number>();
        for (let z = 0; z * 5 < oldBoxes.length; z++) oldIdxOfGid.set(oldBoxes[5 * z], z);
        const mapped: number[] = [];
        for (let i = 0; i < wasZones.length; i++) {
          const nz = newIdxOfGid.get(oldBoxes[5 * wasZones[i]]);
          if (nz !== undefined) mapped.push(nz);
        }
        wasZones = Uint32Array.from(mapped);
      }
      sub.set_window(nowMask, wasZones, w.reach, WINDOW_SHARE, WINDOW_FLOOR);
    }
    const win = w && sub ? {
      sub,
      less: (q: number) => {
        if (!(w.part.solved_mask() & (1 << q))) return null;
        let zones = sub.window_zones();
        if (!zones.length) return null;
        if (cross && newBoxes && oldIdxOfGid) {
          const mapped: number[] = [];
          for (let i = 0; i < zones.length; i++) {
            const oz = oldIdxOfGid.get(newBoxes[5 * zones[i]]);
            if (oz !== undefined) mapped.push(oz);
          }
          zones = Uint32Array.from(mapped);
        }
        const blocks = toWhole(w.part.window_loads(q, zones), viewOf(c, w.part).nodeGlobal);
        if (!blocks.length) return null;
        lessOf.set(q, blocks);
        return blocks[0];
      },
    } : undefined;
    const own = citiesOf(c, e.fresh), touched = hl ? agreed!.get(c)!.edit!.zones : own, sent = new Set<number>(), deltas: (Float32Array[] | undefined)[] = [];
    const send = (q: number, round = job.rounds) => {
      const isFinal = round >= job.rounds;
      if (isFinal) sent.add(q);
      const less = isFinal ? lessOf.get(q) : undefined;
      const delta = sub && less ? marketBlocks(r, c, sub, q).map((v, i) => { const t = v.slice(), l = less[i]; if (l) for (let k = 0; k < t.length; k++) t[k] -= l[k]; return t; }) : undefined;
      if (isFinal) deltas[q] = delta;
      if (import.meta.env.DEV && delta) { let a = 0, b = 0; for (let k = state.jobNodes; k < 2 * state.jobNodes; k++) { a += less![0][k]; b += delta[0][k] + less![0][k]; } console.info(`T1735 v${job.version} period ${q}: the window's pairs board ${Math.round(b)} on the new network, ${Math.round(a)} on the old`); }
      const { msg, transfer } = figures(q, round, 0, [c], heldPart(r, c, q), sharedOf(c, q, shared), delta);
      sendMessage({ kind: "result", ...msg, cluster: { cities: touched, market: false, lines: c.lines.slice(), local: true } }, transfer);
    };
    try {
      const keep = keptOf(c);
      localKeep.set(c, keep);
      const hasEarly = job.rounds > EARLY_ROUND;
      // (T-3373 B: for any period where this worker's populations are all frozen, send frozen loads and its part)
      if (hl) {
        sendFrozen(r, c, hl, e.sig);
        for (const q of state.mine) if (hl.holdersQ(q).includes(sp!.me) && !hl.localsQ(q).includes(sp!.me)) { if (hasEarly) send(q, EARLY_ROUND); send(q); }
        if (!state.mine.some((q) => hl.localsQ(q).includes(sp!.me))) continue;
      }
      if (hasEarly) {
        for (const q of state.mine) if ((keep & (1 << q)) && (!hl || hl.localsQ(q).includes(sp!.me))) send(q, EARLY_ROUND);
      }
      // T-2624: each period's result as it ends, but the last, which goes after the zones' bubbles below
      // T-2879: two crowding rounds first as an early result, then refined to three
      const lo = job.oneSend ? null : localOrder(c.lines, netBefore, lastNet);
      const early = hasEarly ? { round: EARLY_ROUND, done: (q: number) => send(q, EARLY_ROUND) } : undefined;
      const ok = lo ? await localSolve(c, e.fresh, { ratioSig: e.sig, shared, win, stage: 0, early, done: (q, last) => { if (!last && !lo.quiet.has(q)) send(q); }, periods: lo.periods, books, hl }) : await localSolve(c, e.fresh, { ratioSig: e.sig, shared, win, stage: 0, early, books, hl });
      if (ok === null) {
        if (import.meta.env.DEV) console.info(`T3512 v${job.version} local solve stopped for the whole solve after ${Math.round(performance.now() - t0)} ms`); // i18n-ignore
        break;
      }
      if (!ok) { r.stale = true; break; }
      for (const p of e.fresh) { cityOn.set(p, viewOf(c, p)); if (c.part) holdNet(p); } // (T-4237: with no market part the baseline stays at the last whole solve)
      // T-2532: the touched zones' bubbles from this result, ahead of it, as a round's go ahead of
      // its last result; the whole solve's of the same round replace them
      for (const id of own) keepSums(job.version, [job.rounds], id, cities.get(id)!, undefined, true);
      for (const q of state.mine) if ((!hl || hl.localsQ(q).includes(sp!.me)) && !sent.has(q)) send(q);
      // T-4220: the touched populations' figures are the ones on screen now, the market's with this window or none
      // (unless `whole` came first: another worker went straight to the whole solve, so this result is never shown)
      if (state.wholeGo < job.version) {
        for (const p of e.fresh) shownIntact.set(p, inOf(c));
        if (before) before.shown = true;
        if (part && !prevPart) { if (deltas.some(Boolean)) windowShown.set(part, { ids: lastNet!, delta: deltas }); else windowShown.delete(part); }
      }
      // i18n-ignore
      if (import.meta.env.DEV) console.info(`T1733 v${job.version} local solve of ${touched.length} zones (${touched.slice(0, 8).join(",")}) of ${c.cities.length} after an edit${sub ? `, the market's pairs of ${sub.window_zones().length} of its zones${cross ? " (recomposed)" : ""}` : ""}: ${Math.round(performance.now() - t0)} ms`);
    } finally {
      if (prevPart && newPart) {
        c.views.delete(prevPart);
        swapPop(prevPart, newPart);
        unaliasPopMask(prevPart);
      }
      if (sub) { c.views.delete(sub); held.delete(sub); heldQ.delete(sub); disturbed(sub); sub.free(); }
    }
  }
  // T-1733: the whole solve sets every population on the new network, after which no later edit
  // can be solved locally until it ends. So it waits for the page's `whole`: every worker's local
  // result is in, and a moment has passed for the next edit (stations built, then the line)
  if (editN && !r.stale) {
    const until = performance.now() + WHOLE_WAIT_MS;
    while (!state.pending && state.wholeGo < job.version && !(ends && state.endLocalGo >= job.version) && performance.now() < until) await waitWake(until - performance.now());
    if (state.pending) r.stale = true;
  }
  // T-4220 stage 8: `whole` came as the plans came in (a worker solves nothing locally, T-1733), so no local result of
  // this solve is shown, though one here may have ended before it came: the touched populations are not the figures on
  // screen, and what they held of those before the local stage goes to the page in their place. The same for a
  // cluster whose local result was never shown (stopped for a `whole` that came after the first cluster's result, or
  // ended after it). A newer edit already waiting (`stale`): nothing is sent, but what was marked as shown is not
  for (const b of befores) {
    const never = state.wholeEarly >= job.version || (!b.shown && state.wholeGo >= job.version);
    if (!never) continue;
    for (const p of b.fresh) shownIntact.delete(p);
    if (r.stale) continue;
    if (b.part) { if (b.win) windowShown.set(b.part, b.win); else windowShown.delete(b.part); }
    const s = b.snap, snap: Snapshot = { pops: s.pops, periods: state.mine.slice(), bytes: s.bytes, ms: b.ms, again: true, ...(s.over ? { over: true } : {}) };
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
  r.endHere = ends && !r.stale && state.wholeGo < job.version && state.endLocalGo >= job.version;
  if (r.endHere) for (const [c, e] of editOf) {
    const keep = localKeep.get(c) ?? 0;
    for (const p of c.pops) {
      holdFinal(p, c.sig);
      const h = heldQ.get(p) ?? [];
      for (const q of state.mine) if (solvesQ(p, q) && !(keep & (1 << q))) h[q] = c.psig[q] + LOCAL;
      heldQ.set(p, h);
    }
    const ratio = e.sig === undefined ? undefined : capRatio.get(e.sig);
    if (ratio) capRatio.set(c.sig, ratio);
  }
  else if (ends && !r.stale) {
    // (T-2188: `whole` came instead, as when another worker solves nothing locally)
    keptSums.clear();
    if (state.work) { for (const c of early) if (editOf.has(c)) planWhole(c); state.work.send(false); }
  }
  // T-4640: free any solved old-composition market parts before the whole solve allocates its own periods/skims
  if (!r.stale) dropSpareParts();
  // (with nothing dirty here too: the refresh solves again only the clusters holding a local period, which are by worker,
  // so another worker may set up whole what this one holds as shown, and a side job needs every period)
  r.snapping = !!job.snap && !r.stale && state.mine.length > 0 && (!early.length || early.some((c) => !localOf.has(c) && !(r.endHere && editOf.has(c)))) && sendShown(r, state.jobClusters, false);
}

async function runEarly(r: RunState) {
  const { job, sp, ctx, jobLocal, solvesQ, solversOf, activeQ, spPart, holdNet, sideOf, localOf, cq, mq, editOf, early, freshCities, inOf, previews, roundExp, splitExp, roundSize, splitSize, inView, books, keptSums, tools: { figures, sharedOf, localSolve } } = r;
  for (const c of early) {
    if (r.stale) break;
    // (T-2188: its local results went as they landed; the last one's figures go with the solve's, below)
    if (r.endHere && editOf.has(c)) { if (c === early[early.length - 1]) break; continue; }
    // (T-3373 B: a cluster this worker holds none of is its holders' alone)
    if (sp && !c.pops.length) continue;
    const fresh = localOf.get(c);
    if (fresh) {
      const t0 = performance.now(), shared = c.part ? sharedMkt.get(c.part) : undefined, hl = heldLocal(r, c, "refine");
      if (hl) sendFrozen(r, c, hl, c.sig);
      if ((!hl || state.mine.some((q) => hl.localsQ(q).includes(sp!.me))) && fresh.length && !(await localSolve(c, fresh, { ratioSig: c.sig, shared, books, hl }))) { r.stale = true; break; }
      if (c.part) windowShown.delete(c.part); // (T-4220: its result shown with no window)
      for (const p of c.pops) {
        holdFinal(p, c.sig);
        if (!fresh.includes(p)) continue;
        cityOn.set(p, viewOf(c, p));
        shownIntact.set(p, inOf(c));
        holdNet(p);
        const h = heldQ.get(p)!;
        for (const q of state.mine) if (solvesQ(p, q)) h[q] = c.psig[q] + LOCAL;
      }
      if (import.meta.env.DEV) console.info(`T1609 local refine of ${freshCities(c).join(",")} in a cluster of ${c.cities.length} zones: ${Math.round(performance.now() - t0)} ms`);
      if (c === early[early.length - 1]) break;
      // (a period whose market is the other worker's: its loads added, the market's own figures
      // left as shown)
      for (const q of state.mine) {
        if (sp && !solversOf(c, q).includes(sp.me)) continue;
        const extra = sharedOf(c, q, shared);
        const { msg, transfer } = figures(q, job.rounds, 0, [c], heldPart(r, c, q), extra);
        sendMessage({ kind: "result", ...msg, cluster: { cities: c.cities, market: c.market && !(c.part && sharedParts.has(c.part)), lines: c.lines.slice() } }, transfer);
      }
      if (r.snapping) sendShown(r, [c], true);
      continue;
    }
    setUp(r, c);
    if (!(await agreeKeep(r, [c]))) { r.stale = true; break; }
    if (state.work) for (const q of state.mine) if (c.reuse & (1 << q)) for (let round = 0; round <= job.rounds; round++) { const x = roundExp(c, q, round); state.work.plan(1, -1, x === null ? null : -x, inView(c, 1), q, roundSize(c, round)); }
    // T-1533: the zone in view's cluster's free-flow figures at once, for the lines new since
    // the shown result (T-324), rather than at the cluster's last round
    // (T-1733: none after its local result)
    const preview = job.rounds > 0 && c === early[0] && !!job.first && c.cities.includes(job.first) && !editOf.has(c) && !job.noPreview;
    const sendPreview = () => {
      for (const q of state.mine) {
        const { msg, transfer } = figures(q, 0, 0, [c]);
        sendMessage({ kind: "result", ...msg, cluster: { cities: c.cities, market: c.market, lines: c.lines.slice() } }, transfer);
      }
    };
    // T-2624: the zone in view's cluster after an edit goes period after period, each period's final sent as it
    // lands (periods share no rider, so its figures are the same as round after round)
    const ahead = state.mine.filter((q) => !(c.reuse & (1 << q)) && sideOf(c, q) !== null);
    const byPeriod = !job.roundFirst && c === early[0] && job.rounds > 0 && ahead.length > 1;
    // T-2879: show two crowding rounds early on an edit's whole solve when no local result already showed it
    const earlyRound = job.rounds > EARLY_ROUND && !job.refresh && (!editOf.has(c) || state.wholeEarly >= job.version) ? EARLY_ROUND : -1;
    const sendEarly = (qs: number[]) => {
      for (const q of qs) {
        if (sp && !solversOf(c, q).includes(sp.me)) continue;
        const { msg, transfer } = figures(q, earlyRound, 0, [c], heldPart(r, c, q));
        sendMessage({ kind: "result", ...msg, cluster: { cities: c.cities, market: c.market, lines: c.lines.slice(), step: true } }, transfer);
      }
    };
    const sentQ = new Set<number>();
    if (byPeriod) {
      const done = new Map<number, Set<Population>>();
      let previewed = false, parted = false;
      if (preview) {
        const timed = !!state.work && previews(c);
        if (timed) state.work!.begin(1, splitExp(c), inView(c, 1), -1, splitSize(c));
        const res = await splitRound(r, [c], c, [], done);
        if (res === false) r.stale = true;
        if (timed) state.work!.end(res !== null);
        previewed = parted = !!res;
      }
      // (a period's own free flow, as `sendPreview` sends every period's after the round: the page takes it
      // for a period whose parts did not all come)
      const sendOwn = (qs: number[]) => {
        for (const q of qs) {
          const { msg, transfer } = figures(q, 0, 0, [c]);
          sendMessage({ kind: "result", ...msg, cluster: { cities: c.cities, market: c.market, lines: c.lines.slice() } }, transfer);
        }
      };
      const runTo = earlyRound >= 0 ? earlyRound : job.rounds;
      for (let i = 0; i < ahead.length && !r.stale; i++) {
        const q = ahead[i];
        for (let round = 0; round <= runTo; round++) {
          await yieldNow();
          state.work?.begin(1, roundExp(c, q, round), inView(c, 1), q, roundSize(c, round));
          if (state.pending || !(await step(r, c, round, q, round === 0 ? done.get(q) : undefined))) { r.stale = true; break; }
          state.work?.end();
          release_skims();
          if (round > 0 || !preview) continue;
          // T-1538: the other periods estimated from the first one's free flow, as round after round
          if (i === 0 && !previewed && !job.exact0) {
            const rest = ahead.slice(1);
            if (rest.every((rd) => { const d = new Set<Population>(); done.set(rd, d); return estimate(c, q, rd, d); })) { sendPreview(); previewed = true; continue; }
          }
          if (parted || !previewed) sendOwn(i === 0 ? [q, ...state.mine.filter((k) => !ahead.includes(k))] : [q]);
        }
        if (r.stale) break;
        if (earlyRound >= 0) {
          sendEarly(i === 0 ? [q, ...state.mine.filter((k) => !ahead.includes(k))] : [q]);
          continue;
        }
        // (the last goes with the cluster's other figures below, or with the solve's)
        if (i === ahead.length - 1) continue;
        const { msg, transfer } = figures(q, job.rounds, 0, [c], heldPart(r, c, q));
        sendMessage({ kind: "result", ...msg, cluster: { cities: c.cities, market: c.market, lines: c.lines.slice(), step: true } }, transfer);
        sentQ.add(q);
      }
      if (earlyRound >= 0 && !r.stale) {
        for (let i = 0; i < ahead.length && !r.stale; i++) {
          const q = ahead[i];
          for (let round = earlyRound + 1; round <= job.rounds; round++) {
            await yieldNow();
            state.work?.begin(1, roundExp(c, q, round), inView(c, 1), q, roundSize(c, round));
            if (state.pending || !(await step(r, c, round, q))) { r.stale = true; break; }
            state.work?.end();
            release_skims();
          }
          if (r.stale) break;
          if (i === ahead.length - 1) continue;
          const { msg, transfer } = figures(q, job.rounds, 0, [c], heldPart(r, c, q));
          sendMessage({ kind: "result", ...msg, cluster: { cities: c.cities, market: c.market, lines: c.lines.slice(), step: true } }, transfer);
          sentQ.add(q);
        }
      }
    }
    for (let round = 0; round <= job.rounds && !r.stale && !byPeriod; round++) {
      let previewed = false, parted = false;
      const done = new Map<number, Set<Population>>();
      if (preview && round === 0) {
        const timed = !!state.work && previews(c);
        if (timed) state.work!.begin(1, splitExp(c), inView(c, 1), -1, splitSize(c));
        const res = await splitRound(r, [c], c, [], done);
        if (res === false) { r.stale = true; break; }
        if (timed) state.work!.end(res !== null);
        previewed = parted = !!res;
      }
      const todo = state.mine.filter((q) => !(c.reuse & (1 << q)) && sideOf(c, q) !== null);
      for (const q of todo) {
        await yieldNow();
        state.work?.begin(1, roundExp(c, q, round), inView(c, 1), q, roundSize(c, round));
        if (state.pending || !(await step(r, c, round, q, done.get(q)))) { r.stale = true; break; }
        state.work?.end();
        release_skims();
        // T-1538: the other periods estimated from the first one's free flow, so the preview
        // goes now; they are solved after it, replacing the estimates
        if (preview && round === 0 && !previewed && !job.exact0 && todo.length > 1) {
          const rest = todo.filter((rd) => rd !== q);
          if (rest.every((rd) => { const d = new Set<Population>(); done.set(rd, d); return estimate(c, q, rd, d); })) { sendPreview(); previewed = true; }
        }
      }
      // (after the parts, this worker's own periods too: the page takes them for any period whose
      // parts did not all come, as when another worker kept a period and sent no part)
      if (!r.stale && round === 0 && preview && (!previewed || parted)) sendPreview();
      if (!r.stale && round === earlyRound) sendEarly(state.mine);
    }
    if (r.stale) break;
    solved(r, c);
    // the last one's figures go with the solve's results, below
    if (c === early[early.length - 1]) break;
    for (const q of state.mine) {
      if (sentQ.has(q) || (sp && !solversOf(c, q).includes(sp.me))) continue;
      const { msg, transfer } = figures(q, job.rounds, 0, [c], heldPart(r, c, q));
      sendMessage({ kind: "result", ...msg, cluster: { cities: c.cities, market: c.market, lines: c.lines.slice() } }, transfer);
    }
    if (r.snapping) sendShown(r, [c], true);
  }
  if (!r.stale && !job.barrier) {
    // Every cluster is solved to its last round, so the solve's result for every round is its
    // final figures, worked out once: after an edit only the final is shown, and a line new
    // since the shown result takes these at round 0 (T-324).
    state.stageRound = job.rounds;
    for (const q of state.mine) roundsHeld[q] = job.rounds;
    // T-4051: the zones on screen's bubble sums go ahead of the results, the others after them, so the final
    // does not wait for zones nobody is looking at (a big save's took a worker seconds; a query meanwhile is
    // answered once they are kept, from the same state)
    const rounds = Array.from({ length: job.rounds + 1 }, (_, rd) => rd);
    const offScreen = state.mine.length ? jobLocal.filter(([id]) => !state.viewZones.has(id)) : [];
    if (state.mine.length) {
      for (const [id, a] of jobLocal) if (state.viewZones.has(id)) keepSums(job.version, rounds, id, a, keptSums.get(id));
    }
    answerWaiting();
    // (T-3373 B: under the split each worker solving period q sends its part, the page adds them)
    for (const q of sp && !sp.active.includes(sp.me) ? [] : [...state.mine, ...mq]) {
      if (sp && !activeQ(q).includes(sp.me)) continue;
      const t0 = performance.now();
      // (T-1733: a period kept split, as the barrier's solve sent it, T-1607)
      const split = spPart(q) ?? (cq.includes(q) || mq.includes(q) ? { at: (state.mine.includes(q) ? [0, 2] : [1, 2]) as [number, number], noMarket: state.mine.includes(q), side: (state.mine.includes(q) ? "cities" : "market") as Side } : undefined);
      const { msg } = figures(q, job.rounds, 0, state.jobClusters, split);
      msg.ms = msg.summary[4] = performance.now() - t0;
      for (let rd = 0; rd <= job.rounds; rd++) {
        const lean = msg.parts.lean?.slice();
        const m = { ...msg, summary: [rd, ...msg.summary.slice(1)], seg: msg.seg.slice(), board: msg.board.slice(), alight: msg.alight.slice(), arrive: msg.arrive.slice(), loadOfCrush: msg.loadOfCrush.slice(), parts: { keys: msg.parts.keys, seg: msg.parts.seg.slice(), board: msg.parts.board.slice(), alight: msg.parts.alight.slice(), ...(lean ? { lean } : {}) }, setupMs: rd === 0 ? ctx.setupMs : 0 };
        sendMessage({ kind: "result", ...m }, [m.seg.buffer, m.board.buffer, m.alight.buffer, m.arrive.buffer, m.loadOfCrush.buffer, m.parts.seg.buffer, m.parts.board.buffer, m.parts.alight.buffer, ...(lean ? [lean.buffer] : [])]);
      }
    }
    ctx.setupMs = 0;
    for (const [id, a] of offScreen) keepSums(job.version, rounds, id, a, keptSums.get(id), undefined, true);
  }
}

async function runBarrier(r: RunState) {
  const { job, sp, ctx, only, jobLocal, sharing, solversOf, activeQ, spPart, sideOf, shared, onlyLines, groups, roundExp, groupView, sizeB, tools: { figures } } = r;
  for (let g = 0; g < groups.length && !r.stale; g++) {
    const late = groups[g];
    // a group solved ahead sends its cluster's figures alone; the last group's results are the
    // solve's, with the groups before it held at their last round
    const alone = g < groups.length - 1 ? late[0] : null;
    const sumsFor = jobLocal.filter(([id]) => alone ? alone.cities.includes(id) : !groups.slice(0, g).some((cs) => cs.some((c) => c.cities.includes(id))));
    state.stageGroup = g;
    state.stageRound = -1;
    roundsHeld.fill(-1);
    for (const c of late) setUp(r, c);
    if (!(await agreeKeep(r, late))) { r.stale = true; break; }
    if (state.work) for (const c of late) for (const q of state.units) if (c.reuse & (1 << q) || !sideOf(c, q)) for (let round = 0; round <= job.rounds; round++) { const x = roundExp(c, q, round); state.work.plan(1, -1, x === null ? null : -x, groupView(g), q, sizeB(c, round), round > 0); }
    for (let round = 0; round <= job.rounds && !r.stale; round++) {
      // T-327: a worker ahead holds its last round until every worker has finished it
      while (round > 0 && state.units.length && !state.pending && !goAllows(job.version, g, round)) await waitWake();
      if (state.pending) { r.stale = true; break; }
      // T-1543: a rough solve's free flow in parts first; the opens waiting go on once it is out,
      // and this worker's own round 0 follows (its results only stand in for missing parts)
      let parted = false;
      if (round === 0 && only) {
        const res = await splitRound(r, late, alone, sumsFor, undefined, alone ? [alone] : state.jobClusters);
        if (res === false) { r.stale = true; break; }
        parted = !!res;
        if (parted) setRough(false);
      }
      state.stageRound = round;
      for (const q of state.units) {
        await yieldNow();
        if (state.pending) { r.stale = true; break; }
        const t0 = performance.now();
        // The period is part way between rounds until every population has had it; a query in
        // between (the yields below) must not read it.
        roundsHeld[q] = -2;
        sendMessage({ kind: "unit", version: job.version, round, period: q });
        // T-1538: a rough solve's free flow is the worker's first period alone, its others
        // estimated from it
        const from = state.mine.find((rd) => !(late.some((c) => c.reuse & (1 << rd))));
        const est = round === 0 && !!only && !job.exact0 && from !== undefined && from !== q;
        for (const c of late) {
          if (c.reuse & (1 << q) || !sideOf(c, q)) continue;
          if (est && estimate(c, from, q, new Set())) { r.estimated = true; state.work?.begin(1, roundExp(c, q, round), groupView(g), q, sizeB(c, round), round > 0); state.work?.end(false); continue; }
          state.work?.begin(1, roundExp(c, q, round), groupView(g), q, sizeB(c, round), round > 0);
          if (!(await step(r, c, round, q))) { r.stale = true; break; }
          state.work?.end();
        }
        release_skims();
        if (r.stale) break;
        roundsHeld[q] = round;
        // (after the parts, round 0's sums are theirs: every worker's must be of the same kind)
        let offScreen: typeof sumsFor = [];
        if (q === state.mine[state.mine.length - 1] && !parted) {
          // sent unasked, ahead of this round's last result: the client holds every worker's by
          // the time it publishes the round, and the bubbles need no query to a worker that is
          // busy with the next round
          // T-2596: before the last round only the zones on screen (82 zones' took a worker 4 s a round)
          // T-4051: at the last round, when no unit of it follows, the zones off screen go after the result
          const after = round === job.rounds && q === state.units[state.units.length - 1] && !(sp && !sp.active.includes(sp.me));
          const kept = round < job.rounds || after ? sumsFor.filter(([id]) => state.viewZones.has(id)) : sumsFor;
          // (T-3493: a zone off screen's are kept here for a question, not sent: the page asks for them when it shows the zone)
          if (after) offScreen = sumsFor.filter(([id]) => !state.viewZones.has(id));
          for (const [id, a] of kept) keepSums(job.version, [round], id, a, undefined, undefined, state.viewZones.has(id) ? undefined : true);
        }
        // (T-3373 B: under the split each worker solving period q sends its part, the page adds them)
        const spSend = !sp || (sp.active.includes(sp.me) && (alone ? solversOf(alone, q).includes(sp.me) : activeQ(q).includes(sp.me)));
        if (!spSend) { if (q === state.units[state.units.length - 1]) answerWaiting(); continue; }
        const partQ = alone ? heldPart(r, alone, q) : spPart(q);
        const { msg, transfer } = figures(q, round, performance.now() - t0, alone ? [alone] : state.jobClusters, partQ ?? (sharing && shared(q) ? { at: state.mine.includes(q) ? [0, 2] : [1, 2], noMarket: state.mine.includes(q), side: state.mine.includes(q) ? "cities" : "market" } : undefined));
        // T-327: ahead of the result, so the client holds every worker's answer for a round by
        // the time it publishes that round
        if (q === state.units[state.units.length - 1]) answerWaiting();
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
    if (!r.stale && (!r.estimated || job.keep)) for (const c of late) solved(r, c);
  }
}

function finishJob(r: RunState) {
  const { job, sp, ctx, only, allP, mSolver, jobLocal, regional, sharing, solvesQ, localHeld, dirty, shared, freshCities, refined } = r;
  if (state.aux) {
    for (const c of state.jobClusters) if (!dirty.includes(c)) for (const p of c.pops) if (p instanceof DemandApi) layoutKeep(p, job.version);
  }
  for (const c of state.jobClusters) if (c.part) windowShown.delete(c.part); // (T-4220: the final shows no window)
  // T-1733: a shared period's market loads from the other side, for a local solve after an edit
  if (sharing) state.jobClusters.forEach((c, i) => {
    if (!c.part || !dirty.includes(c)) return;
    for (const q of state.mine) {
      const t = shared(q) ? inbox.get(`${job.version}:${i}:${q}:${job.rounds}`) : undefined;
      if (!t) continue;
      const list = sharedMkt.get(c.part) ?? [];
      list[q] = t.slice();
      sharedMkt.set(c.part, list);
      const rounds: PartSum[] = [];
      for (let rd = 0; rd <= job.rounds; rd++) { const v = inbox.get(`${job.version}:${i}:${q}:${rd}`); if (v) rounds.push(v.slice()); }
      const trails = sharedTrail.get(c.part) ?? [];
      trails[q] = rounds.length === job.rounds + 1 ? rounds : undefined;
      sharedTrail.set(c.part, trails);
    }
  });
  if (state.work && import.meta.env.DEV) console.info(`T2729 v${job.version} units ${state.work.done.join("+")} of ${state.work.of.join("+")}, ${unitMsLast.map((v) => Math.round(v)).join(" and ")} ms each`); // i18n-ignore
  state.work = null;
  let unitMs: Record<string, number[]> | undefined;
  if (sp && !only) {
    unitMs = {};
    const timedRow = (pops: Population[], owns: (q: number) => boolean) => allP.map((q) => {
      if (!owns(q)) return -1;
      let total = 0;
      for (const p of pops) {
        const ms = passMs.get(p)?.[q];
        if (ms === undefined) return -1;
        total += ms;
      }
      return total;
    });
    for (const [id, a] of jobLocal) {
      const e = everyday.get(id);
      const row = timedRow(e ? [a, e] : [a], (q) => solvesQ(a, q));
      if (row.some((v) => v >= 0)) unitMs[id] = row;
    }
    if (regional && mSolver) {
      const row = timedRow(state.jobClusters.flatMap((c) => c.part ? [c.part] : []), (q) => mSolver[q] === sp.me);
      if (row.some((v) => v >= 0)) unitMs[MARKET_POP] = row;
    }
  }
  sendMessage({ kind: "done", version: job.version, memBytes: wasm_memory_bytes(), heap: heap(), clusters: [state.jobClusters.length - dirty.length, dirty.length], periods: [r.periodsKept, ctx.periodsSolved], ...(dirty.some(refined) ? { local: dirty.filter(refined).flatMap(freshCities) } : {}), ...(state.jobClusters.some(localHeld) ? { localHeld: true } : {}), ...(unitMs ? { unitMs } : {}) });
}

export async function run() {
  state.busy = true;
  try {
    while (state.pending && state.started && !dead) {
      // T-1533: a rough solve waits until its zones are open here (`startRough`)
      if (state.pending.only && !roughReady(state.pending)) break;
      setRough(!!state.pending.only);
      closeDeferred();
      if (state.dealt) deal();
      wasm_heap_peak(true);
      const job = state.pending;
      state.pending = null;
      // T-4220 stage 4: a side job solves none of this worker's own clusters (`sideJob`); none of what follows is its
      const side = job.aside;
      if (side) {
        await sideJob({ ...job, aside: side });
        continue;
      }
      const prepared = await prepareJob(job);
      if (!prepared) continue;
      const planned = await planJob(prepared);
      if (!planned) continue;
      const r = setupWork(planned);
      await runEditLocal(r);
      await runEarly(r);
      await runBarrier(r);
      if (!r.stale) finishJob(r);
    }
  } catch (err) {
    failed(err);
  }
  state.busy = false;
  setRough(false);
  if (!dead) {
    closeDeferred();
    // however the run ended, a question held for a round of the version in hand would else wait for the next solve
    answerWaiting();
  }
}
