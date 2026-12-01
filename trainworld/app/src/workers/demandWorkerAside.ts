// Shown-figure snapshots and side-job planning and execution for the demand worker (T-2374).

import { EverydayApi, IntercityApi } from "../wasm/demand/sim";
import { setWorldFrame, type CityId } from "../game/cities";
import { PERIODS } from "../game/periods";
import type { ToDemand } from "./demandProtocol";
import { sameView } from "./demandView";
import { cityReach, clusterView, reachView, splitClusters, type PopView } from "./demandClusters";
import { ASIDE_MAX_ZONES, SNAP_MAX_BYTES, ShownPop, type AsideAnswer, type AsideRefusal, type AsideShown, type SnapIds, type SnapOn, type SnapPeriod, type SnapPop } from "./demandShown";
import { disturbed, editedStations, fareOf, faresMoved, lastNet, nodeMap, NONE, RUN_SHIFT_MIN, WINDOW_EDIT_MIN } from "./demandWorkerNet";
import { jobTools, type JobCtx } from "./demandWorkerTools";
import { boards, boardsOf, cities, CITY_ORDER, cityOn, everyday, held, heldQ, keptIn, marketFare, marketOn, passByRound, passPrior, popScales, putAsideCities, sendMessage, shownIntact, sumsDays, sumsNow, trail, viewOf, windowShown, type FareOf, type JobCluster, type NetIds, type Population, type Reader, type SolveJob } from "./demandWorkerState";

/**
 * T-4220: copies of what this worker holds of the populations of `cs` whose figures are on screen, each period it holds,
 * with their buffers to transfer. Copies only: `keepTrails` puts a kept period's trail back and later solves read
 * `boardsOf`. Past `SNAP_MAX_BYTES` it stops (`over`, `bytes` where it stopped).
 */
export function snapPops(cs: JobCluster[]): { pops: SnapPop[]; transfer: ArrayBuffer[]; bytes: number; over: boolean } {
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
export function holdSnap(gen: number, shown: AsideShown) {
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
export function planAside(msg: Extract<ToDemand, { kind: "aside" }>): { answer: AsideAnswer; clusters: AsideCluster[] } {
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
export async function sideJob(job: SolveJob & { aside: NonNullable<SolveJob["aside"]> }): Promise<void> {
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
  putAsideCities(new Set(level.keys()));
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
    putAsideCities(new Set());
    // (solved against stand-ins: never a period a later set-up keeps, nor a cluster a question reads)
    for (const p of real.values()) { held.delete(p); heldQ.delete(p); disturbed(p); }
  }
  end(answer, { sums });
}
