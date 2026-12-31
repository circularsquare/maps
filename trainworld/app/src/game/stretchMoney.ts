// T-2420 (design notes/T-2411.md): money by stretch of track, for the Profit track display. On the day
// shown, each running rail line's money is placed on its path, each amount spread evenly over a span of
// edges (T-6169: a span may start or end partway along an edge, where a stop stands inside it):
// - fares: the per-km part (and demand's bent-curve extra) and the line's base fares (its T-2104 share)
//   all by the paid passenger-km on each stretch between stops, both directions, as `incomeFor` charges
//   the per-km part (T-2440: a line's form of spreading each trip's fare over the km it rides);
// - running trains: the line's running cost a day (`lineRunningADay`) by length,
//   between its first and last stop;
// - upkeep: what the line's trains pay towards the track (`lineWearADay`) by length as their running cost; each edge's flat part split between the lines on it by trains a day, as `line_upkeep_periods` does, over the
//   whole edge; each station's flat part split so between the lines stopping there, then half to the stretch
//   on each side; what a line's own riders cost at a station (`useByStop`) wholly to that line, on the same
//   stretches.
// So a line's edges sum to its fares on that day and its upkeep share. Track no running line uses keeps
// its own upkeep, and what stands in an inactive city has none (T-7505). Construction and trains bought are left out, as in the Cities tab.
//
// A track stretch, what the colour and the hover cover, runs between stations (one inside a piece of
// track too), junctions and track ends; it takes each amount placed on it by its share of the amount's
// span, and is coloured by its fares over its costs (running trains and upkeep).
//
// Bus and ferry money belongs on the route between stops. Busway shares follow the route's
// upkeep by length, so the busway itself carries no second charge. Ferries split port upkeep
// between the adjacent stretches. Buses pay no share of a station's flat upkeep, only for their riders at bus stations.

import { run0Stop, runsFit, runsOf, stretchIndex } from "./lineRuns";
import { computed, signal } from "@preact/signals";
import { demandView, lineFiguresIn, lineLoadsFor, type DemandView } from "./demand";
import { faresOf, type Fares } from "./fareCurve";
import { lineFares } from "./fareInEffect";
import { lineRunningADay, lineWearADay } from "./profitEstimate";
import { baseTrips, fareMulOf, lineGeo, moneyTerms, moneyWorld, scalesOf, useByStop, type MoneyTerms } from "./money";
import { trainsADay } from "./periods";
import { busUpkeepHere, edgeUpkeepHere, lineRunFactor, lineUpkeepFactor, nodeUpkeepHere } from "./regionMoney";
import { zonesLoaded } from "./zones";
import { stopsById, world } from "./world";
import { ROW } from "../map/runRows";
import type { LineInput, WorldView } from "./types";

/** US$ a day. */
export interface Money3 { fares: number; running: number; upkeep: number }
export interface StretchFigures extends Money3 {
  /** its km */
  km: number;
  /** no running line uses it */
  bare: boolean;
  /** a running line on it has no demand figures for its stops yet */
  noFigures: boolean;
}
export interface StretchMoney {
  /** by edge id: the money placed on it, each line's part by line id */
  edges: Map<number, { all: Money3; lines: Map<string, Money3> }>;
  /** the track stretches */
  stretches: StretchFigures[];
  /** the stretch `m` metres along edge `edge` from its end a; undefined off built track */
  stretchAt(edge: number, m: number): StretchFigures | undefined;
  /** its first `edgeN` values by edge id: the edge's stretch's fares over its costs, `NO_PROFIT` for blueprint track,
   * stretches with no figures yet and ids with no edge; an edge holding more than one stretch (a station inside it)
   * minus the index its parts follow at: how many, where each later one starts (a share of the edge's length from
   * its end a), then each one's fares over costs */
  ratio: Float32Array;
  edgeN: number;
  /** T-2452: per running bus or ferry line's number, each stretch between its stops (run 0's order):
   * its figures (`bare`: no vehicles run), and its fares over costs (`NO_PROFIT` where none) */
  buses: Map<number, { stretches: StretchFigures[]; ratio: Float32Array }>;
}
/** What `perKm` holds where there is no figure. */
export const NO_PROFIT = 1e30;
/** The ratio of fares to costs where there are fares and no costs. */
const FREE_RATIO = 1000;

const zero = (): Money3 => ({ fares: 0, running: 0, upkeep: 0 });

// Each new view costs a whole network count in Profit. Keep the first deadline even
// when results arrive too often for the quiet timer to fire.
export const profitDemand = signal<DemandView | null>(null);
let quiet: number | undefined, deadline: number | undefined;
function publishProfitDemand() {
  clearTimeout(quiet);
  clearTimeout(deadline);
  deadline = undefined;
  profitDemand.value = demandView.peek();
}
demandView.subscribe(view => {
  if (!view || view.day !== profitDemand.peek()?.day) return publishProfitDemand();
  clearTimeout(quiet);
  quiet = setTimeout(publishProfitDemand, 500);
  deadline ??= setTimeout(publishProfitDemand, 3000);
});

let memo: { shape: WorldView; t: MoneyTerms; dv: WeakRef<DemandView>; run: string; out: StretchMoney } | null = null;
/** Money by edge and stretch on the day shown; null until demand has an answer. Redone when the
 * network (`moneyWorld`), the fares, the day's demand or a line's trains change, not on every state. */
export const stretchMoney = computed<StretchMoney | null>(() => {
  const shape = moneyWorld.value, w = world.value, t = moneyTerms.value, dv = profitDemand.value;
  if (!shape || !w || !t || !dv) return null;
  let run = String(zonesLoaded.value); // boundaries arriving re-place the edges and stations
  for (const l of w.save.lines) run += `|${l.tphP.join()},${l.runCost.join()},${lineRunFactor(l.num)},${lineUpkeepFactor(l.num)}`;
  for (const e of w.edges) if (e.built) run += `,${e.id}`;
  if (memo && memo.shape === shape && memo.t === t && memo.dv.deref() === dv && memo.run === run) return memo.out;
  const out = stretchMoneyOf(w, t, dv, shape);
  memo = { shape, t, dv: new WeakRef(dv), run, out };
  return out;
});

/** `shape`: the same network as `moneyWorld` holds it, for the fare figures' caches (`lineGeo`). */
export function stretchMoneyOf(w: WorldView, t: MoneyTerms, dv: DemandView, shape = w): StretchMoney {
  const E = t.economy;
  const byId = stopsById(shape);
  const edgeById = new Map(w.edges.map((e) => [e.id, e]));
  /** every amount placed, each on its span of an edge */
  const spans: Span[] = [];
  /** a whole edge's span for a line's share of its upkeep */
  const whole = (edge: number, line: string): Span => {
    const s: Span = { edge, from: 0, to: edgeById.get(edge)?.lengthM ?? 0, line, m: zero() };
    spans.push(s);
    return s;
  };
  // trains a day of each running line, the weight `line_upkeep_periods` splits shared upkeep by
  const weight = new Map<string, number>();
  for (const l of w.save.lines) {
    if (w.lineStats[l.id]?.status !== "running") continue;
    weight.set(l.id, trainsADay(l.tphP));
  }
  /** running rail lines with no demand figures for their stops yet (the game loading, a new line) */
  const dark = new Set<string>();
  const based = baseTrips(shape, dv, t.fares, "stretches");
  const curves = new Map<Fares, Fares>();
  /** per rail line placed: each stretch between stops, its spans */
  const placed = new Map<string, Span[][]>();
  /** T-3403: per rail line whose way back takes other track (a flyover's other leg), each stretch of run 1 */
  const placedBack = new Map<string, Span[][]>();
  /** per bus or ferry line placed, its stretches' figures */
  const busFigs = new Map<string, { figs: StretchFigures[]; running: number; upkeep: number }>();
  /** a line's riders for the stops it has now: the shown ones, or while demand solves an edit the old ones carried
   * onto the new stops (as the line's own displays do), so an edited line keeps its colour; undefined with none */
  const shapeLines = new Map(shape.save.lines.map(l => [l.id, l]));
  const ridersOf = (id: string, stops: string[], back?: number) => {
    const d = dv.lines.get(id);
    if (!d || stops.length < 2) return undefined;
    if (lineFiguresIn(dv, id, stops.length, back)) return d;
    const loads = lineLoadsFor(dv, id, "all", stops, undefined, back);
    return loads?.length ? { ...d, loads } : undefined;
  };
  for (const l of w.save.lines) {
    const st = w.lineStats[l.id], n = l.stops.length;
    if (!st || st.status !== "running" || n < 2) continue;
    const dm = ridersOf(l.id, l.stops, st.backRun?.length);
    let pieces: Span[][] | null = null;
    let figs: StretchFigures[] | null = null;
    if (st.bus) {
      const s0 = st.stopS[0];
      if (s0?.length !== n) continue;
      const wt = weight.get(l.id) ?? 0;
      figs = Array.from({ length: n - 1 }, (_, j) => ({ fares: 0, running: 0, upkeep: 0, km: Math.abs(s0[j + 1] - s0[j]) / 1000, bare: !(wt > 0), noFigures: !dm }));
      const upkeep = st.bus.built && !st.bus.ferry && wt > 0 ? busUpkeepHere(w, l.id, t) : 0;
      busFigs.set(l.id, { figs, running: lineRunningADay(l), upkeep });
    } else {
      const rr = st.runRows;
      pieces = rr ? runSpans(l, rr.own, edgeById, spans) : null;
      if (!pieces) continue;
      placed.set(l.id, pieces);
      const back = rr!.back.length && !st.oneWay ? runSpans(l, rr!.back, edgeById, spans, st.backRun?.length) : null;
      if (back) placedBack.set(l.id, back);
      if (!dm) dark.add(l.id);
      // running trains by length between its stops
      const runDay = lineRunningADay(l), wear = lineWearADay(l, st);
      spread((back ? pieces.concat(back) : pieces).flat(), (s, sh) => {
        s.m.running += runDay * sh;
        s.m.upkeep += wear * sh;
      });
    }
    // fares, as `incomeFor` charges them, by stretch
    if (!dm || !runsFit(n, st)) continue;
    const sl = shapeLines.get(l.id) ?? l;
    const g = lineGeo(shape, sl, byId), km = g.km;
    const lf = lineFares(dm, t.fares);
    let f = curves.get(lf);
    if (!f) curves.set(lf, (f = faresOf(lf, lf)));
    const { from } = scalesOf(g, sl, byId, lf);
    const pk = new Array<number>(n - 1).fill(0), pkBack = new Array<number>((st.backRun?.length ?? n) - 1).fill(0);
    const backPieces = placedBack.get(l.id);
    const split = stretchIndex(n, 1, 0);
    for (const seg of dm.loads) {
      if (seg.length !== km.length) continue;
      for (let j = 0; j < seg.length; j++) {
        const riders = seg[j] * km[j] * from[j];
        if (j < split) pk[j] += riders;
        else {
          const m = j - split;
          pkBack[m] += riders;
          // Keep mirrored lines' original summation order, including when the two runs use different tracks.
          if (!st.backRun) pk[run0Stop(l.stops, undefined, m + 1)] += riders;
        }
      }
    }
    let pkAll = 0;
    for (const v of pk) pkAll += v;
    if (st.backRun) for (const v of pkBack) pkAll += v;
    if (!(pkAll > 0)) continue;
    const fx = dm.fareX?.reduce((a, b) => a + b, 0) ?? 0;
    const mul = fareMulOf(l.id, st, lf);
    const base = E * f.base * (based.get(l.id) ?? 0);
    const fareOf = (riders: number) => E * (mul * f.perKm * riders + fx * riders / pkAll) + base * riders / pkAll;
    const place = (rows: Span[][], paid: number[]) => {
      for (let j = 0; j < paid.length; j++) {
        const fare = fareOf(paid[j]);
        spread(rows[j], (p, sh) => (p.m.fares += fare * sh));
      }
    };
    if (figs) {
      for (let j = 0; j < pk.length; j++) figs[j].fares += fareOf(pk[j]);
    } else {
      if (backPieces && !st.backRun) {
        for (let j = 0; j < pk.length; j++) pk[j] -= pkBack[run0Stop(l.stops, undefined, j + 1)];
      }
      place(pieces!, pk);
      if (backPieces) place(backPieces, pkBack);
      else if (st.backRun) {
        const fare = fareOf(pkBack.reduce((a, b) => a + b, 0));
        spread(pieces!.flat(), (p, sh) => (p.m.fares += fare * sh));
      }
    }
  }
  // the lines whose way back takes an edge their path does not
  const backLines = new Map<number, string[]>();
  for (const l of w.save.lines) {
    const st = w.lineStats[l.id];
    if (!st?.back?.length || st.status !== "running" || st.oneWay || !placedBack.has(l.id)) continue;
    const own = new Set(st.path.map((p) => p >> 1));
    for (const e of new Set(st.back.map((p) => p >> 1))) if (!own.has(e)) backLines.set(e, [...(backLines.get(e) ?? []), l.id]);
  }
  const paidBusways = new Set<number>();
  const bareUpkeep = new Map<number, number>();
  for (const e of w.edges) {
    const u = edgeUpkeepHere(w, e, t);
    if (!(u > 0)) continue;
    let total = 0;
    const lines = backLines.has(e.id) ? [...e.lines, ...backLines.get(e.id)!.filter((id) => !e.lines.includes(id))] : e.lines;
    for (const id of lines) total += weight.get(id) ?? 0;
    if (total > 0) {
      for (const id of lines) {
        const wt = weight.get(id) ?? 0;
        if (!(wt > 0)) continue;
        const part = u * wt / total;
        if (e.kind === 4) {
          paidBusways.add(e.id);
          const bus = busFigs.get(id);
          if (bus) bus.upkeep += part;
        } else whole(e.id, id).m.upkeep += part;
      }
    } else bareUpkeep.set(e.id, u);
  }
  for (const { figs, running, upkeep } of busFigs.values()) {
    const km = figs.reduce((sum, f) => sum + f.km, 0);
    if (km > 0) for (const f of figs) {
      f.running = running * f.km / km;
      f.upkeep = upkeep * f.km / km;
    }
  }
  /** a line's upkeep at stop `k` of the run `rows` (or `figs`) is of: half to the stretch on each side; to the whole line
   * where that run has no stretches of its own or the stop is no longer on it */
  const beside = (id: string, rows: Span[][] | undefined, k: number, amount: number) => {
    const pieces = placed.get(id), figs = busFigs.get(id)?.figs, count = (figs ?? rows)?.length ?? 0;
    const sides = [k - 1, k].filter((x) => x >= 0 && x < count);
    if (figs) {
      const km = figs.reduce((sum, f) => sum + f.km, 0);
      if (sides.length) for (const x of sides) figs[x].upkeep += amount / sides.length;
      else if (km > 0) for (const f of figs) f.upkeep += amount * f.km / km;
    } else if (sides.length) for (const x of sides) spread(rows![x], (p, sh) => (p.m.upkeep += amount / sides.length * sh));
    else if (pieces) spread(pieces.flat(), (p, sh) => (p.m.upkeep += amount * sh));
  };
  for (const l of w.save.lines) {
    const n = l.stops.length, runs = runsOf(l.stops, w.lineStats[l.id]);
    for (const { id, k, per } of useByStop(shape, shapeLines.get(l.id) ?? l, dv.lines.get(l.id), t, byId)) {
      const at = runs[k] === id ? k : runs.indexOf(id), back = at >= n;
      beside(l.id, back ? placedBack.get(l.id) : placed.get(l.id), !back ? at : busFigs.has(l.id) ? -1 : at - n, E * per.reduce((a, v) => a + v, 0));
    }
  }
  // each built station's flat part between the running lines stopping there, a line's part beside it
  const stopping = new Map<string, { l: LineInput; k: number }[]>();
  for (const l of w.save.lines) {
    if (!(weight.get(l.id)! > 0)) continue;
    // a bus pays no share of the flat part of the stations it stops at, as `line_upkeep_periods` has it (its stops are not the network's)
    const bus = w.lineStats[l.id]?.bus;
    if (bus && !bus.ferry) continue;
    l.stops.forEach((s, k) => {
      const v = stopping.get(s);
      if (v) v.push({ l, k });
      else stopping.set(s, [{ l, k }]);
    });
  }
  for (const s of w.save.stations) {
    if (!s.built) continue;
    const on = stopping.get(s.id);
    if (!on) continue;
    const u = nodeUpkeepHere(t, s);
    let total = 0;
    for (const { l } of on) total += weight.get(l.id)!;
    for (const { l, k } of on) beside(l.id, placed.get(l.id), k, u * weight.get(l.id)! / total);
  }
  const edges: StretchMoney["edges"] = new Map();
  const on = new Map<number, Span[]>();
  for (const s of spans) {
    let e = edges.get(s.edge);
    if (!e) edges.set(s.edge, (e = { all: zero(), lines: new Map() }));
    let p = e.lines.get(s.line);
    if (!p) e.lines.set(s.line, (p = zero()));
    add(p, s.m, 1);
    add(e.all, s.m, 1);
    const v = on.get(s.edge);
    if (v) v.push(s);
    else on.set(s.edge, [s]);
  }
  // track stretches: each part of an edge takes the amounts whose spans it overlaps, by its share of each
  const stretches: StretchFigures[] = [];
  const parted: Parted = new Map();
  const { chains, cuts } = trackStretches(w);
  for (const chain of chains) {
    const fig: StretchFigures = { fares: 0, running: 0, upkeep: 0, km: 0, bare: true, noFigures: false };
    for (const p of chain) {
      const len = p.to - p.from, L = edgeById.get(p.edge)?.lengthM ?? 0;
      for (const s of on.get(p.edge) ?? []) {
        // (a span with no length is on an edge with none, of one part)
        const sl = s.to - s.from, sh = sl > 0 ? (Math.min(p.to, s.to) - Math.max(p.from, s.from)) / sl : 1;
        if (!(sh > 0)) continue;
        add(fig, s.m, sh);
        if ((weight.get(s.line) ?? 0) > 0) fig.bare = false;
        if (dark.has(s.line)) fig.noFigures = true;
      }
      if (paidBusways.has(p.edge)) fig.bare = false;
      if (L > 0) fig.upkeep += (bareUpkeep.get(p.edge) ?? 0) * len / L;
      fig.km += len / 1000;
      let q = parted.get(p.edge);
      if (!q) parted.set(p.edge, (q = { cuts: cuts.get(p.edge) ?? [], figs: [] }));
      q.figs[p.k] = fig;
    }
    stretches.push(fig);
  }
  // each edge's fares over costs, an edge of more than one stretch its parts after the ids
  let edgeN = 0;
  for (const e of w.edges) edgeN = Math.max(edgeN, e.id + 1);
  const head = new Float32Array(edgeN).fill(NO_PROFIT), tail: number[] = [];
  for (const [edge, q] of parted) {
    if (!q.cuts.length) { head[edge] = ratioOf(q.figs[0]); continue; }
    const L = edgeById.get(edge)!.lengthM;
    head[edge] = -(edgeN + tail.length);
    tail.push(q.cuts.length + 1, ...q.cuts.map((c) => c / L));
    for (let k = 0; k <= q.cuts.length; k++) tail.push(q.figs[k] ? ratioOf(q.figs[k]) : NO_PROFIT);
  }
  const ratio = new Float32Array(edgeN + tail.length);
  ratio.set(head);
  ratio.set(tail, edgeN);
  const buses: StretchMoney["buses"] = new Map();
  for (const [id, { figs }] of busFigs) {
    const r = new Float32Array(figs.length).fill(NO_PROFIT);
    figs.forEach((f, j) => (r[j] = ratioOf(f)));
    buses.set(Number(id), { stretches: figs, ratio: r });
  }
  return { edges, stretches, stretchAt: stretchIn(parted), ratio, edgeN, buses };
}

type Parted = Map<number, { cuts: number[]; figs: StretchFigures[] }>;
/** `StretchMoney.stretchAt` (made out here: a function made in `stretchMoneyOf` would keep the demand view it reads) */
const stretchIn = (parted: Parted): StretchMoney["stretchAt"] => (edge, m) => {
  const q = parted.get(edge);
  if (!q) return undefined;
  let k = 0;
  while (k < q.cuts.length && m >= q.cuts[k]) k++;
  return q.figs[k];
};

/** An amount placed on a line's span of an edge, metres from its end a. */
interface Span { edge: number; from: number; to: number; line: string; m: Money3 }

/** `to` += `v` x `k` */
function add(to: Money3, v: Money3, k: number) {
  to.fares += v.fares * k;
  to.running += v.running * k;
  to.upkeep += v.upkeep * k;
}

/** A stretch's fares over its costs, as its colour takes it. */
function ratioOf(f: StretchFigures): number {
  const costs = f.running + f.upkeep;
  return f.noFigures ? NO_PROFIT : costs > 0 ? f.fares / costs : f.fares > 0 ? FREE_RATIO : NO_PROFIT;
}

/** A line's stretches between stops on one run, from the sim's rows for it (`LineStats.runRows`, each a window of a piece
 * and the stretch it is in, so a run starting, ending or reversing at a station inside a piece covers only its part):
 * each stretch's spans of edges, added to `into` too; null when an edge is missing or the run has no rows. */
function runSpans(l: LineInput, rows: readonly number[], edgeById: Map<number, { lengthM: number }>, into: Span[], n = l.stops.length): Span[][] | null {
  const out: Span[][] = Array.from({ length: n - 1 }, () => []);
  let any = false;
  for (let i = 0; i + ROW <= rows.length; i += ROW) {
    const e = edgeById.get(rows[i]), w0 = rows[i + 2], w1 = rows[i + 3], k = rows[i + 5];
    if (!e) return null;
    if (!(k >= 0 && k < n - 1 && w1 > w0)) continue;
    out[k].push({ edge: rows[i], from: w0 * e.lengthM, to: w1 * e.lengthM, line: l.id, m: zero() });
    any = true;
  }
  if (!any) return null;
  for (const v of out) for (const s of v) into.push(s);
  return out;
}

/** `f` for each span of a stretch with its share of the stretch's metres. */
function spread(piece: Span[], f: (s: Span, share: number) => void) {
  let total = 0;
  for (const s of piece) total += s.to - s.from;
  if (total > 0) for (const s of piece) f(s, (s.to - s.from) / total);
}

/** A part of an edge in a track stretch, metres from its end a; `k` its place among the edge's parts. */
interface Part { edge: number; from: number; to: number; k: number }

/** Built track in stretches between stations, junctions and track ends (a crossover's diagonal is one of its own,
 * between the junctions at its ends); a station inside a piece (`TrackNode.anchor`) cuts it there. With, by edge, the
 * metres from its end a it is cut at. */
function trackStretches(w: WorldView): { chains: Part[][]; cuts: Map<number, number[]> } {
  const at = new Map<number, WorldView["edges"]>();
  const built = w.edges.filter((e) => e.built);
  for (const e of built) for (const nd of [e.a, e.b]) {
    const v = at.get(nd);
    if (v) v.push(e);
    else at.set(nd, [e]);
  }
  const lengthOf = new Map(built.map((e) => [e.id, e.lengthM]));
  const cuts = new Map<number, number[]>();
  for (const n of w.nodes.values()) {
    if (n.anchor === undefined || n.anchorM === undefined || !n.platform) continue;
    const L = lengthOf.get(n.anchor);
    if (L === undefined || !(n.anchorM > 0 && n.anchorM < L)) continue;
    const v = cuts.get(n.anchor);
    if (v) v.push(n.anchorM);
    else cuts.set(n.anchor, [n.anchorM]);
  }
  for (const [e, v] of cuts) cuts.set(e, v.sort((x, y) => x - y).filter((m, k) => k === 0 || m > v[k - 1]));
  const through = (nd: number) => {
    const node = w.nodes.get(nd);
    return !!node && !node.platform && at.get(nd)?.length === 2;
  };
  /** the part of edge `e` that ends at its node `nd`: all of it where nothing cuts it */
  const endPart = (e: WorldView["edges"][number], nd: number): Part => {
    const c = cuts.get(e.id);
    return !c ? { edge: e.id, from: 0, to: e.lengthM, k: 0 } : nd === e.a ? { edge: e.id, from: 0, to: c[0], k: 0 } : { edge: e.id, from: c[c.length - 1], to: e.lengthM, k: c.length };
  };
  // (an edge cut is seen by its two end parts, 2 id and 2 id + 1; one not cut by 2 id)
  const seen = new Set<number>(), chains: Part[][] = [];
  const keyOf = (e: WorldView["edges"][number], nd: number) => 2 * e.id + (cuts.has(e.id) && nd !== e.a ? 1 : 0);
  /** the chain carried on from edge `e` through its node `nd` */
  const walk = (chain: Part[], e: WorldView["edges"][number], nd: number) => {
    while (through(nd)) {
      const next = at.get(nd)!.find((x) => x !== e)!;
      if (seen.has(keyOf(next, nd))) break;
      seen.add(keyOf(next, nd));
      chain.push(endPart(next, nd));
      if (cuts.has(next.id)) break;
      nd = next.a === nd ? next.b : next.a;
      e = next;
    }
  };
  for (const e0 of built) {
    const c = cuts.get(e0.id);
    for (const nd of c ? [e0.a, e0.b] : [e0.a]) {
      if (seen.has(keyOf(e0, nd))) continue;
      seen.add(keyOf(e0, nd));
      const chain = [endPart(e0, nd)];
      if (c) walk(chain, e0, nd);
      else { walk(chain, e0, e0.a); walk(chain, e0, e0.b); }
      chains.push(chain);
    }
    if (c) for (let k = 1; k < c.length; k++) chains.push([{ edge: e0.id, from: c[k - 1], to: c[k], k }]);
  }
  return { chains, cuts };
}
