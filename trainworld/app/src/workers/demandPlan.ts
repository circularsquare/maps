/**
 * T-3373 B: which solving workers hold which populations, and which holder solves each period
 * (notes/T-3373-B-plan.md "What is copied today, and what B changes"). Pure, with no imports, so a
 * check loads it in Node (`checks/t3373-plan.mjs`). The game uses `Holding` under `?split=1`; `planHolding` not yet.
 *
 * A unit is what is held together: a city's commutes with its everyday layer (they share their
 * cells), or the market (every cluster's part shares one composition). Today's pool is the plan
 * that holds every unit on every worker (`everywhere`); stage A's is one worker.
 */

/** the market's unit: every zone's market pack, one composition */
export const MARKET_UNIT = "market";
/** the market's share of a load's passes before any are measured (stage 1 measured 23-65%) */
const MARKET_SHARE = 0.4;
/** relative cost of the five periods (morning, midday, afternoon, evening, night; T-1607, one copy shared with demandClient.ts) */
export const PERIOD_COST: readonly number[] = [126, 125, 120, 120, 67];
const PERIOD_COST_SUM = PERIOD_COST.reduce((a, b) => a + b, 0);

/** T-3373 B stage 8: per-population measured costs kept in the save header (`[p0..p4 pass ms, open ms?, mem MB?]`; mem
 * is a copy's whole bytes, held and working). Each saved period is at least 1 ms. */
export type SavedCosts = Record<string, number[]>;

export function wholeRow(row: readonly number[]): boolean {
  return row.length === PERIOD_COST.length && PERIOD_COST.every((_, q) => Number.isFinite(row[q]) && row[q] > 0);
}

/** T-3373 B stage 8: a unit's holder diff from a plan or re-deal */
export interface RedealChange { unit: string; remove: number[]; add: number[] }
/** Opening a pack measures only `held`. Keep the whole `copy` from the save or solve because
 * Belgrade holds just 6 MB but needs another 640-670 MB on each worker solving it. */
export interface UnitMeasure { cost?: number[]; open?: number; held?: number; copy?: number }

/**
 * T-3373 B (`?split=1`): the page's holding plan. Each unit has one or more solving holders (`holders`) and a
 * per-period solver array (`solver`, length 5, each one of its holders). Stage 8 adds dominant-city / market copies
 * via `planHolding`, measured costs/memory/opening (seeded from the save header), and between-solve re-dealing.
 */
export class Holding {
  private of = new Map<string, number[]>();
  private solverMap = new Map<string, number[]>();
  /** per unit an edit left off `solverMap` (`evenOut`), the worker holding each period */
  private moved = new Map<string, number[]>();
  private cost = new Map<string, number>();
  private memEst = new Map<string, number>();
  private measured = new Map<string, UnitMeasure>();
  capped = false;
  private n: number;
  constructor(n: number) { this.n = n; }
  get workers() { return this.n; }
  private marketAt() { return this.n - 1; }

  /** T-3373 B stage 8: seed measured per-population costs from a save header (`demandCosts`), before packs open */
  seed(saved: SavedCosts | null | undefined) {
    this.measured.clear();
    if (!saved) return;
    for (const [id, v] of Object.entries(saved)) {
      if (!Array.isArray(v)) continue;
      const cost = v.slice(0, PERIOD_COST.length);
      if (!wholeRow(cost)) continue;
      const open = v.length >= 6 && Number.isFinite(v[5]) && v[5] >= 0 ? v[5] : undefined;
      const copy = v.length >= 7 && Number.isFinite(v[6]) && v[6] > 0 ? v[6] * 2 ** 20 : undefined;
      this.measured.set(id, { cost, open, copy });
    }
  }

  /** T-3373 B stage 8: record measured pass ms per period, open ms, or memory bytes for a unit */
  noteMeasured(unit: string, data: { cost?: readonly number[]; mem?: number; open?: number }) {
    const cur = this.measured.get(unit) ?? {};
    if (data.cost && wholeRow(data.cost)) cur.cost = data.cost.slice();
    if (data.mem !== undefined && Number.isFinite(data.mem) && data.mem > 0) cur.held = data.mem;
    if (data.open !== undefined && Number.isFinite(data.open) && data.open >= 0) cur.open = data.open;
    this.measured.set(unit, cur);
  }

  /** each solving worker's working bytes in its last solve (`work[w]`). A pass's tables are freed before the next, so
   * a worker's peak is its costliest pass's: it goes to the unit with the costliest period there, the others solved
   * there take none from it, and a unit keeps the most any worker gave it */
  noteWork(work: readonly number[]) {
    const top = new Array<string>(this.n).fill(""), most = new Map<string, number>();
    const solved = [...this.solverMap].filter(([unit]) => this.measured.get(unit)?.cost);
    const passes = solved.flatMap(([unit, sv]) => this.measured.get(unit)!.cost!.map((ms, q) => ({ ms, unit, w: (this.moved.get(unit) ?? sv)[q] })));
    // cheapest first, so each worker ends at its costliest pass's unit
    for (const p of passes.sort((a, b) => a.ms - b.ms)) top[p.w] = p.unit;
    top.forEach((unit, w) => most.set(unit, Math.max(most.get(unit) ?? 0, work[w] ?? 0)));
    for (const [unit] of solved) {
      const m = this.measured.get(unit)!;
      const bytes = (m.held ?? this.memEst.get(unit) ?? 0) + (most.get(unit) ?? 0);
      if (bytes > 0) m.copy = bytes;
    }
  }

  private unsized(m?: UnitMeasure) { return this.capped && m?.copy === undefined ? { unsized: Infinity } : {}; }

  private copyBytes(unit: string, fallback: number | undefined): number {
    const m = this.measured.get(unit);
    return m?.copy ?? m?.held ?? fallback ?? this.memEst.get(unit) ?? 0;
  }

  /** T-3373 B stage 8: measured costs for all placed units, compact integer form for the save header */
  savedCosts(): SavedCosts {
    const out: SavedCosts = {};
    for (const unit of this.of.keys()) {
      const m = this.measured.get(unit);
      if (!m?.cost) continue;
      const row = m.cost.map((x) => Math.max(1, Math.round(x)));
      const open = m.open !== undefined ? Math.max(0, Math.round(m.open)) : 0;
      const memMB = Math.round((m.copy ?? 0) / 2 ** 20);
      if (memMB > 0) row.push(open, memMB);
      else if (open > 0) row.push(open);
      out[unit] = row;
    }
    return out;
  }

  /** Build `PlanUnit[]` for `planHolding` from placed (or given) units, blending measured ms with fallback trips */
  private buildUnits(specs: readonly { id: string; trips?: number; mem?: number }[]): PlanUnit[] {
    let measMs = 0, measTrips = 0;
    for (const s of specs) {
      if (s.id === MARKET_UNIT) continue;
      const m = this.measured.get(s.id)?.cost, t = s.trips ?? this.cost.get(s.id) ?? 1;
      if (m && t > 0) { measMs += sum(m); measTrips += t; }
    }
    const msPerTrip = measTrips > 0 ? measMs / measTrips : 1;
    let totalCityCost = 0;
    const out: PlanUnit[] = [];
    for (const s of specs) {
      if (s.id === MARKET_UNIT) continue;
      const m = this.measured.get(s.id);
      const t = Math.max(1, s.trips ?? this.cost.get(s.id) ?? 1);
      const known = !!m?.cost;
      const cost = m?.cost?.slice() ?? PERIOD_COST.map((w) => (t * msPerTrip * w) / PERIOD_COST_SUM);
      totalCityCost += sum(cost);
      const mem = this.copyBytes(s.id, s.mem);
      out.push({ id: s.id, cost, mem, ...(m?.open !== undefined ? { open: m.open } : {}), ...(known ? {} : { guess: true }), ...this.unsized(m) });
    }
    const mkt = specs.find((s) => s.id === MARKET_UNIT);
    if (mkt) {
      const m = this.measured.get(MARKET_UNIT);
      const known = !!m?.cost;
      const estTotal = totalCityCost > 0 ? (totalCityCost * MARKET_SHARE) / (1 - MARKET_SHARE) : msPerTrip;
      const cost = m?.cost?.slice() ?? PERIOD_COST.map((w) => (estTotal * w) / PERIOD_COST_SUM);
      const mem = this.copyBytes(MARKET_UNIT, mkt.mem);
      out.push({ id: MARKET_UNIT, cost, mem, ...(m?.open !== undefined ? { open: m.open } : {}), ...(known ? {} : { guess: true }), ...this.unsized(m) });
    }
    return out;
  }

  /** each worker's load as placed, using measured costs when known else fallback trips (market counted at MARKET_SHARE before placed) */
  loads(): number[] {
    const load = new Array<number>(this.n).fill(0);
    const hasMeasured = [...this.of.keys()].some((u) => !!this.measured.get(u)?.cost);
    if (hasMeasured) {
      const specs = [...this.of.keys()].map((id) => ({ id }));
      const units = this.buildUnits(specs);
      for (const u of units) {
        const sv = this.solverMap.get(u.id)!;
        u.cost.forEach((ms, q) => { load[sv[q]] += ms; });
      }
      return load;
    }
    let cities = 0;
    for (const [u, hs] of this.of) {
      if (u === MARKET_UNIT) continue;
      const c = this.cost.get(u) ?? 0;
      cities += c;
      if (hs.length === 1) load[hs[0]] += c;
      else {
        const sv = this.solverMap.get(u)!;
        for (let q = 0; q < PERIOD_COST.length; q++) load[sv[q]] += (c * PERIOD_COST[q]) / PERIOD_COST_SUM;
      }
    }
    const mktCost = (cities * MARKET_SHARE) / (1 - MARKET_SHARE);
    const mhs = this.of.get(MARKET_UNIT);
    if (!mhs) load[this.marketAt()] += mktCost;
    else if (mhs.length === 1) load[mhs[0]] += mktCost;
    else {
      const sv = this.solverMap.get(MARKET_UNIT)!;
      for (let q = 0; q < PERIOD_COST.length; q++) load[sv[q]] += (mktCost * PERIOD_COST[q]) / PERIOD_COST_SUM;
    }
    return load;
  }

  /** ratio of the busiest worker's load to the even share (1 when balanced or single-worker) */
  imbalance(): number {
    if (this.n <= 1 || !this.of.size) return 1;
    const load = this.loads(), mean = sum(load) / this.n;
    return mean > 0 ? Math.max(...load) / mean : 1;
  }

  private place(unit: string, cost: number, among: number): number {
    if (unit === MARKET_UNIT) return among - 1;
    const load = this.loads().slice(0, among), k = MARKET_SHARE / (1 - MARKET_SHARE), mh = this.of.get(MARKET_UNIT)?.[0] ?? among - 1;
    const mktUnplaced = !this.of.has(MARKET_UNIT);
    let best = 0, bestLoad = Infinity;
    for (let w = 0; w < among; w++) {
      const l = load[w] + cost + (mktUnplaced && w === mh ? k * cost : 0);
      if (l < bestLoad - 1e-9) { best = w; bestLoad = l; }
    }
    return best;
  }

  /** `unit`'s solving holders (ascending), placed on the least loaded worker if it has none (`cost` worked out only then) */
  holders(unit: string, cost: () => number = () => 1, mem = 0): number[] {
    let hs = this.of.get(unit);
    if (!hs) {
      const c = Math.max(1, cost());
      this.cost.set(unit, c);
      if (mem > 0) this.memEst.set(unit, mem);
      const w = unit === MARKET_UNIT ? this.marketAt() : this.place(unit, c, this.n);
      hs = [w];
      this.of.set(unit, hs);
      this.solverMap.set(unit, PERIOD_COST.map(() => w));
    }
    return hs;
  }

  /** `unit`'s primary holder, placed now if it has none */
  holder(unit: string, cost = 1): number { return this.holders(unit, () => cost)[0]; }
  /** `unit`'s primary holder if placed, else undefined */
  placed(unit: string): number | undefined { return this.of.get(unit)?.[0]; }
  /** all solving holders of `unit` if placed, else undefined */
  placedHolders(unit: string): readonly number[] | undefined { return this.of.get(unit); }
  /** per-period solver array for `unit` if placed, else undefined */
  solver(unit: string): readonly number[] | undefined { return this.solverMap.get(unit); }
  /** the worker holding each of `unit`'s periods where an edit left them off `solver`, else undefined */
  now(unit: string): readonly number[] | undefined { return this.moved.get(unit); }
  /** where a solve of `units` leaves their periods: those off `solver` in `now`. A map from before a re-deal, naming
   * a worker that no longer holds the unit, is dropped */
  noteNow(units: readonly string[], now: Readonly<Record<string, number[]>>) {
    for (const u of units) {
      const at = now[u], hs = this.of.get(u);
      if (at && hs && at.every((w) => hs.includes(w))) this.moved.set(u, at);
      else this.moved.delete(u);
    }
  }

  /** forget a closed unit so it does not skew loads or a later re-deal (measured costs stay if it reopens) */
  drop(unit: string) {
    this.of.delete(unit);
    this.solverMap.delete(unit);
    this.moved.delete(unit);
    this.cost.delete(unit);
    this.memEst.delete(unit);
  }

  /** apply a `Plan`, its worker `w` renamed `to[w]` (`keepPlaced`), to `this.of` and `this.solverMap`, returning
   * holder diffs */
  private applyPlan(plan: Plan, n: number, to: readonly number[]): RedealChange[] {
    const prev = new Map(this.of);
    this.of.clear();
    this.solverMap.clear();
    this.moved.clear();
    this.n = n;
    for (const [id, hs] of Object.entries(plan.holders)) {
      this.of.set(id, hs.map((w) => to[w]).sort((a, b) => a - b));
      this.solverMap.set(id, plan.solver[id].map((w) => to[w]));
    }
    const changes: RedealChange[] = [];
    for (const [unit, next] of this.of) {
      const old = prev.get(unit) ?? [];
      const remove = old.filter((w) => !next.includes(w));
      const add = next.filter((w) => !old.includes(w));
      if (remove.length || add.length) changes.push({ unit, remove, add });
    }
    for (const [unit, old] of prev) {
      if (!this.of.has(unit) && old.length) changes.push({ unit, remove: old.slice(), add: [] });
    }
    return changes;
  }

  /**
   * T-3373 B stage 8: plan `specs` across `n` workers using `planHolding` (with copies of dominant cities / market
   * when room allows). Replaces current placements for those units and returns any holder changes.
   */
  planAll(specs: readonly { id: string; trips?: number; mem?: number }[], n: number, room: number, totalRoom = Infinity, periodsOf?: (w: number) => readonly number[]): RedealChange[] {
    for (const s of specs) {
      if (s.trips !== undefined) this.cost.set(s.id, Math.max(1, s.trips));
      if (s.mem !== undefined && s.mem > 0) this.memEst.set(s.id, s.mem);
    }
    const units = this.buildUnits(specs);
    const plan = planHolding({ units, workers: n, room, totalRoom }, periodsOf);
    return this.applyPlan(plan, n, keepPlaced(plan, units, this.of, n));
  }

  /** T-3373 B stage 8: re-deal all currently placed units across `n` workers using `planHolding` */
  redealPlan(n: number, room: number, totalRoom = Infinity, periodsOf?: (w: number) => readonly number[]): RedealChange[] {
    const specs = [...this.of.keys()].map((id) => ({ id }));
    if (!specs.length) { this.n = n; return []; }
    return this.planAll(specs, n, room, totalRoom, periodsOf);
  }

  /**
   * T-3373 B stage 8: between-solve re-deal. Only runs when the busiest worker is more than `threshold` (25%) over
   * the even share. A unit moved is downloaded and opened again (T-5434: the market's every pack and its drives),
   * so the new plan is adopted only when it shortens the busiest worker by at least 8% after paying that opening once.
   */
  maybeRedeal(room: number, totalRoom = Infinity, periodsOf?: (w: number) => readonly number[], threshold = 0.25): RedealChange[] | null {
    if (this.n <= 1 || !this.of.size || this.imbalance() <= 1 + threshold) return null;
    const units = this.buildUnits([...this.of.keys()].map((id) => ({ id })));
    const curMax = Math.max(...this.loads());
    const next = planHolding({ units, workers: this.n, room, totalRoom }, periodsOf);
    const to = keepPlaced(next, units, this.of, this.n);
    const opening = new Array<number>(this.n).fill(0);
    for (const u of units) {
      const was = this.of.get(u.id) ?? [];
      for (const w of next.holders[u.id] ?? []) if (!was.includes(to[w])) opening[w] += u.open ?? 0;
    }
    if (Math.max(...next.load) + Math.max(...opening) >= curMax * 0.92) return null;
    return this.applyPlan(next, this.n, to);
  }

  /** the pool is cut to `n`: holders `>= n` are dropped; units with surviving holders re-deal their periods over them,
   * and units with none are placed on the least loaded survivor. Returns holder changes. */
  shrinkPlan(n: number): RedealChange[] {
    const prev = new Map<string, number[]>([...this.of].map(([u, hs]) => [u, hs.slice()]));
    const orphans: string[] = [];
    this.moved.clear();
    this.n = n;
    for (const [u, hs] of [...this.of]) {
      const kept = hs.filter((w) => w < n);
      if (kept.length) {
        this.of.set(u, kept);
        if (kept.length !== hs.length) {
          const load = new Array<number>(n).fill(0);
          const sv = this.solverMap.get(u)!;
          const unit = this.buildUnits([{ id: u }])[0];
          const dealt = dealPeriods(unit, kept, load);
          for (let q = 0; q < sv.length; q++) sv[q] = dealt[q];
        }
      } else {
        this.of.delete(u);
        this.solverMap.delete(u);
        orphans.push(u);
      }
    }
    for (const u of orphans.sort((a, b) => (a === MARKET_UNIT ? -1 : b === MARKET_UNIT ? 1 : (this.cost.get(b) ?? 0) - (this.cost.get(a) ?? 0) || (a < b ? -1 : 1)))) {
      const w = u === MARKET_UNIT ? this.marketAt() : this.place(u, this.cost.get(u) ?? 1, n);
      this.of.set(u, [w]);
      this.solverMap.set(u, PERIOD_COST.map(() => w));
    }
    const changes: RedealChange[] = [];
    for (const [u, next] of this.of) {
      const old = prev.get(u) ?? [];
      const remove = old.filter((w) => !next.includes(w));
      const add = next.filter((w) => !old.includes(w));
      if (remove.length || add.length) changes.push({ unit: u, remove, add });
    }
    return changes;
  }

  /** the pool is cut to `n`: units held past it are placed again among the first `n` (returned); the rest stay */
  shrink(n: number): string[] {
    return this.shrinkPlan(n).filter((c) => c.add.length > 0).map((c) => c.unit);
  }

  /** deal every placed unit afresh among `n` workers (single-holder, costliest first, market on the last); returns those whose holder changed */
  redeal(n: number): { unit: string; from: number; to: number }[] {
    const prev = new Map<string, number>([...this.of].map(([u, hs]) => [u, hs[0]]));
    this.of.clear();
    this.solverMap.clear();
    this.moved.clear();
    this.n = n;
    const units = [...prev.keys()].sort((a, b) => (a === MARKET_UNIT ? -1 : b === MARKET_UNIT ? 1 : (this.cost.get(b) ?? 0) - (this.cost.get(a) ?? 0) || (a < b ? -1 : 1)));
    for (const u of units) {
      const w = u === MARKET_UNIT ? this.marketAt() : this.place(u, this.cost.get(u) ?? 1, n);
      this.of.set(u, [w]);
      this.solverMap.set(u, PERIOD_COST.map(() => w));
    }
    const moved: { unit: string; from: number; to: number }[] = [];
    for (const [u, from] of prev) {
      const to = this.of.get(u)![0];
      if (to !== from) moved.push({ unit: u, from, to });
    }
    return moved;
  }
}

export interface PlanUnit {
  /** a zone id, or "market" */
  id: string;
  /** ms per period of a whole solve (its passes over every crowding round) */
  cost: readonly number[];
  /** bytes it adds to a worker that holds it */
  mem: number;
  /** ms to open its packs on a worker (each holder opens it), before a load's solve can start */
  open?: number;
  /** `cost` is worked out from trips (`MARKET_SHARE` for the market), none of its passes measured */
  guess?: boolean;
  /** Infinity keeps Auto from copying a unit until a save or solve supplies a whole copy size. */
  unsized?: number;
}

export interface Plan {
  /** each unit's holders, ascending */
  holders: Record<string, number[]>;
  /** each unit's solving worker per period, one of its holders */
  solver: Record<string, number[]>;
  /** each worker's ms of passes */
  load: number[];
  /** each worker's bytes of units held */
  mem: number[];
  /** every worker within `room` */
  fits: boolean;
}

export interface PlanInput {
  units: readonly PlanUnit[];
  workers: number;
  /** bytes of units a worker may hold */
  room: number;
  /** bytes of units all workers together may hold (copies stop before crossing it; default Infinity) */
  totalRoom?: number;
  /** a copy is added while the busiest worker is over the even share by more than this */
  over?: number;
}

const sum = (a: readonly number[]) => a.reduce((s, x) => s + x, 0);
const extra = ({ unsized = 0 }: PlanUnit) => unsized;
const copyMem = (u: PlanUnit) => u.mem + extra(u);
const byCost =(a: PlanUnit, b: PlanUnit) => sum(b.cost) - sum(a.cost) || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0);

/** the plan's loads and memory, from its holders and solvers */
export function measure(units: readonly PlanUnit[], workers: number, holders: Record<string, number[]>, solver: Record<string, number[]>, room = Infinity): Plan {
  const load = new Array<number>(workers).fill(0), mem = new Array<number>(workers).fill(0);
  for (const u of units) {
    for (const w of holders[u.id]) mem[w] += u.mem;
    u.cost.forEach((ms, q) => { load[solver[u.id][q]] += ms; });
  }
  return { holders, solver, load, mem, fits: mem.every((m) => m <= room) };
}

/** a load's length under a plan: the slowest worker's opening, then the busiest worker's passes */
export function spanOf(units: readonly PlanUnit[], plan: Plan): number {
  const open = plan.load.map(() => 0);
  for (const u of units) for (const w of plan.holders[u.id]) open[w] += u.open ?? 0;
  return Math.max(...open) + Math.max(...plan.load);
}

/** every unit on every worker, period q solved by `periodsOf`'s owner of q (today's pool) */
export function everywhere(units: readonly PlanUnit[], workers: number, periodsOf: (w: number) => readonly number[], room = Infinity): Plan {
  const all = Array.from({ length: workers }, (_, w) => w);
  const owner = (q: number) => all.find((w) => periodsOf(w).includes(q)) ?? 0;
  const holders: Record<string, number[]> = {}, solver: Record<string, number[]> = {};
  for (const u of units) { holders[u.id] = all.slice(); solver[u.id] = u.cost.map((_, q) => owner(q)); }
  return measure(units, workers, holders, solver, room);
}

/** deal unit u's periods over `hs`, each to the holder whose load is least (periods costliest first) */
function dealPeriods(u: PlanUnit, hs: readonly number[], load: number[]): number[] {
  const qs = u.cost.map((_, q) => q).sort((a, b) => u.cost[b] - u.cost[a] || a - b);
  const out = new Array<number>(u.cost.length).fill(hs[0]);
  for (const q of qs) {
    let best = hs[0];
    for (const w of hs) if (load[w] < load[best]) best = w;
    out[q] = best;
    load[best] += u.cost[q];
  }
  return out;
}

/**
 * Workers are alike to a plan (the same room each, and under `Holding` any may solve any period), but a unit that
 * changes worker is downloaded and opened again. So a new plan's worker `w` becomes `to[w]`, renamed to keep the most
 * bytes held where they already are (`prev`), most workers keeping their own name on a tie. A copied unit counts once
 * per holder it keeps: with `to` one-to-one, each of its old holders is reached by at most one new one. The match is
 * exact (greedy picks lose even with 2 workers), over subsets of old workers: at most one solves a period (5), so 32 subsets.
 */
export function keepPlaced(plan: Plan, units: readonly PlanUnit[], prev: ReadonlyMap<string, readonly number[]>, n: number): number[] {
  const kept = Array.from({ length: n }, () => new Array<number>(n).fill(0));
  for (const u of units) {
    // whole bytes, so sums in any order compare equal
    const bytes = Math.max(Math.round(u.mem), 1), was = new Set((prev.get(u.id) ?? []).filter((b) => b >= 0 && b < n));
    for (const a of new Set(plan.holders[u.id] ?? [])) if (a >= 0 && a < n) for (const b of was) kept[a][b] += bytes;
  }
  // best[m]: new workers 0..|m|-1 renamed onto the old workers in set m, the most kept bytes then the most same names
  const size = 1 << n, best = new Array<number>(size).fill(-1), same = new Array<number>(size).fill(0), last = new Array<number>(size).fill(-1);
  best[0] = 0;
  for (let m = 1; m < size; m++) {
    let a = -1;
    for (let r = m; r; r &= r - 1) a++;
    for (let b = 0; b < n; b++) {
      if (!(m & (1 << b))) continue;
      const p = m ^ (1 << b), k = best[p] + kept[a][b], s = same[p] + (a === b ? 1 : 0);
      if (k > best[m] || (k === best[m] && s > same[m])) { best[m] = k; same[m] = s; last[m] = b; }
    }
  }
  const to = new Array<number>(n);
  for (let m = size - 1, a = n - 1; a >= 0; a--) { to[a] = last[m]; m ^= 1 << last[m]; }
  return to;
}

/** a zone an edit solves locally: the worker holding each period, each one's ms (-1: not known), and the periods (bits)
 * the edit solves again */
export interface EditZone { at: readonly number[]; ms: readonly number[]; todo: number }

/**
 * Where each of `zones`' periods goes for an edit's local solve, which leaves out what the plan balanced them against
 * (the market): one at a time from the busiest worker to another already solving some of the zone, or in exchange for
 * one of that worker's (New York's five can sit where no single move helps), while that shortens the busiest. A worker keeps at least one period of each zone it has, so a zone's questions go to the same workers.
 * Every worker runs it on the same facts, so ties go by order alone.
 */
export function evenOut(zones: readonly EditZone[]): number[][] {
  const at = zones.map((z) => z.at.slice()), load = new Map<number, number>();
  const known = zones.map((z) => z.ms.every((ms) => ms >= 0));
  for (const z of zones) z.at.forEach((w, q) => load.set(w, (load.get(w) ?? 0) + (z.todo & (1 << q) ? Math.max(0, z.ms[q]) : 0)));
  for (;;) {
    let top = -1, worst = 0;
    for (const [w, l] of load) if (l > worst) { top = w; worst = l; }
    let least = worst - 1e-9, best: { row: number[]; q: number; to: number; back: number; ms: number } | null = null;
    for (const [i, z] of zones.entries()) {
      const row = at[i];
      if (!known[i]) continue;
      const canGive = row.filter((w) => w === top).length > 1;
      for (const to of new Set(row)) for (const [q, ms] of z.ms.entries()) {
        if (to === top || row[q] !== top || !(z.todo & (1 << q))) continue;
        for (let back = canGive ? -1 : 0; back < row.length; back++) {
          if (back >= 0 && (row[back] !== to || !(z.todo & (1 << back)))) continue;
          const net = ms - (back < 0 ? 0 : z.ms[back]), busiest = Math.max(worst - net, load.get(to)! + net);
          if (busiest < least) { least = busiest; best = { row, q, to, back, ms: net }; }
        }
      }
    }
    if (!best) return at;
    const { row, q, to, back, ms } = best;
    row[q] = to;
    if (back >= 0) row[back] = top;
    load.set(top, worst - ms);
    load.set(to, load.get(to)! + ms);
  }
}

const leastOf = (cands: number[], load: readonly number[]) => cands.reduce((b, w) => (load[w] < load[b] ? w : b), cands[0]);

/**
 * T-5453: a unit whose cost is a guess and at least this share of the even share is held by as many workers as memory
 * allows, its periods split as if it were alone. Guesses miss far (the market measured at 23-65% of a load against
 * MARKET_SHARE's 40%; a city's passes follow its lines more than its trips), and periods dealt by guessed loads left
 * Belgrade's busiest worker 839 s against 142 (pre-v05-fd5468c4, no `demandCosts` in the save).
 */
const HEDGE = 0.5;

/** u's periods over `hs` as if it were alone (no holder more than its costliest period past another), the largest
 * share to the least loaded holder: however far its guess is off, it adds evenly to its holders */
function ownSplit(u: PlanUnit, hs: readonly number[], load: readonly number[]): number[] {
  const alone = load.map(() => 0);
  const dealt = dealPeriods(u, hs, alone);
  const byShare = hs.slice().sort((a, b) => alone[b] - alone[a] || a - b);
  const byLoad = hs.slice().sort((a, b) => load[a] - load[b] || a - b);
  const to = new Map(byShare.map((h, k) => [h, byLoad[k]]));
  return dealt.map((w) => to.get(w)!);
}

/**
 * The plan B uses: each unit to the least loaded worker with room, costliest first (T-5453: a large guessed unit
 * to several, `HEDGE`); then, while the busiest worker is more than `over` past the even share, a copy of its costliest
 * unit that shortens the busiest worker on the least loaded worker with room, the unit's periods dealt over its holders.
 * Returns `everywhere` instead when that fits and is shorter, so it is never slower than today's pool.
 */
export function planHolding(input: PlanInput, periodsOf?: (w: number) => readonly number[]): Plan {
  const { units, workers, room, totalRoom = Infinity } = input;
  let plan = laid(input, true);
  // (copies made for a guess never cost a plan its fit)
  if (!plan.fits) { const flat = laid(input, false); if (flat.fits) plan = flat; }
  if (periodsOf && units.length) {
    const today = everywhere(units, workers, periodsOf, room);
    if (today.fits && sum(today.mem) + sum(units.map(extra)) <= totalRoom && spanOf(units, today) < spanOf(units, plan) - 1e-9) return today;
  }
  return plan;
}

function laid({ units, workers, room, totalRoom = Infinity, over = 0.15 }: PlanInput, hedge: boolean): Plan {
  const order = units.slice().sort(byCost);
  const load = new Array<number>(workers).fill(0), mem = new Array<number>(workers).fill(0);
  const holders: Record<string, number[]> = {}, solver: Record<string, number[]> = {};
  const all = Array.from({ length: workers }, (_, w) => w);
  const even = sum(units.map((u) => sum(u.cost))) / workers;
  // every unit's first holder is counted before any copy, so copies never take the room a later unit needs
  let totalMem = sum(units.map((u) => u.mem));
  for (const u of order) {
    const fit = all.filter((w) => mem[w] + u.mem <= room);
    // none with room: the worker with the most room left (the plan then does not fit)
    const w = fit.length ? leastOf(fit, load) : all.reduce((b, x) => (mem[x] < mem[b] ? x : b), 0);
    const hs = [w];
    if (hedge && u.guess && workers > 1 && sum(u.cost) >= even * HEDGE) {
      const most = Math.min(workers, u.cost.length);
      for (let free = fit.filter((x) => x !== w); hs.length < most && free.length && totalMem + copyMem(u) <= totalRoom; ) {
        const v = leastOf(free, load);
        hs.push(v);
        free = free.filter((x) => x !== v);
        totalMem += u.mem;
      }
      hs.sort((a, b) => a - b);
    }
    holders[u.id] = hs;
    solver[u.id] = hs.length > 1 ? ownSplit(u, hs, load) : u.cost.map(() => w);
    u.cost.forEach((ms, q) => { load[solver[u.id][q]] += ms; });
    for (const h of hs) mem[h] += u.mem;
  }
  const mean = sum(load) / workers;
  for (let guard = 0; guard < units.length * workers; guard++) {
    const top = load.reduce((b, x, w) => (x > load[b] ? w : b), 0), worst = load[top];
    if (worst <= mean * (1 + over)) break;
    // the units the busiest worker solves a period of, costliest there first
    const onTop = (u: PlanUnit) => sum(u.cost.filter((_, q) => solver[u.id][q] === top));
    const mine = order.filter((u) => solver[u.id].includes(top)).sort((a, b) => onTop(b) - onTop(a) || byCost(a, b));
    let done = false;
    for (const u of mine) {
      const free = all.filter((w) => !holders[u.id].includes(w) && mem[w] + u.mem <= room && totalMem + copyMem(u) <= totalRoom);
      if (!free.length) continue;
      const v = leastOf(free, load);
      const hs = [...holders[u.id], v].sort((a, b) => a - b);
      const trial = load.slice();
      u.cost.forEach((ms, q) => { trial[solver[u.id][q]] -= ms; });
      const dealt = dealPeriods(u, hs, trial);
      if (Math.max(...trial) >= worst - 1e-9) continue;
      holders[u.id] = hs;
      solver[u.id] = dealt;
      trial.forEach((x, w) => { load[w] = x; });
      mem[v] += u.mem;
      totalMem += u.mem;
      done = true;
      break;
    }
    if (!done) break;
  }
  // a load waits for every worker's opening, then solves: where opening is known, move units held
  // once to the worker that most shortens the slowest opening plus the busiest solve
  if (units.some((u) => u.open)) {
    const open = new Array<number>(workers).fill(0);
    for (const u of units) for (const w of holders[u.id]) open[w] += u.open ?? 0;
    const span = () => Math.max(...open) + Math.max(...load);
    const once = order.filter((u) => holders[u.id].length === 1).sort((a, b) => (a.id < b.id ? -1 : 1));
    for (let guard = 0; guard < units.length * workers; guard++) {
      const now = span();
      let best: { u: PlanUnit; to: number; s: number } | null = null;
      for (const u of once) {
        const from = holders[u.id][0], c = sum(u.cost), o = u.open ?? 0;
        for (const to of all) {
          if (to === from || mem[to] + u.mem > room) continue;
          open[from] -= o; open[to] += o; load[from] -= c; load[to] += c;
          const s = span();
          open[from] += o; open[to] -= o; load[from] += c; load[to] -= c;
          if (s < now - 1e-6 * Math.max(1, now) && (!best || s < best.s - 1e-9)) best = { u, to, s };
        }
      }
      if (!best) break;
      const { u, to } = best, from = holders[u.id][0];
      open[from] -= u.open ?? 0; open[to] += u.open ?? 0; load[from] -= sum(u.cost); load[to] += sum(u.cost);
      mem[from] -= u.mem; mem[to] += u.mem;
      holders[u.id] = [to];
      solver[u.id] = u.cost.map(() => to);
    }
  }
  return measure(units, workers, holders, solver, room);
}
