// A grid over boxes for pointer queries (T-724): picking and the build tools' snap.

/** cell sides, local units: a query uses the smallest whose side covers its width */
const CELL_SIDES = [256, 2048, 16384, 131072];
/** an item covering more cells than this is kept apart and handed to every query */
const BIG_CELLS = 16;
const SLICE_MS = 4;
const BATCH = 1024;

const hash = (cx: number, cy: number) => Math.imul(cx, 0x9e3779b1) ^ Math.imul(cy, 0x85ebca77);

/** The items, by cell, of `box`: four numbers an item, two corners in any order. */
class CellIndex {
  private cx: Int32Array;
  private cy: Int32Array;
  private used: Uint8Array;
  private start: Int32Array;
  private items: Int32Array;
  private big: Int32Array;
  private mask: number;

  private constructor(readonly side: number, size: number, entries: number, bigs: number) {
    this.mask = size - 1;
    this.cx = new Int32Array(size);
    this.cy = new Int32Array(size);
    this.used = new Uint8Array(size);
    this.start = new Int32Array(size + 1);
    this.items = new Int32Array(entries);
    this.big = new Int32Array(bigs);
  }

  static whole(box: ArrayLike<number>, count: number, side: number): CellIndex {
    const build = CellIndex.build(box, count, side);
    let step = build.next();
    while (!step.done) step = build.next();
    return step.value;
  }

  static *build(box: ArrayLike<number>, count: number, side: number): Generator<void, CellIndex> {
    let entries = 0;
    const range = new Int32Array(count * 4), isBig = new Uint8Array(count);
    let bigs = 0;
    for (let i = 0; i < count; i++) {
      if (i % BATCH === 0) yield;
      const ax = box[i * 4], ay = box[i * 4 + 1], bx = box[i * 4 + 2], by = box[i * 4 + 3];
      const x0 = Math.floor(Math.min(ax, bx) / side), x1 = Math.floor(Math.max(ax, bx) / side);
      const y0 = Math.floor(Math.min(ay, by) / side), y1 = Math.floor(Math.max(ay, by) / side);
      const cells = (x1 - x0 + 1) * (y1 - y0 + 1);
      if (!(cells <= BIG_CELLS)) {
        isBig[i] = 1;
        bigs++;
        continue;
      }
      range[i * 4] = x0, range[i * 4 + 1] = y0, range[i * 4 + 2] = x1, range[i * 4 + 3] = y1;
      entries += cells;
    }
    let size = 16;
    while (size < entries * 1.5) size *= 2;
    const grid = new CellIndex(side, size, entries, bigs);
    const counts = grid.start;
    const slotOf = new Int32Array(entries);
    let e = 0;
    for (let i = 0, k = 0; i < count; i++) {
      if (i % BATCH === 0) yield;
      if (isBig[i]) { grid.big[k++] = i; continue; }
      for (let x = range[i * 4]; x <= range[i * 4 + 2]; x++)
        for (let y = range[i * 4 + 1]; y <= range[i * 4 + 3]; y++) {
          const s = grid.insert(x, y);
          counts[s + 1]++;
          slotOf[e++] = s;
        }
    }
    const fill = new Int32Array(size);
    for (let s = 0; s < size; s++) {
      if (s % BATCH === 0) yield;
      fill[s] = counts[s];
      counts[s + 1] += counts[s];
    }
    e = 0;
    for (let i = 0; i < count; i++) {
      if (i % BATCH === 0) yield;
      if (isBig[i]) continue;
      const cells = (range[i * 4 + 2] - range[i * 4] + 1) * (range[i * 4 + 3] - range[i * 4 + 1] + 1);
      for (let c = 0; c < cells; c++) grid.items[fill[slotOf[e++]]++] = i;
    }
    return grid;
  }

  private insert(x: number, y: number): number {
    for (let s = hash(x, y) & this.mask; ; s = (s + 1) & this.mask) {
      if (!this.used[s]) {
        this.used[s] = 1;
        this.cx[s] = x;
        this.cy[s] = y;
        return s;
      }
      if (this.cx[s] === x && this.cy[s] === y) return s;
    }
  }

  private find(x: number, y: number): number {
    for (let s = hash(x, y) & this.mask; this.used[s]; s = (s + 1) & this.mask) if (this.cx[s] === x && this.cy[s] === y) return s;
    return -1;
  }

  /** Calls `take` with every item whose box comes within `reach` of (x, y), and perhaps others;
   * an item may come more than once. */
  near(x: number, y: number, reach: number, take: (i: number) => void) {
    for (let k = 0; k < this.big.length; k++) take(this.big[k]);
    const side = this.side;
    for (let cx = Math.floor((x - reach) / side); cx <= Math.floor((x + reach) / side); cx++)
      for (let cy = Math.floor((y - reach) / side); cy <= Math.floor((y + reach) / side); cy++) {
        const s = this.find(cx, cy);
        if (s < 0) continue;
        for (let k = this.start[s]; k < this.start[s + 1]; k++) take(this.items[k]);
      }
  }
}

/** T-4284: a renumbering of items as runs, (from, count, to) triples ascending by `from`: item `from + k` is now
 * `to + k`, an item in no run gone. An edit's costs its runs, never a pass over every item. */
type RunMap = Int32Array;
const EMPTY_I32 = new Int32Array(0);
/** item `i`'s number through `m`, -1 when it went */
function mapItem(m: RunMap, i: number): number {
  let lo = 0, hi = m.length / 3;
  while (lo < hi) { const mid = (lo + hi) >> 1; if (m[mid * 3] <= i) lo = mid + 1; else hi = mid; }
  if (!lo) return -1;
  const k = (lo - 1) * 3;
  return i < m[k] + m[k + 1] ? m[k + 2] + (i - m[k]) : -1;
}
/** `a` then `b`: an item's number through both */
function composeRuns(a: RunMap, b: RunMap): RunMap {
  if (!a.length || !b.length) return EMPTY_I32;
  const nb = b.length / 3;
  let cap = Math.max(a.length, b.length, 12);
  let out = new Int32Array(cap), len = 0;
  let lastJ = 0, prevEnd = 0;
  for (let k = 0; k < a.length; k += 3) {
    const from = a[k], n = a[k + 1], mid = a[k + 2];
    // the runs of `b` over [mid, mid + n): the first that ends past mid, then on while they start before its end
    let lo: number;
    if (mid >= prevEnd) {
      if (lastJ >= nb || b[lastJ * 3] + b[lastJ * 3 + 1] > mid) lo = lastJ;
      else if (lastJ + 1 < nb && b[(lastJ + 1) * 3] + b[(lastJ + 1) * 3 + 1] > mid) lo = lastJ + 1;
      else {
        lo = lastJ + 1;
        let hi = nb;
        while (lo < hi) { const m = (lo + hi) >> 1; if (b[m * 3] + b[m * 3 + 1] <= mid) lo = m + 1; else hi = m; }
      }
    } else {
      lo = 0;
      let hi = nb;
      while (lo < hi) { const m = (lo + hi) >> 1; if (b[m * 3] + b[m * 3 + 1] <= mid) lo = m + 1; else hi = m; }
    }
    let j = lo;
    for (; j < nb && b[j * 3] < mid + n; j++) {
      const s = Math.max(mid, b[j * 3]), e = Math.min(mid + n, b[j * 3] + b[j * 3 + 1]);
      if (s >= e) continue;
      const f = from + (s - mid), t = b[j * 3 + 2] + (s - b[j * 3]), c = e - s, q = len - 3;
      // (a run that goes on where the last ended, both ways, extends it)
      if (q >= 0 && out[q] + out[q + 1] === f && out[q + 2] + out[q + 1] === t) out[q + 1] += c;
      else {
        if (len + 3 > cap) {
          cap *= 2;
          const next = new Int32Array(cap);
          next.set(out);
          out = next;
        }
        out[len] = f;
        out[len + 1] = c;
        out[len + 2] = t;
        len += 3;
      }
    }
    lastJ = j > lo ? j - 1 : lo;
    prevEnd = mid + n;
  }
  return len === 0 ? EMPTY_I32 : len * 2 < cap ? out.slice(0, len) : out.subarray(0, len);
}
/** Renumber `ids` through `step` into a new array (-1 where gone) and count live items. */
function mapIds(ids: Int32Array, step: RunMap): { ids: Int32Array; live: number } {
  const out = new Int32Array(ids.length), nr = step.length / 3;
  let live = 0, rFrom = 0, rEnd = 0, rTo = 0;
  for (let k = 0; k < ids.length; k++) {
    const id = ids[k];
    if (id < 0) { out[k] = -1; continue; }
    if (id >= rFrom && id < rEnd) { out[k] = rTo + (id - rFrom); live++; continue; }
    let lo = 0, hi = nr;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (step[mid * 3] <= id) lo = mid + 1; else hi = mid; }
    if (lo > 0) {
      const p = (lo - 1) * 3, f = step[p], e = f + step[p + 1];
      if (id < e) {
        rFrom = f;
        rEnd = e;
        rTo = step[p + 2];
        out[k] = rTo + (id - f);
        live++;
        continue;
      }
    }
    out[k] = -1;
  }
  return { ids: out, live };
}

/** Items added over edits, in a small grid of their own: `ids` their current numbers (-1 if gone), `live` how many remain. */
interface Extra { grid: CellIndex; ids: Int32Array; live: number }
/** A grid carried over edits (T-1030): an older grid with its items renumbered (`map`, T-4284 as runs), and small grids of
 * the items added since: T-4284 stage 5, one an edit (its own new items), merged into one past `EXTRAS_MAX`, so an edit's
 * carry costs its own items rather than every item added since the older grid was built. */
class PatchedIndex {
  constructor(readonly base: CellIndex, readonly map: RunMap, readonly extras: readonly Extra[]) {}
  near(x: number, y: number, reach: number, take: (i: number) => void) {
    const m = this.map;
    this.base.near(x, y, reach, (i) => {
      const j = mapItem(m, i);
      if (j >= 0) take(j);
    });
    for (const e of this.extras) {
      const ids = e.ids;
      e.grid.near(x, y, reach, (k) => {
        const j = ids[k];
        if (j >= 0) take(j);
      });
    }
  }
}
/** a grid carried past this many runs is built anew instead */
const RUNS_MAX = 4096;
/** past this many grids of added items, they are merged into one (each item is laid again about once in this many edits) */
const EXTRAS_MAX = 8;
type Grid = CellIndex | PatchedIndex;

/** Runs `job` when the main thread is idle. */
export function whenIdle(job: () => void) {
  if (typeof requestIdleCallback === "function") requestIdleCallback(job, { timeout: 1000 });
  else setTimeout(job, 50);
}

/** How a set of items came from an older one over an edit (T-1030), for `CellLevels.carried`. */
interface CarriedFrom {
  old: CellLevels;
  runs: Int32Array;
  itemBox?: (i: number, out: Float64Array, at: number) => void;
  /** the old items' new numbers (`RunMap`), and the new items, worked out when first needed */
  step?: RunMap;
  fresh?: Int32Array;
  tooMany?: boolean;
}

/** Only complete levels can answer a query or be carried over an edit. */
export class CellLevels {
  private static jobs: { owner: CellLevels; level: number; build: Generator<void, CellIndex> }[] = [];
  private static timer: ReturnType<typeof setTimeout> | undefined;
  private levels: (Grid | "asked" | undefined)[] = [];
  private boxes: ArrayLike<number> | null = null;
  private from: CarriedFrom | null = null;
  /** Snap readers need exact cells immediately, including batches like hidden track marks. */
  constructor(private box: () => ArrayLike<number>, readonly count: number, private now = false) {}

  // Scans on repeated moves can starve idle callbacks (T-1861), so all levels share one timer budget.
  private static slice() {
    const end = performance.now() + SLICE_MS;
    const jobs = CellLevels.jobs;
    while (jobs.length && performance.now() < end) {
      const job = jobs[0], step = job.build.next();
      if (step.done) {
        job.owner.levels[job.level] = step.value;
        jobs.shift();
      }
    }
    CellLevels.timer = jobs.length ? setTimeout(CellLevels.slice, 0) : undefined;
  }

  private queue(L: number) {
    if (this.levels[L]) return;
    this.levels[L] = "asked";
    const build = CellIndex.build(this.boxes ??= this.box(), this.count, CELL_SIDES[L]);
    CellLevels.timer ??= setTimeout(CellLevels.slice, 0);
    CellLevels.jobs.push({ owner: this, level: L, build });
  }

  /** A patch can reuse the buffers behind an old view. No suspended build may read them again. */
  private retire() {
    CellLevels.jobs = CellLevels.jobs.filter(job => job.owner !== this);
  }

  static after(old: CellLevels | undefined, box: () => ArrayLike<number>, count: number): CellLevels {
    const out = new CellLevels(box, count);
    old?.retire();
    if (!count) return out;
    for (let L = CELL_SIDES.length - 1; L >= 0; L--) {
      const g = old?.levels[L] ?? old?.from?.old.levels[L];
      if (g && g !== "asked") out.queue(L);
    }
    if (!out.levels.length) out.queue(CELL_SIDES.length - 1);
    return out;
  }

  /** A finer level could probe quadratically many cells on zoom-out. Without a coarser one, scan. */
  for(reach: number): Grid | null {
    const L = CELL_SIDES.findIndex((side) => 2 * reach <= side);
    if (L < 0 || !(reach >= 0)) return null;
    const had = this.level(L);
    if (had) return had;
    if (this.now) return (this.levels[L] = CellIndex.whole(this.boxes ??= this.box(), this.count, CELL_SIDES[L]));
    this.queue(L);
    for (let k = L + 1; k < CELL_SIDES.length; k++) {
      const coarser = this.level(k);
      if (coarser) return coarser;
    }
    return null;
  }

  /** Level L if built or carried over (carrying it now if the older set has it), else null. */
  private level(L: number): Grid | null {
    const had = this.levels[L];
    if (had && had !== "asked") return had;
    if (had || !this.from) return null;
    const g = this.carry(L);
    if (g) this.levels[L] = g;
    if (this.from.tooMany) this.from = null;
    else {
      let more = false;
      for (let k = 0; k < CELL_SIDES.length; k++) {
        const og = this.from.old.levels[k];
        if (og && og !== "asked" && !this.levels[k]) { more = true; break; }
      }
      if (!more) this.from = null;
    }
    return g;
  }

  /**
   * T-1030: these items' grids carried over from `old`'s, the set before an edit, instead of built
   * again: `runs` (start, count, old start or -1, as `NetPatch`) make the new items from the old;
   * `itemBox(i)` writes new item i's box where `box()` would build all of them. Each level is carried
   * when a query first asks for it; one whose added items pass a share of the whole is built anew.
   */
  static carried(old: CellLevels, runs: Int32Array, box: () => ArrayLike<number>, count: number, itemBox?: (i: number, out: Float64Array, at: number) => void): CellLevels {
    old.retire();
    const out = new CellLevels(box, count);
    // edits with no query between: the older set's levels are carried now, so only one older set
    // (and its boxes) is ever held
    if (old.from) {
      for (let L = 0; L < CELL_SIDES.length; L++) if (old.from && (old.from.old.levels[L] instanceof CellIndex || old.from.old.levels[L] instanceof PatchedIndex)) old.level(L);
      old.from = null;
    }
    if (old.levels.some((g) => g && g !== "asked")) out.from = { old, runs, itemBox };
    return out;
  }

  private carry(L: number): Grid | null {
    const f = this.from!;
    if (f.tooMany) return null;
    const g = f.old.levels[L];
    if (!g || g === "asked") return null;
    const maxAdd = Math.max(4096, this.count / 8);
    if (!f.step) {
      const r = f.runs;
      let keptRuns = 0, added = 0, prevFrom = -1, sorted = true;
      for (let k = 0; k < r.length; k += 3) {
        const n = r[k + 1], from = r[k + 2];
        if (from >= 0) {
          if (from < prevFrom) sorted = false;
          prevFrom = from;
          keptRuns++;
        } else {
          added += n;
        }
      }
      if (added > maxAdd) { f.tooMany = true; return null; }
      const step = new Int32Array(keptRuns * 3);
      if (sorted) {
        for (let k = 0, p = 0; k < r.length; k += 3) {
          const from = r[k + 2];
          if (from >= 0) { step[p] = from; step[p + 1] = r[k + 1]; step[p + 2] = r[k]; p += 3; }
        }
      } else {
        const idx = new Int32Array(keptRuns);
        for (let k = 0, p = 0; k < r.length; k += 3) if (r[k + 2] >= 0) idx[p++] = k;
        idx.sort((a, b) => r[a + 2] - r[b + 2]);
        for (let i = 0, p = 0; i < keptRuns; i++, p += 3) {
          const k = idx[i];
          step[p] = r[k + 2]; step[p + 1] = r[k + 1]; step[p + 2] = r[k];
        }
      }
      const fresh = added ? new Int32Array(added) : EMPTY_I32;
      if (added) {
        for (let k = 0, p = 0; k < r.length; k += 3) {
          if (r[k + 2] < 0) for (let start = r[k], end = start + r[k + 1]; start < end; start++) fresh[p++] = start;
        }
      }
      f.step = step;
      f.fresh = fresh;
    }
    const step = f.step, fresh = f.fresh!;
    const base = g instanceof PatchedIndex ? g.base : g;
    const map = g instanceof PatchedIndex ? composeRuns(g.map, step) : step;
    if (map.length / 3 > RUNS_MAX) return null;
    let extras: Extra[] = [];
    if (g instanceof PatchedIndex) {
      for (const e of g.extras) {
        const mapped = mapIds(e.ids, step);
        if (mapped.live > 0) extras.push({ grid: e.grid, ids: mapped.ids, live: mapped.live });
      }
    }
    const all = f.itemBox ? null : (this.boxes ??= this.box());
    // a grid of items by their numbers in this set
    const gridOf = (ids: Int32Array): Extra => {
      const b = all ? (all instanceof Float32Array ? new Float32Array(ids.length * 4) : new Float64Array(ids.length * 4)) : new Float64Array(ids.length * 4);
      for (let k = 0; k < ids.length; k++) {
        if (all) {
          const src = ids[k] * 4, dst = k * 4;
          b[dst] = all[src]; b[dst + 1] = all[src + 1]; b[dst + 2] = all[src + 2]; b[dst + 3] = all[src + 3];
        } else {
          f.itemBox!(ids[k], b as Float64Array, k * 4);
        }
      }
      return { grid: CellIndex.whole(b, ids.length, CELL_SIDES[L]), ids, live: ids.length };
    };
    if (extras.length + (fresh.length ? 1 : 0) > EXTRAS_MAX) {
      let totalLive = fresh.length;
      for (const e of extras) totalLive += e.live;
      if (totalLive > maxAdd) return null;
      if (totalLive) {
        const ids = new Int32Array(totalLive);
        let p = 0;
        for (const e of extras) for (let k = 0; k < e.ids.length; k++) { const j = e.ids[k]; if (j >= 0) ids[p++] = j; }
        ids.set(fresh, p);
        extras = [gridOf(ids)];
      } else {
        extras = [];
      }
    } else {
      let totalSlots = fresh.length;
      for (const e of extras) totalSlots += e.ids.length;
      if (totalSlots > maxAdd) return null;
      if (fresh.length) extras.push(gridOf(fresh));
    }
    return new PatchedIndex(base, map, extras);
  }

  /** `?patch=check`: every level that can be carried over, carried, answering as grids built from
   * scratch would at the boxes of up to `samples` items spread over all; the levels that do not. */
  verify(samples = 64): string[] {
    const bad: string[] = [];
    for (let L = 0; L < CELL_SIDES.length; L++) {
      const g = this.level(L);
      if (!(g instanceof PatchedIndex)) continue;
      const all = (this.boxes ??= this.box());
      const fresh = CellIndex.whole(all, this.count, CELL_SIDES[L]);
      for (let s = 0; s < samples && this.count; s++) {
        const i = Math.floor((s * this.count) / samples);
        const x = (all[i * 4] + all[i * 4 + 2]) / 2, y = (all[i * 4 + 1] + all[i * 4 + 3]) / 2, reach = CELL_SIDES[L] / 4;
        const a = new Set<number>(), b = new Set<number>();
        // the same cells hold the same items, so the answers match exactly
        g.near(x, y, reach, (j) => a.add(j));
        fresh.near(x, y, reach, (j) => b.add(j));
        if (a.size !== b.size || [...b].some((j) => !a.has(j))) { bad.push(`level ${L}`); break; }
      }
    }
    return bad;
  }
}
