// Per-line phase-table cache and incremental layout extracted from workers/stateRows.ts (T-5109).
import type { TrackApi } from "../wasm/track/sim";
import { META_PER_LINE, PROFILES_PER_LINE } from "../map/profiles";
import { ALL, NO_TABLE } from "./stateRowsParts";
import { sameNumbers } from "../same";

export class StatePhases {
  /** each line's phase tables (`line_phases`), by id, and all of them laid end to end as `phases`
   * answers (T-1540): the same array until a line's tables change */
  private tables = new Map<number, Float32Array>();
  private allBuf: Float32Array | null = null;
  /** T-4291: the model's stamp of each line's kept table (`line_phase_stamp`), so a line whose stamp is as kept is not read */
  private stamps = new Map<number, number>();
  /** T-4280: the lines whose phase tables may differ from those last posted (`ClockState.touched.phases`), and whether
   * every line's may (the rows read whole) */
  moved = new Set<number>();
  all = true;
  /** the tables changed since `allBuf` was laid out, which of them, and whether any changed in length */
  private stale = false;
  private dirty = new Set<number>();
  private layout = false;
  /** lines whose tables the last `lines` found may have changed, and the lines it read */
  private pending = new Set<number>();
  private seen = new Set<number>();
  /** how many lines' tables the last `lines` read */
  reads = 0;
  private calls = 0;

  /** a state carrying the phase tables was posted (a network's, or a train count's) */
  posted() {
    this.moved.clear();
    this.all = false;
  }

  reset() {
    this.tables.clear();
    this.stamps.clear();
    this.allBuf = null;
    this.stale = this.layout = false;
    this.dirty.clear();
    this.pending.clear();
    this.seen = new Set();
    this.moved.clear();
    this.all = true;
  }

  noteLines(refresh: Iterable<number>, seen: Set<number>) {
    for (const id of refresh) this.pending.add(id);
    this.seen = seen;
  }

  /** T-3966: each line's table as `phases` last laid them out (the kept arrays: never to be changed) */
  get tablesLaid(): ReadonlyMap<number, Float32Array> {
    return this.tables;
  }

  /** Every line's phase tables laid end to end, as `TrackApi.phases` answers, read after `lines`
   * (the trials that price a planned line or the construct-all quote, asked between states, note the
   * lines they recompute as changed: they are read here, and again by the next `lines`). The same
   * array as last time while no line's tables changed; never to be transferred or changed.
   * `meta` (`profile_meta`, read with them): T-3896, tables laid out to another length than it counts
   * are read whole, since every line's after the first wrong one would be read from the wrong place. */
  phases(a: TrackApi, meta: Float32Array | undefined, wholePhases: number, alternate: boolean): Float32Array {
    const ids = new Set(this.pending);
    this.pending.clear();
    const moved = a.peek_changed_lines();
    if (moved.length && moved[0] === ALL) for (const id of this.seen) ids.add(id);
    else for (const id of moved) if (this.seen.has(id)) ids.add(id);
    this.reads = ids.size;
    if (ids.size > (alternate && this.calls++ % 2 ? -1 : wholePhases)) this.split(a, true);
    else {
      for (const id of ids) this.read(a, id, alternate);
      for (const id of this.tables.keys()) if (!this.seen.has(id)) this.drop(id);
    }
    const out = this.stale || !this.allBuf ? this.layOut() : this.allBuf;
    if (!meta) return out;
    let n = 0;
    for (let k = 1; k < meta.length; k += 4) n += meta[k];
    if (n * 4 === out.length) return out;
    console.error(`T-3896: the phase tables laid out by line are ${out.length / 4} phases against the ${n} counted: read whole`);
    this.split(a);
    return this.allBuf!;
  }

  /** T-4149: each line's phase tables as `TrackApi.line_phases` gives them now, from the kept ones: the lines `phases`
   * would read again (pending from a rows read, or moved since the last take: an edit not yet read, a trial) are read
   * first, as it reads them, and laid out by the next `phases`. A line the rows have not seen is asked of the model. The
   * tables are the kept arrays: never to be changed. */
  tablesNow(a: TrackApi, alternate: boolean): (id: number) => Float32Array {
    const moved = a.peek_changed_lines();
    const ids = new Set(this.pending);
    if (moved.length && moved[0] === ALL) for (const id of this.seen) ids.add(id);
    else for (const id of moved) if (this.seen.has(id)) ids.add(id);
    for (const id of ids) { this.read(a, id, alternate); this.pending.delete(id); }
    const seen = this.seen, tables = this.tables;
    return (id) => (seen.has(id) ? tables.get(id) ?? NO_TABLE : a.line_phases(id));
  }

  /** A line's phase tables, kept if they are the same: by the model's stamp of them (a long line's are about 1 MB), compared
   * only when the kept table has none */
  private read(a: TrackApi, id: number, alternate: boolean) {
    const stamp = a.line_phase_stamp(id), had = this.stamps.get(id), old = this.tables.get(id);
    if (had === stamp) {
      if (alternate && !sameNumbers(old ?? NO_TABLE, a.line_phases(id))) console.error(`T-4291 check: line ${id}'s phase tables moved with their stamp as kept`);
      return;
    }
    this.stamps.set(id, stamp);
    const t = a.line_phases(id);
    if (had === undefined && (old ? sameNumbers(old, t) : t.length === 0)) return;
    this.stale = true;
    this.dirty.add(id);
    this.moved.add(id);
    if (old?.length !== t.length) this.layout = true;
    if (t.length) this.tables.set(id, t); else this.tables.delete(id);
  }

  private drop(id: number) {
    this.tables.delete(id);
    this.stamps.delete(id);
    this.stale = this.layout = true;
    this.moved.add(id);
  }

  /** All the lines' tables in one call, for an edit that changed many of them (a call each costs
   * more past `wholePhases`): the answer is that array, and each line's table a view of it. `named`: the lines whose
   * tables differ from the last are named as changed (T-4280), else every line is. */
  private split(a: TrackApi, named = false) {
    const whole = a.phases(), meta = a.profile_meta(), was = new Map(this.tables);
    this.tables.clear();
    this.stamps.clear();
    for (const id of this.seen) {
      const m = id * META_PER_LINE;
      if (m + META_PER_LINE > meta.length) continue;
      let count = 0;
      for (let p = 0; p < PROFILES_PER_LINE; p++) count += meta[m + p * 4 + 1];
      if (count > 0) this.tables.set(id, whole.subarray(meta[m] * 4, (meta[m] + count) * 4));
    }
    // (as `read` names them; this read is a pass over every table anyway)
    if (!named) this.all = true;
    else for (const [id, t] of this.tables) if (!sameNumbers(was.get(id) ?? NO_TABLE, t)) this.moved.add(id);
    for (const id of was.keys()) if (!this.tables.has(id)) this.moved.add(id);
    this.allBuf = whole;
    this.stale = this.layout = false;
    this.dirty.clear();
  }

  /** The tables end to end in line order: a copy of the last array with the changed tables written
   * over theirs when none changed in length, otherwise all of them laid out again. */
  private layOut(): Float32Array {
    const ids = [...this.tables.keys()].sort((x, y) => x - y);
    let out: Float32Array;
    if (this.allBuf && !this.layout) {
      out = this.allBuf.slice();
      let at = 0;
      for (const id of ids) {
        const t = this.tables.get(id)!;
        if (this.dirty.has(id)) out.set(t, at);
        at += t.length;
      }
    } else {
      let n = 0;
      for (const id of ids) n += this.tables.get(id)!.length;
      out = new Float32Array(n);
      let at = 0;
      for (const id of ids) { const t = this.tables.get(id)!; out.set(t, at); at += t.length; }
    }
    this.allBuf = out;
    this.stale = this.layout = false;
    this.dirty.clear();
    return out;
  }
}
