// T-3025: a line turned round a loop of track (T-3021) lists its stops as the way out and then the
// stem again in reverse, so a station comes up twice. The line panel shows it as one row per
// station instead: the stem once, then the loop's stations, the loop drawn as a bend at the side.

import type { LineStats } from "./types";

/**
 * T-3538: the stops where a line's trains turn back partway, as the map's mark and the stop list's icon show
 * them. A loop that turns back at its first stop (a balloon) and at one other stop, and nowhere else, runs out
 * to that stop and back by another way (over a one-way pair, say): both turns are its ends, so neither is
 * partway. `reversals` itself keeps every turn for the timings and the stop edits.
 */
export function partwayReversals(st: Pick<LineStats, "loop" | "reversals" | "endTurns">): number[] {
  const r = st.reversals ?? [];
  return st.loop === "balloon" && r.length === 1 && !st.endTurns?.length ? [] : r;
}

/** One hop belonging to a turned row's stretch, with its direction down the list. */
export interface TurnHop {
  gap: number;
  /** true when the hop runs up the list (from a lower row to an upper row) */
  reverse: boolean;
}

/** One row of a turned line's stop list. */
export interface TurnRow {
  /** the stop index of the station's first pass (in row order), which its time and stretches belong to */
  i: number;
  /** every stop index of the station (the stem is passed twice, a loop's stations once) */
  occ: number[];
  /** every hop (`0..stops.length-2`) belonging to this row's stretch, each with its direction down the list */
  gaps: TurnHop[];
  first: boolean;
  last: boolean;
  /** the station is a loop's own, drawn in its bend (its dot's fill is `LineStats.oneWayAt`'s, T-3122) */
  once: boolean;
  /** T-3050: a row listed before the walk's first stop (a loop at the top); its place along the line is a lap earlier */
  lead?: boolean;
  /** a row of the loop's bend: the station the loop leaves, the loop's own stations, the last of them */
  arc?: "start" | "mid" | "end";
  /** the station the line turns at, where the turn opens again */
  turn?: boolean;
}

export interface TurnedLine {
  rows: TurnRow[];
  /** a loop past the first or last row, with no station on it */
  tipTop: boolean;
  tipBottom: boolean;
  /** T-3050: the stop index the first row's walk starts at, when that is not the line's first stop (a loop at the top or closed on the stem) */
  start?: number;
  /** T-3050: the loop past the stem's top has stations of its own (the rows above the stem's first station) */
  topLoop?: boolean;
}

/** In the outward walk a bend closes from its end to its start. Other hops, including
 * those skipping a station in one direction, belong to the upper row. */
export function hopRow(rows: Pick<TurnRow, "occ" | "arc">[], a: number, b: number) {
  if (Math.abs(a - b) > 1 && rows[a].arc === "end" && rows[b].arc === "start") {
    return a === rows.length - 1 ? a : a - 1;
  }
  return Math.min(a, b);
}

function finalizeTurned(res: TurnedLine, stops: readonly string[]): TurnedLine {
  const { rows, tipTop, tipBottom } = res;
  const rowOf = new Map(rows.map((r, k) => [stops[r.i], k]));
  const m = stops.length - 1;
  for (let gap = 0; gap < m; gap++) {
    const a = rowOf.get(stops[gap]), b = rowOf.get(stops[gap + 1]);
    if (a === undefined || b === undefined) continue;
    const k = hopRow(rows, a, b);
    rows[k].gaps.push({ gap, reverse: a > b });
  }
  const turnRow =
    rows.find((r) => r.arc && !r.once) ??
    (tipBottom ? rows[rows.length - 1] : tipTop ? rows[0] : rows[rows.length - 1]);
  turnRow.turn = true;
  return res;
}

/**
 * The stops of a closed line read as a stem and the loop at its end (one way or both ways): the line
 * goes out over the stem, round the loop, and back over the stem, so its walk (the stops less the
 * closing one, taken round) turns straight back at the stem's end. Null for any other line (an open
 * line, a ring) and for a walk that does not read that way.
 */
export function turnedLine(stops: readonly string[], st: Pick<LineStats, "loop"> & Partial<Pick<LineStats, "oneWay" | "reversals">>, topFirst?: (a: string, b: string) => boolean): TurnedLine | null {
  const n = stops.length;
  if (!st.loop || n < 4 || stops[0] !== stops[n - 1]) return null;
  const c = stops.slice(0, n - 1), m = c.length;
  // T-3099: the stops alone can't tell a loop past a station from a turn back there (an out-and-back
  // list in Exact edits reads as a loop at each end); a station where the trains reverse is never on a loop.
  // The walk's closing stop is its first: a circle goes on round there, a balloon turns back.
  const turnsAt = (i: number) => (i === 0 ? st.loop !== "circle" : !!st.reversals?.includes(i));
  const both = loopsBothEnds(stops, c, turnsAt, topFirst);
  if (both) return finalizeTurned(both, stops);
  const at = (k: number) => c[((k % m) + m) % m];
  const backs: number[] = [];
  for (let k = 0; k < m; k++) if (at(k - 1) === at(k + 1)) backs.push(k);
  if (!backs.length || backs.length > 2) return null;
  const loopAt = (k: number) => !turnsAt(((k % m) + m) % m);
  const makeRows = (s0: number, total: number, isLoop: (r: number) => boolean): TurnRow[] => {
    const wrapped = s0 + total - 1 >= m;
    return Array.from({ length: total }, (_, r) => {
      const i = (s0 + r) % m;
      const occ = stops.flatMap((s, j) => (s === c[i] ? [j] : []));
      const row: TurnRow = { i, occ, gaps: [], first: r === 0, last: r === total - 1, once: isLoop(r) && !turnsAt(i) };
      if (wrapped && s0 + r < m) row.lead = true;
      return row;
    });
  };
  let rows: TurnRow[];
  let s0: number;
  let tipTop = false, tipBottom = false, topLoop = false;
  if (backs.length === 2) {
    let [a, b] = backs;
    if (m % 2 || b - a !== m / 2) return null;
    for (let k = 1; k < m / 2; k++) if (at(a + k) !== at(a - k)) return null;
    if (topFirst && !topFirst(at(a), at(b))) [a, b] = [b, a];
    s0 = a;
    rows = makeRows(s0, m / 2 + 1, () => false);
    tipTop = loopAt(a);
    tipBottom = loopAt(b);
  } else {
    const t = backs[0];
    let p = 0;
    while (2 * (p + 1) < m && at(t + p + 1) === at(t - p - 1)) p++;
    const q = m - (2 * p + 1);
    if (q < 2) return null;
    if (topFirst && !topFirst(at(t), at(t + p))) {
      s0 = (t + p + 1) % m;
      rows = makeRows(s0, q + p + 1, (r) => r < q);
      rows[0].arc = "start";
      for (let r = 1; r < q; r++) rows[r].arc = "mid";
      rows[q].arc = "end";
      tipBottom = loopAt(t);
      topLoop = true;
    } else {
      s0 = t;
      rows = makeRows(s0, p + 1 + q, (r) => r > p);
      rows[p].arc = "start";
      for (let r = p + 1; r < p + q; r++) rows[r].arc = "mid";
      rows[p + q].arc = "end";
      tipTop = loopAt(t);
    }
  }
  if (new Set(rows.map((r) => c[r.i])).size !== rows.length) return null;
  return finalizeTurned({ rows, tipTop, tipBottom, ...(s0 !== 0 ? { start: s0 } : {}), ...(topLoop ? { topLoop: true } : {}) }, stops);
}

/** Loop stations of a turned line, or null if not a turned line with loop stations. */
function loopStationsOf(
  lStops: readonly string[],
  stops: readonly string[],
  st: Pick<LineStats, "loop"> & Partial<Pick<LineStats, "oneWay" | "reversals">>,
): Set<string> | null {
  if (!st.loop || stops.length < 4 || stops[0] !== stops[stops.length - 1]) return null;
  const turned = turnedLine(lStops, st);
  if (!turned) return null;
  const loopStops = new Set(turned.rows.filter((r) => r.once).map((r) => lStops[r.i]));
  return loopStops.size ? loopStops : null;
}

/** First loop station reached along `stops` from departure `k` before any turnback, or null if on the loop or heading away. */
function loopAhead(stops: readonly string[], loopStops: ReadonlySet<string>, k: number): string | null {
  const m = stops.length - 1;
  const at = (j: number) => stops[((j % m) + m) % m];
  if (loopStops.has(at(k))) return null;
  for (let step = 1; step < m; step++) {
    const cur = at(k + step);
    if (loopStops.has(cur)) return cur;
    if (at(k + step - 1) === at(k + step + 1)) return null;
  }
  return null;
}

/**
 * Station id for a loop departure's "via" direction label: on a turned line's stem, a departure heading
 * toward a loop is named by the loop's first stop that way around so the two directions can be told apart;
 * a departure heading away from the loop, on the loop itself, or on any other loop keeps its next stop
 * (a closing row wraps to the list's second stop).
 */
export function loopViaStop(
  lStops: readonly string[],
  stops: readonly string[],
  st: Pick<LineStats, "loop"> & Partial<Pick<LineStats, "oneWay" | "reversals">>,
  k: number,
): string {
  const closed = stops.length > 1 && stops[0] === stops[stops.length - 1];
  const next = stops[k + 1] ?? (k === stops.length - 1 && closed ? stops[1] : "");
  const loopStops = loopStationsOf(lStops, stops, st);
  return (loopStops && loopAhead(stops, loopStops, k)) || next;
}

export function passStop(
  lStops: readonly string[],
  stops: readonly string[],
  st: Pick<LineStats, "loop"> & Partial<Pick<LineStats, "oneWay" | "reversals">>,
  k: number,
): string | null {
  // The closing row and the first row are the same visit.
  const last = stops.length - 1;
  const end = stops[0] === stops[last] ? last - 1 : last;
  const id = stops[k];
  if (!id || stops.indexOf(id) === stops.lastIndexOf(id, end)) return null;
  return loopViaStop(lStops, stops, st, k) || null;
}

/**
 * Station id naming a loop's direction as a whole (for split-stop hover labels and timetable direction headers):
 * the loop's first stop from the first departure of `stops` that heads toward a loop, else `stops[1]`.
 */
export function loopDirStop(
  lStops: readonly string[],
  stops: readonly string[],
  st: Pick<LineStats, "loop"> & Partial<Pick<LineStats, "oneWay" | "reversals">>,
): string {
  const loopStops = loopStationsOf(lStops, stops, st);
  if (loopStops) {
    for (let k = 0; k < stops.length - 1; k++) {
      const hit = loopAhead(stops, loopStops, k);
      if (hit) return hit;
    }
  }
  return stops[1] ?? "";
}

/**
 * T-3050: a stem with a loop past each end, each loop having stations of its own: the walk goes down the
 * stem x1..xk, round the loop L2 and back to xk, up the stem again to x1, round the loop L1 and back to
 * x1. Drawn as the stem once with a bend above and a bend below, each loop's stations once in loop
 * order. `topFirst(a, b)` says which of the stem's two ends goes on top (true: a); without it the reading
 * found first, which starts where the line's stops do.
 */
function loopsBothEnds(stops: readonly string[], c: string[], turnsAt: (i: number) => boolean, topFirst?: (a: string, b: string) => boolean): TurnedLine | null {
  const m = c.length, n = stops.length;
  if (m < 8) return null;
  const count = new Map<string, number>();
  for (const s of c) count.set(s, (count.get(s) ?? 0) + 1);
  for (const v of count.values()) if (v > 2) return null;
  const found: TurnedLine[] = [];
  for (let p = 0; p < m; p++) {
    const d = (u: number) => c[(p + u) % m];
    if (count.get(d(0)) !== 2) continue;
    for (let k = 2; 2 * k + 2 <= m; k++) {
      const xk = d(k - 1);
      if (count.get(xk) !== 2) continue;
      // the loop past the stem's far end, then the stem back
      for (let q = 1; 2 * k + q + 1 <= m; q++) {
        if (d(k + q) !== xk) continue;
        let ok = true;
        for (let j = 0; j < k && ok; j++) ok = d(k + q + j) === d(k - 1 - j);
        if (!ok) continue;
        const r = m - 2 * k - q;
        const seen = new Set<string>();
        let fine = true;
        for (let u = 0; u < k + q && fine; u++) { const s = d(u); if (seen.has(s)) fine = false; seen.add(s); }
        for (let u = 2 * k + q; u < m && fine; u++) { const s = d(u); if (seen.has(s)) fine = false; seen.add(s); }
        if (!fine) continue;
        const s0 = (p + 2 * k + q) % m;
        const total = r + k + q;
        const wrapped = s0 + total - 1 >= m;
        const idx: number[] = [];
        for (let u = 0; u < r; u++) idx.push((s0 + u) % m);
        for (let u = 0; u < k + q; u++) idx.push((p + u) % m);
        if (idx.some((i, u) => (u < r || u >= r + k) && turnsAt(i))) continue;
        const rows = idx.map((i, u): TurnRow => {
          const stem = u >= r && u < r + k;
          const occ = stem || i !== 0 ? stops.flatMap((s, j) => (s === c[i] ? [j] : [])) : [0, n - 1];
          const row: TurnRow = { i, occ, gaps: [], first: u === 0, last: u === idx.length - 1, once: !stem };
          if (wrapped && s0 + u < m) row.lead = true;
          if (u < r) row.arc = u === 0 ? "start" : "mid";
          else if (u === r) row.arc = "end";
          else if (u === r + k - 1) { row.arc = "start"; }
          else if (u > r + k - 1) row.arc = u === idx.length - 1 ? "end" : "mid";
          return row;
        });
        found.push({ rows, tipTop: false, tipBottom: false, start: s0, topLoop: true });
      }
    }
  }
  if (!found.length) return null;
  if (topFirst) {
    const top = (t: TurnedLine) => c[t.rows.find((x) => x.arc === "end")!.i], bottom = (t: TurnedLine) => c[t.rows.find((x, u) => x.arc === "start" && u > 0 && !x.once)!.i];
    const pick = found.find((t) => topFirst(top(t), bottom(t)));
    if (pick) return pick;
  }
  return found[0];
}
