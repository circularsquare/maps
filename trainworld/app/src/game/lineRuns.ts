import type { LineStats } from "./types";

export function runsOf(stops: string[], st: LineStats | undefined) {
  return st?.backRun ? stops.concat(st.backRun) : stops;
}

export function runsFit(n: number, st: LineStats) {
  return st.stopS[0]?.length === n && st.stopS[1]?.length === (st.backRun?.length ?? n);
}

/** Whether run `r` receives riders staying aboard from another run (`fed`) and carries riders past
 * its last stop (`ridesOn`), matching `boarding.rs::line_carry`. */
export function runCarry(st: LineStats | undefined, n: number, r: number): { fed: boolean; ridesOn: boolean } {
  const ro = st?.runsOn;
  if (!ro) return { fed: false, ridesOn: false };
  const live = st.oneWay ? 1 : 2;
  const fits = (p: number) => p >= 0 && p < live && st.stopS[p].length === (p === 0 ? n : st.backRun?.length ?? n);
  const ok = (p: number) => fits(p) && fits(ro[p]);
  return { ridesOn: ok(r), fed: (ok(0) && ro[0] === r) || (ok(1) && ro[1] === r) };
}

export function figuresFit(loads: readonly Float32Array[] | undefined, n: number, back?: number, solved?: { backCount?: number }) {
  const n1 = back ?? n;
  return (!solved || solved.backCount === back) && !!loads?.length && n >= 2 && n1 >= 2 && loads.every(p => p.length === n + n1 - 2);
}

export function stretchIndex(n: number, run: number, j: number) {
  return run === 0 ? j : n - 1 + j;
}

type Stops = readonly (string | number)[];

export function runStops<T extends string | number>(stops: readonly T[], back: readonly T[] | undefined, run: number) {
  return run === 0 ? stops : back ?? [...stops].reverse();
}

export function run0Stop(stops: Stops, back: Stops | undefined, m: number, index?: ReadonlyMap<string | number, number>) {
  if (!back) return stops.length - 1 - m;
  // A loop's two ends can have the same station id.
  if (m === back.length - 1 && back[m] === stops[0]) return 0;
  return index ? index.get(back[m]) ?? -1 : stops.lastIndexOf(back[m]);
}

export function countedStops<T extends string | number>(stops: readonly T[], back: readonly T[] | undefined): readonly T[] {
  if (!back) return stops;
  const index = new Map<string | number, number>(stops.map((id, k) => [id, k]));
  let out: T[] | null = null;
  for (let m = 0; m < back.length; m++) {
    if (run0Stop(stops, back, m, index) < 0) (out ??= [...stops]).push(back[m]);
  }
  return out ?? stops;
}

// Only shared stops bound a stretch on both runs. Grouping them keeps a whole line linear even
// when many consecutive stops are served in just one direction.
function* sharedSpans(stops: Stops, back: Stops) {
  const index = new Map(stops.map((id, k) => [id, k]));
  let start = -1, previous = -1;
  for (let m = 0; m < back.length; m++) {
    const k = run0Stop(stops, back, m, index);
    if (k < 0) continue;
    if (start >= 0) yield { start, end: m, lo: Math.min(k, previous), hi: Math.max(k, previous) };
    start = m;
    previous = k;
  }
}

export function run0Cover(stops: Stops, back: Stops | undefined, j: number): [number, number] {
  if (!back) {
    const hi = run0Stop(stops, back, j);
    return [hi - 1, hi];
  }
  for (const { start, end, lo, hi } of sharedSpans(stops, back)) if (start <= j && j < end) return [lo, hi];
  return [0, 0];
}

export function backLoads(row: Float32Array, stops: Stops, back: Stops | undefined) {
  if (!back) return undefined;
  const out = new Float32Array(stops.length - 1);
  for (const { start, end, lo, hi } of sharedSpans(stops, back)) {
    let peak = 0;
    for (let j = start; j < end; j++) peak = Math.max(peak, row[stretchIndex(stops.length, 1, j)]);
    for (let k = lo; k < hi; k++) out[k] = Math.max(out[k], peak);
  }
  return out;
}

export function backLoadAt(row: Float32Array, stops: Stops, back: Stops | undefined, k: number, projected = backLoads(row, stops, back)) {
  return projected?.[k] ?? row[stretchIndex(stops.length, 1, run0Stop(stops, undefined, k + 1))];
}

// The return train enters the highest numbered stretch of its cover first.
function firstBackStretch(lo: number, hi: number) {
  return hi > lo ? hi - 1 : -1;
}

export function run0Stretch(stops: Stops, back: Stops | undefined, run: number, j: number) {
  if (j < 0 || j + 1 >= (run && back ? back : stops).length) return -1;
  return run === 0 ? j : firstBackStretch(...run0Cover(stops, back, j));
}

export function backStretches(stops: Stops, back: Stops) {
  const stretches = new Int32Array(Math.max(0, back.length - 1)).fill(-1);
  for (const { start, end, lo, hi } of sharedSpans(stops, back)) stretches.fill(firstBackStretch(lo, hi), start, end);
  return stretches;
}

export function atStop(row: Float32Array, k: number, separate: boolean) {
  return separate ? row[k] : row[k] + row[row.length - 1 - k];
}
