import type { LineStats } from "./types";

export function runsOf(stops: string[], st: LineStats) {
  return st?.backRun ? stops.concat(st.backRun) : stops;
}

export function runsFit(n: number, st: LineStats) {
  return st.stopS[0]?.length === n && st.stopS[1]?.length === (st.backRun?.length ?? n);
}

export function figuresFit(loads: readonly Float32Array[] | undefined, n: number, back?: number, solved?: { backCount?: number }) {
  const n1 = back ?? n;
  return (!solved || solved.backCount === back) && !!loads?.length && n >= 2 && n1 >= 2 && loads.every(p => p.length === n + n1 - 2);
}

export function stretchIndex(n: number, run: number, j: number) {
  return run === 0 ? j : n - 1 + j;
}

// Until both directions have their own rows on the map, only equal counts can be paired.
export function paired(n: number, back = n) {
  return n === back;
}

export function atStop(row: Float32Array, k: number, separate: boolean) {
  return separate ? row[k] : row[k] + row[row.length - 1 - k];
}
