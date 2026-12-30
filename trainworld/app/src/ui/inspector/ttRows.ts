import { stopKey } from "../../game/complexView";
import { groupRows, pathPlaces } from "../../game/groupLayout";
import { run0Stop, runStops } from "../../game/lineRuns";
import type { LineInput, WorldView } from "../../game/types";

/** The table's rows in each direction (0: the axis line's run 0 way down), and where each line's trains go in them. */
export interface TtLayout {
  rows: [readonly string[], readonly string[]];
  /** Per line and run, rows in travel order (-1 off the table). A flipped line's run 0 uses direction 1. */
  rowOf: [number[], number[]][];
  /** per line, per direction, the rows its trains run through without stopping ("|"); none: every row between
   * a train's first and last */
  fill: ([Uint8Array, Uint8Array] | null)[];
  /** per line: its run 0 goes up the table */
  flipped: boolean[];
}

/** A line's table: its stops down the side. */
export function lineRows(l: LineInput, back?: string[]): TtLayout {
  const rows: TtLayout["rows"] = [l.stops, runStops(l.stops, back, 1)];
  const indices = (row: readonly string[]) => row.map((_, i) => i);
  return { rows, rowOf: [[indices(rows[0]), indices(rows[1])]], fill: [null], flipped: [false] };
}

export function backIndices(stops: string[], back?: string[]) {
  const index = back && new Map(stops.map((id, i) => [id, i]));
  return (back ?? stops).map((_, m) => run0Stop(stops, back, m, index));
}

/** The axis line comes first so its station names take precedence at shared stops. */
export function groupTable(w: WorldView, lines: readonly LineInput[]): TtLayout {
  const ins = lines.map((l) => ({ num: l.num, places: pathPlaces(l.stops, w.lineStats[l.id]?.passed ?? [], stopKey) }));
  // the places some line stops at, top to bottom
  const pos = groupRows(ins, undefined, 0).filter((r) => r.cells.some((c) => c?.stop));
  const P = pos.length, L = lines.length;
  const stopsAt = (k: number, p: number) => !!pos[p].cells[k]?.stop;
  // each line's stops' places (a loop's last stop at its first's)
  const placeOf = lines.map((l, k) => {
    const out = l.stops.map(() => -1);
    pos.forEach((r, p) => { const c = r.cells[k]; if (c?.stop && c.index >= 0 && c.index < out.length) out[c.index] = p; });
    l.stops.forEach((s, i) => {
      if (out[i] >= 0) return;
      const key = stopKey(s);
      out[i] = pos.findIndex((r) => r.key === key && !!r.cells[k]?.stop);
    });
    return out;
  });
  const flipped = placeOf.map((ps) => { const on = ps.filter((p) => p >= 0); return on.length > 1 && on[on.length - 1] < on[0]; });
  const stations = pos.map((r) => r.cells.find((c) => c?.stop)!.station);
  const rowAt = (d: number, p: number) => p < 0 || !d ? p : P - 1 - p;
  const rowOf = placeOf.map((ps, k): [number[], number[]] => {
    const l = lines[k], dir = flipped[k] ? 1 : 0;
    const back = backIndices(l.stops, w.lineStats[l.id]?.backRun);
    return [ps.map(p => rowAt(dir, p)), back.map(i => rowAt(1 - dir, ps[i] ?? -1))];
  });
  // where a line runs through without stopping: a station it passes, or one between two of its stops where another
  // line stopping at both stops too (a local beside an express); never another branch's stations
  const fill = lines.map((_, k): [Uint8Array, Uint8Array] => {
    const by = new Uint8Array(P);
    pos.forEach((r, p) => { if (r.cells[k] && !r.cells[k]!.stop) by[p] = 1; });
    const own = [...new Set(placeOf[k].filter((p) => p >= 0))].sort((a, b) => a - b);
    for (let i = 0; i + 1 < own.length; i++) {
      const a = own[i], b = own[i + 1];
      for (let j = 0; j < L; j++) {
        if (j === k || !stopsAt(j, a) || !stopsAt(j, b)) continue;
        for (let p = a + 1; p < b; p++) if (stopsAt(j, p)) by[p] = 1;
      }
    }
    return [by, by.slice().reverse()];
  });
  return { rows: [stations, stations.slice().reverse()], rowOf, fill, flipped };
}
