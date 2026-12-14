import { ROW, type RunRows } from "../map/runRows";

/** A stop can split one pass into touching windows, even across the ends of a lap. */
export function repeatedEdge({ runRows }: { runRows?: RunRows }): number | null {
  if (!runRows) return null;
  for (const rows of [runRows.own, runRows.back]) {
    if (rows.length < 2 * ROW) continue;
    const seen = new Map<number, number[]>();
    for (let i = 0; i < rows.length; i += ROW) {
      const piece = rows[i], track = rows[i + 1], lo = rows[i + 2], hi = rows[i + 3], dir = rows[i + 4];
      const visits = seen.get(piece);
      if (!visits) {
        seen.set(piece, [i]);
        continue;
      }
      for (const j of visits) {
        if (rows[j + 1] === track && rows[j + 4] === dir &&
            Math.max(lo, rows[j + 2]) < Math.min(hi, rows[j + 3])) return piece;
      }
      visits.push(i);
    }
  }
  return null;
}
