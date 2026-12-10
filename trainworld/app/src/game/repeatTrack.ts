// T-3562: a line whose run goes over the same piece of track twice in the same direction. Going over a
// piece out and back (opposite directions) is how every line works and is not flagged.

import { backPathOf, type RunRows } from "../map/runRows";

/** The edge where a run's path first repeats a piece in the same direction (a path entry is
 * `edge << 1 | direction`), or null. A line with a separate return path is checked run by run.
 * A loop line's lap is cyclic: a last entry equal to its first is the arrival half of the same pass
 * through a mid-piece first stop, not a second pass. */
export function repeatedEdge(
  l: { path: readonly number[]; back?: readonly number[]; runRows?: RunRows } & (
    | { loop: "circle" | "balloon" | null; loopKind?: undefined }
    | { loopKind: number; loop?: undefined }
  ),
): number | null {
  const loop = !!(l.loop || l.loopKind);
  for (const run of [l.path, l.back ?? backPathOf(l.runRows)]) {
    if (!run) continue;
    // Drop a cyclic lap's closing half on the first stop's piece so one pass isn't read as two.
    const end = loop && run.length > 1 && run[run.length - 1] === run[0] ? run.length - 1 : run.length;
    const seen = new Set<number>();
    for (let i = 0; i < end; i++) {
      const p = run[i];
      if (seen.has(p)) return p >> 1;
      seen.add(p);
    }
  }
  return null;
}
