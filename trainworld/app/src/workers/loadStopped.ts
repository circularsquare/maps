import { LINE_COL, LINE_INFO_STRIDE } from "./infoRows";

/** The lines of a v0.4 save that stopped, as `load_changes` triples of kind 0. `info` is `lines_info` before any edit
 * renumbers a line, `days` the save's own `lineDays`. A line ran if it has an entry in the record's last 7 days, which
 * a line that runs only on weekends has too. */
export function stoppedOnLoad(info: Float64Array, days: ReadonlyMap<number, readonly (readonly [number, number, number])[]>): number[] {
  const newest = Math.max(...[...days.values()].map((l) => l[l.length - 1][0]));
  // v0.3 saves have no record, and v0.4 wrote it under ids that no longer matched once a line had been deleted
  // (T-4713), which shows only as an id past the last line. Neither says which lines ran.
  const unusable = !days.size || Math.max(...days.keys()) >= info.length / LINE_INFO_STRIDE;
  const out: number[] = [];
  for (let i = 0; i < info.length; i += LINE_INFO_STRIDE) {
    const id = info[i + LINE_COL.id], last = days.get(id)?.at(-1)?.[0];
    const stopped = unusable
      ? info[i + LINE_COL.broken] === 1
      : info[i + LINE_COL.running] === 0 && last !== undefined && last > newest - 7;
    if (stopped) out.push(0, id, 0);
  }
  return out;
}
