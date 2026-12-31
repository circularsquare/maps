import { LINE_COL, LINE_INFO_STRIDE } from "./infoRows";

/** The lines that ran when a save without `SaveHeader.running` was written, for `load_changes`. `info` is
 * `lines_info` before any edit renumbers a line, `days` the save's own `lineDays`. A v0.4 line ran if it has an
 * entry in the record's last 7 days, which a line that runs only on weekends has too; a v0.5 line if it has one on
 * the newest day or the day before. */
export function ranAtSave(info: Float64Array, days: ReadonlyMap<number, readonly (readonly [number, number, number])[]>, v04: boolean): number[] {
  const newest = Math.max(...[...days.values()].map((l) => l[l.length - 1][0]));
  // v0.3 saves have no record, and one could be written under ids that no longer matched once a line had been deleted
  // (T-4713), which shows only as an id past the last line. Neither says which lines ran: for a v0.4 or older save
  // every line not waiting on blueprint track counts, for a later one none.
  const unusable = !days.size || Math.max(...days.keys()) >= info.length / LINE_INFO_STRIDE;
  if (unusable && !v04) return [];
  const window = v04 ? 7 : 2;
  const out: number[] = [];
  for (let i = 0; i < info.length; i += LINE_INFO_STRIDE) {
    const id = info[i + LINE_COL.id], last = days.get(id)?.at(-1)?.[0];
    const ran = unusable
      ? info[i + LINE_COL.built] === 1 || info[i + LINE_COL.broken] === 1
      : last !== undefined && last > newest - window;
    if (ran) out.push(id);
  }
  return out;
}
