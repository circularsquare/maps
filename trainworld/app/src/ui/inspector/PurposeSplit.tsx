// Riders by trip purpose under a line's riders and a station's boardings (T-165, SPEC 8): a thin
// stacked bar in the purpose colours (game/purposes.ts, the purpose pie's), each segment's hover
// naming the purpose and its share (T-293: no forecast counts); no key (T-669). While the map's
// purpose filter is on, the purpose it draws is ringed in the bar (DECISIONS 2026-10-12).
//
// The figures are `DemandView.purposes` (T-158), summed over exactly the stops the inspector's own
// total sums, so the parts add up to the number shown above them.

import { demandView, type DemandView } from "../../game/demand";
import { PURPOSES, purposeColour, splitFilter, type PurposeKey } from "../../game/purposes";
import { purposeFilter } from "../../game/ui";
import { t } from "../../i18n";
import { SegBar } from "../widgets";
import { pctOf } from "../../game/tripText";

/** What to count: a whole line (`at` left out, its riders a day), some of its stops' boardings
 * (indices into the line's stops), or a set of stations' boardings (`stations`, T-3335). */
export type SplitScope = ({ line: string; at?: number[] } | { stations: string[] })[];

function sum(dv: DemandView, scope: SplitScope, key?: PurposeKey): number {
  let s = 0;
  for (const item of scope) {
    if ("stations" in item) {
      const st = key ? dv.purposes?.get(key)?.stations : dv.stations;
      if (st) for (const id of item.stations) s += st.get(id)?.boardings ?? 0;
      continue;
    }
    const { line, at } = item;
    const d = key ? dv.purposes?.get(key)?.lines.get(line) : dv.lines.get(line);
    if (!d) continue;
    if (!at) s += d.ridersPerDay;
    else for (const k of at) s += d.boardings[k] ?? 0;
  }
  return s;
}

/** Each purpose's share of `scope`'s riders (or boardings), and the total; null before demand. */
export function purposeSplit(dv: DemandView | null, scope: SplitScope): { parts: { key: PurposeKey; n: number }[]; total: number } | null {
  if (!dv?.purposes || !scope.some((item) => ("stations" in item ? item.stations.some((id) => dv.stations.has(id)) : dv.lines.has(item.line)))) return null;
  return { parts: PURPOSES.map(({ key }) => ({ key, n: sum(dv, scope, key) })), total: sum(dv, scope) };
}

/** A list item for a `.rows` list. `unit`: "riders" for a line, "boardings" for a station. */
export function PurposeSplit({ scope, unit }: { scope: SplitScope; unit: string }) {
  const split = purposeSplit(demandView.value, scope);
  if (!split) return null;
  const all = split.parts.reduce((a, p) => a + p.n, 0);
  if (all <= 0) return null;
  const of = (key: PurposeKey) => split.parts.find((p) => p.key === key)!.n;
  const shown = splitFilter(purposeFilter.value, of("holidays"), of("longer"));
  // T-293: shares only; the panels count today's riders, not a whole day's forecast
  const words = (p: { key: PurposeKey; n: number }) =>
    t("purposeSplit.words", { name: PURPOSES.find((q) => q.key === p.key)!.name, share: pctOf(p.n, all), unit });
  return (
    <li class="purpose-split">
      <SegBar kind="split-bar" label={t("purposeSplit.label", { parts: split.parts.map(words).join("; ") })}
        parts={split.parts.map((p) => ({ share: p.n / all, cls: p.key === shown ? "shown" : undefined, colour: purposeColour(p.key), tip: words(p) }))} />
    </li>
  );
}
