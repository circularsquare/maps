// T-4896: a rail line on exact stops (`TrackApi::set_line_exact`, notes/T-3980.md): the Stops heading's switch, and the
// line's stops as a plain numbered list in running order, the way out and then the way back (`TrackApi::line_visits`).

import { t as tr, tNumber } from "../../i18n";
import { complexOf } from "../../game/complexView";
import { shown as pendingShown } from "../../game/pending";
import { selection } from "../../game/ui";
import { setListHot } from "../../map/hovered";
import type { EditOp } from "../../workers/protocol";
import { StopToday } from "./LineInspector";

/** A row of the list: the run (0 out, 1 back), the stop's place in the line's stops (-1 where the way back stops at other
 * stations than the way out), the station the run stops at there */
export interface Visit { run: number; place: number; node: number }

/** `line_visits` (four numbers a visit) as the list's rows: only where trains stop, and each simple terminus
 * once, since the way back starts at the far terminus and ends back at the first */
export function exactRows(v: ArrayLike<number>): Visit[] {
  const out: Visit[] = [];
  for (let k = 0; k + 3 < v.length; k += 4) {
    if (v[k + 3] !== 1) continue;
    const row = { run: v[k], place: v[k + 1], node: v[k + 2] };
    const last = out[out.length - 1];
    if (row.run === 1 && last?.run === 0 && last.node === row.node) continue;
    out.push(row);
  }
  if (out.length > 1 && out[out.length - 1].node === out[0].node) out.pop();
  return out;
}

/** The switch, sent through the panel's stop edit queue (`send`) so it lands after the stop clicks before it */
export function ExactToggle({ line, on, send }: { line: number; on: boolean; send: (op: EditOp) => void }) {
  const now = pendingShown(`line:${line}`, "exact", on);
  return (
    <button class={"btn text mini exact-toggle" + (now ? " on" : "")} aria-pressed={now} data-tip={tr("exactStops.toggleTip")}
      onClick={() => send({ op: "lineExact", line, on: !now })}>
      {tr("exactStops.toggle")}
    </button>
  );
}

export function ExactStops({ line, visits, colour, name }: { line: string; visits: number[]; colour: string; name: ReadonlyMap<string, string> }) {
  // a stop's boardings count both ways: they go on its first row
  const counted = new Set<number>();
  return (
    <ul class="stops exact" style={{ "--c": colour }}>
      {exactRows(visits).map((r, k) => {
        const s = String(r.node);
        const first = r.place >= 0 && !counted.has(r.place);
        if (first) counted.add(r.place);
        return (
          <li data-station={s} onMouseEnter={() => setListHot({ stations: complexOf(s) })} onMouseLeave={() => setListHot(null)}>
            <span class="grow">
              <span class="visit-n num">{tNumber(k + 1)}</span>
              <span class="stop-name" onClick={() => { selection.value = { kind: "station", station: s }; }}>{name.get(s)}</span>
            </span>
            {first ? <StopToday line={line} i={r.place} /> : <span class="n" />}
          </li>
        );
      })}
    </ul>
  );
}
