// T-4896: a rail line on exact stops (`TrackApi::set_line_exact`, notes/T-3980.md): the Stops heading's switch, and the
// line's stops as a plain numbered list in running order, the way out and then the way back (`TrackApi::line_visits`).

import { useEffect } from "preact/hooks";
import { t as tr, tNumber } from "../../i18n";
import { complexOf } from "../../game/complexView";
import { shown as pendingShown } from "../../game/pending";
import { planStopsOf, type LineInput, type LineStats, type LineVia } from "../../game/types";
import { turnedLine } from "../../game/turnedLine";
import { exactRowAdd, selection } from "../../game/ui";
import { setListHot } from "../../map/hovered";
import type { EditOp } from "../../workers/protocol";
import { Icon } from "../widgets";
import { StopToday } from "./LineInspector";

/** A row of the list: the run (0 out, 1 back), its index in that run's stored `exact_stops`, the stop's place in the
 * line's stops (-1 where the way back stops at other stations than the way out), the station, its platform `(side, platPlace)`,
 * and the exact hop `(afterRun, afterHop, afterFrom, afterTo)` that follows it */
export interface Visit { run: number; runIdx: number; place: number; node: number; side: number; platPlace: number; pin: number; afterRun: number; afterHop: number; afterFrom: number; afterTo: number }

function sameStop(a: Visit, b: Visit): boolean {
  if (a.node !== b.node) return false;
  if (a.side < 0 || b.side < 0) return true;
  return a.side === b.side && a.platPlace === b.platPlace;
}

/** `line_visits` (seven numbers a visit: `[run, place, node, stops_here, side, plat_place, pin]`) as the list's rows:
 * only where trains stop, and each shared terminus once, since the way back starts at the far terminus and ends back
 * at the first. When `flip` is true (matching simple mode's north/west-first orientation) and run 1 has stops, starts
 * the cycle with run 1 followed by run 0 so the displayed first terminus matches simple mode while keeping true `(run, runIdx)`. */
export function exactRows(v: ArrayLike<number>, flip = false): Visit[] {
  const byRun: [Visit[], Visit[]] = [[], []];
  const runStops: [number[], number[]] = [[], []];
  for (let k = 0; k + 6 < v.length; k += 7) {
    const run = v[k];
    if (run !== 0 && run !== 1) continue;
    const idx = runStops[run].length;
    const node = v[k + 2];
    runStops[run].push(node);
    if (v[k + 3] !== 1) continue;
    byRun[run].push({ run, runIdx: idx, place: v[k + 1], node, side: v[k + 4], platPlace: v[k + 5], pin: v[k + 6], afterRun: run, afterHop: idx, afterFrom: node, afterTo: -1 });
  }
  const order: (0 | 1)[] = flip && byRun[1].length > 0 ? [1, 0] : [0, 1];
  const out: Visit[] = [];
  for (const run of order) {
    for (const row of byRun[run]) {
      const last = out[out.length - 1];
      if (last && last.run !== row.run && sameStop(last, row)) {
        last.afterRun = row.run;
        last.afterHop = row.runIdx;
        last.afterFrom = row.node;
        continue;
      }
      out.push(row);
    }
  }
  const loopClosed = out.length > 1 && out[0].run === 0 && out[out.length - 1].run === 0
    && runStops[0].length >= 3 && runStops[0][0] === runStops[0][runStops[0].length - 1]
    && out[out.length - 1].node === out[0].node;
  if (loopClosed || (out.length > 1 && sameStop(out[out.length - 1], out[0]))) out.pop();
  for (const r of out) {
    const stops = runStops[r.afterRun];
    r.afterFrom = stops?.[r.afterHop] ?? r.node;
    r.afterTo = stops?.[r.afterHop + 1] ?? -1;
  }
  return out;
}

/** T-5432: the line's plan closes on its first stop. `st` is what its trains run, so for a partly built line (T-3474)
 * the plan's own ends say it. */
export function planLoops(l: Pick<LineInput, "stops" | "planStops">, st: Pick<LineStats, "loop"> | undefined): boolean {
  const p = l.planStops;
  return p ? p.length >= 3 && p[0] === p[p.length - 1] : !!st?.loop;
}

/** Single stop-count rule shared by the line inspector panel and the Edit stops banner: the stops of its plan, which
 * the map draws and Edit stops edits (T-5432: a partly built line's too, not only the part its trains run). */
export function displayedStopCount(l: Pick<LineInput, "stops" | "planStops">, st: LineStats | undefined): number {
  if (st?.exact?.visits.length) return exactRows(st.exact.visits).length;
  const turned = st && !l.planStops ? turnedLine(l.stops, st) : null;
  return turned ? turned.rows.length : planStopsOf(l).length - (planLoops(l, st) ? 1 : 0);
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

export function ExactStops({ line, lineNum, visits, flip = false, colour, name, editing, vias, onDropVia, onDropStop }: {
  line: string; lineNum: number; visits: number[]; flip?: boolean; colour: string; name: ReadonlyMap<string, string>; editing: boolean; vias?: LineVia[]; onDropVia?: (index: number) => void; onDropStop?: (run: number, index: number) => void;
}) {
  const rows = exactRows(visits, flip);
  const adding = exactRowAdd.value;
  const active = adding && adding.line === lineNum && adding.n === rows.length ? adding : null;
  useEffect(() => {
    const cur = exactRowAdd.peek();
    if (cur && cur.line === lineNum && (!editing || cur.n !== rows.length)) exactRowAdd.value = null;
  }, [lineNum, editing, rows.length]);
  useEffect(() => () => { if (exactRowAdd.peek()?.line === lineNum) exactRowAdd.value = null; }, [lineNum]);
  // a stop's boardings count both ways: they go on its first row (hidden while editing exact stops, T-5143)
  const counted = new Set<number>();
  return (
    <ul class="stops exact" style={{ "--c": colour }}>
      {rows.map((r, k) => {
        const s = String(r.node);
        const label = name.get(s) ?? "";
        const first = !editing && r.place >= 0 && !counted.has(r.place);
        if (first) counted.add(r.place);
        const addWayOn = active?.index === k && active.kind === "waypoint";
        const addStopOn = active?.index === k && active.kind === "stop";
        const arm = (kind: "stop" | "waypoint") => {
          exactRowAdd.value = active?.index === k && active.kind === kind
            ? null
            : { line: lineNum, index: k, n: rows.length, kind, place: r.place, run: r.run, node: r.node, afterRun: r.afterRun, afterHop: r.afterHop, afterFrom: r.afterFrom, afterTo: r.afterTo };
        };
        return (
          <>
            <li data-station={s} onMouseEnter={() => setListHot({ stations: complexOf(s) })} onMouseLeave={() => setListHot(null)}>
              <span class="grow">
                <span class="visit-n num">{tNumber(k + 1)}</span>
                <span class="stop-name" onClick={() => { selection.value = { kind: "station", station: s }; }}>{label}</span>
              </span>
              {!editing && (first ? <StopToday line={line} i={r.place} /> : <span class="n" />)}
              {editing && (
                <>
                  <button class={"btn icon mini" + (addWayOn ? " on" : "")} aria-pressed={addWayOn}
                    data-tip={tr(addWayOn ? "exactStops.stopAdding" : "exactStops.addWaypoint", { name: label })}
                    aria-label={tr("exactStops.addWaypoint", { name: label })}
                    onClick={() => arm("waypoint")}>
                    <Icon.waypoint />
                  </button>
                  <button class={"btn icon mini" + (addStopOn ? " on" : "")} aria-pressed={addStopOn}
                    data-tip={tr(addStopOn ? "exactStops.stopAdding" : "exactStops.addStop", { name: label })}
                    aria-label={tr("exactStops.addStop", { name: label })}
                    onClick={() => arm("stop")}>
                    <Icon.plus />
                  </button>
                  {onDropStop && (
                    <button class="btn icon mini danger"
                      data-tip={tr("lineInspector.removeStop", { name: label })}
                      aria-label={tr("lineInspector.removeStop", { name: label })}
                      onClick={() => onDropStop(r.run, r.runIdx)}>
                      <Icon.cross />
                    </button>
                  )}
                </>
              )}
            </li>
            {editing && active?.index === k && (
              <li class="adding">
                <span class="grow"><span class="stop-name">+ {tr(active.kind === "waypoint" ? "exactStops.addWaypointHint" : "exactStops.addStopHint")}</span></span>
              </li>
            )}
            {(vias ?? []).filter((v) => v.run === r.afterRun && v.gap === r.afterHop).map((v) => (
              <li class="via" key={`via-${v.index}`}>
                <span class="grow">
                  <span class="stop-name" onClick={() => { selection.value = { kind: "track", edge: v.edge }; }}>{tr("lineInspector.waypoint")}</span>
                </span>
                {editing && onDropVia && (
                  <button class="btn icon mini danger" data-tip={tr("lineInspector.removeWaypoint")} aria-label={tr("lineInspector.removeWaypoint")} onClick={() => onDropVia(v.index)}>
                    <Icon.cross />
                  </button>
                )}
              </li>
            ))}
          </>
        );
      })}
    </ul>
  );
}
