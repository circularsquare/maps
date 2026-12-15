// T-4896: a rail line on exact stops (`TrackApi::set_line_exact`, notes/T-3980.md): the Stops heading's switch, and the
// line's stops as a plain numbered list in running order, the way out and then the way back (`TrackApi::line_visits`).

import { useEffect } from "preact/hooks";
import { t as tr, tNumber } from "../../i18n";
import { complexOf } from "../../game/complexView";
import { shown as pendingShown } from "../../game/pending";
import type { LineVia } from "../../game/types";
import { stopRowAdd, selection } from "../../game/ui";
import { setListHot } from "../../map/hovered";
import type { EditOp } from "../../workers/protocol";
import { Icon } from "../widgets";
import { exactRows } from "../../game/exactRows";
import { StopToday } from "./LineInspector";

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

export function useRowAdd(lineNum: number, n: number, editing: boolean) {
  const adding = stopRowAdd.value;
  const active = adding && adding.line === lineNum && adding.n === n ? adding : null;
  useEffect(() => {
    const cur = stopRowAdd.peek();
    if (cur && cur.line === lineNum && (!editing || cur.n !== n)) stopRowAdd.value = null;
  }, [lineNum, editing, n]);
  useEffect(() => () => { if (stopRowAdd.peek()?.line === lineNum) stopRowAdd.value = null; }, [lineNum]);
  return active;
}

export function RowAddButton({ kind, on, name, onClick }: { kind: "stop" | "waypoint"; on: boolean; name: string; onClick: () => void }) {
  const label = tr(kind === "stop" ? "exactStops.addStop" : "exactStops.addWaypoint", { name });
  return (
    <button class={"btn icon mini" + (on ? " on" : "")} aria-pressed={on}
      data-tip={on ? tr("exactStops.stopAdding") : label} aria-label={label} onClick={onClick}>
      {kind === "stop" ? <Icon.plus /> : <Icon.waypoint />}
    </button>
  );
}

export function RowRemoveButton({ name, tip = tr("lineInspector.takeOut"), onClick }: { name: string; tip?: string; onClick: () => void }) {
  return (
    <button class="btn icon mini danger" data-tip={tip} aria-label={tr("lineInspector.removeStop", { name })} onClick={onClick}>
      <Icon.cross />
    </button>
  );
}

export function RowAddingLine({ text }: { text: string }) {
  return <li class="adding"><span class="grow"><span class="stop-name">+ {text}</span></span></li>;
}

export function ExactStops({ line, lineNum, visits, flip = false, colour, name, editing, vias, onDropVia, onDropStop }: {
  line: string; lineNum: number; visits: number[]; flip?: boolean; colour: string; name: ReadonlyMap<string, string>; editing: boolean; vias?: LineVia[]; onDropVia?: (index: number) => void; onDropStop?: (run: number, index: number) => void;
}) {
  const rows = exactRows(visits, flip);
  const active = useRowAdd(lineNum, rows.length, editing);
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
          stopRowAdd.value = active?.index === k && active.kind === kind
            ? null
            : { mode: "rail", line: lineNum, index: k, n: rows.length, kind, place: r.place, run: r.run, node: r.node, afterRun: r.afterRun, afterHop: r.afterHop, afterFrom: r.afterFrom, afterTo: r.afterTo };
        };
        return (
          <>
            <li data-station={s} onMouseEnter={() => setListHot({ stations: complexOf(s) })} onMouseLeave={() => setListHot(null)}>
              <span class="grow">
                <span class={"visit-n num" + (r.pin === 1 ? "" : " auto")} data-tip={tr(r.pin === 2 ? "exactStops.anyTip" : r.pin === 0 ? "exactStops.autoTip" : "exactStops.pinnedTip")}>{tNumber(k + 1)}</span>
                <span class="stop-name" onClick={() => { selection.value = { kind: "station", station: s }; }}>{label}</span>
              </span>
              {!editing && (first ? <StopToday line={line} i={r.place} /> : <span class="n" />)}
              {editing && (
                <>
                  <RowAddButton kind="waypoint" on={addWayOn} name={label} onClick={() => arm("waypoint")} />
                  <RowAddButton kind="stop" on={addStopOn} name={label} onClick={() => arm("stop")} />
                  {onDropStop && (
                    <RowRemoveButton name={label} tip={tr("lineInspector.removeStop", { name: label })} onClick={() => onDropStop(r.run, r.runIdx)} />
                  )}
                </>
              )}
            </li>
            {editing && active?.index === k && (
              <RowAddingLine text={tr(active.kind === "waypoint" ? "exactStops.addWaypointHint" : "exactStops.addStopHint")} />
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
