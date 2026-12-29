// T-4896: a rail line on exact stops (`TrackApi::set_line_exact`, notes/T-3980.md): the Stops heading's switch, and the
// line's stops as a plain numbered list in running order, the way out and then the way back (`TrackApi::line_visits`).

import type { ComponentChildren } from "preact";
import { useEffect } from "preact/hooks";
import { t as tr, tNumber } from "../../i18n";
import { complexOf } from "../../game/complexView";
import { openEndText } from "../../game/endWhy";
import { stationNodes } from "../../game/links";
import { shown as pendingShown } from "../../game/pending";
import { linesById, world } from "../../game/world";
import type { Vehicle } from "../../game/vehicle";
import type { LineVia } from "../../game/types";
import { stopRowAdd, selection, loopTap, viaTap, type RailAddPosition } from "../../game/ui";
import { setListHot } from "../../map/hovered";
import type { EditOp } from "../../workers/protocol";
import { Icon } from "../widgets";
import { exactRows, type PlaceRef } from "../../game/exactRows";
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

export function RowAddButton({ kind, on, name, onClick }: { kind: "stop" | "waypoint"; on: boolean; name?: string; onClick: () => void }) {
  const label = name === undefined
    ? tr(kind === "stop" ? "exactStops.stopAfterWaypoint" : "exactStops.waypointAfterWaypoint")
    : tr(kind === "stop" ? "exactStops.addStop" : "exactStops.addWaypoint", { name });
  return (
    <button class={"btn icon mini" + (on ? " on" : "")} aria-pressed={on}
      data-tip={on ? tr("exactStops.stopAdding") : label} aria-label={label} onClick={onClick}>
      {kind === "stop" ? <Icon.plus /> : <Icon.waypoint />}
    </button>
  );
}

export function RowRemoveButton({ name, tip, onClick }: { name?: string; tip?: string; onClick: () => void }) {
  const label = name === undefined ? tr("lineInspector.removeWaypoint") : tr("lineInspector.removeStop", { name });
  return (
    <button class="btn icon mini danger" data-tip={tip ?? (name === undefined ? label : tr("lineInspector.takeOut"))} aria-label={label} onClick={onClick}>
      <Icon.cross />
    </button>
  );
}

export function RowAddingLine({ text }: { text: string }) {
  return <li class="adding"><span class="grow"><span class="stop-name">+ {text}</span></span></li>;
}

function WaypointRow({ via, inArc, drop, children }: {
  via: LineVia; inArc: boolean; drop?: () => void; children: ComponentChildren;
}) {
  return (
    <li class="via">
      {inArc && <i class="arc mid" aria-hidden="true" />}
      <span class="grow">
        <span class="stop-name" onClick={() => { selection.value = { kind: "track", edge: via.edge }; }}>{tr("lineInspector.waypoint")}</span>
      </span>
      {children}
      {drop && <RowRemoveButton onClick={drop} />}
    </li>
  );
}

export function useRailRows(line: number, stops: number, vias: LineVia[] | undefined, editing: boolean) {
  const n = stops + (vias?.length ?? 0);
  const active = useRowAdd(line, n, editing);
  const controls = (index: number, position: RailAddPosition, name?: string) => {
    const kind = active?.index === index ? active.kind : null;
    const button = (add: "waypoint" | "stop") => (
      <RowAddButton kind={add} on={kind === add} name={name} onClick={() => {
        loopTap.value = viaTap.value = false;
        stopRowAdd.value = kind === add ? null : { mode: "rail", line, index, n, kind: add, ...position };
      }} />
    );
    return {
      buttons: editing && <>{button("waypoint")}{button("stop")}</>,
      hint: editing && kind && <RowAddingLine text={tr(kind === "waypoint" ? "exactStops.addWaypointHint" : "exactStops.addStopHint")} />,
    };
  };
  const waypointRows = (run: number, gap: number, reverse: boolean, inArc: boolean, drop?: (ref: PlaceRef) => void) => {
    if (!vias?.length) return [];
    const held = vias.filter((v) => v.run === run && v.gap === gap);
    if (reverse) held.reverse();
    return held.map((v) => {
      // (station rows use the indices from 0 up)
      const add = controls(-1 - v.n, { by: { n: v.n, seen: { vias } }, before: reverse });
      return (
        <>
          <WaypointRow via={v} inArc={inArc} drop={editing && drop ? () => drop({ n: v.n, seen: { vias } }) : undefined}>{add.buttons}</WaypointRow>
          {add.hint}
        </>
      );
    });
  };
  return { controls, waypointRows };
}

export function ExactStops({ line, lineNum, vehicle, visits, flip = false, colour, name, editing, vias, onDrop }: {
  line: string; lineNum: number; vehicle: Vehicle; visits: number[]; flip?: boolean; colour: string; name: ReadonlyMap<string, string>; editing: boolean; vias?: LineVia[]; onDrop: (ref: PlaceRef) => void;
}) {
  const rows = exactRows(visits, flip);
  const w = world.value, input = w && linesById(w).get(line);
  const anyTip = (station: string) => (input && openEndText(input, w.lineStats[line], stationNodes(station))) || tr("exactStops.anyTip", { vehicle });
  const { controls, waypointRows } = useRailRows(lineNum, rows.length, vias, editing);
  // a stop's boardings count both ways: they go on its first row (hidden while editing exact stops, T-5143)
  const counted = new Set<number>();
  return (
    <ul class="stops exact" style={{ "--c": colour }}>
      {rows.map((r, k) => {
        const s = String(r.node);
        const label = name.get(s) ?? "";
        const first = !editing && r.place >= 0 && !counted.has(r.place);
        if (first) counted.add(r.place);
        const add = controls(k, { by: { n: r.next.n, seen: { visits } } }, label);
        return (
          <>
            <li data-station={s} onMouseEnter={() => setListHot({ stations: complexOf(s) })} onMouseLeave={() => setListHot(null)}>
              <span class="grow">
                <span class={"visit-n num" + (r.pin === 1 ? "" : " auto")} data-tip={r.pin === 2 ? anyTip(s) : tr(r.pin === 0 ? "exactStops.autoTip" : "exactStops.pinnedTip")}>{tNumber(k + 1)}</span>
                <span class="stop-name" onClick={() => { selection.value = { kind: "station", station: s }; }}>{label}</span>
              </span>
              {!editing && (first ? <StopToday line={line} i={r.place} /> : <span class="n" />)}
              {editing && (
                <>
                  {add.buttons}
                  <RowRemoveButton name={label} tip={tr("lineInspector.removeStop", { name: label })} onClick={() => onDrop({ n: r.n, seen: { visits } })} />
                </>
              )}
            </li>
            {add.hint}
            {waypointRows(r.next.run, r.next.hop, false, false, onDrop)}
          </>
        );
      })}
    </ul>
  );
}
