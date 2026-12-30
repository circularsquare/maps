import type { ComponentChildren } from "preact";
import { useEffect } from "preact/hooks";
import { t as tr, tNumber } from "../../i18n";
import { shown as pendingShown } from "../../game/pending";
import type { LineVia } from "../../game/types";
import { stopRowAdd, selection, loopTap, viaTap, type RailAddPosition } from "../../game/ui";
import type { EditOp } from "../../workers/protocol";
import { Icon } from "../widgets";
import type { Call, PlaceRef, GapPlace } from "../../game/exactRows";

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
  const waypointRows = ({ via, before }: Exclude<GapPlace, Call>, inArc: boolean, drop: (ref: PlaceRef) => void) => {
    const by = { n: via.n, seen: { vias } };
    const add = controls(-1 - via.n, { by, before });
    return (
      <>
        <WaypointRow via={via} inArc={inArc} drop={editing ? () => drop(by) : undefined}>{add.buttons}</WaypointRow>
        {add.hint}
      </>
    );
  };
  return { controls, waypointRows };
}

export function CallNumbers({ calls, marked, choose }: {
  calls: Call[]; marked: Call; choose?: (call: Call) => void;
}) {
  return <span class="visit-numbers">{calls.map((call, k) => {
    const n = tNumber(call.number);
    const cls = "visit-n num" + (call.visit.pin === 1 ? "" : " auto");
    const platform = tr(call.visit.pin === 0 ? "exactStops.autoTip" : "exactStops.pinnedTip");
    const label = choose && calls.length > 1 ? tr("exactStops.change", { n }) : null;
    return <>{k > 0 && " · "}{label && choose
      ? <button class={cls} aria-pressed={call === marked} aria-label={label} data-tip={label + "\n" + platform} onClick={() => {
          stopRowAdd.value = null;
          choose(call);
        }}>{n}</button>
      : <span class={cls} data-tip={platform}>{n}</span>}</>;
  })}</span>;
}
