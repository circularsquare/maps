// The line panel's stops drawn with the lines related to the line (T-1168, notes/T-1168.md; T-1391):
// the selected line down the middle, lines beside it in thin columns that turn out where they
// leave, stop pills over every column stopping at a row, crossing lines as bars. Layout in
// game/relatedLayout.ts; the selected line's own rows come from the line panel (`lRow`).

import type { ComponentChildren, RefObject } from "preact";
import { useEffect, useLayoutEffect, useRef, useState } from "preact/hooks";
import { decodeRelated, type RelatedGroup } from "../../game/relatedLines";
import { BAR, LINE, ROUND_MAX, TALL_MAX, barOffset, layoutStopS, pillHeight, relatedLayout } from "../../game/relatedLayout";
import type { LineInput } from "../../game/types";
import { selection } from "../../game/ui";
import { t } from "../../i18n";
import { complexOf } from "../../game/complexView";
import { linesAtMap, linesByNum, rightHand, stationNames, world } from "../../game/world";
import { useClockQuery } from "../useClockQuery";
import { tracePhase } from "../../game/freezeTrace";
import { oneWaySide, oneWayTip } from "./stopOnly";

/** The other lines at a row whose bullets show after its name, in the order they show. */
export type RowTransfers = (stop: number, drawn: ReadonlySet<number>) => LineInput[];

/** T-1391: a stop row whose name, time and bullets do not all fit drops its time (`data-tight`),
 * measured after every render and when the list's width changes. */
export function useTightTimes(ref: RefObject<HTMLElement | null>) {
  const fit = () => tracePhase("stop-row-fit", () => {
    const el = ref.current;
    if (!el) return;
    const rows = Array.from(el.querySelectorAll<HTMLElement>(":scope > li"));
    for (const li of rows) delete li.dataset.tight;
    const tight = rows.filter((li) => {
      const g = li.querySelector<HTMLElement>(".grow");
      return !!g && !!g.querySelector(".t") && g.scrollWidth > g.clientWidth + 0.5;
    });
    for (const li of tight) li.dataset.tight = "";
  });
  useLayoutEffect(fit);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const ro = new ResizeObserver(() => fit());
    ro.observe(el);
    return () => ro.disconnect();
  }, [ref.current]);
}

export function RelatedStops({ l, stopS: routeS, colour, loop, flip, lRow, after, adder, onAdd, transfers, rows: turnRows }: {
  l: LineInput;
  /** T-3040: a turned line is drawn as one row per station: each row's first stop index on the line; the rows' stops
   * stand for every pass of the station, and what the other lines meet on the way back is left out */
  rows?: { i: number; occ: number[]; lead?: boolean }[];
  stopS: number[];
  colour: string;
  /** the line is a loop drawn once round */
  loop: boolean;
  /** the line drawn last stop first (T-1894, north up) */
  flip: boolean;
  /** while stops are edited: the station the line passes at a side line's stop (its node), which a
   * click on the row makes a stop (`onAdd`), else null; without it side lines' stops the line passes
   * get no row (T-1894) */
  adder?: (station: string) => number | null;
  onAdd?: (node: number) => void;
  /** the selected line's stop `i` as the plain list draws it, without the bullets of `drawn`
   * lines, with those of `marks` after the crossing lines' */
  lRow: (i: number, drawn: ReadonlySet<number>, marks: LineInput[]) => ComponentChildren;
  /** rows after the selected line's stop `i` that are not stops (the stations it passes while
   * its stops are edited) */
  after?: (i: number) => ComponentChildren;
  transfers: RowTransfers;
}) {
  const w = world.value!;
  const stopS = layoutStopS(routeS, l.stops.length);
  const answer = useClockQuery({ what: "lineRelated", line: l.num }, [l.num, w.version], (d) => ({ line: l.num, groups: decodeRelated(d) }));
  const rowOf = new Map<number, number>();
  turnRows?.forEach((r, k) => r.occ.forEach((j) => rowOf.set(j, k)));
  const firstS = turnRows?.length ? stopS[turnRows[0].i] : 0;
  const lastS = turnRows?.length ? stopS[turnRows[turnRows.length - 1].i] : Infinity;
  // T-3050: rows listed before the walk's first stop (a loop above the stem) lie a lap earlier along the line
  const lap = stopS[stopS.length - 1] ?? 0;
  const leadRow = turnRows?.find((r) => r.lead);
  const leadS = leadRow ? stopS[leadRow.i] : Infinity;
  const shift = (s: number) => (leadRow ? (s <= lastS + 1 ? s : s >= leadS - 1 ? s - lap : null) : s >= firstS - 1 && s <= lastS + 1 ? s : null);
  const groups: RelatedGroup[] = (answer?.line === l.num ? answer.groups : []).flatMap((g) => {
    if (!turnRows) return [g];
    const s0 = shift(g.sL0);
    if (s0 === null) return [];
    const back = s0 !== g.sL0 ? -lap : 0;
    const meetings = g.meetings.flatMap((m) => { const sL = shift(m.sL); return sL === null ? [] : [{ ...m, sL, stopL: rowOf.get(m.stopL) ?? -1 }]; });
    return [{ ...g, sL0: s0, sL1: g.sL1 + back, meetings, own: g.own.flatMap((o) => { const sL = shift(o.sL); return sL === null ? [] : [{ ...o, sL }]; }), gaps: g.gaps.map((x) => ({ ...x, sL0: x.sL0 + back, sL1: x.sL1 + back })) }];
  });
  const nStops = turnRows ? turnRows.length : l.stops.length;
  const ul = useRef<HTMLUListElement>(null);
  useTightTimes(ul);
  // the rows' centres in the list, and the room kept above and below it for ends past the rows
  const [geo, setGeo] = useState<{ rows: { y: number; shown: boolean }[]; width: number; pad: [number, number] }>({ rows: [], width: 340, pad: [0, 0] });
  const byNum = linesByNum(w), names = stationNames(w);
  const stopName = (line: number, stop: number) => names.get(byNum.get(line)?.stops[line === l.num && turnRows ? turnRows[stop]?.i ?? -1 : stop] ?? "") ?? "";
  const addAt = (line: number, stop: number) => { const s = byNum.get(line)?.stops[stop]; return s && adder ? adder(s) : null; };
  const atMap = linesAtMap(w);
  const stopsAt = (line: number, stop: number) => complexOf(l.stops[turnRows ? turnRows[stop].i : stop]).some((s) => atMap.get(s)?.some((o) => o.num === line));
  const lay = tracePhase("stop-diagram-layout", () => relatedLayout(groups, {
    line: l.num, stopS: turnRows ? turnRows.map((r) => stopS[r.i] - (r.lead ? lap : 0)) : stopS, width: geo.width, loop, flip, stopsAt, sideStop: (line, stop) => addAt(line, stop) !== null,
    rowY: geo.rows.length ? (i) => (geo.rows[i] ?? geo.rows[geo.rows.length - 1]).y : undefined,
    lineName: (n) => byNum.get(n)?.name ?? "",
    stopName,
  }));
  const listH = geo.rows.some((r) => r.shown) ? geo.rows[geo.rows.length - 1].y + 13 : 0;
  const padding = useRef<[number, number]>([0, 0]);
  padding.current = listH ? [Math.ceil(Math.max(0, -lay.extent[0])), Math.ceil(Math.max(0, lay.extent[1] - listH))] : [0, 0];
  const measure = () => tracePhase("stop-diagram-measure", () => {
    const el = ul.current;
    if (!el) return;
    // Keep layout indices stable while a removal is pending. Hidden rows collapse onto
    // the displayed row above, or the first displayed row for a hidden start.
    let y = 0;
    const rows = Array.from(el.querySelectorAll<HTMLElement>(":scope > li[data-r]"), (c) => {
      const h = c.offsetHeight;
      if (h) y = c.offsetTop - el.offsetTop + h / 2;
      return { y, shown: h > 0 };
    });
    const first = rows.findIndex((r) => r.shown);
    for (let i = 0; i < first; i++) rows[i].y = rows[first].y;
    const width = el.parentElement?.clientWidth ?? 340;
    const pad = padding.current;
    setGeo((prev) => {
      const same = width === prev.width && pad[0] === prev.pad[0] && pad[1] === prev.pad[1] &&
        rows.length === prev.rows.length && rows.every((r, i) => r.shown === prev.rows[i].shown && Math.abs(r.y - prev.rows[i].y) <= 0.5);
      return same ? prev : { rows, width, pad };
    });
  });
  useLayoutEffect(measure);
  useEffect(() => {
    const el = ul.current;
    if (!el) return;
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  const pick = (n: number) => { const o = byNum.get(n); if (o) selection.value = { kind: "line", line: o.id }; };
  const stats = w.lineStats[l.id], stopOnly = stats?.stopOnly ?? {};
  const halfId = `rs-half-${l.num}`, halfRightId = `rs-half-r-${l.num}`;

  // crossing bars: the bullets after a row's name (all of them, up to TALL_MAX, where more than two
  // stretch the row's mark, T-1786), or the first two lines crossing a side line's row
  const bars = lay.rows.map((r, i) => {
    if (!geo.rows[i]?.shown) return [];
    const drawn = new Set(r.drawn);
    const lines = r.lStop >= 0 ? transfers(r.lStop, drawn).map((o) => o.num) : r.cross.slice(0, ROUND_MAX);
    return lines.slice(0, lines.length > ROUND_MAX ? TALL_MAX : ROUND_MAX);
  });
  const W = lay.width;
  const rows: ComponentChildren[] = [];
  const n = nStops;
  lay.rows.forEach((r) => {
    // the stations passed between two stops go between their rows, whichever way up
    if (after && (flip ? r.lStop >= 0 && r.lStop < n - 1 : r.lStop > 0)) rows.push(after(flip ? r.lStop : r.lStop - 1));
    if (r.lStop >= 0) { rows.push(lRow(r.lStop, new Set(r.drawn), r.marks.map((n) => byNum.get(n)).filter((o) => o !== undefined))); return; }
    const add = addAt(r.ref.line, r.ref.stop), here = stopName(r.ref.line, r.ref.stop);
    rows.push(
      <li class="side" data-r>
        {add !== null && onAdd && <span class="stop-hit add" data-tip={t("relatedStops.add", { name: here })} onClick={() => onAdd(add)} />}
        <span class="grow">
          <span class="stop-name muted" onClick={() => { const s = byNum.get(r.ref.line)?.stops[r.ref.stop]; if (s) selection.value = { kind: "station", station: s }; }}>
            {here}
          </span>
        </span>
      </li>
    );
  });
  if (after && turnRows && n > 0) rows.push(after(n - 1));
  return (
    <div class="related" style={{ "--c": colour, "--gw": W + "px", "--spine": lay.spineX + "px", paddingTop: geo.pad[0] + "px", paddingBottom: geo.pad[1] + "px" }}>
      {listH > 0 && <svg class="related-draw" width={W} height={listH + geo.pad[0] + geo.pad[1]}>
        <defs>
          <linearGradient id={halfId}><stop offset="50%" stop-color={colour} /><stop offset="50%" stop-color="#fff" /></linearGradient>
          <linearGradient id={halfRightId} x1="1" x2="0"><stop offset="50%" stop-color={colour} /><stop offset="50%" stop-color="#fff" /></linearGradient>
        </defs>
        <g transform={`translate(0 ${geo.pad[0]})`}>
        {lay.rows.map((r, i) => bars[i].map((n, k) => (
          <line x1={1} x2={W - 1} y1={r.y + barOffset(k, bars[i].length)} y2={r.y + barOffset(k, bars[i].length)}
            stroke={byNum.get(n)?.colour} stroke-width={LINE} onClick={() => pick(n)} />
        )))}
        {lay.columns.map((c) => {
          const stroke = byNum.get(c.line)?.colour;
          return (
            <g class="link" onClick={() => pick(c.line)}>
              {[c.d, ...c.ends.map((e) => e.d)].map((d) => <path d={d} fill="none" stroke="var(--bg)" stroke-width={LINE + 3} />)}
              <path d={c.d} fill="none" stroke={stroke} stroke-width={LINE} />
              {c.ends.map((e) => <path d={e.d} fill="none" stroke={stroke} stroke-width={LINE} />)}
            </g>
          );
        })}
        {lay.rows.length > 0 && <line x1={lay.spineX} x2={lay.spineX} y1={lay.rows[lay.spine[0]].y} y2={lay.rows[lay.spine[1]].y} stroke={colour} stroke-width={BAR} />}
        {lay.loopEnds.map((d) => <path d={d} fill="none" stroke={colour} stroke-width={BAR} />)}
        {lay.pills.map((p) => {
          if (!geo.rows[p.row]?.shown) return null;
          const r = lay.rows[p.row], n = bars[p.row].length, h = pillHeight(n, p.big), w = Math.min(h, 10);
          const stopId = r.lStop >= 0 ? l.stops[turnRows ? turnRows[r.lStop]?.i ?? -1 : r.lStop] ?? "" : "";
          // T-4333: single-column spine dot yields to the split semicircle/arrow control when restricted
          if (r.lStop >= 0 && !p.passed && p.x0 === p.x1 && !!stopOnly[stopId]) return null;
          // a stop the line serves one way (T-3041, T-3122, T-3332): half filled on the stopping direction's side
          const side = r.lStop >= 0 && !p.passed ? oneWaySide(stats, stopId, flip, rightHand.value) : null;
          return <rect class={p.passed ? "pill passed" : "pill"} style={side ? { fill: `url(#${side === "right" ? halfRightId : halfId})` } : undefined} x={p.x0 - w / 2 - 1} y={r.y - h / 2 - 1} width={p.x1 - p.x0 + w + 2} height={h + 2} rx={w / 2 + 1} data-tip={side && stats ? oneWayTip(stats, side) + "\n" + p.tip : p.tip} />;
        })}
        </g>
      </svg>}
      <ul class="stops related-rows" ref={ul}>
        {rows}
      </ul>
    </div>
  );
}
