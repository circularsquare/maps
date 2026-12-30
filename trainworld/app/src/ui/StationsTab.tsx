// The Stations tab: station ridership setting and the list of stations and complexes.

import { memo } from "preact/compat";
import { signal } from "@preact/signals";
import { sameNumbers } from "../same";
import { demandView } from "../game/demand";
import { stationUse, useFigure } from "../game/stationUse";
import { useMemo, useRef, useState } from "preact/hooks";
import { count } from "../game/format";
import { type LineInput, type StationInput } from "../game/types";
import { complexes } from "../game/complexView";
import { membersOf, type Complexes } from "../game/complexes";
import { complexTitle, leadOf } from "../game/complexLead";
import type { EditOp } from "../workers/protocol";
import { edit, lineIndicesAt, stationsById } from "../game/world";
import { display, selection, shownDayPhrase, stationSort, uiScale, type StationUseMode, playerPick } from "../game/ui";
import { listStats, listWorld, scopedLists } from "../game/listScope";
import { accountVersion } from "../game/boarding";
import { stationsToday, today, todayLoaded, useToday } from "../game/today";
import { Icon, SortHead } from "./widgets";
import { StationChips, type StationBullet } from "./StationChips";
import { locateStation } from "./locate";
import { byNear, ListFind, ListFindButton, MoreRows, nameHas, natural, Near, ScopeToggle, stationsFind, stationsFindOpen, useRowLimit } from "./listParts";
import { stationLineOrder, type StationLineOrder } from "./stationLines";
import { byHand, handOrder, setHandOrder } from "../game/handOrder";
import { t } from "../i18n";
import { composing } from "../game/keys";
import { normalise } from "../game/nameMatch";

/** how far a row is dragged before it counts as a drag, not a click (px) */
const DRAG_PX = 6;
/** T-1813: a drag of a station row: its first member, where it started, the row it is over and
 * which half of it */
interface Drag { id: string; x0: number; y0: number; x: number; y: number; on: boolean; over: string | null; after: boolean }

/** T-905: a station's or complex's riders: under the map's Origins or Transfers, the circle's own
 * figure (the demand solve's, game/stationUse.ts); otherwise its boardings in the past 24 hours (T-446). */
function stationRiders(mode: StationUseMode) {
  const split = mode === "origins" || mode === "transfers";
  const by = split ? null : stationsToday.value, dv = split ? demandView.value : null;
  if (split) void stationUse.value;
  return (r: StationRow) => {
    let n: number | null = null;
    for (const id of r.members) {
      const v = by ? by.get(id) : useFigure(dv, mode, id);
      if (v !== undefined) n = (n ?? 0) + v;
    }
    return n;
  };
}
function stationRidersTip(n: number, mode: StationUseMode): string {
  return t("stationsTab.ridersTip", { mode, count: count(n), when: shownDayPhrase.value });
}
function StationToday({ n, mode }: { n: number | null; mode: StationUseMode }) {
  return <span class="val w-num" data-tip={n !== null ? stationRidersTip(n, mode) : undefined}>{n !== null ? count(n) : ""}</span>;
}

function rowBullets(lines: readonly LineInput[], order: StationLineOrder, collapse: boolean): StationBullet[] {
  if (!collapse) return lines.map((line) => ({ kind: "line", line }));
  const out: StationBullet[] = [];
  const seen = new Map<number, { kind: "group"; g: number; ls: LineInput[]; here: LineInput[] }>();
  for (const l of lines) {
    const g = order.topGroup(l);
    if (!g) { out.push({ kind: "line", line: l }); continue; }
    let b = seen.get(g);
    if (!b) {
      b = { kind: "group", g, ls: order.groups.get(g) ?? [l], here: [] };
      seen.set(g, b);
      out.push(b);
    }
    b.here.push(l);
  }
  return out;
}

/** A Stations tab row: a station complex (T-530), or a station on its own. */
interface StationRow {
  /** the member a click selects (`leadOf`: a typed name, then most lines) */
  lead: StationInput;
  /** the name the row shows: the complex's (`complexTitle`), or with "Show stations separately" the station's (T-3759) */
  name: string;
  /** "Show stations separately": a rename names the station, not its complex */
  apart: boolean;
  members: string[];
  lines: LineInput[];
  built: boolean;
  dist: number | undefined;
}

/** The Stations tab's rows: one per complex with a member in `stations` (T-530, Anita: Times Sq's
 * platforms were rows of one bullet each), its lines and numbers over the whole complex. */
function stationRows(stations: readonly StationInput[], byId: ReadonlyMap<string, StationInput>, lines: readonly LineInput[], lineIdx: Map<string, number[]>, dist: Map<string, number>, cx: Complexes, apart = false): StationRow[] {
  if (import.meta.env.DEV) listStats.stationBuilds++;
  const seen = new Set<number | string>();
  const rows: StationRow[] = [];
  for (const s of stations) {
    const k = apart ? s.id : cx.of.get(s.id) ?? s.id;
    if (seen.has(k)) continue;
    seen.add(k);
    const members = apart ? [s.id] : membersOf(cx, s.id);
    const at = new Set<number>();
    let built = false, d: number | undefined;
    const present: StationInput[] = [];
    for (const id of members) {
      const m = byId.get(id);
      if (!m) continue;
      present.push(m);
      for (const i of lineIdx.get(id) ?? []) at.add(i);
      built ||= m.built;
      const dm = dist.get(id);
      if (dm !== undefined && (d === undefined || dm < d)) d = dm;
    }
    const lead = present.length ? leadOf(present, (id) => lineIdx.get(id)?.length ?? 0) : s;
    rows.push({ lead, name: apart ? lead.name : complexTitle(lead), apart, members, lines: [...at].map((i) => lines[i]), built, dist: d });
  }
  return rows;
}

/** The edit a row's rename makes (T-3759): a complex's row names the complex, a station's row the station. */
function rowName(r: StationRow, name: string): EditOp {
  return { op: r.apart ? "renameStation" : "renameComplex", node: r.lead.num, name };
}

/** T-2788: list each station of a complex on its own row (off: one row per complex) */
const apart = signal(false);
/** T-4411: collapse each top-level line group's lines at a station into the group's one bullet */
const collapseGroups = signal(false);

interface StationProps {
  r: StationRow;
  cls: string;
  near: boolean;
  renaming: boolean;
  setRenamingStation: (id: string | null) => void;
  down: { current: (e: PointerEvent, id: string) => void };
  dragged: { current: boolean };
  mode: StationUseMode;
  n: number | null;
  bullets: StationBullet[];
}

const sameItems = <T,>(a: T[], b: T[]) => a.length === b.length && a.every((x, i) => x === b[i]);
const StationItem = memo(function StationItem({ r, cls, near, renaming, setRenamingStation, down, dragged, mode, n, bullets }: StationProps) {
  if (import.meta.env.DEV) listStats.stationRows++;
  return (
    <li class={cls} data-drop={r.members[0]} onPointerDown={(e) => down.current(e, r.members[0])}
      onClick={() => { if (!dragged.current) playerPick({ kind: "station", station: r.lead.id }); }} onDblClick={() => locateStation(r.lead.lng, r.lead.lat)}>
      {renaming ? (
        <input class="name-edit grow" value={r.name} aria-label={t("stationsTab.stationName")} ref={(el) => { if (el && document.activeElement !== el) { el.focus(); el.select(); } }}
          onClick={(e) => e.stopPropagation()} onDblClick={(e) => e.stopPropagation()} onPointerDown={(e) => e.stopPropagation()}
          onBlur={(e) => { const n = e.currentTarget.value.trim(); setRenamingStation(null); if (n && n !== r.name) void edit(rowName(r, n)); }}
          onKeyDown={(e) => { if (composing(e)) return; if (e.key === "Enter") e.currentTarget.blur(); if (e.key === "Escape") setRenamingStation(null); }} />
      ) : (
        // T-2786: a triple click renames (a double click snaps the camera)
        <span class={"grow" + (r.built ? "" : " muted")}><span onClick={(e) => { if (e.detail === 3) { e.stopPropagation(); setRenamingStation(r.lead.id); } }}>{r.name}</span></span>
      )}
      <StationChips bullets={bullets} name={r.name} />
      {r.built ? <StationToday n={n} mode={mode} /> : <span class="val w-num">{t("stationsTab.plan")}</span>}
      {near && <Near m={r.dist} />}
    </li>
  );
}, (a, b) => {
  const x = a.r, y = b.r;
  return a.cls === b.cls && a.near === b.near && a.renaming === b.renaming && a.mode === b.mode && a.n === b.n &&
    x.lead === y.lead && x.name === y.name && x.apart === y.apart && x.built === y.built && x.dist === y.dist &&
    sameItems(x.members, y.members) && sameItems(x.lines, y.lines) &&
    a.bullets.length === b.bullets.length && a.bullets.every((p, i) => {
      const q = b.bullets[i];
      return p.kind === "line" ? q.kind === "line" && p.line === q.line :
        q.kind === "group" && p.g === q.g && sameItems(p.here, q.here) && sameItems(p.ls, q.ls);
    });
});

export function StationsTab() {
  if (import.meta.env.DEV) listStats.stations++;
  const down = useRef<(e: PointerEvent, id: string) => void>(pointerDown);
  useToday(); // T-293
  const [renamingStation, setRenamingStation] = useState<string | null>(null);
  const [drag, setDrag] = useState<Drag | null>(null);
  /** a drag just ended: the click that follows it selects nothing */
  const dragged = useRef(false);
  void accountVersion.value; // re-sorted each game hour, as the lines
  void todayLoaded.value;
  const w = listWorld.value;
  const sel = selection.value;
  // T-1813: while the player's hand order holds, no sort
  const hand = handOrder.value.stations;
  const key = hand.length ? null : stationSort.value.key, dir = stationSort.value.dir;
  const d = display.value;
  const near = key === "near";
  const selected = sel?.kind === "station" ? sel.station : null;
  const sc = w ? scopedLists(w.save.stations, w.save.lines, "station", selected, near) : null;
  const [limit, more] = useRowLimit(sc?.zone ?? null);
  const cx = complexes.value, separate = apart.value;
  const lineIdx = w && lineIndicesAt(w), byId = w && stationsById(w);
  const lines = w?.save.lines;
  // The complex index can patch in place. A new station list still invalidates the rows.
  const scoped = useMemo(() => sc && byId && lines && lineIdx
    ? stationRows(sc.stations, byId, lines, lineIdx, sc.stationDist, cx, separate) : [],
    [sc?.stations, sc?.stationDist, w?.save.stations, byId, lines, lineIdx, cx, separate]);
  const q = normalise(stationsFind.value);
  const filtered = useMemo(() => q && byId ? scoped.filter((r) =>
    nameHas(r.name, q) || r.members.some((id) => nameHas(byId.get(id)?.name ?? "", q)) ||
    (selected !== null && r.members.includes(selected))) : scoped, [scoped, q, selected, byId]);

  const riders = stationRiders(d.stationUse);
  const sortValues = (rows: StationRow[]) => key === "riders" ? rows.map((r) => riders(r) ?? 0) : [];
  // Fares and train counts can change without any change to station boardings.
  const previous = useRef<number[]>([]);
  const counts = sortValues(filtered);
  if (!sameNumbers(previous.current, counts)) previous.current = counts;
  const inOrder = (rows: StationRow[], values: number[]) => {
    if (import.meta.env.DEV) listStats.stationSorts++;
    const sorted = rows.map((_, i) => i).sort((a, b) =>
      (key === "riders" ? (values[a] - values[b]) * dir
        : key === "near" ? byNear(rows[a].dist, rows[b].dist, dir) : 0)
      || natural(rows[a].name, rows[b].name) * (key === "name" ? dir : 1)
    ).map((i) => rows[i]);
    return hand.length ? byHand(sorted, (r) => r.members, hand) : sorted;
  };
  const st = useMemo(() => inOrder(filtered, previous.current), [filtered, key, dir, hand, previous.current]);
  if (!w || !sc || !byId || !lineIdx) return null;
  const tod = today.value;
  const lineOrder = stationLineOrder(w, near ? sc.lineDist : undefined);
  const sortRowLines = (ls: readonly LineInput[]) => lineOrder.sortLines(ls, (l) => tod.get(l.id)?.riders ?? 0);
  // T-1813: a row dragged into the gap above or below another goes there; the order then covers
  // every station, the viewed place's or not
  const dropRow = (d: Drag) => {
    const from = st.find((r) => r.members[0] === d.id), to = st.find((r) => r.members[0] === d.over);
    if (!from || !to || from === to) return;
    const rows = stationRows(w.save.stations, byId, w.save.lines, lineIdx, sc.stationDist, cx);
    const all = inOrder(rows, sortValues(rows)).flatMap((r) => r.members);
    const rest = all.filter((id) => !from.members.includes(id));
    const anchor = d.after ? to.members[to.members.length - 1] : to.members[0];
    const i = rest.indexOf(anchor) + (d.after ? 1 : 0);
    const next = [...rest.slice(0, i), ...from.members, ...rest.slice(i)];
    if (next.join() !== all.join()) setHandOrder("stations", next);
  };
  function pointerDown(e: PointerEvent, id: string) {
    if (e.button !== 0 || e.pointerType === "touch") return;
    const d: Drag = { id, x0: e.clientX, y0: e.clientY, x: e.clientX, y: e.clientY, on: false, over: null, after: false };
    const move = (m: PointerEvent) => {
      if (!d.on && Math.hypot(m.clientX - d.x0, m.clientY - d.y0) < DRAG_PX) return;
      d.on = true;
      d.x = m.clientX; d.y = m.clientY;
      const row = document.elementFromPoint(m.clientX, m.clientY)?.closest("[data-drop]") as HTMLElement | null;
      d.over = row?.dataset.drop ?? null;
      if (row) { const b = row.getBoundingClientRect(); d.after = m.clientY > b.top + b.height / 2; }
      setDrag({ ...d });
    };
    const end = (u: PointerEvent | KeyboardEvent) => {
      removeEventListener("pointermove", move);
      removeEventListener("pointerup", end);
      removeEventListener("keydown", key);
      if (d.on) {
        dragged.current = true;
        setTimeout(() => { dragged.current = false; }, 0);
        if (u.type === "pointerup") dropRow(d);
      }
      setDrag(null);
    };
    const key = (k: KeyboardEvent) => { if (k.key === "Escape") end(k); };
    addEventListener("pointermove", move);
    addEventListener("pointerup", end);
    addEventListener("keydown", key);
  }
  down.current = pointerDown;
  const mark = (r: StationRow) => (drag?.on && drag.over === r.members[0] && drag.id !== drag.over ? (drag.after ? " drop-after" : " drop-before") : "")
    + (drag?.on && drag.id === r.members[0] ? " dragged" : "");
  const ghost = drag?.on ? st.find((r) => r.members[0] === drag.id) : undefined;
  const ridersWhat = t("stationsTab.ridersWhat", { mode: d.stationUse, when: shownDayPhrase.value });
  const hasStations = w.save.stations.length > 0;
  const findOpen = hasStations && (stationsFindOpen.value || stationsFind.value.length > 0);
  return (
    <>
      <div class="line-list-actions">
        <span class="list-vis">
          <button class={"btn icon" + (collapseGroups.value ? " on" : "")} aria-pressed={collapseGroups.value} aria-label={t("stationsTab.collapseGroups")} data-tip={t("stationsTab.collapseGroups")} onClick={() => (collapseGroups.value = !collapseGroups.value)}><Icon.collapseGroups /></button>
          <button class={"btn icon" + (apart.value ? " on" : "")} aria-pressed={apart.value} aria-label={t("stationsTab.apart")} data-tip={t("stationsTab.apart")} onClick={() => (apart.value = !apart.value)}><Icon.interchange /></button>
          {hasStations && <ListFindButton open={stationsFindOpen} text={stationsFind} on={findOpen} />}
          <ScopeToggle />
        </span>
      </div>
      {findOpen && <ListFind text={stationsFind} open={stationsFindOpen} />}
      {st.length === 0 && <p class="muted">{w.save.stations.length === 0 ? t("stationsTab.none") : scoped.length ? t("stationsTab.noMatch") : t("stationsTab.noneHere")}</p>}
      {st.length > 0 && <SortHead sort={stationSort} hand={hand.length ? () => setHandOrder("stations", []) : undefined} cols={[
        { key: "name", label: t("stationsTab.name"), tip: t("stationsTab.sortName"), first: 1 },
        { key: "riders", label: t("stationsTab.riders"), tip: t("stationsTab.sortRiders", { what: ridersWhat }), first: -1, cls: "w-num" },
        { key: "near", label: t("stationsTab.near"), tip: t("stationsTab.sortNear"), first: 1, cls: key === "near" ? "w-near" : "near-off" },
      ]} />}
      <ul class={"rows pick stations" + (drag?.on ? " dragging" : "")}>
        {st.slice(0, limit).map((r) => (
          <StationItem key={r.members[0]} r={r} cls={(sel?.kind === "station" && r.members.includes(sel.station) ? "on" : "") + mark(r)}
            near={near} renaming={renamingStation === r.lead.id} setRenamingStation={setRenamingStation}
            down={down} dragged={dragged} mode={d.stationUse} n={r.built ? riders(r) : null}
            bullets={rowBullets(sortRowLines(r.lines), lineOrder, collapseGroups.value)} />
        ))}
        {st.length > limit && <MoreRows key={limit} more={more} />}
      </ul>
      {ghost && drag && (
        // the dock is zoomed by the UI scale, the pointer is not
        <div class="row-ghost" style={{ left: (drag.x + 12) / uiScale.value + "px", top: (drag.y + 8) / uiScale.value + "px" }}><span>{ghost.name}</span></div>
      )}
      {st.length > 0 && (
        <div class="pane-foot">
          <span class="muted">{t("stationsTab.footer", { scoped: !!sc.zone, shown: st.length, count: st.length, total: complexes.value.members.size, what: ridersWhat })}</span>
        </div>
      )}
    </>
  );
}
