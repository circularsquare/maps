// T-3780: Station and complex departures board and scheduled departures totals row.
// Reuses the line departures board layout (`.sp-board` / `.sp-grid` / `.sp-row`) with colour-coded
// minutes, a 2-column dominant-axis direction split, optional mode visibility toggles, and a
// Weekdays/Weekends switch when any serving line has a distinct weekend schedule. T-5224: split by line,
// each line gets its own direction columns under its name, side by side past a fixed hour column.

import { useLayoutEffect, useMemo, useRef, useState } from "preact/hooks";
import { clock } from "../../game/clock";
import { complexOf } from "../../game/complexView";
import { stationDemand } from "../../game/demand";
import { countryAt, rowIn } from "../../game/holidays";
import { shapeOf } from "../../game/lineShapeState";
import { stationNodes } from "../../game/links";
import { shiftAt } from "../../game/localTime";
import { compass } from "../../game/oneTrack";
import { inkOn, legibleOn } from "../../game/palette";
import { transitName, type TransitMode } from "../../game/transitModes";
import { onlyFor, type LineInput, type LineStats, type WorldView } from "../../game/types";
import { display, setDisplay, shade as uiShade } from "../../game/ui";
import { modeOf } from "../../game/vehicle";
import { linesByNum, stationNames, stationsById, stopLabel, world } from "../../game/world";
import { t, tNumber } from "../../i18n";
import { tipBullet } from "../tip";
import { useClockQuery } from "../useClockQuery";
import { Chip, Icon, Row, Segmented, SHOW_MODES } from "../widgets";
import { ONLY_TIP } from "./stopOnly";
import { dayKind, pickedTrain } from "./trainPick";

const DAY = 86400, HOUR = 3600;
/** Operational day starts at 04:00 local time, matching SchedulePanel's Board. */
const DAY_START_H = 4;

/** Ordered stop node numbers for a station or complex (busiest/lead station first for complex tie-breaks). */
export function timetableNodes(w: WorldView, stationId: string, complex: boolean): number[] {
  const byId = stationsById(w);
  const members = complex ? [...complexOf(stationId)] : [stationId];
  if (complex && members.length > 1) {
    members.sort((a, b) => (stationDemand(b)?.boardings ?? 0) - (stationDemand(a)?.boardings ?? 0) || (byId.get(a)?.name ?? "").localeCompare(byId.get(b)?.name ?? ""));
  }
  const seen = new Set<number>();
  const out: number[] = [];
  for (const m of members) {
    for (const id of stationNodes(m)) {
      const n = byId.get(id)?.num;
      if (n !== undefined && !seen.has(n)) {
        seen.add(n);
        out.push(n);
      }
    }
  }
  return out;
}

/** Operational day index (04:00–03:59 local) and its `[t0, t1)` window in game seconds. */
function opDay(shift: number, dayOverride?: number | null): { localDay: number; t0: number; t1: number } {
  const localDay = Math.floor((clock.hour.value * HOUR + shift - DAY_START_H * HOUR) / DAY);
  const d = dayOverride ?? localDay;
  const t0 = d * DAY + DAY_START_H * HOUR - shift;
  return { localDay, t0, t1: t0 + DAY };
}

/** Whether a running line has a distinct weekend schedule. */
function hasWeekendDiff(st: LineStats | undefined): boolean {
  if (!st || st.status !== "running") return false;
  const wk = st.rows?.weekend ?? st.weekend;
  if (wk && (wk[0] !== 100 || wk[1] !== 0)) return true;
  if (st.rows) return st.rows.restTph.some((v, i) => Math.abs(v - (st.rows!.tph[i] ?? 0)) > 1e-6);
  return false;
}

/** Station/complex scheduled departures totals row under Boardings today in StationInspector. */
export function DeparturesToday({ nodes, stationName, shift }: { nodes: number[]; stationName: string; shift: number }) {
  const w = world.value;
  const { localDay, t0, t1 } = opDay(shift);
  const key = nodes.join(",");
  const counts = useClockQuery(
    w && nodes.length ? { what: "stationDepCounts", nodes, t0, t1 } : null,
    [key, w?.version, localDay],
    (d) => Array.from(d.subarray(0, 5)),
  );
  if (!counts) return null;
  const present = SHOW_MODES.map((entry, i) => ({ entry, count: Math.round(counts[i] ?? 0) })).filter((x) => x.count > 0);
  if (!present.length) return null;
  return (
    <ul class="rows">
      <Row label={t("stationInspector.departuresToday")} bold>
        <span class="dep-counts">
          {present.map(({ entry: [m, I], count }, idx) => (
            <span key={m} class="dep-item">
              {idx > 0 && <span class="dep-sep" aria-hidden="true">|</span>}
              <span class="dep-mode" data-tip={t("stationInspector.scheduledMode", { station: stationName, n: count, mode: m })}>
                <I />
                <span>{tNumber(count)}</span>
              </span>
            </span>
          ))}
        </span>
      </Row>
    </ul>
  );
}

interface StDep {
  at: number;
  line: number;
  run: number;
  k: number;
  dir: 0 | 1;
  node: number;
  dep: number;
}
type Dep = StDep & { l: LineInput; st: LineStats; mode: TransitMode };
type Cell = Dep & { min: string; hhmm: string };
/** A board column: one direction, or with the timetable split by line one line's direction (`first`: its line's first). */
interface Col {
  l: LineInput | null;
  dir: 0 | 1;
  head: string;
  first: boolean;
}

function decodeTimetable(d: Float64Array): { axis: number; deps: StDep[] } {
  const axis = d.length > 0 ? d[0] : 0;
  const deps: StDep[] = [];
  for (let i = 1; i + 6 < d.length; i += 7) {
    deps.push({
      at: d[i],
      line: d[i + 1],
      run: d[i + 2],
      k: d[i + 3],
      dir: d[i + 4] === 1 ? 1 : 0,
      node: d[i + 5],
      dep: d[i + 6],
    });
  }
  return { axis, deps };
}

/** Direction text for a single departure: "to <Terminus>" or "via <Next stop>" for loops. */
function depDirection(w: WorldView, l: LineInput, st: LineStats, run: number, k: number): string {
  const n = l.stops.length;
  if (st.loop) {
    const next = run === 0 ? l.stops[k + 1] : l.stops[n - 2 - k];
    return t("schedulePanel.via", { station: stopLabel(w, next ?? "") });
  }
  return t("schedulePanel.to", { station: stopLabel(w, run === 0 ? l.stops[n - 1] : l.stops[0]) });
}

/** Station or complex timetable modal body, rendered inside SchedulePanel's Frame. */
export function StationTimetableBody({
  stationId,
  complex,
  stationName,
  onOpenLine,
}: {
  stationId: string;
  complex: boolean;
  stationName: string;
  onOpenLine: (lineId: string) => void;
}) {
  const w = world.value!;
  const byId = stationsById(w);
  const s = byId.get(stationId)!;
  const nodes = useMemo(() => timetableNodes(w, stationId, complex), [w, stationId, complex]);
  const nodeKey = nodes.join(",");
  const shift = shiftAt(s.lng, s.lat);
  const country = countryAt(s.lng, s.lat);
  const { localDay } = opDay(shift);
  const todayRow = rowIn(country, localDay);

  // Determine whether any running line at this station/complex has a distinct weekend schedule.
  const members = useMemo(() => (complex ? complexOf(stationId) : [stationId]), [w, stationId, complex]);
  const anyWeekend = useMemo(() => {
    const inside = new Set(members.flatMap((m) => stationNodes(m)));
    return w.save.lines.some((l) => l.stops.some((stId) => inside.has(stId)) && hasWeekendDiff(w.lineStats[l.id]));
  }, [w, members]);

  const otherDay = useMemo(() => {
    if (!anyWeekend) return null;
    for (let d = 1; d <= 7; d++) if (rowIn(country, localDay + d) !== todayRow) return localDay + d;
    return null;
  }, [anyWeekend, country, localDay, todayRow]);

  const kind = dayKind.value;
  const viewingOther = kind !== null && kind !== todayRow && otherDay !== null;
  const { t0, t1 } = opDay(shift, viewingOther ? otherDay : null);

  const data = useClockQuery(
    nodes.length ? { what: "stationTimetable", nodes, t0, t1 } : null,
    [nodeKey, w.version, t0],
    decodeTimetable,
  );

  // Line visibility toggles (all shown by default; mode buttons toggle all lines of that mode).
  const [hiddenLines, setHiddenLines] = useState<ReadonlySet<string>>(() => new Set());

  const byNum = linesByNum(w);
  const names = stationNames(w);
  const byNodeNum = useMemo(() => new Map(w.save.stations.map((st) => [st.num, st])), [w]);
  const distinctComplexNames = useMemo(() => {
    if (!complex) return false;
    const set = new Set(members.map((m) => names.get(m) ?? "").filter(Boolean));
    return set.size > 1;
  }, [complex, members, names]);

  // Mode and per-line counts from the fetched timetable (exact match with board departures).
  const { counts, lineList, filtered } = useMemo(() => {
    const counts = new Map<TransitMode, number>();
    const lineCounts = new Map<string, { l: LineInput; mode: TransitMode; count: number }>();
    const filtered: Dep[] = [];
    if (!data) return { counts, lineList: [] as { l: LineInput; mode: TransitMode; count: number }[], filtered };
    for (const d of data.deps) {
      const l = byNum.get(d.line);
      const st = l ? w.lineStats[l.id] : undefined;
      if (!l || !st) continue;
      const mode = modeOf(st);
      counts.set(mode, (counts.get(mode) ?? 0) + 1);
      const cur = lineCounts.get(l.id);
      if (cur) cur.count++;
      else lineCounts.set(l.id, { l, mode, count: 1 });
      if (!hiddenLines.has(l.id)) filtered.push({ ...d, l, st, mode });
    }
    const modeRank = new Map<TransitMode, number>(SHOW_MODES.map(([m], i) => [m, i]));
    const lineList = [...lineCounts.values()].sort(
      (a, b) => (modeRank.get(a.mode) ?? 9) - (modeRank.get(b.mode) ?? 9) || a.l.name.localeCompare(b.l.name, undefined, { numeric: true }),
    );
    return { counts, lineList, filtered };
  }, [data, byNum, w, hiddenLines]);

  const presentModes = SHOW_MODES.filter(([m]) => (counts.get(m) ?? 0) > 0);
  const multiMode = presentModes.length > 1;
  const toggleMode = (m: TransitMode) => {
    const ids = lineList.filter((x) => x.mode === m).map((x) => x.l.id);
    if (!ids.length) return;
    setHiddenLines((prev) => {
      const next = new Set(prev);
      const anyShown = ids.some((id) => !next.has(id));
      for (const id of ids) {
        if (anyShown) next.add(id);
        else next.delete(id);
      }
      return next;
    });
  };
  const toggleLine = (id: string) => {
    setHiddenLines((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };
  const allHidden = lineList.length > 0 && lineList.every((x) => hiddenLines.has(x.l.id));
  const toggleAll = () => setHiddenLines(allHidden ? new Set() : new Set(lineList.map((x) => x.l.id)));
  const split = display.value.timetableByLine && lineList.length > 1;

  // Departures in 24 operational-day hour rows, a column per direction; split by line, a column per line and direction.
  const { cols, boards, rows } = useMemo(() => {
    const axis = data?.axis ?? 0;
    const headOf = (deps: Dep[], dir: 0 | 1) => {
      // one station or one line: the direction every departure in the column shares, when they share one
      if (!complex || split) {
        const first = depDirection(w, deps[0].l, deps[0].st, deps[0].run, deps[0].k);
        if (deps.every((d) => depDirection(w, d.l, d.st, d.run, d.k) === first)) return first;
      }
      return t("stationTimetable.bound", { bound: compass(dir === 0 ? axis : axis + Math.PI) });
    };
    const owners = split ? lineList.filter((x) => !hiddenLines.has(x.l.id)).map((x) => x.l) : [null];
    const cols: Col[] = [];
    const boards: { l: LineInput; span: number }[] = [];
    const colAt = new Map<string, number>();
    for (const l of owners) {
      for (const dir of [0, 1] as const) {
        const deps = filtered.filter((d) => d.dir === dir && (!l || d.l === l));
        if (!deps.length) continue;
        colAt.set(`${l?.id ?? ""}:${dir}`, cols.length);
        const first = !!l && boards[boards.length - 1]?.l !== l;
        if (l && first) boards.push({ l, span: 0 });
        if (l) boards[boards.length - 1].span++;
        cols.push({ l, dir, head: headOf(deps, dir), first: first && cols.length > 0 });
      }
    }

    const grid = Array.from({ length: 24 }, (_, i) => ({ hour: (DAY_START_H + i) % 24, cols: cols.map(() => [] as Cell[]) }));
    for (const d of filtered) {
      const c = colAt.get(`${split ? d.l.id : ""}:${d.dir}`);
      if (c === undefined) continue;
      const local = (((d.at + shift) % DAY) + DAY) % DAY;
      const h = Math.floor(local / HOUR);
      const min = String(Math.floor((local % HOUR) / 60)).padStart(2, "0");
      const hhmm = `${String(h).padStart(2, "0")}:${min}`;
      grid[(h - DAY_START_H + 24) % 24].cols[c].push({ ...d, min, hhmm });
    }
    const used = grid.map((r) => r.cols.some((c) => c.length > 0));
    const a = used.indexOf(true), b = used.lastIndexOf(true);
    const rows = a < 0 ? [] : grid.slice(a, b + 1);
    return { cols, boards, rows };
  }, [filtered, shift, data?.axis, complex, w, split, lineList, hiddenLines]);

  const dark = uiShade.value === "dark";
  const now = clock.minute.value * 60;
  const hourNow = viewingOther ? -1 : Math.floor((((now + shift) % DAY) + DAY) % DAY / HOUR);

  const body = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    const el = body.current, row = el?.querySelector<HTMLElement>(".sp-row.now");
    if (el && row) el.scrollTop = row.offsetTop - el.offsetTop - (el.querySelector<HTMLElement>(".sp-heads")?.offsetHeight ?? 0);
  }, [nodeKey, !!data, viewingOther, split]);

  const clickDep = (d: Dep) => {
    pickedTrain.value = { line: d.l.num, run: d.run, dep: d.dep };
    onOpenLine(d.l.id);
  };
  const minutes = (cells: Cell[]) => cells.map((d, idx) => {
    const line1 = t("stationTimetable.depTip", {
      bullet: tipBullet(d.l.letter, d.l.colour, shapeOf(d.l.id)),
      line: d.l.name,
      direction: depDirection(w, d.l, d.st, d.run, d.k),
    });
    const stObj = byNodeNum.get(d.node);
    const only = stObj ? onlyFor(d.st.stopOnly?.[stObj.id], d.run as 0 | 1) : 0;
    const metaParts = [d.hhmm];
    if (distinctComplexNames && stObj?.name) metaParts.push(stObj.name);
    if (only) metaParts.push(t(ONLY_TIP[only]));
    return (
      <span
        key={idx}
        class="stt-min"
        style={{ color: legibleOn(d.l.colour, dark) }}
        data-tip={line1}
        data-tip-muted={metaParts.join(" · ")}
        onClick={() => clickDep(d)}
      >
        {d.min}
      </span>
    );
  });
  const splitTip = t(split ? "stationTimetable.together" : "stationTimetable.byLine");

  return (
    <div class="stt-body">
      <div class="stt-tools">
        {presentModes.length > 0 && (
          <div class="stt-modes">
            {multiMode ? (
              presentModes.map(([m, I, c]) => {
                const on = lineList.some((x) => x.mode === m && !hiddenLines.has(x.l.id));
                const n = counts.get(m) ?? 0;
                return (
                  <button
                    key={m}
                    type="button"
                    class={"btn mini stt-mode-btn" + (on ? " on" : "")}
                    style={{ "--lc": c, "--lk": inkOn(c) }}
                    aria-pressed={on}
                    aria-label={transitName(m)}
                    data-tip={transitName(m)}
                    data-tip-muted={t("stationTimetable.depCount", { n })}
                    onClick={() => toggleMode(m)}
                  >
                    <I />
                    <span>{tNumber(n)}</span>
                  </button>
                );
              })
            ) : (
              presentModes.map(([m, I]) => {
                const n = counts.get(m) ?? 0;
                return (
                  <span key={m} class="dep-mode" data-tip={t("stationInspector.scheduledMode", { station: stationName, n, mode: m })}>
                    <I />
                    <span>{tNumber(n)}</span>
                  </span>
                );
              })
            )}
          </div>
        )}
        {otherDay !== null && (
          <div class="stt-day">
            <Segmented<number>
              options={[[0, t("schedule.weekdays")], [1, t("schedule.weekends")]]}
              value={viewingOther ? 1 - todayRow : todayRow}
              onChange={(k) => { dayKind.value = k === todayRow ? null : k; }}
            />
          </div>
        )}
      </div>
      {lineList.length > 0 && (
        <div class="stt-lines">
          {lineList.map(({ l, count }) => {
            const on = !hiddenLines.has(l.id);
            return (
              <button
                key={l.id}
                type="button"
                class={"btn mini stt-line-btn" + (on ? " on" : "")}
                style={{ "--lc": l.colour, "--lk": inkOn(l.colour) }}
                aria-pressed={on}
                aria-label={l.name}
                data-tip={l.name}
                data-tip-muted={t("stationTimetable.depCount", { n: count })}
                onClick={() => toggleLine(l.id)}
              >
                <Chip line={l} size="sm" plain />
                <span>{tNumber(count)}</span>
              </button>
            );
          })}
          {lineList.length > 1 && (
            <span class="stt-line-tools">
              <button type="button" class="btn" onClick={toggleAll}>
                {t(allHidden ? "stationTimetable.showAll" : "stationTimetable.hideAll")}
              </button>
              <button
                type="button"
                class={"btn icon mini" + (split ? " on" : "")}
                aria-pressed={split}
                aria-label={splitTip}
                data-tip={splitTip}
                onClick={() => setDisplay("timetableByLine", !split)}
              >
                <Icon.byLine />
              </button>
            </span>
          )}
        </div>
      )}

      <div class={"sp-board stt-board" + (split ? " stt-split" : "")} ref={body} style={{ "--runs": Math.max(1, cols.length) }}>
        {data && !rows.length && !allHidden && <p class="muted">{t("schedulePanel.noDepartures")}</p>}
        {rows.length > 0 && (
          <div class="sp-grid">
            <div class="sp-heads">
              {split && (
                <div class="sp-row">
                  <span class="sp-hour" />
                  {boards.map(({ l, span }, i) => (
                    <span key={l.id} class={"stt-board-name" + (i > 0 ? " stt-first" : "")} style={{ gridColumn: `span ${span}` }}>
                      <Chip line={l} size="sm" plain />
                      <span>{l.name}</span>
                    </span>
                  ))}
                </div>
              )}
              <div class="sp-row">
                <span class="sp-hour" />
                {cols.map((c, i) => <span key={i} class={"sp-dir" + (c.first ? " stt-first" : "")}>{c.head}</span>)}
              </div>
            </div>
            {rows.map((r) => (
              <div key={r.hour} class={"sp-row" + (r.hour === hourNow ? " now" : "")}>
                <span class="sp-hour">{r.hour}</span>
                {r.cols.map((cells, i) => <span key={i} class={"sp-mins" + (cols[i].first ? " stt-first" : "")}>{minutes(cells)}</span>)}
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
