// T-3346 stage 1: the schedule panel, centred like Community (notes/T-3346.md). A line's, opened
// from its panel's schedule heading: the schedule in Simple mode on the left (the line panel's own
// table, steppers and dots) and its departures board, and its timetable and chart on the right. A
// group's, opened from the group view: a timetable of every station of its lines (T-4276) over the
// chart of the longest line, the others drawn where they share its track. A bus or ferry line's
// (T-3703, T-4245) shows its schedule, departures board, timetable and chart (no track limits,
// offsets or moves). docs/ui-panels.md "Schedule panel".

import { signal } from "@preact/signals";
import type { ComponentChildren } from "preact";
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "preact/hooks";
import { clock, lineSeconds } from "../../game/clock";
import { complexTitle } from "../../game/complexLead";
import { complexOf } from "../../game/complexView";
import { stationNodes } from "../../game/links";
import { periodAt, rowsOf } from "../../game/periods";
import { groupName, lineGroups } from "../../game/lineGroups";
import { onlyFor, type LineInput, type LineStats } from "../../game/types";
import { ask, display, setDisplay } from "../../game/ui";
import { edit, linesById, linesByNum, noteHeadwayLimits, rowCount, rowHeadwayShown, rowTrainsShown, setPeriods, stationsById, stopLabel, stopsById, world } from "../../game/world";
import { duration, headwaySet, money } from "../../game/format";
import { carsCost } from "../../game/money";
import { t, tList, tNumber, tRich } from "../../i18n";
import { queryClock } from "../../workers/clockClient";
import { GroupPill } from "../GroupPill";
import { Modal } from "../Modal";
import { WindowNotice } from "../WindowNotice";
import { useClockQuery, useFirstAsk, useLatestAnswer } from "../useClockQuery";
import { Chip, Icon, Segmented, Stepper } from "../widgets";
import { holdsTrack } from "../../game/trainTypes";
import { capsFrom, limitsFrom } from "./LineInspector";
import { useChartLinks } from "./MareyChart";
import { dayViewRow, dayViewStart, TrainTable, useRelated } from "./TrainTable";
import { AutoSpace, ResetMoves } from "./TrainMove";
import { dayKind, pickedTrain } from "./trainPick";
import { undoKeys } from "../../game/fareUndo";
import { dailyRuns, headwaySets, NO_LIMITS, Schedule, useLinePeriods, vehicleOf, vehiclesText } from "./schedule";
import { callDirection, depDirection, hasRunningAt, StationTimetableBody } from "./StationTimetable";
import { endStand, parseStopTime, type StopError } from "./stopTime";
import { lineTrips } from "./lineTrips";
import { runsOf, runStops } from "../../game/lineRuns";
import { live } from "../../map/live";
import { arriveS } from "../../map/networkEval";
import { profileRun } from "../../map/profiles";
import { crowdingShown } from "./CrowdingPanel";
import { ONLY_TIP, OnlyIcon } from "./stopOnly";

/** What the panel shows: a line's schedule, a group's chart, or a station/complex timetable; null closed. */
export type ScheduleShown = { kind: "line"; line: string } | { kind: "group"; group: number } | { kind: "station"; station: string; complex: boolean };
export const scheduleShown = signal<ScheduleShown | null>(null);

/** The chart's stops span under the timetable, px. */
const PLOT_H = 240;
/** The board's day starts at this local hour, as Japanese station timetables do. */
const DAY_START_H = 4;

const DAY = 86400, HOUR = 3600;

/** A line the panel opens for: running, with two stops (T-3703: a bus or ferry line too). */
const scheduled = (st: LineStats | undefined, l: LineInput | undefined): st is LineStats => !!st && !!l && st.status === "running" && l.stops.length >= 2;
/** A line the group chart can show: a scheduled rail line. */
const charted = (st: LineStats | undefined, l: LineInput | undefined): st is LineStats => scheduled(st, l) && !st.bus;

// ---------------------------------------------------------------- departures

/** One train leaving the board's station: its run, its stop index in that run, game seconds. */
export interface Departure { run: number; k: number; t: number }

/** T-3346: the one read of a station's departures (`TrackApi.station_departures`: each trip's
 * leaving time there from its own timetable, in the sim, all shares included, T-3335). */
export async function stationDepartures(l: LineInput, _st: LineStats, station: string, t0: number, t1: number, live?: () => boolean, fresh = false): Promise<Departure[] | null> {
  const w = world.value;
  if (!w) return null;
  const node = stopsById(w).get(station)?.num;
  if (node === undefined) return [];
  const d = await queryClock({ what: "stationDeps", line: l.num, node, t0, t1 }, false, live, fresh);
  if (!d) return null;
  const out: Departure[] = [];
  for (let i = 0; i + 2 < d.length; i += 3) out.push({ run: d[i], k: d[i + 1], t: d[i + 2] });
  return out;
}

/** T-4515: one shared stretch's wait at the board's station: the run that leaves there, the mean wait and the wait if
 * the stretch's trains were evenly spaced, seconds, and the other lines on it. */
interface StretchWait { run: number; wait: number; even: number; lines: LineInput[] }

/** `TrackApi.station_wait`'s answer `[run, wait, even, count, lines...]` a stretch, with the lines found (a hidden twin's
 * and a line with no name left out; one bullet for each name). */
function stretchWaits(d: Float64Array, w: NonNullable<typeof world.value>): StretchWait[] {
  const out: StretchWait[] = [];
  const byNum = linesByNum(w);
  for (let i = 0; i + 3 < d.length; i += 4 + d[i + 3]) {
    const found = Array.from(d.subarray(i + 4, i + 4 + d[i + 3]), (n) => byNum.get(n)).filter((x): x is LineInput => !!x);
    const lines = [...new Map(found.map((x) => [x.name, x])).values()];
    if (lines.length) out.push({ run: d[i], wait: d[i + 1], even: d[i + 2], lines });
  }
  return out;
}

/** The board's hours from the day's start, local: [hour, minutes per run]. */
function boardRows(deps: Departure[], shift: number): { hour: number; mins: string[][] }[] {
  const rows = Array.from({ length: 24 }, (_, i) => ({ hour: (DAY_START_H + i) % 24, mins: [[], []] as string[][] }));
  for (const d of deps) {
    const local = (((d.t + shift) % DAY) + DAY) % DAY;
    const h = Math.floor(local / HOUR);
    rows[(h - DAY_START_H + 24) % 24].mins[d.run === 1 ? 1 : 0].push(String(Math.floor((local % HOUR) / 60)).padStart(2, "0"));
  }
  const used = rows.map((r) => r.mins[0].length + r.mins[1].length > 0);
  const a = used.indexOf(true), b = used.lastIndexOf(true);
  return a < 0 ? [] : rows.slice(a, b + 1);
}

/** The station's departures over the next 24 hours from the start of this hour, laid out as a day:
 * the line's current timetable for every hour. */
function Board({ l, st, exact = false }: { l: LineInput; st: LineStats; exact?: boolean }) {
  const w = world.value!;
  // the stations in the line's order, each once; a loop's first stop again at its end left out
  const stops = [...new Set(runsOf(l.stops, st))];
  const [station, setStation] = useState<string | null>(null);
  const initial = (st.daily && stops.find((s) => s !== l.stops[0] && s !== l.stops[l.stops.length - 1])) || stops[0];
  const at = station !== null && stops.includes(station) ? station : initial;
  // T-4013, T-4333: trains still leave a disembarking-only stop, so its departures stay, marked per direction
  const onlyPacked = st.stopOnly?.[at] ?? 0;
  const shift = st.shift ?? 0;
  const now = clock.minute.value * 60;
  const other = dayViewStart(l, st);
  const t0 = other ?? Math.floor((now + shift) / HOUR) * HOUR - shift;
  const firstDeps = useFirstAsk(), firstGap = useFirstAsk();
  const deps = useLatestAnswer((live) => stationDepartures(l, st, at, t0, t0 + DAY, live, firstDeps(at)).then((d) => (d ? { at, d } : null)), [l.num, at, w.version, t0]);
  const shown = deps && deps.at === at ? deps.d : null;
  // T-4515: the wait there where lines share the stretch it leaves on, in the period the line is in now (rail only)
  const q = periodAt(lineSeconds(st)), node = st.bus ? undefined : stopsById(w).get(at)?.num;
  const gap = useLatestAnswer(
    (live) => node === undefined ? Promise.resolve({ at, w: [] as StretchWait[] }) : queryClock({ what: "stationWait", line: l.num, node, q }, false, live, firstGap(at)).then((d) => (d ? { at, w: stretchWaits(d, w) } : null)),
    [l.num, at, w.version, q],
  );
  const label = (run: number) => depDirection(w, l, st, run);
  const runs = [0, 1].filter((r) => shown?.some((d) => d.run === r));
  const rows = shown ? boardRows(shown, shift) : [];
  const waitMin = (s: number) => t("inspector.min", { n: tNumber(s / 60, { maximumFractionDigits: 1 }) });
  // the runs' waits shown once where they read alike, else each with the way it heads
  const waits = (gap && gap.at === at ? gap.w : []).map((x) => ({ ...x, text: waitMin(x.wait), even: waitMin(x.even) }));
  const alike = waits.every((x) => x.text === waits[0].text && x.lines.map((q) => q.name).join() === waits[0].lines.map((q) => q.name).join());
  const waitRows = (alike ? waits.slice(0, 1) : waits).map((x) => {
    const lines = <span class="sp-chips">{x.lines.map((q) => <Chip line={q} size="sm" />)}</span>, wait = x.text;
    return { key: x.run, text: !alike ? tRich("schedulePanel.waitDir", { direction: label(x.run), lines, wait }) : tRich("schedulePanel.wait", { lines, wait }), even: x.even !== x.text ? t("schedulePanel.waitEven", { wait: x.even, vehicle: vehicleOf(st) }) : undefined };
  });
  const hourNow = other !== null ? -1 : Math.floor((((now + shift) % DAY) + DAY) % DAY / HOUR);
  const body = useRef<HTMLDivElement>(null);
  // opened, or another station: the hour now at the top
  useLayoutEffect(() => {
    const el = body.current, row = el?.querySelector<HTMLElement>(".sp-row.now");
    if (el && row) el.scrollTop = row.offsetTop - el.offsetTop - (el.querySelector<HTMLElement>(".sp-heads")?.offsetHeight ?? 0);
  }, [at, !!shown]);
  return (
    <>
      <div class="sp-tools">
        <span class="h sp-board-h">{t(exact ? "schedulePanel.stopTime" : "schedulePanel.departures")}</span>
        <select aria-label={t("schedulePanel.station")} value={at} onChange={(e) => setStation(e.currentTarget.value)}>
          {stops.map((s) => <option value={s}>{stopLabel(w, s)}</option>)}
        </select>
      </div>
      {exact && <StopTimes l={l} st={st} at={at} t0={t0} />}
      {waitRows.map((r) => <div class="sp-wait muted" key={r.key} data-tip={r.even}>{r.text}</div>)}
      <div class="sp-board" ref={body} style={{ "--runs": Math.max(1, runs.length) }}>
        {shown && !rows.length && <p class="muted">{t("schedulePanel.noDepartures")}</p>}
        {rows.length > 0 && (
          <div class="sp-grid">
            <div class="sp-row sp-heads">
              <span class="sp-hour" />
              {runs.map((r) => {
                const o = onlyFor(onlyPacked, r as 0 | 1);
                return <span class="sp-dir">{label(r)}{o ? <span class="muted sp-only" data-tip={t(ONLY_TIP[o])}><OnlyIcon kind={o} /></span> : null}</span>;
              })}
            </div>
            {rows.map((r) => (
              <div class={"sp-row" + (r.hour === hourNow ? " now" : "")}>
                <span class="sp-hour">{r.hour}</span>
                {runs.map((run) => <span class="sp-mins">{r.mins[run].map((m) => <span>{m}</span>)}</span>)}
              </div>
            ))}
          </div>
        )}
      </div>
    </>
  );
}

// ---------------------------------------------------------------- the panel

/** The toggle for other lines' trains on the chart, where any meet it. */
function OthersToggle({ any }: { any: boolean }) {
  if (!any) return null;
  const on = display.value.chartOtherLines;
  const tip = t(on ? "mareyChart.hideOthers" : "mareyChart.showOthers");
  return <button type="button" class={"btn icon mini sp-others" + (on ? " on" : "")} aria-pressed={on} data-tip={tip} aria-label={tip}
    onClick={() => setDisplay("chartOtherLines", !on)}><Icon.related /></button>;
}

// ---------------------------------------------------------------- periods (T-3542)

const PERIOD_CHOICES: [number, string][] = [[3, "3"], [4, "4"], [5, "5"]];

/** The rows of a line of `from` rows that a switch to `to` joins into one (none when `to` is not fewer):
 * five to three joins morning, midday and afternoon, five to four morning and afternoon, four to three
 * rush and midday. */
function joinedRows(from: number, to: number): number[] {
  if (to >= from) return [];
  const into = rowsOf(to), was = rowsOf(from);
  for (const r of into) {
    const olds = was.flatMap((o, i) => (o.periods.some((p) => r.periods.includes(p)) ? [i] : []));
    if (olds.length > 1) return olds;
  }
  return [];
}
/** "Morning, midday and afternoon" for a line of `n` rows' rows `rs`. */
function rowList(n: number, rs: number[]): string {
  const s = tList(rs.map((r) => t("schedulePanel.rowWord", { row: rowsOf(n)[r].code })));
  return s.charAt(0).toLocaleUpperCase() + s.slice(1);
}

/** Switch to `to` rows, after a question where rows are joined (Anita, 2026-11-17). `line`: this line's
 * own choice (0: the game's), else the game's. `from`: the rows the switch moves from, for the question. */
function switchPeriods(l: LineInput, to: number, line: boolean, from: number, after: number) {
  const send = () => setPeriods(to, line ? l.id : undefined);
  const join = joinedRows(from, after);
  if (!join.length) return send();
  const rows = rowList(from, join), count = join.length;
  let text: string;
  if (!line) text = t("schedulePanel.joinAskGame", { rows, count });
  else {
    const st = world.value!.lineStats[l.id];
    const auto = rowHeadwayShown(l.id), trains = rowTrainsShown(l.id) ?? [];
    const h = auto ? Math.min(...join.map((r) => auto[r]).filter((x) => x > 0)) : 0;
    text = auto && Number.isFinite(h) && h > 0 ? t("schedulePanel.joinAskHeadway", { rows, count, headway: headwaySet(h / headwaySets(st)) })
      : t("schedulePanel.joinAskTrains", { rows, count, trains: vehiclesText(vehicleOf(st), Math.max(0, ...join.map((r) => trains[r] ?? 0))) });
  }
  ask.value = { text, yes: t("schedulePanel.usePeriods", { n: after }), no: t("schedulePanel.keepPeriods", { n: from }), run: send };
}

/** The window's periods: the game's 3 / 4 / 5 (every line on the game's), "Set for this line" at its end; once the
 * line has its own, a "This line" 3 / 4 / 5 under it with "Same as game" at its end (Anita, 2026-11-19). */
function Periods({ l, st }: { l: LineInput; st: LineStats }) {
  const w = world.value!, game = w.periods, own = st.periodsOwn, n = rowCount(st);
  return (
    <div class="sp-periods">
      <span class="sp-periods-label">{t("schedulePanel.periods")}</span>
      <Segmented<number> options={PERIOD_CHOICES} value={game} onChange={(to) => switchPeriods(l, to, false, game, to)} />
      {own > 0 ? <span /> : (
        <button type="button" class="btn text mini sp-periods-own" data-tip={t("schedulePanel.setForLineTip")}
          onClick={() => setPeriods(n, l.id)}>{t("schedulePanel.setForLine")}</button>
      )}
      {own > 0 && (
        <>
          <span class="sp-periods-label">{t("schedulePanel.thisLine")}</span>
          <Segmented<number> options={PERIOD_CHOICES} value={own} onChange={(to) => switchPeriods(l, to, true, n, to)} />
          <button type="button" class="btn text mini sp-periods-own" onClick={() => switchPeriods(l, 0, true, n, game)}>{t("schedulePanel.useGame")}</button>
        </>
      )}
    </div>
  );
}

// ---------------------------------------------------------------- exact daily trains (T-5116)

interface DailyState { isDaily: boolean; hasWeekend: boolean; fleet: number; run0: number[]; run1: number[] }
const EMPTY_DAILY: DailyState = { isDaily: false, hasWeekend: false, fleet: 0, run0: [], run1: [] };

function decodeDaily(d: Float64Array | null | undefined): DailyState {
  if (!d || d[0] < 0.5) return EMPTY_DAILY;
  const hasWeekend = d[1] > 0.5, fleet = d[2] ?? 0, n0 = d[3] ?? 0;
  const run0 = Array.from(d.subarray(4, 4 + n0));
  const n1 = d[4 + n0] ?? 0;
  const run1 = Array.from(d.subarray(5 + n0, 5 + n0 + n1));
  return { isDaily: true, hasWeekend, fleet, run0, run1 };
}

/** An Exact line's stop times at the chosen station `at`. Mounted only on Exact: the last answer is kept while a newer one
 * loads, and leaving Exact drops the stop times, so the answer goes with it. */
function StopTimes({ l, st, at, t0 }: { l: LineInput; st: LineStats; at: string; t0: number }) {
  const w = world.value!;
  const times = useClockQuery({ what: "lineStopTimes", line: l.num }, [l.num, w.version], (d) => {
    const stops = [0, 1].map((r) => runStops(l.stops, st.backRun, r));
    const calls = Array.from({ length: Math.max(0, (d.length - 1) / 4) }, (_, i) => {
      const [run, stop, row, seconds] = d.subarray(1 + i * 4, 5 + i * 4);
      return { maximum: d[0], run, stop, row, seconds, at: stops[run][row] };
    });
    return { version: w.version, calls };
  });
  if (!times) return null;
  const here = times.calls.filter((c) => c.at === at);
  // the runs whose trains end here and turn back: where they carry on instead, the stop time can be set
  const ends = dailyRuns(l, st).filter((run) => {
    const order = runStops(l.stops, st.backRun, run), last = order.length - 1;
    return order[last] === at && !times.calls.some((c) => c.run === run && c.row === last);
  });
  return <>
    {here.length > 0 && <div class="sp-exact">
      {here.map(({ run, stop, row, seconds, maximum }) =>
        <StopTime maximum={maximum} key={run + "/" + stop} line={l.num} run={run} stop={stop} stored={seconds} version={times.version}
          st={st} direction={callDirection(w, l, st, run, row)} />)}
    </div>}
    {ends.length > 0 && <EndStop l={l} runs={ends} t0={t0} />}
  </>;
}

function StopTime({ line, run, stop, stored, version, maximum, direction, st }: {
  line: number; run: number; stop: number; stored: number; version: number; maximum: number; direction: string; st: LineStats;
}) {
  const [error, setError] = useState<StopError>();
  // clicks made before the stored time catches up add to the time last asked for; `from` is the world version holding it
  const [asked, setAsked] = useState<{ value: number; from: number } | null>(null);
  const seconds = asked && version < asked.from ? asked.value : stored;
  const shown = duration(seconds);
  const set = (value: number) => {
    setError(undefined);
    if (value === seconds) return;
    const mine = { value, from: Infinity };
    setAsked(mine);
    void edit({ op: "setStopTime", line, run, stop, seconds: value }).then((a) =>
      setAsked((now) => (now !== mine ? now : a.ok ? { value, from: world.peek()?.version ?? 0 } : null)));
  };
  const parse = (text: string) => {
    const result = parseStopTime(text, st.dwellS, maximum);
    if (typeof result === "number") return result;
    setError(result);
    return null;
  };
  return <>
    <div class="sp-exact-row sp-exact-way" onFocusIn={() => setError(undefined)}>
      <span class="sp-periods-label" data-tip={direction}>{direction}</span>
      <Stepper value={shown} label={direction} wide type={{ text: shown, parse, set }}
        spent={seconds <= st.dwellS ? "down" : seconds >= maximum ? "up" : undefined}
        steps={{ by: [5, 15, 60], tip: t("schedulePanel.stopSteps") }}
        onStep={(by) => set(Math.max(st.dwellS, Math.min(maximum, seconds + by)))} />
    </div>
    {error && <span class="bad small" role="alert">{error === "invalid"
      ? t("schedulePanel.stopInvalid", { time: duration(300) })
      : error === "long" ? t("schedulePanel.stopMaximum", { time: duration(maximum), vehicle: vehicleOf(st) })
      : t("schedulePanel.stopMinimum", { time: duration(st.dwellS), vehicle: vehicleOf(st) })}</span>}
  </>;
}

/** How long trains that end `runs` at the chosen station stand there until they leave again, over the board's day. */
function EndStop({ l, runs, t0 }: { l: LineInput; runs: number[]; t0: number }) {
  const trips = useClockQuery({ what: "lineTrips", line: l.num, t0, t1: t0 + DAY }, [l.num, world.value!.version, t0], lineTrips);
  const net = live.overlay?.renderer.net;
  const stand = trips && net ? endStand(trips.filter((x) => runs.includes(profileRun(x.p))), (p) => arriveS(net, p)) : null;
  const [from, to] = (stand ?? []).map(duration);
  return <div class="sp-exact">
    {(stand || !trips) && <div class="sp-exact-row sp-exact-way">
      <span class="sp-periods-label">{t("schedulePanel.endStop")}</span>
      <span>{stand ? (from === to ? from : t("schedulePanel.endStopRange", { from, to })) : null}</span>
    </div>}
    <span class="muted small">{t("schedulePanel.endStopWhy")}</span>
  </div>;
}

function ExactControls({ l, st, daily, viewingWeekend }: {
  l: LineInput; st: LineStats; daily: DailyState; viewingWeekend: boolean;
}) {
  const vehicle = vehicleOf(st);
  const label = t("schedulePanel.dailyTrains", { vehicle });
  const weekend = viewingWeekend && daily.hasWeekend;
  const runs = dailyRuns(l, st);
  const direction = (run: number) => depDirection(world.value!, l, st, run);
  const stepper = (run: number, name: string) => {
    const n = (run === 0 ? daily.run0 : daily.run1).length;
    const step = (by: number) => {
      pickedTrain.value = null;
      void edit({ op: "stepDailyCount", line: l.num, run, by, weekend });
    };
    const set = (to: number) => {
      const count = Math.max(0, Math.min(1440, Math.round(to)));
      if (count === n) return;
      pickedTrain.value = null;
      void edit({ op: "setDailyCount", line: l.num, run, count, weekend });
    };
    return <Stepper value={tNumber(n)} label={name} jump onStep={step} type={{ text: String(n), set }} />;
  };
  return (
    <div class="sp-exact">
      <div class="sp-exact-row">
        <span class="sp-periods-label">{label}</span>
        <span class="muted sp-exact-fleet">{t("schedulePanel.dailyFleet", { count: daily.fleet, vehicle })}</span>
      </div>
      {runs.map((run) => {
        const name = direction(run);
        return <div class="sp-exact-row sp-exact-way" key={run}>
          <span class="sp-periods-label" data-tip={name}>{name}</span>
          {stepper(run, name)}
        </div>;
      })}
      <div class="sp-exact-row">
        <span class="sp-periods-label">{t("schedule.weekends")}</span>
        <Segmented<boolean>
          options={[[true, t("schedulePanel.dailyWeekendsSame")], [false, t("schedulePanel.dailyWeekendsCustom")]]}
          value={!daily.hasWeekend}
          onChange={(same) => { void edit({ op: "setDailyWeekendSame", line: l.num, same }); }} />
      </div>
    </div>
  );
}

function LineBody({ l, st, daily }: { l: LineInput; st: LineStats; daily: DailyState }) {
  const w = world.value!;
  const rv = vehicleOf(st);
  const asker = useRef(null);
  const [adding, setAdding] = useState(false);
  useEffect(() => { setAdding(false); }, [l.num, daily.isDaily]);
  const readLimits = (d: Float64Array) => ({ limits: limitsFrom(d, rv), caps: capsFrom(d) });
  const weekday = useClockQuery({ what: "lineHeld", line: l.num }, [l.num, w.version, rv], readLimits);
  const limits = weekday?.limits ?? NO_LIMITS;
  if (limits !== NO_LIMITS) noteHeadwayLimits(l.id, limits.map((x) => x?.s ?? 0));
  // the weekends' own: with every other line's weekend rate (T-4728)
  const weekend = useClockQuery({ what: "lineHeld", line: l.num, weekend: true }, [l.num, w.version, rv], readLimits);
  const { periods } = useLinePeriods(l.id, l);
  const { links, related } = useRelated(l, st, useChartLinks(l, st));
  const any = related.length > 0 || (!!links && (links.shared.size > 0 || links.passes.length > 0));
  const viewingWeekend = dayViewRow(l, st) === 1;
  const showOffsets = !daily.isDaily && display.value.scheduleOffsets;
  return (
    <div class="sp-body">
      <div class={"sp-left" + (showOffsets ? " sp-nudge" : "")}>
        {daily.isDaily
          ? <ExactControls l={l} st={st} daily={daily} viewingWeekend={viewingWeekend} />
          : <Schedule l={l} st={st} limits={limits} caps={weekday?.caps} restLimits={weekend?.limits} restCaps={weekend?.caps} crowd={periods} label={t("schedulePanel.setBy")} weekends hours nudge above={<Periods l={l} st={st} />} />}
        <Board key={l.num} l={l} st={st} exact={daily.isDaily} />
      </div>
      <div class="sp-right">
        <TrainTable axis={l} st={st} related={related} links={links} plotH={PLOT_H}
          exact={daily.isDaily} ownWeekends={daily.hasWeekend} adding={daily.isDaily && adding}
          onAddAt={daily.isDaily ? (run, sec, weekend) => { setAdding(false); void edit({ op: "addDailyTrain", line: l.num, run, sec, weekend }); } : undefined}
          onDragMove={daily.isDaily ? (run, fromSec, toSec, weekend) => {
            const move = { line: l.num, run, fromSec, toSec, weekend };
            return {
              drop: async () => (await edit({ op: "moveDailyTrain", ...move })).ok,
              tip: async (live) => {
                const answer = await queryClock({ what: "movedFleet", ...move, asker }, false, live);
                if (!answer?.length) return "";
                const [count, current] = answer;
                if (count <= current) return "";
                const price = carsCost(l.id, (count - current) * st.cars);
                return t("schedulePanel.dailyFleet", { count, vehicle: rv })
                  + (price > 0 ? "\n" + t("lineInspector.extraCars", { price: money(price * 1e6) }) : "");
              },
            };
          } : undefined}
          onRemove={daily.isDaily ? (run, sec, weekend) => { void edit({ op: "removeDailyTrain", line: l.num, run, sec, weekend }); } : undefined}
          tools={daily.isDaily
            ? <><button type="button" class={"btn text mini" + (adding ? " on" : "")} aria-pressed={adding} onClick={() => { pickedTrain.value = null; setAdding(!adding); }}>{adding ? t("schedulePanel.addingTrain") : t("schedulePanel.addTrain", { vehicle: rv })}</button><OthersToggle any={any} /></>
            : <><AutoSpace l={l} vehicle={rv} shares={any} /><ResetMoves l={l} vehicle={rv} /><OthersToggle any={any} /></>} />
      </div>
    </div>
  );
}

/** T-3703, T-3767, T-4245: a bus or ferry line's schedule, departures board, timetable and chart
 * (no track limits, offsets, auto-space or individual trip moves). */
function BusBody({ l, st }: { l: LineInput; st: LineStats }) {
  const { periods } = useLinePeriods(l.id, l);
  return (
    <div class="sp-body">
      <div class="sp-left">
        <Schedule l={l} st={st} crowd={periods} label={t("schedulePanel.setBy")} weekends hours above={<Periods l={l} st={st} />} />
        <Board key={l.num} l={l} st={st} />
      </div>
      <div class="sp-right">
        <TrainTable axis={l} st={st} related={[]} links={null} plotH={PLOT_H} />
      </div>
    </div>
  );
}

function GroupBody({ axis, st, others }: { axis: LineInput; st: LineStats; others: LineInput[] }) {
  // kept while the group's lines are the same: the chart redraws its trains when it changes
  const key = others.map((o) => o.num).join(",");
  const group = useMemo<ReadonlySet<number>>(() => new Set(others.map((o) => o.num)), [key]);
  const { links, related } = useRelated(axis, st, useChartLinks(axis, st), group);
  const any = !!links && [...links.shared.keys(), ...links.passes.map((p) => p.o)].some((o) => !group.has(o));
  return (
    <div class="sp-group">
      <TrainTable axis={axis} st={st} others={others} related={related} links={links} group={group} plotH={PLOT_H} tools={<OthersToggle any={any} />} />
    </div>
  );
}

/** The panel's frame: a modal like the saved games panel's, its title the line's or group's bullet,
 * name and "schedule". */
/** The modes the heading offers (T-5116, T-3346 Exact mode). */
const scheduleModes = (): [string, string][] => [["simple", t("schedulePanel.simple")], ["exact", t("schedulePanel.exact")]];

function Frame({ label, title, mode, actions, word, cls, children }: { label: string; title: ComponentChildren; mode?: ComponentChildren; actions?: ComponentChildren; word?: string; cls?: string; children: ComponentChildren }) {
  const close = () => { pickedTrain.value = null; dayKind.value = null; scheduleShown.value = null; };
  // Esc lets a picked train go first (T-4555), then closes
  const escape = () => { if (pickedTrain.value) pickedTrain.value = null; else close(); };
  return (
    <Modal open cls={"sched-panel" + (cls ? " " + cls : "")} label={label} title={<>{title}<span class="sp-word">{word ?? t("schedulePanel.schedule")}</span></>}
      headCls="sp-title" head={<>{mode}<WindowNotice />{actions}</>} onClose={close} onEscape={escape} onKey={undoKeys}>
      {children}
    </Modal>
  );
}

/** The schedule panel while `scheduleShown`; it closes when its line or group goes. */
export function SchedulePanel() {
  const s = scheduleShown.value;
  const w = world.value;
  const line = s && w && s.kind === "line" ? linesById(w).get(s.line) : undefined;
  const lineSt = line && w ? w.lineStats[line.id] : undefined;
  const viewingWeekend = line && lineSt ? dayViewRow(line, lineSt) === 1 : dayKind.value === 1;
  const asks = !!line && charted(lineSt, line) && holdsTrack(lineSt.type);
  const answer = useClockQuery(
    asks ? { what: "lineDaily", line: line!.num, weekend: viewingWeekend } : null,
    [line?.num, w?.version, viewingWeekend],
    (d) => ({ line: line!.num, ...decodeDaily(d) }),
  );
  // null until the worker has said whether this line is Exact: nothing that changes the line is shown before that
  const daily = !asks ? EMPTY_DAILY : answer?.line === line!.num ? answer : null;
  let body: ComponentChildren = null;
  if (s && w && s.kind === "line") {
    const l = line, st = lineSt;
    if (l && scheduled(st, l)) {
      const vehicle = vehicleOf(st);
      const switchMode = (to: string) => {
        if (to === "exact" && !daily?.isDaily) {
          pickedTrain.value = null;
          void edit({ op: "setDailyMode", line: l.num, on: true });
        } else if (to === "simple" && daily?.isDaily) {
          ask.value = {
            text: t("schedulePanel.leaveExactAsk", { vehicle }),
            yes: t("schedulePanel.dropChanges"),
            no: t("schedulePanel.stay"),
            run: () => { pickedTrain.value = null; void edit({ op: "setDailyMode", line: l.num, on: false }); },
          };
        }
      };
      body = (
        <Frame label={t("schedulePanel.label", { line: l.name })} title={<><Chip line={l} plain /><span class="sp-name">{l.name}</span></>}
          mode={holdsTrack(st.type) && daily ? <span class="sp-mode" data-tip={t("schedulePanel.exactTip", { vehicle })}><Segmented options={scheduleModes()} value={daily.isDaily ? "exact" : "simple"} onChange={switchMode} /></span> : undefined}
          actions={
            <button
              type="button"
              class="btn icon cp-switch"
              aria-label={t("crowdingPanel.open")}
              data-tip={t("crowdingPanel.open")}
              onClick={() => { pickedTrain.value = null; dayKind.value = null; scheduleShown.value = null; crowdingShown.value = { line: l.id }; }}
            >
              <Icon.crowding />
            </button>
          }>
          {st.bus ? <BusBody l={l} st={st} /> : daily && <LineBody l={l} st={st} daily={daily} />}
        </Frame>
      );
    }
  } else if (s && w && s.kind === "group") {
    const ls = lineGroups(w.save.lines).get(s.group) ?? [];
    const rail = ls.filter((l) => charted(w.lineStats[l.id], l));
    // the longest line's stops down the side
    const axis = rail.reduce<LineInput | undefined>((a, l) => (!a || w.lineStats[l.id].km > w.lineStats[a.id].km ? l : a), undefined);
    if (axis && rail.length >= 2) {
      const name = groupName(ls, s.group);
      body = (
        <Frame label={t("schedulePanel.label", { line: name })} title={<><GroupPill ls={ls} g={s.group} /><span class="sp-name">{name}</span></>}>
          <GroupBody axis={axis} st={w.lineStats[axis.id]} others={rail.filter((l) => l !== axis)} />
        </Frame>
      );
    }
  } else if (s && w && s.kind === "station") {
    const st = stationsById(w).get(s.station);
    if (st) {
      const members = s.complex ? complexOf(s.station) : [s.station];
      const inside = new Set(members.flatMap((m) => stationNodes(m)));
      if (hasRunningAt(w, inside)) {
        const name = s.complex ? complexTitle(st) : st.name;
        body = (
          <Frame
            label={t("stationTimetable.label", { station: name })}
            title={<><span class="st-glyph" /><span class="sp-name">{name}</span></>}
            word={t("stationTimetable.word")}
            cls="station-tt"
          >
            <StationTimetableBody
              key={`${s.station}:${s.complex ? 1 : 0}`}
              stationId={s.station}
              complex={s.complex}
              stationName={name}
              onOpenLine={(lineId) => { dayKind.value = null; scheduleShown.value = { kind: "line", line: lineId }; }}
            />
          </Frame>
        );
      }
    }
  }
  // its line gone or stopped: closed, so it does not come back by itself
  useEffect(() => { if (s && w && !body) { pickedTrain.value = null; scheduleShown.value = null; } }, [s, w, !body]);
  return <>{body}</>;
}

/** The line panel's icon beside its schedule: the schedule panel (T-3543: a size bigger than the others there). */
export function ScheduleButton({ l, st }: { l: LineInput; st: LineStats }) {
  if (!scheduled(st, l)) return null;
  const tip = t("schedulePanel.open");
  return <button class="btn icon mini sched-open" aria-label={tip} data-tip={tip} onClick={() => (scheduleShown.value = { kind: "line", line: l.id })}><Icon.timetable /></button>;
}

/** The group view's icon: the group's timetable and chart, for a group of two or more running rail lines; the
 * line panel's icon and hover, so it is found where a line's is (T-4276). */
export function GroupChartButton({ ls }: { ls: readonly LineInput[] }) {
  const w = world.value;
  if (!w || ls.filter((l) => charted(w.lineStats[l.id], l)).length < 2 || !ls[0].group) return null;
  const tip = t("schedulePanel.open");
  return <button class="btn icon mini related-toggle" aria-label={tip} data-tip={tip} onClick={() => (scheduleShown.value = { kind: "group", group: ls[0].group! })}><Icon.timetable /></button>;
}
