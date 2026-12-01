// T-3456: Line crowding and upgrades popup panel (notes/T-3456.md).
// Horizontally scrollable schematic showing per-direction segment crowding bars, T-2198 lost time
// behind slower trains, station names, live currently waiting riders, and cross/parallel lines for
// all modes (rail, tram, bus, BRT, ferry).

import { signal } from "@preact/signals";
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "preact/hooks";
import { accountVersion, capacity, platformsAt, type PlatformNow } from "../../game/boarding";
import { busPlaceOf } from "../../game/busLinks";
import { clock, lineSeconds } from "../../game/clock";
import { DAY_KIND_NAME } from "../../game/days";
import { undoKeys } from "../../game/fareUndo";
import { count, duration } from "../../game/format";
import { kindIn, lineCountry } from "../../game/holidays";
import { stationNodes } from "../../game/links";
import { lineReversed } from "../../game/northUp";
import { crowdColour, inkOn } from "../../game/palette";
import { hourSpan, periodAt, PERIODS } from "../../game/periods";
import type { LineInput, LineStats, StationInput, WorldView } from "../../game/types";
import { selection } from "../../game/ui";
import { vehicleCars, vehicleOf } from "../../game/vehicle";
import { linesByNum, namedBusStops, stationNames, stationsById, world } from "../../game/world";
import { t, tNumber } from "../../i18n";
import { live } from "../../map/live";
import { locateStation } from "../locate";
import { useModalDialog } from "../Modal";
import { useClockQuery } from "../useClockQuery";
import { Chip, Icon, Segmented } from "../widgets";
import { placeLines } from "./BusConnections";
import { useEndNames } from "./BusInspector";
import { CrowdingUpgrades } from "./CrowdingUpgrades";
import { transferLines } from "./LineInspector";
import { carsText } from "./schedule";
import { scheduleShown } from "./SchedulePanel";

export type DayChoice = "current" | "weekday" | "weekend" | "worst";
export type IntervalChoice = "current" | 0 | 1 | 2 | 3 | 4 | "worst";

export interface CrowdingShown {
  line: string;
  /** Optional initial day filter (e.g. from a schedule row's crowding dot). */
  day?: DayChoice;
  /** Optional initial time filter. */
  interval?: IntervalChoice;
  /** Optional run-0 stretch index to scroll into view. */
  stretch?: number;
}

export const crowdingShown = signal<CrowdingShown | null>(null);

interface CrowdingDetail {
  runs: number;
  stops: number;
  rated: number;
  crush: number;
  load: Float64Array[];
  left: Float64Array[];
}

function parseDetail(d: Float64Array): CrowdingDetail | null {
  if (d.length < 4) return null;
  const runs = Math.round(d[0]);
  const stops = Math.round(d[1]);
  const rated = d[2];
  const crush = d[3];
  const s = stops - 1;
  if (runs < 1 || s < 1 || d.length < 4 + runs * s * 48) return null;
  const load: Float64Array[] = [];
  const left: Float64Array[] = [];
  let off = 4;
  for (let r = 0; r < runs; r++) {
    load.push(d.subarray(off, off + s * 24));
    off += s * 24;
    left.push(d.subarray(off, off + s * 24));
    off += s * 24;
  }
  return { runs, stops, rated, crush, load, left };
}

interface FollowSeg {
  delayS: number;
  leaders: number[];
  multiple: boolean;
}

/** Parse `TrackApi::line_follow_segments` flat 5-tuples `[run, t_min, t_max, leader, delay_s]`. */
function parseFollow(d: Float64Array): Map<string, FollowSeg> {
  const out = new Map<string, FollowSeg>();
  for (let i = 0; i + 4 < d.length; i += 5) {
    const run = Math.round(d[i]);
    const tMin = Math.round(d[i + 1]);
    const tMax = Math.round(d[i + 2]);
    const leader = Math.round(d[i + 3]);
    const delayS = d[i + 4];
    if (!(delayS > 0)) continue;
    for (let seg = tMin; seg <= tMax; seg++) {
      const k = `${run}:${seg}`;
      const cur = out.get(k) ?? { delayS: 0, leaders: [], multiple: false };
      cur.delayS += delayS;
      if (leader < 0) cur.multiple = true;
      else if (!cur.leaders.includes(leader)) cur.leaders.push(leader);
      if (cur.leaders.length > 1) cur.multiple = true;
      out.set(k, cur);
    }
  }
  return out;
}

const formatHour = (h: number) => `${String(((h % 24) + 24) % 24).padStart(2, "0")}:00`;

function hoursFor(interval: IntervalChoice, localHour: number): number[] {
  if (interval === "current") return [localHour];
  if (interval === "worst") return Array.from({ length: 24 }, (_, h) => h);
  const p = PERIODS[interval];
  const out: number[] = [];
  for (let h = p.from; h < p.to; h++) out.push(h % 24);
  return out;
}

interface SegCell {
  riders: number;
  rated: number;
  crush: number;
  leftBehind: number;
  peakHour: number;
  peakDay: number;
  hasData: boolean;
}

function aggregateSeg(
  sources: { dayKind: number; detail: CrowdingDetail }[],
  run: number,
  stretch: number,
  hours: number[],
  interval: IntervalChoice,
  fallbackCap: { rated: number; crush: number },
): SegCell {
  let bestRiders = -1;
  let bestLeft = 0;
  let bestHour = hours[0] ?? 0;
  let bestDay = sources[0]?.dayKind ?? 0;
  let rated = fallbackCap.rated;
  let crush = fallbackCap.crush;
  let hasData = false;

  for (const src of sources) {
    if (run >= src.detail.runs || stretch >= src.detail.stops - 1) continue;
    hasData = true;
    rated = src.detail.rated;
    crush = src.detail.crush;
    const loadArr = src.detail.load[run];
    const leftArr = src.detail.left[run];
    const base = stretch * 24;

    let dayPeak = -1;
    let dayPeakHour = hours[0] ?? 0;
    let dayLeftSum = 0;
    let dayPeakLeft = 0;

    for (const h of hours) {
      const r = loadArr[base + h] ?? 0;
      const lf = leftArr[base + h] ?? 0;
      dayLeftSum += lf;
      if (r > dayPeak || (r === dayPeak && lf > dayPeakLeft)) {
        dayPeak = r;
        dayPeakHour = h;
        dayPeakLeft = lf;
      }
    }

    const leftVal = typeof interval === "number" ? dayLeftSum : dayPeakLeft;
    if (dayPeak > bestRiders || (dayPeak === bestRiders && leftVal > bestLeft)) {
      bestRiders = dayPeak;
      bestLeft = leftVal;
      bestHour = dayPeakHour;
      bestDay = src.dayKind;
    }
  }

  return {
    riders: Math.max(0, bestRiders),
    rated,
    crush,
    leftBehind: bestLeft,
    peakHour: bestHour,
    peakDay: bestDay,
    hasData,
  };
}

interface StopColumn {
  /** Index in `l.stops`. */
  stopIndex: number;
  /** True for the closing stop of a loop (same station as stop 0). */
  loopClose: boolean;
  name: string;
  /** Resolved station for rail/tram/port/BRT stops; null for plain bus stops. */
  station: StationInput | null;
  /** Sim node numbers for live waiting lookup. */
  nodes: number[];
  /** Click action to select and pan to this station/stop. */
  onPick: () => void;
  /** Other lines stopping here (deduplicated, excluding `l`). */
  others: LineInput[];
}

const MAX_CHIPS = 4;

/** Live waiting riders per stop column, refreshed on clock minute and once per second while ticking. */
function useWaitingTicker(): number {
  const [tick, setTick] = useState(0);
  const minute = clock.minute.value;
  useEffect(() => {
    const id = setInterval(() => {
      if (clock.ticking) setTick((x) => x + 1);
    }, 1000);
    return () => clearInterval(id);
  }, []);
  return minute * 1000 + (tick % 1000);
}

function CrowdingBody({ w, l, st, initial }: { w: WorldView; l: LineInput; st: LineStats; initial: CrowdingShown }) {
  const [day, setDay] = useState<DayChoice>(initial.day ?? "current");
  const [interval, setInterval] = useState<IntervalChoice>(initial.interval ?? "current");

  // Sync filter state when reopened or switched with explicit initial filters.
  useEffect(() => {
    setDay(initial.day ?? "current");
    setInterval(initial.interval ?? "current");
  }, [initial.line, initial.day, initial.interval]);

  const scrollRef = useRef<HTMLDivElement>(null);
  const waitTick = useWaitingTicker();

  const localSec = lineSeconds(st);
  const localDay = Math.floor(localSec / 86400);
  const localHour = Math.floor((((localSec % 86400) + 86400) % 86400) / 3600);
  const currentDayKind = kindIn(lineCountry(l.stops), localDay);
  const acct = accountVersion.value;
  const running = st.status === "running";

  // Query only the day kinds needed for the current selection.
  const q0Day = day === "current" ? currentDayKind : (day === "weekday" || day === "worst") ? 0 : -1;
  const d0 = useClockQuery(running && q0Day >= 0 ? { what: "lineCrowdingDetail", line: l.num, day: q0Day } : null, [l.num, w.version, acct, q0Day, running], parseDetail);
  const d1 = useClockQuery(running && (day === "weekend" || day === "worst") ? { what: "lineCrowdingDetail", line: l.num, day: 1 } : null, [l.num, w.version, acct, day, running], parseDetail);
  const d2 = useClockQuery(running && (day === "weekend" || day === "worst") ? { what: "lineCrowdingDetail", line: l.num, day: 2 } : null, [l.num, w.version, acct, day, running], parseDetail);

  const sources = useMemo(() => {
    const out: { dayKind: number; detail: CrowdingDetail }[] = [];
    if (d0 && q0Day >= 0) out.push({ dayKind: q0Day, detail: d0 });
    if (d1 && (day === "weekend" || day === "worst")) out.push({ dayKind: 1, detail: d1 });
    if (d2 && (day === "weekend" || day === "worst")) out.push({ dayKind: 2, detail: d2 });
    return out;
  }, [d0, d1, d2, q0Day, day]);

  // T-2198 following loss segments (rail/tram only).
  const followPeriod = typeof interval === "number" ? interval : interval === "current" ? periodAt(localSec) : 0;
  const followWeekend = day === "weekend" || (day === "current" && currentDayKind >= 1);
  const followMap = useClockQuery(
    running && !st.bus ? { what: "lineFollowSegments", line: l.num, period: followPeriod, weekend: followWeekend } : null,
    [l.num, w.version, followPeriod, followWeekend, running, !!st.bus],
    parseFollow,
  );

  // Stop names and metadata (rail, tram, bus, BRT, ferry).
  const bus = st.bus;
  const ferry = !!bus?.ferry;
  const stationTaken = useMemo(() => new Set(w.save.stations.map((s) => s.name)), [w.save.stations]);
  const endName = useEndNames(bus && !ferry ? bus : undefined, stationTaken);

  const n = l.stops.length;
  const sCount = Math.max(0, n - 1);
  const isLoop = !!st.loop || (n > 2 && l.stops[0] === l.stops[n - 1]);
  const twoWay = !st.oneWay && (sources[0]?.detail.runs ?? 2) !== 1;
  const flip = !isLoop && !st.oneWay && lineReversed(l, w, false);
  const stopOrder = useMemo(() => Array.from({ length: n }, (_, c) => (flip ? n - 1 - c : c)), [n, flip]);

  const byStationId = stationsById(w);
  const names = stationNames(w);
  const namedBus = namedBusStops(w);
  const byLineNum = linesByNum(w);
  const vehicle = vehicleOf(st);

  const columns: StopColumn[] = useMemo(() => {
    return stopOrder.map((i, c) => {
      const stopId = l.stops[i];
      const loopClose = isLoop && c === n - 1;
      if (bus && !ferry) {
        const bs = bus.stops[i];
        if (bs && bs.station >= 0) {
          const stId = String(bs.station);
          const station = byStationId.get(stId);
          const name = station?.name ?? names.get(stId) ?? t("busInspector.station");
          const nodes = stationNodes(stId).map((nid) => byStationId.get(nid)?.num).filter((x): x is number => x !== undefined);
          const pl = busPlaceOf(w, bs.id);
          const seen = new Set<string>([l.id]);
          const others: LineInput[] = [];
          for (const o of [...(pl ? placeLines(w, pl) : []), ...transferLines(l, i, undefined, true)]) {
            if (!seen.has(o.id)) { seen.add(o.id); others.push(o); }
          }
          return {
            stopIndex: i,
            loopClose,
            name,
            station: station ?? null,
            nodes: nodes.length ? nodes : [bs.station],
            onPick: () => {
              crowdingShown.value = null;
              selection.value = { kind: "station", station: stId };
              if (station) locateStation(station.lng, station.lat);
            },
            others,
          };
        }
        const bsId = bs ? String(bs.id) : stopId;
        const name = namedBus.get(bsId) ?? (bs?.kind === 0 ? endName.get(i) : undefined) ?? t("crowdingPanel.stopNum", { n: i + 1 });
        const pl = bs ? busPlaceOf(w, bs.id) : null;
        const others = pl ? placeLines(w, pl).filter((o) => o.id !== l.id) : [];
        return {
          stopIndex: i,
          loopClose,
          name,
          station: null,
          nodes: bs ? [bs.id] : [],
          onPick: () => {
            crowdingShown.value = null;
            if (bs) {
              selection.value = { kind: "busStop", stop: bsId, at: [bs.lng, bs.lat] };
              locateStation(bs.lng, bs.lat);
            }
          },
          others,
        };
      }
      // Rail, tram, or ferry (all stops are StationInputs).
      const station = byStationId.get(stopId);
      const name = station?.name ?? names.get(stopId) ?? (ferry ? t("busInspector.port") : "");
      const nodes = stationNodes(stopId).map((nid) => byStationId.get(nid)?.num).filter((x): x is number => x !== undefined);
      const seen = new Set<string>([l.id]);
      const others = transferLines(l, i, undefined, true).filter((o) => !seen.has(o.id) && !!seen.add(o.id));
      return {
        stopIndex: i,
        loopClose,
        name,
        station: station ?? null,
        nodes,
        onPick: () => {
          crowdingShown.value = null;
          selection.value = { kind: "station", station: stopId };
          if (station) locateStation(station.lng, station.lat);
        },
        others,
      };
    });
  }, [stopOrder, w, l, bus, ferry, isLoop, n, endName]);

  // Parallel vs cross classification: a line is parallel if it also stops at an adjacent column.
  const lineSets = useMemo(() => columns.map((col) => new Set(col.others.map((o) => o.id))), [columns]);
  const orderedLines = useMemo(() => {
    return columns.map((col, c) => {
      const prev = c > 0 ? lineSets[c - 1] : null;
      const next = c + 1 < columns.length ? lineSets[c + 1] : null;
      const parallel: LineInput[] = [];
      const cross: LineInput[] = [];
      for (const o of col.others) {
        if (prev?.has(o.id) || next?.has(o.id)) parallel.push(o);
        else cross.push(o);
      }
      return { parallel, cross, all: [...parallel, ...cross], parallelSet: new Set(parallel.map((o) => o.id)) };
    });
  }, [columns, lineSets]);

  // Live waiting riders per column (includes hidden quad twins of `l`).
  const lineIds = useMemo(() => {
    const ids = new Set<string>([l.id]);
    for (const o of w.save.lines) if (o.twinOf === l.id) ids.add(o.id);
    return ids;
  }, [w.save.lines, l.id]);

  const waitingByCol = useMemo(() => {
    void waitTick;
    const r = live.overlay?.renderer;
    const board = r?.board;
    if (!board || !r) return columns.map(() => null as { total: number; left: boolean; rows: PlatformNow[] } | null);
    const tNow = clock.now() - r.tripsEpoch;
    return columns.map((col) => {
      const rows: PlatformNow[] = [];
      for (const node of col.nodes) {
        for (const p of platformsAt(board, node, tNow)) {
          if (lineIds.has(p.line)) rows.push(p);
        }
      }
      if (!rows.length) return { total: 0, left: false, rows: [] };
      const total = rows.reduce((sum, p) => sum + p.waiting, 0);
      const left = rows.some((p) => p.leftBehind >= 1);
      return { total, left, rows };
    });
  }, [columns, lineIds, waitTick]);

  // Scroll to requested stretch if opened from a specific segment.
  useLayoutEffect(() => {
    if (initial.stretch === undefined || !scrollRef.current) return;
    const target = scrollRef.current.querySelector<HTMLElement>(`[data-seg="${initial.stretch}"]`);
    if (target) {
      const sc = scrollRef.current;
      sc.scrollLeft = Math.max(0, target.offsetLeft - sc.clientWidth / 2 + target.clientWidth / 2);
    }
  }, [initial.line, initial.stretch]);

  const cap = capacity(vehicleCars(st));
  const hours = hoursFor(interval, localHour);

  const leftEndName = columns[0]?.name ?? "";
  const rightEndName = columns[columns.length - 1]?.name ?? "";

  const dirForwardRun = flip ? 1 : 0;
  const dirReverseRun = flip ? 0 : 1;

  const dayOptions: [DayChoice, string][] = [
    ["current", t("crowdingPanel.dayCurrent")],
    ["weekday", t("crowdingPanel.dayWeekday")],
    ["weekend", t("crowdingPanel.dayWeekend")],
    ["worst", t("crowdingPanel.dayWorst")],
  ];

  const timeOptions: [IntervalChoice, string][] = [
    ["current", t("crowdingPanel.timeCurrent")],
    ...PERIODS.map((p, i) => [i as IntervalChoice, p.name] as [IntervalChoice, string]),
    ["worst", t("crowdingPanel.timeWorst")],
  ];

  const timeTip = (v: IntervalChoice): string | undefined =>
    typeof v === "number" ? hourSpan(PERIODS[v].from, PERIODS[v].to) : undefined;

  const onDayChange = (next: DayChoice) => {
    setDay(next);
    if (next === "worst" && interval === "current") setInterval("worst");
  };

  // Segment hover builder.
  const segTip = (segIdx: number, run: number, fromName: string, toName: string, cell: SegCell): string => {
    const lines: string[] = [`${fromName} → ${toName}`];
    if (!cell.hasData || cell.riders < 0.5) {
      lines.push(t("crowdingPanel.noService", { vehicle }));
    } else {
      const pct = cell.rated > 0 ? Math.round((cell.riders / cell.rated) * 100) : 0;
      const riders = tNumber(Math.round(cell.riders));
      const rated = tNumber(Math.round(cell.rated));
      const pctStr = tNumber(pct);
      if (day === "worst" || day === "weekend") {
        lines.push(t("crowdingPanel.segLoadDayAt", { riders, rated, pct: pctStr, day: DAY_KIND_NAME[cell.peakDay], time: formatHour(cell.peakHour) }));
      } else if (interval === "current") {
        lines.push(t("crowdingPanel.segLoad", { riders, rated, pct: pctStr }));
      } else {
        lines.push(t("crowdingPanel.segLoadAt", { riders, rated, pct: pctStr, time: formatHour(cell.peakHour) }));
      }
      if (cell.crush > cell.rated + 0.5) {
        lines.push(t("crowdingPanel.segMaxCap", { crush: tNumber(Math.round(cell.crush)) }));
      }
      if (cell.leftBehind >= 1) {
        lines.push(t("crowdingPanel.segLeftBehind", { count: tNumber(Math.round(cell.leftBehind)) }));
      }
    }
    const follow = followMap?.get(`${run}:${segIdx}`);
    if (follow && follow.delayS >= 0.5) {
      const leaderName = !follow.multiple && follow.leaders.length === 1 ? byLineNum.get(follow.leaders[0])?.name : undefined;
      lines.push(
        leaderName
          ? t("crowdingPanel.segLostBehind", { time: duration(follow.delayS), line: leaderName, vehicle })
          : t("crowdingPanel.segLostSlower", { time: duration(follow.delayS), vehicle }),
      );
    }
    return lines.join("\n");
  };

  // Waiting cell hover builder.
  const waitTip = (col: StopColumn, wInfo: { total: number; left: boolean; rows: PlatformNow[] } | null): string => {
    if (!wInfo || !wInfo.rows.length) return t("stationInspector.nobody");
    const lines: string[] = [];
    for (const p of wInfo.rows) {
      const endStop = p.run === 0 ? l.stops[n - 1] : l.stops[0];
      const endLabel = names.get(endStop) ?? (p.run === 0 ? rightEndName : leftEndName);
      const dirHead = isLoop ? col.name : t("stationInspector.to", { name: endLabel });
      const detail = p.leftBehind >= 1
        ? `${count(Math.round(p.waiting))} (${t("stationInspector.behind", { count: count(Math.round(p.leftBehind)), time: duration(p.longestWait) })})`
        : count(Math.round(p.waiting));
      lines.push(`${dirHead}: ${detail}`);
    }
    return lines.join("\n");
  };

  const renderBarRow = (run: number, dirLabel: string, reverse: boolean) => (
    <>
      <div class="cp-sticky cp-row-label cp-dir-label" data-tip={dirLabel}>
        <span class="cp-dir-text">{dirLabel}</span>
      </div>
      {Array.from({ length: n }, (_, c) => {
        if (c === n - 1) return <div key={`bar-end-${run}-${c}`} class="cp-bar-pad" />;
        const segIdx = flip ? n - 2 - c : c;
        const fromName = reverse ? columns[c + 1].name : columns[c].name;
        const toName = reverse ? columns[c].name : columns[c + 1].name;
        const cell = aggregateSeg(sources, run, segIdx, hours, interval, cap);
        const ratio = cell.rated > 0 ? cell.riders / cell.rated : 0;
        const pct = Math.round(ratio * 100);
        const active = cell.hasData && cell.riders >= 0.5;
        const bg = active ? crowdColour(ratio) : undefined;
        const fg = bg ? inkOn(bg) : undefined;
        const follow = followMap?.get(`${run}:${segIdx}`);
        const hasLoss = !!follow && follow.delayS >= 0.5;
        return (
          <>
            <div key={`bar-pad-${run}-${c}`} class="cp-bar-pad" />
            <div
              key={`bar-seg-${run}-${c}`}
              class={"cp-seg-bar" + (active ? " active" : "") + (hasLoss ? " loss" : "")}
              data-seg={segIdx}
              style={bg ? { background: bg, color: fg } : undefined}
              data-tip={segTip(segIdx, run, fromName, toName, cell)}
            >
              <span class="cp-seg-pct num">{active ? `${pct}%` : "—"}</span>
              {hasLoss && <span class="cp-loss-pip" aria-hidden="true" />}
            </div>
          </>
        );
      })}
    </>
  );

  const gridStyle = {
    "--cols": sCount > 0 ? `204px repeat(${sCount}, 84px 72px) 84px` : "204px 84px",
    "--c": l.colour,
  };

  const capSummary = (!st.bus && st.cars ? `${carsText(st.cars)} · ` : "") + t("crowdingPanel.capSummary", { rated: tNumber(Math.round(cap.rated)), crush: tNumber(Math.round(cap.crush)) });

  return (
    <div class="cp-body">
      <div class="cp-controls">
        <Segmented<DayChoice> options={dayOptions} value={day} onChange={onDayChange} />
        <Segmented<IntervalChoice> options={timeOptions} value={interval} onChange={setInterval} tips={timeTip} />
        <span class="cp-meta muted">
          {day === "current" && interval === "current" && <span>{DAY_KIND_NAME[currentDayKind]} · {formatHour(localHour)}</span>}
          <span>{capSummary}</span>
        </span>
      </div>

      {!running && <div class="cp-planned muted">{t("crowdingPanel.plannedNote")}</div>}

      <div class="cp-scroll" ref={scrollRef}>
        <div class="cp-grid" style={gridStyle}>
          {/* Row A: Segment crowding bars */}
          {renderBarRow(dirForwardRun, !twoWay && isLoop ? t("crowdingPanel.loopDir") : `→ ${rightEndName}`, false)}
          {twoWay && renderBarRow(dirReverseRun, `← ${leftEndName}`, true)}

          {/* Row B: Track line + station dots & names */}
          <div class="cp-sticky cp-row-label top">{t("crowdingPanel.stationsRow")}</div>
          {columns.map((col, c) => (
            <>
              <div key={`st-${c}`} class="cp-st-cell">
                <div class={"cp-track-node" + (c === 0 ? " first" : "") + (c === n - 1 ? " last" : "")}>
                  <span class={"cp-dot" + (col.others.length > 0 ? " xfer" : "") + (col.loopClose ? " loop-close" : "")} />
                </div>
                <button type="button" class="cp-st-name" data-tip={col.name} onClick={col.onPick}>
                  {col.name}
                </button>
              </div>
              {c < n - 1 && (
                <div key={`tr-${c}`} class="cp-track-seg">
                  <span class="cp-track-line" />
                </div>
              )}
            </>
          ))}

          {/* Row C: Live currently waiting riders */}
          <div class="cp-sticky cp-row-label">{t("crowdingPanel.waitingRow")}</div>
          {columns.map((col, c) => {
            const wInfo = waitingByCol[c];
            const val = wInfo ? Math.round(wInfo.total) : null;
            return (
              <>
                <div key={`wt-${c}`} class={"cp-wait-cell num" + (wInfo?.left ? " bad" : val === 0 ? " muted" : "")} data-tip={waitTip(col, wInfo)}>
                  {val === null ? "—" : count(val)}
                </div>
                {c < n - 1 && <div key={`wt-gap-${c}`} class="cp-gap" />}
              </>
            );
          })}

          {/* Row D: Cross & parallel lines */}
          <div class="cp-sticky cp-row-label top">{t("crowdingPanel.linesRow")}</div>
          {columns.map((_col, c) => {
            const { all, parallelSet } = orderedLines[c];
            const shown = all.slice(0, MAX_CHIPS);
            const rest = all.slice(MAX_CHIPS);
            return (
              <>
                <div key={`ln-${c}`} class="cp-lines-cell">
                  {shown.map((o) => {
                    const isPar = parallelSet.has(o.id);
                    return (
                      <span key={o.id} class={isPar ? "cp-par-chip" : undefined}>
                        <Chip
                          line={o}
                          size="sm"
                          tip={isPar ? t("crowdingPanel.parallelLine", { name: o.name }) : undefined}
                          pick={() => (crowdingShown.value = { line: o.id, day, interval })}
                        />
                      </span>
                    );
                  })}
                  {rest.length > 0 && (
                    <span class="cp-lines-more muted" data-tip={[...new Set(rest.map((o) => o.name))].join("\n")}>
                      +{rest.length}
                    </span>
                  )}
                </div>
                {c < n - 1 && <div key={`ln-gap-${c}`} class="cp-gap" />}
              </>
            );
          })}
          {/* Row E: Per-station eligible upgrades + left-end Build all / Remove all */}
          <CrowdingUpgrades w={w} columns={columns} />
        </div>
      </div>
    </div>
  );
}

/** Modal shell for Line crowding and upgrades; auto-closes if the line is removed or broken. */
export function CrowdingPanel() {
  const s = crowdingShown.value;
  const w = world.value;
  const l = s && w ? w.save.lines.find((x) => x.id === s.line) : undefined;
  const st = l && w ? w.lineStats[l.id] : undefined;
  const valid = !!l && !!st && l.stops.length >= 2 && st.status !== "broken";

  useEffect(() => {
    if (s && w && !valid) crowdingShown.value = null;
  }, [s, w, valid]);

  if (!s || !w || !valid || !l || !st) return null;

  return <CrowdingDialog w={w} l={l} st={st} shown={s} />;
}

function CrowdingDialog({ w, l, st, shown }: { w: WorldView; l: LineInput; st: LineStats; shown: CrowdingShown }) {
  const dialog = useRef<HTMLDialogElement>(null);
  useModalDialog(dialog, true);
  const close = () => { crowdingShown.value = null; };
  const pressedOutside = useRef(false);
  const canSchedule = st.status === "running" && l.stops.length >= 2;

  return (
    <dialog
      class="saves-panel sched-panel crowd-panel"
      ref={dialog}
      aria-label={t("crowdingPanel.label", { line: l.name })}
      onCancel={(e) => { e.preventDefault(); close(); }}
      onPointerDown={(e) => { pressedOutside.current = e.target === e.currentTarget; }}
      onClick={(e) => { if (e.target === e.currentTarget && pressedOutside.current) close(); }}
      onKeyDown={(e) => { e.stopPropagation(); if (e.key === "Escape") { e.preventDefault(); close(); } else undoKeys(e); }}
    >
      <div class="saves-inner">
        <div class="saves-head sp-title">
          <h2>
            <Chip line={l} plain />
            <span class="sp-name">{l.name}</span>
            <span class="sp-word">{t("crowdingPanel.word")}</span>
          </h2>
          {canSchedule && (
            <button
              type="button"
              class="btn text mini cp-switch"
              data-tip={t("schedulePanel.open")}
              onClick={() => { crowdingShown.value = null; scheduleShown.value = { kind: "line", line: l.id }; }}
            >
              <Icon.timetable />
              {t("crowdingPanel.scheduleButton")}
            </button>
          )}
          <button
            type="button"
            class="btn icon sp-close"
            autofocus
            aria-label={t("modal.close")}
            data-tip={t("modal.closeTip")}
            onClick={close}
          >
            <Icon.cross />
          </button>
        </div>
        <CrowdingBody key={l.id} w={w} l={l} st={st} initial={shown} />
      </div>
    </dialog>
  );
}

/** Line panel icon beside ScheduleButton: opens Line crowding and upgrades. */
export function CrowdingButton({ l, st }: { l: LineInput; st: LineStats }) {
  if (l.stops.length < 2 || st.status === "broken") return null;
  const tip = t("crowdingPanel.open");
  return (
    <button
      type="button"
      class="btn icon mini sched-open"
      aria-label={tip}
      data-tip={tip}
      onClick={() => (crowdingShown.value = { line: l.id })}
    >
      <Icon.crowding />
    </button>
  );
}
