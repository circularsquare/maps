// T-3456: Line crowding and upgrades popup panel (notes/T-3456.md).
// Horizontally scrollable schematic showing per-direction segment crowding bars, T-2198 lost time
// behind slower trains, station names, live currently waiting riders, and cross/parallel lines for
// all modes (rail, tram, bus, BRT, ferry).

import { signal } from "@preact/signals";
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "preact/hooks";
import { accountVersion, capacity, platformRoom, platformsAt, type PlatformNow } from "../../game/boarding";
import { busPlaceOf } from "../../game/busLinks";
import { clock, lineSeconds } from "../../game/clock";
import { DAY_KIND_NAME } from "../../game/days";
import { undoKeys } from "../../game/fareUndo";
import { count, duration } from "../../game/format";
import { kindIn, lineCountry } from "../../game/holidays";
import { stationNodes } from "../../game/links";
import { lineReversed } from "../../game/northUp";
import { crowdColour } from "../../game/palette";
import { hourSpan, periodAt, PERIODS } from "../../game/periods";
import { BAR, barOffset, layoutStopS, LINE, PITCH, relatedLayout, ROUND_MAX, TALL_MAX } from "../../game/relatedLayout";
import { decodeRelated, type RelatedGroup } from "../../game/relatedLines";
import type { LineInput, LineStats, StationInput, WorldView } from "../../game/types";
import { display, selection, uiScale } from "../../game/ui";
import { sortLines } from "../../game/placeLineOrder";
import { onRails, vehicleCars, vehicleOf } from "../../game/vehicle";
import { linesByNum, namedBusStops, stationNames, stationsById, world } from "../../game/world";
import { t, tNumber } from "../../i18n";
import { tipKeys } from "../tip";
import { live } from "../../map/live";
import { locateStation } from "../locate";
import { useModalDialog, useOutsideClose } from "../Modal";
import { useClockQuery } from "../useClockQuery";
import { Chip, Icon, Segmented } from "../widgets";
import { placeLines } from "./BusConnections";
import { useEndNames } from "./BusInspector";
import { CrowdingUpgrades } from "./CrowdingUpgrades";
import { transferLines } from "./LineInspector";
import { carsText, vehiclesText } from "./schedule";
import { scheduleShown } from "./SchedulePanel";

export type DayChoice = "current" | "weekday" | "weekend";
export type SingleInterval = "current" | 0 | 1 | 2 | 3 | 4;
export type IntervalChoice = SingleInterval | "all";

interface CrowdingView {
  day: DayChoice;
  interval: IntervalChoice;
}

/** Without a day or interval, the panel shows the player's last pick (`pickedView`). */
export interface CrowdingShown extends Partial<CrowdingView> {
  line: string;
  /** Optional run-0 stretch index to scroll into view. */
  stretch?: number;
}

export const crowdingShown = signal<CrowdingShown | null>(null);

/** The view last picked with the panel's own buttons, kept until the page closes. */
let pickedView: CrowdingView = { day: "current", interval: "current" };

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

function hoursFor(interval: SingleInterval, localHour: number): number[] {
  if (interval === "current") return [localHour];
  const p = PERIODS[interval];
  const out: number[] = [];
  for (let h = p.from; h < p.to; h++) out.push(h % 24);
  return out;
}

/** Clockwise pie wedge from 12 o'clock for station bubble waiting riders (matches map dot pie). */
function piePath(cx: number, cy: number, r: number, share: number): string {
  const angle = share * 2 * Math.PI;
  const ex = cx + r * Math.sin(angle);
  const ey = cy - r * Math.cos(angle);
  const large = share > 0.5 ? 1 : 0;
  return `M${cx},${cy} L${cx},${cy - r} A${r},${r} 0 ${large} 1 ${ex.toFixed(2)},${ey.toFixed(2)} Z`;
}

const COL_W = 34;
const MIN_COL_W = 22;
const HALF_W = COL_W / 2;
const TAIL_W = 12;
const MIN_TAIL_W = 4;
const BUBBLE_R = 7;
const PIE_R = 4.5;
const PILL_PAD = 12;
const MIN_PILL_PAD = 4;
const CROWD_GRAY = "#a4a19d";
const EMPTY_GROUPS: RelatedGroup[] = [];

const evenCeil = (v: number) => Math.ceil(v / 2) * 2;

/** Shrink station columns and trailing margin uniformly toward their readable minimums so all stations fit when they can. */
function fitColumnWidths(
  barCounts: number[],
  avail: number | null,
): { widths: number[]; tailW: number } {
  const pref = barCounts.map((nb) => Math.max(COL_W, evenCeil(pillWidth(nb) + PILL_PAD)));
  const min = barCounts.map((nb) => Math.max(MIN_COL_W, evenCeil(pillWidth(nb) + MIN_PILL_PAD)));
  const prefTotal = pref.reduce((a, b) => a + b, 0) + TAIL_W;
  if (avail === null || avail >= prefTotal) return { widths: pref, tailW: TAIL_W };
  const minTotal = min.reduce((a, b) => a + b, 0) + MIN_TAIL_W;
  if (avail <= minTotal || prefTotal <= minTotal) return { widths: min, tailW: MIN_TAIL_W };
  const frac = (avail - minTotal) / (prefTotal - minTotal);
  const widths = pref.map((pw, c) => Math.floor((min[c] + (pw - min[c]) * frac) / 2) * 2);
  const tailW = Math.floor(MIN_TAIL_W + (TAIL_W - MIN_TAIL_W) * frac);
  return { widths, tailW };
}

const pillWidth = (nBars: number) =>
  nBars > ROUND_MAX ? Math.max(BUBBLE_R * 2, (nBars - 1) * PITCH + LINE + 2 * BUBBLE_R) : BUBBLE_R * 2;

const PERIOD_ICONS = [
  Icon.periodMorning,
  Icon.periodMidday,
  Icon.periodEveningPeak,
  Icon.periodEvening,
  Icon.periodNight,
] as const;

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
  interval: SingleInterval,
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
  const { day, interval } = { ...pickedView, ...initial };
  const pickView = (v: Partial<CrowdingView>) => {
    pickedView = { day, interval, ...v };
    crowdingShown.value = { ...initial, ...pickedView };
  };

  const scrollRef = useRef<HTMLDivElement>(null);
  const [availColW, setAvailColW] = useState<number | null>(null);
  const scale = uiScale.value;
  const waitTick = useWaitingTicker();

  // Measure the modal's max available width for station columns from dialog max-width (not fit-content width, avoiding feedback loops).
  useLayoutEffect(() => {
    const scrollEl = scrollRef.current;
    const dialog = scrollEl?.closest("dialog");
    const inner = scrollEl?.closest(".saves-inner") as HTMLElement | null;
    if (!scrollEl || !dialog || !inner) return;
    const measure = () => {
      const maxDialogW = parseFloat(getComputedStyle(dialog).maxWidth);
      if (!Number.isFinite(maxDialogW)) return;
      const dialogBorder = dialog.offsetWidth - dialog.clientWidth;
      const innerCs = getComputedStyle(inner);
      const innerPad = (parseFloat(innerCs.paddingLeft) || 0) + (parseFloat(innerCs.paddingRight) || 0);
      const innerScrollbar = Math.max(0, inner.offsetWidth - inner.clientWidth);
      const stickyEl = scrollEl.querySelector<HTMLElement>(".cp-sticky");
      const stickyW = stickyEl?.offsetWidth ?? 148;
      const next = Math.max(0, Math.floor(maxDialogW - dialogBorder - innerPad - innerScrollbar - stickyW));
      setAvailColW((prev) => (prev === next ? prev : next));
    };
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(inner);
    const stickyEl = scrollEl.querySelector<HTMLElement>(".cp-sticky");
    if (stickyEl) ro.observe(stickyEl);
    addEventListener("resize", measure);
    return () => {
      ro.disconnect();
      removeEventListener("resize", measure);
    };
  }, [scale]);

  const localSec = lineSeconds(st);
  const localDay = Math.floor(localSec / 86400);
  const localHour = Math.floor((((localSec % 86400) + 86400) % 86400) / 3600);
  const currentDayKind = kindIn(lineCountry(l.stops), localDay);
  const currentPeriod = periodAt(localSec);
  const acct = accountVersion.value;
  const running = st.status === "running";

  // Query only the day kinds needed for the current selection.
  const q0Day = day === "current" ? currentDayKind : day === "weekday" ? 0 : -1;
  const d0 = useClockQuery(running && q0Day >= 0 ? { what: "lineCrowdingDetail", line: l.num, day: q0Day } : null, [l.num, w.version, acct, q0Day, running], parseDetail);
  const d1 = useClockQuery(running && day === "weekend" ? { what: "lineCrowdingDetail", line: l.num, day: 1 } : null, [l.num, w.version, acct, day, running], parseDetail);
  const d2 = useClockQuery(running && day === "weekend" ? { what: "lineCrowdingDetail", line: l.num, day: 2 } : null, [l.num, w.version, acct, day, running], parseDetail);

  const sources = useMemo(() => {
    const out: { dayKind: number; detail: CrowdingDetail }[] = [];
    if (d0 && q0Day >= 0) out.push({ dayKind: q0Day, detail: d0 });
    if (d1 && day === "weekend") out.push({ dayKind: 1, detail: d1 });
    if (d2 && day === "weekend") out.push({ dayKind: 2, detail: d2 });
    return out;
  }, [d0, d1, d2, q0Day, day]);

  // T-2198 following loss segments (rail/tram only). In All view, query all five periods; otherwise only the shown period.
  const followPeriod = typeof interval === "number" ? interval : currentPeriod;
  const followWeekend = day === "weekend" || (day === "current" && currentDayKind >= 1);
  const needFollow = (p: number) => running && !st.bus && (interval === "all" || followPeriod === p);
  const f0 = useClockQuery(needFollow(0) ? { what: "lineFollowSegments", line: l.num, period: 0, weekend: followWeekend } : null, [l.num, w.version, followWeekend, needFollow(0)], parseFollow);
  const f1 = useClockQuery(needFollow(1) ? { what: "lineFollowSegments", line: l.num, period: 1, weekend: followWeekend } : null, [l.num, w.version, followWeekend, needFollow(1)], parseFollow);
  const f2 = useClockQuery(needFollow(2) ? { what: "lineFollowSegments", line: l.num, period: 2, weekend: followWeekend } : null, [l.num, w.version, followWeekend, needFollow(2)], parseFollow);
  const f3 = useClockQuery(needFollow(3) ? { what: "lineFollowSegments", line: l.num, period: 3, weekend: followWeekend } : null, [l.num, w.version, followWeekend, needFollow(3)], parseFollow);
  const f4 = useClockQuery(needFollow(4) ? { what: "lineFollowSegments", line: l.num, period: 4, weekend: followWeekend } : null, [l.num, w.version, followWeekend, needFollow(4)], parseFollow);
  const followMaps = [f0, f1, f2, f3, f4];

  // T-5144: related lines (parallel + crossing) matching main stops view with "show other lines" on.
  const relAnswer = useClockQuery(
    !st.bus ? { what: "lineRelated", line: l.num } : null,
    [l.num, w.version, !!st.bus],
    (d) => ({ line: l.num, groups: decodeRelated(d) }),
  );
  const relGroups: RelatedGroup[] = relAnswer?.line === l.num ? relAnswer.groups : EMPTY_GROUPS;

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
            others: sortLines(others),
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
  }, [stopOrder, w, l, bus, ferry, isLoop, n, endName, display.value.placeLineOrder]);

  // Horizontal related-lines layout (same algorithm as RelatedStops, transposed to horizontal).
  // Station columns shrink toward their readable minimum to fit the modal before scrolling, and expand for wide multi-line pills.
  const { lay, crossBars, colWidths, colCx, totalColW, tailW } = useMemo(() => {
    const stopS = layoutStopS(st.stopS?.[0], n);
    const makeLayout = (rowY: (i: number) => number) =>
      relatedLayout(relGroups, {
        line: l.num,
        stopS,
        width: 340,
        loop: false,
        flip,
        sideStop: () => false,
        rowY,
        lineName: (num) => byLineNum.get(num)?.name ?? "",
        stopName: (_ln, idx) => columns[flip ? n - 1 - idx : idx]?.name ?? "",
      });
    const baseLay = makeLayout((i) => HALF_W + i * COL_W);
    const bars = baseLay.rows.map((r, c) => {
      const drawn = new Set(r.drawn);
      const col = columns[c];
      const lines = col
        ? col.others.filter((o) => !drawn.has(o.num)).map((o) => o.num)
        : r.cross.slice(0, ROUND_MAX);
      return lines.slice(0, lines.length > ROUND_MAX ? TALL_MAX : ROUND_MAX);
    });
    const { widths, tailW: fittedTail } = fitColumnWidths(columns.map((_, c) => bars[c]?.length ?? 0), availColW);
    const cx: number[] = [];
    let x = 0;
    for (const cw of widths) {
      cx.push(x + cw / 2);
      x += cw;
    }
    const finalLay = widths.some((cw) => cw !== COL_W) ? makeLayout((i) => cx[i] ?? HALF_W + i * COL_W) : baseLay;
    return { lay: finalLay, crossBars: bars, colWidths: widths, colCx: cx, totalColW: x, tailW: fittedTail };
  }, [relGroups, l.num, st.stopS, n, flip, byLineNum, columns, availColW]);

  // Live waiting riders per column (includes quad shares of `l`).
  const waitingByCol = useMemo(() => {
    void waitTick;
    const r = live.overlay?.renderer;
    const board = r?.board;
    if (!board || !r) return columns.map(() => null as { total: number; left: boolean; rows: PlatformNow[] } | null);
    const lineIds = new Set<string>([l.id]);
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
  }, [columns, l.id, l.num, waitTick]);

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

  const leftEndName = columns[0]?.name ?? "";
  const rightEndName = columns[columns.length - 1]?.name ?? "";

  const dirForwardRun = flip ? 1 : 0;
  const dirReverseRun = flip ? 0 : 1;

  const dayOptions: [DayChoice, string][] = [
    ["current", t("crowdingPanel.dayCurrent")],
    ["weekday", t("crowdingPanel.dayWeekday")],
    ["weekend", t("crowdingPanel.dayWeekend")],
  ];
  const dayHint = (v: DayChoice) => day === "current" && v === (currentDayKind === 0 ? "weekday" : "weekend");

  const timeOptions: [IntervalChoice, preact.ComponentChildren][] = [
    ["current", t("crowdingPanel.timeCurrent")],
    ["all", t("crowdingPanel.timeAll")],
    ...PERIODS.map((_, i) => {
      const Ic = PERIOD_ICONS[i];
      return [i as IntervalChoice, <Ic />] as [IntervalChoice, preact.ComponentChildren];
    }),
  ];
  const timeTip = (v: IntervalChoice): string | undefined =>
    typeof v === "number" ? `${PERIODS[v].name}\n${hourSpan(PERIODS[v].from, PERIODS[v].to)}` : undefined;
  const timeLabel = (v: IntervalChoice): string | undefined =>
    typeof v === "number" ? PERIODS[v].name : undefined;
  const timeHint = (v: IntervalChoice) => interval === "current" && v === currentPeriod;

  // Segment hover builder.
  const segTip = (
    segIdx: number,
    run: number,
    fromName: string,
    toName: string,
    cell: SegCell,
    barInterval: SingleInterval,
    fMap: Map<string, FollowSeg> | null | undefined,
  ): string => {
    const lines: string[] = [`${fromName} → ${toName}`];
    if (!cell.hasData || cell.riders < 0.5) {
      lines.push(t("crowdingPanel.noService", { vehicle }));
    } else {
      const pct = cell.rated > 0 ? Math.round((cell.riders / cell.rated) * 100) : 0;
      const riders = tNumber(Math.round(cell.riders));
      const rated = tNumber(Math.round(cell.rated));
      const pctStr = tNumber(pct);
      if (day === "weekend") {
        lines.push(t("crowdingPanel.segLoadDayAt", { riders, rated, pct: pctStr, day: DAY_KIND_NAME[cell.peakDay], time: formatHour(cell.peakHour) }));
      } else if (barInterval === "current") {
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
    const follow = fMap?.get(`${run}:${segIdx}`);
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

  // Station bubble hover builder: station name + waiting count(s).
  const bubbleTip = (col: StopColumn, wInfo: { total: number; left: boolean; rows: PlatformNow[] } | null): string => {
    const lines: string[] = [col.name];
    if (!wInfo || !wInfo.rows.length) {
      lines.push(t("stationInspector.nobody"));
      return lines.join("\n");
    }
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

  const pickOtherLine = (lineNum: number) => {
    const o = byLineNum.get(lineNum);
    if (o) crowdingShown.value = { line: o.id, day, interval };
  };

  const fwdFull = !twoWay && isLoop ? t("crowdingPanel.loopDir") : `→ ${rightEndName}`;
  const revFull = `← ${leftEndName}`;
  const fwdShort = !twoWay && isLoop ? "↻" : "→";
  const revShort = "←";

  const renderSegBar = (
    c: number,
    run: number,
    reverse: boolean,
    barHours: number[],
    barInterval: SingleInterval,
    fMap: Map<string, FollowSeg> | null | undefined,
    rowKey: string,
  ) => {
    const segIdx = flip ? n - 2 - c : c;
    const fromName = reverse ? columns[c + 1].name : columns[c].name;
    const toName = reverse ? columns[c].name : columns[c + 1].name;
    const cell = aggregateSeg(sources, run, segIdx, barHours, barInterval, cap);
    const ratio = cell.rated > 0 ? cell.riders / cell.rated : 0;
    const active = cell.hasData && cell.riders >= 0.5;
    const bg = active ? crowdColour(ratio) : undefined;
    const follow = fMap?.get(`${run}:${segIdx}`);
    const hasLoss = !!follow && follow.delayS >= 0.5;
    return (
      <div
        key={`bar-${rowKey}-${run}-${c}`}
        class={"cp-seg-bar" + (active ? " active" : "") + (hasLoss ? " loss" : "")}
        data-seg={segIdx}
        style={bg ? { background: bg } : undefined}
        data-tip={segTip(segIdx, run, fromName, toName, cell, barInterval, fMap)}
      >
        {hasLoss && <span class="cp-loss-pip" aria-hidden="true" />}
      </div>
    );
  };

  const renderBarPair = (barInterval: SingleInterval, periodIdx?: number) => {
    const barHours = hoursFor(barInterval, localHour);
    const fMap = followMaps[typeof barInterval === "number" ? barInterval : currentPeriod];
    const rowKey = periodIdx !== undefined ? `p${periodIdx}` : "s";
    const shortDirs = periodIdx !== undefined && periodIdx > 0;
    const Ic = periodIdx !== undefined ? PERIOD_ICONS[periodIdx] : null;
    const isNow = periodIdx !== undefined && periodIdx === currentPeriod;
    const periodTip = periodIdx !== undefined ? `${PERIODS[periodIdx].name}\n${hourSpan(PERIODS[periodIdx].from, PERIODS[periodIdx].to)}` : undefined;
    return (
      <>
        <div class={"cp-sticky cp-row-label cp-dir-pair" + (periodIdx !== undefined ? " cp-all-row" : "")}>
          {Ic && (
            <span
              class={"cp-period-badge" + (isNow ? " now" : "")}
              data-tip={periodTip}
              aria-label={PERIODS[periodIdx!].name}
            >
              <Ic />
            </span>
          )}
          <span class="cp-dir-stack">
            <span class="cp-dir-text" data-tip={fwdFull}>{shortDirs ? fwdShort : fwdFull}</span>
            {twoWay && <span class="cp-dir-text" data-tip={revFull}>{shortDirs ? revShort : revFull}</span>}
          </span>
        </div>
        <div class="cp-bar-pad" />
        {Array.from({ length: sCount }, (_, c) => (
          <div key={`pair-${rowKey}-${c}`} class="cp-seg-pair">
            {renderSegBar(c, dirForwardRun, false, barHours, barInterval, fMap, rowKey)}
            {twoWay && renderSegBar(c, dirReverseRun, true, barHours, barInterval, fMap, rowKey)}
          </div>
        ))}
        <div class="cp-bar-pad" />
        <div class="cp-gap" />
      </>
    );
  };

  const svgW = totalColW + tailW;
  const minSvgH = 32;
  const padY = Math.max(4, Math.ceil((minSvgH - lay.width) / 2));
  const svgH = Math.max(minSvgH, Math.ceil(lay.width) + padY * 2);
  const spineY = lay.spineX + padY;

  const spinePillByRow = new Map<number, (typeof lay.pills)[number]>();
  for (const p of lay.pills) {
    if (!p.passed) spinePillByRow.set(p.row, p);
  }

  const narrowest = colWidths.length ? Math.min(...colWidths) : COL_W;
  const upgBtn = narrowest >= 30 ? 28 : Math.max(20, narrowest - 2);
  const upgSvg = upgBtn <= 22 ? 14 : 16;
  const colTracks = colWidths.map((cw) => `${cw / 2}px ${cw / 2}px`).join(" ");
  const gridStyle = {
    "--cols": `minmax(148px, max-content) ${colTracks} minmax(${tailW}px, 1fr)`,
    "--cp-upg": `${upgBtn}px`,
    "--cp-upg-svg": `${upgSvg}px`,
    "--c": l.colour,
  };

  const capSummary = (!st.bus && st.cars ? `${onRails(vehicle) ? carsText(st.cars) : vehiclesText(vehicle, st.cars)} · ` : "") + t("crowdingPanel.capSummary", { rated: tNumber(Math.round(cap.rated)), crush: tNumber(Math.round(cap.crush)) });

  return (
    <div class="cp-body">
      <div class="cp-controls">
        <Segmented<DayChoice> options={dayOptions} value={day} onChange={(d) => pickView({ day: d })} hint={dayHint} />
        <span class="cp-time-group">
          <Segmented<IntervalChoice> options={timeOptions} value={interval} onChange={(i) => pickView({ interval: i })} tips={timeTip} labels={timeLabel} hint={timeHint} />
        </span>
        <span class="cp-meta muted">
          {day === "current" && interval === "current" && <span>{DAY_KIND_NAME[currentDayKind]} · {formatHour(localHour)}</span>}
          <span>{capSummary}</span>
        </span>
      </div>

      {!running && <div class="cp-planned muted">{t("crowdingPanel.plannedNote")}</div>}

      <div class="cp-scroll" ref={scrollRef}>
        <div class="cp-grid" style={gridStyle}>
          {/* Row A: Segment crowding bars */}
          {interval === "all"
            ? PERIODS.map((_, p) => renderBarPair(p as SingleInterval, p))
            : renderBarPair(interval)}

          {/* Row B: Continuous track line + cross & parallel lines + station bubbles with waiting pie chart */}
          <div class="cp-sticky cp-row-label"><span class="cp-dir-text">{t("crowdingPanel.stationsRow")}</span></div>
          <div class="cp-diagram-cell" style={{ gridColumn: "2 / -1" }}>
            <svg class="cp-diagram-svg" width={svgW} height={svgH}>
              {/* Crossing lines (vertical bars): 9px outer halo behind exact-lane 5px hit + visible stroke */}
              {lay.rows.map((r, c) =>
                crossBars[c].map((lineNum, k) => {
                  const o = byLineNum.get(lineNum);
                  const x = r.y + barOffset(k, crossBars[c].length);
                  return (
                    <line
                      key={`crh-${c}-${lineNum}`}
                      class="cp-cross-line"
                      x1={x}
                      x2={x}
                      y1={2}
                      y2={svgH - 2}
                      stroke="transparent"
                      stroke-width={9}
                      pointer-events="stroke"
                      data-tip={o?.name}
                      onClick={() => pickOtherLine(lineNum)}
                    />
                  );
                }),
              )}
              {lay.rows.map((r, c) =>
                crossBars[c].map((lineNum, k) => {
                  const o = byLineNum.get(lineNum);
                  const x = r.y + barOffset(k, crossBars[c].length);
                  return (
                    <g key={`cr-${c}-${lineNum}`} class="cp-cross-line" data-tip={o?.name} onClick={() => pickOtherLine(lineNum)}>
                      <line x1={x} x2={x} y1={2} y2={svgH - 2} stroke="transparent" stroke-width={PITCH} pointer-events="stroke" />
                      <line x1={x} x2={x} y1={2} y2={svgH - 2} stroke={o?.colour} stroke-width={LINE} pointer-events="none" />
                    </g>
                  );
                }),
              )}

              {/* Parallel lines (transposed from RelatedStops vertical layout) */}
              <g transform={`translate(0 ${padY}) matrix(0 1 1 0 0 0)`}>
                {lay.columns.map((col, idx) => {
                  const o = byLineNum.get(col.line);
                  return (
                    <g key={`parh-${col.line}-${idx}`} class="cp-par-line" data-tip={o?.name} onClick={() => pickOtherLine(col.line)}>
                      {[col.d, ...col.ends.map((e) => e.d)].map((d, j) => (
                        <path key={`hit-${j}`} d={d} fill="none" stroke="transparent" stroke-width={9} pointer-events="stroke" />
                      ))}
                    </g>
                  );
                })}
                {lay.columns.map((col, idx) => {
                  const o = byLineNum.get(col.line);
                  const stroke = o?.colour;
                  return (
                    <g key={`par-${col.line}-${idx}`} class="cp-par-line" data-tip={o?.name} onClick={() => pickOtherLine(col.line)}>
                      {[col.d, ...col.ends.map((e) => e.d)].map((d, j) => (
                        <path key={`cas-${j}`} d={d} fill="none" stroke="var(--bg)" stroke-width={LINE + 3} pointer-events="none" />
                      ))}
                      {[col.d, ...col.ends.map((e) => e.d)].map((d, j) => (
                        <path key={`lane-${j}`} d={d} fill="none" stroke="transparent" stroke-width={PITCH} pointer-events="stroke" />
                      ))}
                      <path d={col.d} fill="none" stroke={stroke} stroke-width={LINE} pointer-events="none" />
                      {col.ends.map((e, j) => (
                        <path key={`end-${j}`} d={e.d} fill="none" stroke={stroke} stroke-width={LINE} pointer-events="none" />
                      ))}
                    </g>
                  );
                })}
              </g>

              {/* Main continuous line spine (no gaps between stations) */}
              {n >= 2 && (
                <line
                  x1={colCx[0]}
                  x2={colCx[n - 1]}
                  y1={spineY}
                  y2={spineY}
                  stroke={l.colour}
                  stroke-width={BAR}
                />
              )}

              {/* Station bubbles / shared pills + waiting gray pie chart */}
              {columns.map((col, c) => {
                const cx = colCx[c];
                const sp = spinePillByRow.get(c);
                const nBars = crossBars[c]?.length ?? 0;
                const pillW = pillWidth(nBars);
                const y0 = (sp ? sp.x0 : lay.spineX) + padY;
                const y1 = (sp ? sp.x1 : lay.spineX) + padY;
                const pillH = y1 - y0 + BUBBLE_R * 2;
                const wInfo = waitingByCol[c];
                const maxWait = wInfo && wInfo.rows.length ? Math.max(...wInfo.rows.map((p) => p.waiting)) : 0;
                const room = col.station ? platformRoom(col.station.length) : Math.max(40, cap.rated);
                const rawShare = room > 0 ? maxWait / room : 0;
                const share = wInfo && wInfo.total >= 1 ? Math.max(0.08, Math.min(1, rawShare)) : 0;
                const pieFill = wInfo?.left || rawShare >= 1 ? "var(--bad)" : CROWD_GRAY;
                return (
                  <g
                    key={`bub-${c}`}
                    class="cp-station-hit"
                    data-tip={bubbleTip(col, wInfo)}
                    onClick={col.onPick}
                  >
                    <rect
                      class={"cp-pill" + (col.loopClose ? " loop-close" : "")}
                      x={cx - pillW / 2}
                      y={y0 - BUBBLE_R}
                      width={pillW}
                      height={pillH}
                      rx={BUBBLE_R}
                    />
                    {share >= 0.999 ? (
                      <circle cx={cx} cy={spineY} r={PIE_R} fill={pieFill} pointer-events="none" />
                    ) : share > 0 ? (
                      <path d={piePath(cx, spineY, PIE_R, share)} fill={pieFill} pointer-events="none" />
                    ) : null}
                  </g>
                );
              })}
            </svg>
          </div>

          {/* Row C: Vertical station names */}
          <div class="cp-sticky cp-row-label" />
          {columns.map((col, c) => (
            <div key={`stn-${c}`} class="cp-st-name-cell">
              <button type="button" class="cp-st-name" data-tip={col.name} onClick={col.onPick}>
                {col.name}
              </button>
            </div>
          ))}
          <div class="cp-gap" />

          {/* Row D: Per-station eligible upgrades + left-end Build all / Remove all */}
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
  const outsideClose = useOutsideClose(close);
  const canSchedule = st.status === "running" && l.stops.length >= 2;

  return (
    <dialog
      class="saves-panel sched-panel crowd-panel"
      ref={dialog}
      aria-label={t("crowdingPanel.label", { line: l.name })}
      onCancel={(e) => { e.preventDefault(); close(); }}
      {...outsideClose}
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
              class="btn icon cp-switch"
              aria-label={t("schedulePanel.open")}
              data-tip={t("schedulePanel.open")}
              onClick={() => { crowdingShown.value = null; scheduleShown.value = { kind: "line", line: l.id }; }}
            >
              <Icon.timetable />
            </button>
          )}
          <button
            type="button"
            class="btn icon sp-close"
            autofocus
            aria-label={t("modal.close")}
            data-tip={tipKeys(t("modal.closeTip"))}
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
