import { batch, computed, effect, signal } from "@preact/signals";
import { t } from "../i18n";
import { live } from "../map/live";
import { STATIONS_ZOOM } from "../map/stationGeometry";
import { locatePoints } from "../ui/locate";
import { gameStamp, queryClock, SKIPPED_QUERY } from "../workers/clockClient";
import { decodeDetours, type Detour } from "../workers/infoRows";
import { display, lineDraft, selection, stopEditing, tool, troubleOpen } from "./ui";
import { greatCircleM } from "./frame";
import { shortDistance } from "./format";
import { stationsByNum, stopLabel, world } from "./world";
import { vehicleOf, type Vehicle } from "./vehicle";
import type { LineStats, WorldView } from "./types";

type Point = { lng: number; lat: number };
export type RouteFault = { line: number; reason: number; from: number; to: number; metres: number; ends: Point[] };
type RefusedStop = { line: number; station: number };
type Answer = { lines: Map<number, RouteFault | null>; refusal?: { stop: RefusedStop; fault: RouteFault } };
const empty: Answer = { lines: new Map() };
const answer = signal(empty);
export const routeFaults = computed(() => answer.value.lines);
const markedLine = signal<number | null>(null);
export const lineDetours = signal<{ line: number; rows: Detour[] } | null>(null);
export const visibleDetours = computed(() => {
  const d = lineDetours.value;
  return d && markedLine.value === d.line && display.value.flatMarks && d.rows.length ? d : null;
});
const refusedStop = signal<RefusedStop | null>(null);
const dismissed = signal(new Set<string>());

// The same break can stop several lines, in either direction.
const key = (f: RouteFault) => f.ends.map(p => p.lng.toFixed(6) + "," + p.lat.toFixed(6)).sort().join("/");
export const visibleFault = computed(() => {
  const line = markedLine.value;
  if (line === null || !display.value.flatMarks) return null;
  const { lines, refusal } = answer.value;
  const f = refusal && refusal.stop === refusedStop.value && refusal.stop.line === line ? refusal.fault : lines.get(line);
  return f && !dismissed.value.has(key(f)) ? f : null;
});

export function dismissFault(f: RouteFault) {
  dismissed.value = new Set(dismissed.peek()).add(key(f));
}

export function showFault(f: RouteFault) {
  const next = new Set(dismissed.peek());
  if (next.delete(key(f))) dismissed.value = next;
  locatePoints(f.ends, 15, f.reason === REASON.noRoute || f.reason === REASON.tooLong ? undefined : STATIONS_ZOOM);
}

export const REASON = { gap: 1, oneWay: 2, noTurn: 3, byCrossover: 4, byReversal: 5, noRoute: 6, tooLong: 7 } as const;

export function missingTrack(f: Pick<RouteFault, "reason" | "metres">) {
  return (f.reason === REASON.gap || f.reason === REASON.byCrossover || f.reason === REASON.byReversal) && f.metres > 50;
}

export function faultText(f: Pick<RouteFault, "reason" | "metres"> | undefined, vehicle: Vehicle, place?: string | { from: string; to: string }, issue?: string): [string] | [string, string] {
  if (f?.reason === REASON.tooLong) {
    return [typeof place === "object" ? t("routeFault.tooLongBetween", { vehicle, ...place }) : t("routeFault.tooLong", { vehicle })];
  }
  const station = typeof place === "string" ? place : undefined;
  if (!f && issue === "NoLapBack") return [t("lineInspector.brokenNoLap")];
  if (f?.reason === REASON.oneWay) {
    return [station === undefined ? t("stopMarkers.wrongWay") : t("routeFault.wrongWayNear", { station }), t("routeFault.tryDirection")];
  }
  if (f ? f.reason === REASON.noTurn : issue === "NoWayBack") {
    const text = !f ? t("lineInspector.brokenNoTurn", { vehicle })
      : station === undefined ? t("routeFault.noTurn", { vehicle }) : t("routeFault.noTurnNear", { station, vehicle });
    return [text, t("routeFault.tryCrossover")];
  }
  if (!f || f.reason === REASON.noRoute) {
    return [station === undefined ? t("lineInspector.brokenNoRoute") : t("routeFault.near", { station }), t("troubleList.fixBroken")];
  }
  const text = missingTrack(f)
    ? t(station === undefined ? "routeFault.missing" : "routeFault.missingNear", { distance: shortDistance(f.metres), station })
    : station === undefined ? t("routeFault.disconnected") : t("routeFault.disconnectedNear", { station });
  if (f.reason === REASON.byCrossover) return [text, t("routeFault.byCrossover", { vehicle })];
  if (f.reason === REASON.byReversal) return [text, t("routeFault.byReversal", { vehicle })];
  return [text];
}

function nearestStop(w: WorldView, from: number, to: number, a: Point, b: Point) {
  const stations = stationsByNum(w);
  function distance(id: number, end: Point) {
    const stop = stations.get(id);
    return stop ? greatCircleM(stop.lng, stop.lat, end.lng, end.lat) : Infinity;
  }
  return stopLabel(w, String(from === to || distance(from, a) <= distance(to, b) ? from : to));
}

export function detourText(w: WorldView, d: Detour, vehicle: Vehicle) {
  const args = {
    vehicle, real: shortDistance(d.real), short: shortDistance(d.short),
    from: stopLabel(w, String(d.from)), to: stopLabel(w, String(d.to)),
  };
  return d.place
    ? t("routeFault.detourSwitch", { ...args, station: nearestStop(w, d.from, d.to, d.place, d.place) })
    : t("routeFault.detour", args);
}

export function brokenLineText(w: WorldView, st: Partial<Pick<LineStats, "bus" | "tram" | "type" | "issue">>, f: RouteFault | null | undefined) {
  if (f === undefined) return;
  if (f?.reason === REASON.tooLong) {
    return faultText(f, vehicleOf(st), { from: stopLabel(w, String(f.from)), to: stopLabel(w, String(f.to)) });
  }
  return faultText(f ?? undefined, vehicleOf(st), f ? nearestStop(w, f.from, f.to, f.ends[0], f.ends[1]) : undefined, st.issue);
}

// A later stop click can arrive before the worker refuses the first.
let click = 0;
export function stopClick() {
  refusedStop.value = null;
  const stamp = ++click;
  return (line: number, station: number) => {
    if (stamp === click && markedLine.peek() === line) refusedStop.value = { line, station };
  };
}

function frameRefusal(f: RouteFault) {
  const map = live.map;
  if (!map) return;
  const c = map.getCanvas();
  if (f.ends.some(p => {
    const { x, y } = map.project(p);
    return x < 45 || y < 45 || x > c.clientWidth - 45 || y > c.clientHeight - 45;
  })) locatePoints(f.ends, map.getZoom(), STATIONS_ZOOM);
}

export function readFaults(d: Float64Array, lines: number[], stats: Record<string, Pick<LineStats, "status">>, refused: RefusedStop | null): Answer {
  const next: Answer = { lines: new Map() };
  // Only a line already broken when asked can use its issue if no location comes back.
  for (const id of lines) if (stats[id]?.status === "broken") next.lines.set(id, null);
  for (let i = 0; i < d.length; i += 9) {
    const line = d[i];
    const fault: RouteFault = {
      line, reason: d[i + 1], from: d[i + 2], to: d[i + 3], metres: d[i + 4],
      ends: [{ lng: d[i + 5], lat: d[i + 6] }, { lng: d[i + 7], lat: d[i + 8] }],
    };
    // A trial can find an existing fault first. Only a fault on the refused stop is map-only.
    if (refused?.line === line && (fault.from === refused.station || fault.to === refused.station)) {
      next.refusal = { stop: refused, fault };
    } else next.lines.set(line, fault);
  }
  return next.lines.size || next.refusal ? next : empty;
}

export function startRouteFaults() {
  effect(() => {
    gameStamp.value;
    batch(() => {
      markedLine.value = null;
      lineDetours.value = null;
      stopClick();
      dismissed.value = new Set();
      answer.value = empty;
    });
  });
  effect(() => {
    const s = selection.value;
    const line = stopEditing.value ? lineDraft.value.line : s?.kind === "line" ? Number(s.line) : tool.value === "select" ? null : undefined;
    // Switching build tools passes through Select before the next tool takes over.
    let current = true;
    queueMicrotask(() => {
      if (!current || line === undefined || line === markedLine.peek()) return;
      batch(() => {
        stopClick();
        markedLine.value = line;
      });
    });
    return () => { current = false; };
  });

  const version = computed(() => world.value?.version);
  effect(() => {
    const line = markedLine.value;
    if (line === null || version.value === undefined) {
      lineDetours.value = null;
      return;
    }
    let current = true;
    void queryClock({ what: "lineDetours", line }, false, () => current).then(d => {
      if (!current || !d || d === SKIPPED_QUERY) return;
      lineDetours.value = { line, rows: decodeDetours(d) };
    });
    return () => { current = false; };
  });
  let framed: typeof refusedStop.value = null;
  effect(() => {
    const open = troubleOpen.value, refused = refusedStop.value;
    const line = refused?.line ?? markedLine.value;
    const w = (open || line !== null) && version.value !== undefined ? world.peek() : null;
    // Give the selected line first use of the shared search budget.
    const lines: number[] = w && line !== null ? [line] : [];
    if (w && open) {
      for (const l of w.save.lines) if (l.num !== line && w.lineStats[l.id]?.status === "broken") lines.push(l.num);
    }
    if (!w || !lines.length) {
      answer.value = empty;
      return;
    }
    const stations = lines.map(id => refused?.line === id ? refused.station : 0xffffffff);
    let current = true;
    void queryClock({ what: "routeFaults", lines, stations }, false, () => current).then(d => {
      if (!current || !d || d === SKIPPED_QUERY) return;
      answer.value = readFaults(d, lines, w.lineStats, refused);
      if (refused && framed !== refused) {
        framed = refused;
        const f = visibleFault.peek();
        if (f) frameRefusal(f);
      }
    });
    return () => { current = false; };
  });
}
