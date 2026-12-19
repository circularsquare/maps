import { batch, computed, effect, signal } from "@preact/signals";
import { t } from "../i18n";
import { live } from "../map/live";
import { STATIONS_ZOOM } from "../map/stationGeometry";
import { locatePoints } from "../ui/locate";
import { gameStamp, queryClock, SKIPPED_QUERY } from "../workers/clockClient";
import { display, lineDraft, selection, stopEditing, tool, troubleOpen } from "./ui";
import { greatCircleM } from "./frame";
import { stationsByNum, stopLabel, world } from "./world";
import type { WorldView } from "./types";

type Point = { lng: number; lat: number };
export type RouteFault = { line: number; reason: number; from: number; to: number; metres: number; ends: Point[] };
type RefusedStop = { line: number; station: number };
type Answer = { lines: Map<number, RouteFault>; refusal?: { stop: RefusedStop; fault: RouteFault } };
const empty: Answer = { lines: new Map() };
const answer = signal(empty);
export const routeFaults = computed(() => answer.value.lines);
const markedLine = signal<number | null>(null);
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
  locatePoints(f.ends, 15, STATIONS_ZOOM);
}

export const REASON = { gap: 1, oneWay: 2, noTurn: 3 } as const;

export function brokenIssueText(issue: string | undefined, tram?: boolean) {
  if (issue === "NoLapBack") return t("lineInspector.brokenNoLap");
  if (issue === "NoWayBack") return t("lineInspector.brokenNoTurn", { vehicle: tram ? "tram" : "train" });
  return t("lineInspector.brokenNoRoute");
}

export function faultText(w: WorldView, f: RouteFault) {
  const stations = stationsByNum(w);
  function distance(id: number, end: Point) {
    const stop = stations.get(id);
    return stop ? greatCircleM(stop.lng, stop.lat, end.lng, end.lat) : Infinity;
  }
  const nearest = f.from === f.to || distance(f.from, f.ends[0]) <= distance(f.to, f.ends[1]) ? f.from : f.to;
  const station = stopLabel(w, String(nearest));
  if (f.reason === REASON.oneWay) return t("routeFault.wrongWayNear", { station });
  if (f.reason === REASON.noTurn) {
    const vehicle = w.lineStats[String(f.line)]?.tram ? "tram" : "train";
    return t("routeFault.noTurnNear", { station, vehicle });
  }
  return t("routeFault.near", { station });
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

export function startRouteFaults() {
  effect(() => {
    gameStamp.value;
    batch(() => {
      markedLine.value = null;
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
  let framed: typeof refusedStop.value = null;
  effect(() => {
    const open = troubleOpen.value, refused = refusedStop.value;
    // While Issues is open the selection is already covered by the batch.
    const line = open ? refused?.line ?? null : markedLine.value;
    const w = (open || line !== null) && version.value !== undefined ? world.peek() : null;
    const lines: number[] = [];
    if (w && open) {
      for (const l of w.save.lines) if (w.lineStats[l.id]?.status === "broken") lines.push(l.num);
    }
    if (w && line !== null && (refused || w.lineStats[String(line)]?.status === "broken") && !lines.includes(line)) lines.push(line);
    if (!lines.length) {
      answer.value = empty;
      return;
    }
    const stations = lines.map(id => refused?.line === id ? refused.station : 0xffffffff);
    let current = true;
    void queryClock({ what: "routeFaults", lines, stations }, false, () => current).then(d => {
      if (!current || !d || d === SKIPPED_QUERY) return;
      const next: Answer = { lines: new Map() };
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
      answer.value = d.length ? next : empty;
      if (refused && framed !== refused) {
        framed = refused;
        const f = visibleFault.peek();
        if (f) frameRefusal(f);
      }
    });
    return () => { current = false; };
  });
}
