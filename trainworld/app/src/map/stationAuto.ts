// T-4105: the station tool's Auto choice: the kind of station the pointer is over, found before the click so the ghost and
// tag show it. Rule, first match wins: track under the pointer (train, or tram only where no train track is within
// OVERLAP_PX of the nearest), a road a bus may use or a bus route, a ferry route, water or a shore a port could take;
// open ground is a train station.

import { modeShown } from "../game/modes";
import { autoKind, DRAW_PLATFORM_ENABLED, stationChoice, stationOnTram, stationTemplate, tool, type StationKind } from "../game/ui";
import { world } from "../game/world";
import { freeStarted } from "./stationFree";
import { OVERLAP_PX, type Snap } from "./toolParts";
import { roadUnder } from "./stationTool";
import type { Tools } from "./tools";

type At = { px: number; py: number; lng: number; lat: number };

/** the last answer to whether the pointer is on water or a shore a port could take, and whether one is being asked */
let wet: { lng: number; lat: number; on: boolean } | null = null;
let asking = false;

function wetAt(tk: Tools, p: At): boolean | undefined {
  if (wet && wet.lng === p.lng && wet.lat === p.lat) return wet.on;
  if (!asking) {
    asking = true;
    void tk.ferry.water.probe([p.lng, p.lat]).then((r) => {
      asking = false;
      if (r) wet = { lng: p.lng, lat: p.lat, on: r.water || r.shore };
      if (tool.peek() !== "station") return;
      tk.autoPick();
      tk.place();
    });
  }
  return undefined;
}

function kindAt(tk: Tools, p: At): { kind: StationKind | undefined; snap: Snap | null } {
  const w = world.peek();
  const hasTram = modeShown("tram", w), hasBus = modeShown("bus", w), hasFerry = modeShown("ferry", w);
  if (!hasTram && !hasBus && !hasFerry) return { kind: "rail", snap: null };
  tk.autoProbe = true;
  let s: Snap;
  try {
    s = tk.snap(p.px, p.py, { lng: p.lng, lat: p.lat });
  } finally {
    tk.autoProbe = false;
  }
  if (s.kind !== "free") {
    if (!hasTram) return { kind: "rail", snap: s };
    const spots = tk.alts.length ? tk.alts : [s];
    const d = spots.map((a) => { const [x, y] = tk.screen(a.lx, a.ly); return Math.hypot(x - p.px, y - p.py); });
    const near = Math.min(...d);
    const kind: StationKind = spots.some((a, i) => d[i] <= near + OVERLAP_PX && !tk.tramSpot(a)) ? "rail" : "tram";
    const wantTram = kind === "tram";
    const clean = spots.every((a) => tk.tramSpot(a) === wantTram);
    return { kind, snap: clean ? s : null };
  }
  if (hasBus && roadUnder(tk, p.lng, p.lat)) return { kind: "bus", snap: s };
  if (hasFerry) {
    if (roadUnder(tk, p.lng, p.lat, true)) return { kind: "port", snap: s };
    const on = wetAt(tk, p);
    return { kind: on === undefined ? undefined : on ? "port" : "rail", snap: s };
  }
  return { kind: "rail", snap: s };
}

/** With Auto picked, set the kind the pointer (or `at`) is over; it stays while the first platform end of a free station is down
 * or while Draw platform is active on rail/tram. Returns the already-computed snap when it matches the chosen kind so `move()`
 * need not snap twice. */
export function autoPick(tk: Tools, at?: At): Snap | null {
  if (tool.peek() !== "station" || stationChoice.peek() !== "auto" || freeStarted()) return null;
  if (DRAW_PLATFORM_ENABLED && stationTemplate.peek() === "draw" && (autoKind.peek() === "rail" || autoKind.peek() === "tram")) return null;
  const p = at ?? tk.pointer;
  if (!p) return null;
  const { kind, snap } = kindAt(tk, p);
  if (kind && kind !== autoKind.peek()) autoKind.value = kind;
  if (!snap) return null;
  // Only reuse when the chosen kind's tram filter matches the snap's candidates.
  return snap.kind === "free" || tk.alts.every((a) => tk.tramSpot(a) === stationOnTram.peek()) ? snap : null;
}
