// T-4105: the station tool's Auto choice: the kind of station whose own mode's network is under the pointer, found before
// the click so the ghost and tag show it. First match wins: track (train, or tram only where no train track is within
// OVERLAP_PX of the nearest), a bus route or busway (a BRT station, snapped to it), a ferry route (a port). Nothing of
// any mode's under the pointer is no kind: no ghost, and a click places nothing. Placing beside the network (open ground,
// any road, any shore) takes the kind picked by hand.

import { modeShown } from "../game/modes";
import { autoKind, stationChoice, stationOnTram, tool, type StationKind } from "../game/ui";
import { OVERLAP_PX, type Snap } from "./toolParts";
import { busNetUnder } from "./stationTool";
import type { Tools } from "./tools";

type At = { px: number; py: number; lng: number; lat: number };

function kindAt(tk: Tools, p: At): { kind: StationKind | null; snap: Snap | null } {
  // the probe sees tram track only while trams are shown (a mode hidden in the gear keeps its track on the map); else
  // it snaps as a train station does, to train track only
  tk.autoProbe = modeShown("tram");
  let s: Snap;
  try {
    s = tk.snap(p.px, p.py, { lng: p.lng, lat: p.lat });
  } finally {
    tk.autoProbe = false;
  }
  if (s.kind !== "free") {
    const spots = tk.alts.length ? tk.alts : [s];
    const d = spots.map((a) => { const [x, y] = tk.screen(a.lx, a.ly); return Math.hypot(x - p.px, y - p.py); });
    const near = Math.min(...d);
    const kind: StationKind = spots.some((a, i) => d[i] <= near + OVERLAP_PX && !tk.tramSpot(a)) ? "rail" : "tram";
    const wantTram = kind === "tram";
    const clean = spots.every((a) => tk.tramSpot(a) === wantTram);
    return { kind, snap: clean ? s : null };
  }
  if (modeShown("bus") && busNetUnder(tk, p.lng, p.lat)) return { kind: "bus", snap: s };
  if (modeShown("ferry") && busNetUnder(tk, p.lng, p.lat, true)) return { kind: "port", snap: s };
  return { kind: null, snap: null };
}

/** With Auto picked, set the kind the pointer (or `at`) is over, or none.
 * Returns the already-computed snap when it matches the chosen kind so `move()` need not snap twice. */
export function autoPick(tk: Tools, at?: At): Snap | null {
  if (tool.peek() !== "station" || stationChoice.peek() !== "auto") return null;
  const p = at ?? tk.pointer;
  if (!p) return null;
  const { kind, snap } = kindAt(tk, p);
  if (kind !== autoKind.peek()) autoKind.value = kind;
  if (!snap) return null;
  // Only reuse when the chosen kind's tram filter matches the snap's candidates.
  return snap.kind === "free" || tk.alts.every((a) => tk.tramSpot(a) === stationOnTram.peek()) ? snap : null;
}
