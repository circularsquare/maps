// T-4105: the station tool's Auto choice: the kind of station that goes under the pointer, found before the click so the
// ghost and tag show it. First match wins: track (of the kinds within OVERLAP_PX of the nearest, the first in the
// bar's order: train, tram, monorail), a bus route or busway (a BRT station, snapped to it), a shore the Port kind would take (a port). Anywhere
// else is no kind: no ghost, and a click places nothing. Open ground and a road no route runs on take the kind picked
// by hand.

import { modeShown, stationKindShown } from "../game/modes";
import { autoKind, STATION_TRACKS, stationChoice, stationTrack, tool, TRACK_STATION_KINDS, type StationKind } from "../game/ui";
import { OVERLAP_PX, type Snap } from "./toolParts";
import { portAt } from "./stationPort";
import { busNetUnder } from "./stationTool";
import type { Tools } from "./tools";

type At = { px: number; py: number; lng: number; lat: number };

function kindAt(tk: Tools, p: At): { kind: StationKind | null; snap: Snap | null } {
  // only track whose station kind is offered: a mode hidden in the gear keeps its track on the map
  const kinds = TRACK_STATION_KINDS.filter(stationKindShown);
  tk.autoProbe = new Set(kinds.map((k) => STATION_TRACKS[k].track.family));
  let s: Snap;
  try {
    s = tk.snap(p.px, p.py, { lng: p.lng, lat: p.lat });
  } finally {
    tk.autoProbe = null;
  }
  if (s.kind !== "free") {
    const spots = tk.alts.length ? tk.alts : [s];
    const d = spots.map((a) => { const [x, y] = tk.screen(a.lx, a.ly); return Math.hypot(x - p.px, y - p.py); });
    const near = Math.min(...d);
    const under = new Set(spots.filter((_, i) => d[i] <= near + OVERLAP_PX).map((a) => tk.spotFamily(a)));
    const kind = kinds.find((k) => under.has(STATION_TRACKS[k].track.family))!;
    const clean = spots.every((a) => tk.spotFamily(a) === STATION_TRACKS[kind].track.family);
    return { kind, snap: clean ? s : null };
  }
  if (modeShown("bus") && busNetUnder(tk, p.lng, p.lat)) return { kind: "bus", snap: s };
  if (modeShown("ferry")) {
    const shore = portAt(tk, p);
    // until the answer for this spot a port stays one, so its ghost doesn't blink as the pointer moves
    if (shore ? shore.ok : autoKind.peek() === "port") return { kind: "port", snap: s };
  }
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
  // Only reuse when every candidate is on the chosen kind's track.
  return snap.kind === "free" || tk.alts.every((a) => tk.spotFamily(a) === stationTrack.peek().family) ? snap : null;
}
