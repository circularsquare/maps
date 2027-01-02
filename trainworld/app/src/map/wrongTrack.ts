// Why the track or station tool in hand can't use the drawn track under the pointer.

import { describeIssues } from "../game/issues";
import { joins, runsOn, specOf, trackMode } from "../game/trackKinds";
import { buildLevel, STATION_TRACKS, stationChoice, stationKind, tool, trackSettings } from "../game/ui";
import { edgeOf } from "../game/worldDiff";
import { t as tr } from "../i18n";
import { SNAP_EDGE_PX, TRACK_EDGE_PX } from "./toolParts";
import { trackPoint } from "./trackSnap";
import type { Tools } from "./tools";

export function wrongTrack(tk: Tools, px: number, py: number): string | null {
  if (tk.noSnap) return null;
  const map = tk.snapMap, w = map.w;
  if (!w || !map.n) return null;
  const t = tool.peek();
  if (t === "track") {
    const hit = trackPoint(tk, px, py, undefined, TRACK_EDGE_PX, true, map);
    const e = hit && edgeOf(w, hit.edge);
    if (!e) return null;
    const drawing = trackSettings.peek().kind, target = specOf(e);
    if (joins(drawing, target)) return null;
    const higher = drawing.joinGroup > target.joinGroup ? drawing : target;
    return describeIssues([`JoinsOwnOnly:${higher.name[0].toUpperCase()}${higher.name.slice(1)}`]);
  }
  if (t === "station") {
    const kind = stationKind.peek();
    const own = kind ? STATION_TRACKS[kind].track : undefined;
    if (!own || stationChoice.peek() === "auto") return null;
    const level = Math.max(buildLevel.peek(), own.lowestLevel);
    const hit = trackPoint(tk, px, py, (_e, z) => Math.abs(level - z) < 1 - 1e-6, SNAP_EDGE_PX, true, map);
    const e = hit && edgeOf(w, hit.edge);
    if (!e) return null;
    const target = specOf(e);
    if (target.family === own.family) return null;
    if (runsOn(own, target)) return tr("tools.tramStopTrack");
    return tr("stopMarkers.otherTrack", { mode: trackMode({ kind: own.id }) });
  }
  return null;
}
