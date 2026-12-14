// T-3982: Copy layout. A station's layout is the station tool's settings (template, track count, length, kind: T-3963,
// T-4774), which the browser keeps between games, so the copy reaches every game opened after it.

import { queryClock } from "../workers/clockClient";
import { buildPlatform, buildTramPlatform, stationChoice, stationKind, stationTemplate, stationTracks, type StationTemplate } from "./ui";
import type { StationInput } from "./types";

const TEMPLATES: StationTemplate[] = ["side", "island", "single", "outer"];

/** Set the station tool to station `s`'s platforms and length; false where the sim has no layout for it. */
export async function copyStationLayout(s: StationInput): Promise<boolean> {
  const d = await queryClock({ what: "stationLayout", node: s.num });
  const template = d && d.length >= 2 ? TEMPLATES[d[0]] : undefined;
  if (!d || !template) return false;
  const kind = s.tram ? "tram" : "rail";
  if (stationKind.peek() !== kind) stationChoice.value = kind;
  (s.tram ? buildTramPlatform : buildPlatform).value = s.length;
  stationTemplate.value = template;
  if (template !== "single") stationTracks.value = d[1];
  return true;
}
