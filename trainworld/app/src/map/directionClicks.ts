// T-6135: Direction-view clicks on track (right-click flips or turns one way, shift-click toggles one-way/two-way,
// shift-right-click restores automatic), sharing the TrackPicture actions in game/blueprintPick.ts.

import { canMakeAuto, directTracks, type DirectionTarget } from "../game/blueprintPick";
import { display } from "../game/ui";
import { world } from "../game/world";
import { edgeOf } from "../game/worldDiff";
import type { Overlay } from "./overlay";
import { SLOP_PX, trackAt } from "./pick";
import { trackUnder } from "./trackPick";

/** The single track under `(x, y)` (CSS px) that Direction-view clicks act on, or null when not in Direction view,
 * off track, on a station, on a busway, or on a zoomed-out 2+ track whose rails share one stroke. */
export function directionTargetAt(ov: Overlay, x: number, y: number): DirectionTarget | null {
  if (display.peek().trackColour !== "direction") return null;
  // a station drawn over the track keeps its own Shift-click (added to the pick) and right-click
  if (ov.renderer.stationAt(x, y, (a, b) => ov.toScreen(a, b), SLOP_PX) >= 0) return null;
  const edge = trackAt(ov, x, y);
  if (edge < 0) return null;
  const w = world.peek(), e = w ? edgeOf(w, edge) : undefined;
  if (!e || e.kind === 4) return null;
  if (e.tracks === 1) return { single: [e] };
  if (ov.renderer.laneOffPx <= 0) return null;
  const one = trackUnder(edge, ov.screenToLocal(x, y));
  return one ? { multi: [one] } : null;
}

/** Handle a Direction-view gesture at `(x, y)` (CSS px). Returns true when handled on a track. */
export function directionClick(ov: Overlay, x: number, y: number, right: boolean, shift: boolean): boolean {
  if (!right && !shift) return false;
  const target = directionTargetAt(ov, x, y);
  if (!target) return false;
  if (right && shift) {
    if (canMakeAuto(target)) directTracks(target, "auto");
    return true;
  }
  directTracks(target, right ? "turn" : "toggle");
  return true;
}
