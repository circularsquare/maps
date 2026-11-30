// T-3693, T-3714: the track type (regular, high speed, tram) and count (single, double, More's n) being built: the
// track tool's aura and its placing tag's track count icon take the type's colour (`TRACK_TYPE_COLOURS`).

import type { TRACK_TYPE_COLOURS } from "./palette";
import { highSpeed, moreTracks, quadTrack, singleTrack, tramTrack } from "./ui";

export type BuildKind = keyof typeof TRACK_TYPE_COLOURS;

/** The track tool's mode and count now (T-3968: More lays `moreTracks`); `peek` reads without subscribing (from a map frame's effects). */
export const buildMode = (peek = false): { mode: BuildKind; count: number } => {
  const v = <T,>(s: { value: T; peek(): T }) => (peek ? s.peek() : s.value);
  return { mode: v(tramTrack) ? "tram" : v(highSpeed) ? "hsr" : "rail", count: v(quadTrack) ? v(moreTracks) : v(singleTrack) ? 1 : 2 };
};
