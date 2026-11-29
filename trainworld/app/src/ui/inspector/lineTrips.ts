// T-4597: the trips the clock worker answers a "lineTrips" question with (`TrackApi.line_trips`), read in one place for the
// timetable and the chart.

/** Numbers a trip takes in the answer (`TrackApi.line_trip_stride`). */
export const TRIP_STRIDE = 7;

/** Who moved a train off its pattern: the player, with a train timed to it, the 90 s gap between lines, a line's auto-space. */
export type MovedBy = "own" | "with" | "gap" | "auto";
const MOVED_BY: readonly (MovedBy | null)[] = [null, "own", "with", "gap", "auto"];

/** One trip: its profile, when it is drawn leaving (its move included) and until when, the departure its train takes next
 * (NaN for none), its departure in the line's pattern (what `moveTrain` names it by), the seconds it is moved off that,
 * and who moved it (null for nobody). Game seconds. */
export interface LineTrip { p: number; dep: number; end: number; next: number; at: number; moved: number; by: MovedBy | null }

export function lineTrips(d: Float64Array): LineTrip[] {
  const out: LineTrip[] = [];
  for (let i = 0; i + TRIP_STRIDE <= d.length; i += TRIP_STRIDE) {
    out.push({ p: d[i], dep: d[i + 1], end: d[i + 2], next: d[i + 3], at: d[i + 4], moved: d[i + 5], by: MOVED_BY[d[i + 6]] ?? null });
  }
  return out;
}
