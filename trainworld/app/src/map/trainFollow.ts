// Following a selected train onto its next trip (T-245). A trip ends at a terminal or a loop's
// first stop; the track model hands its train over to the next departure from there (T-206,
// `Service::hand_over`) and says which one (`nextTrip`). Once the clock passes the end of
// the selected trip, the selection moves to that departure: the same train, drawn
// from the very spot it stood at. A train that leaves service there names none and stays selected,
// standing where it finished, as before.

import type { Selection } from "../game/types";
import type { NetworkRenderer } from "./renderer";
import { metaAt, nextTrip, shownSeconds, tripSeconds } from "./profiles";
import { LAG_DROPPED } from "./trainGuard";

/** The selection after following the selected train through any hand-overs up to game time `t`;
 * the same object when nothing changed. */
export function followTrain(r: NetworkRenderer, sel: Selection, t: number): Selection {
  if (sel?.kind !== "train" || !r.tripEnds || !r.tripNexts) return sel;
  const epoch = r.tripsEpoch, trips = r.trips;
  let profile = sel.profile, dep = sel.dep;
  // a few hand-overs at once only when the clock jumped (a load, a long pause in a hidden tab)
  for (let hop = 0; hop < 4; hop++) {
    const i = r.tripIndex(profile, dep - epoch);
    if (i < 0) break;
    // a train the guard holds (T-1965) is still on its way until it has caught its timetable up; one it
    // dropped (T-3264) is gone at once
    const lag = r.tripLag(i), leaves = r.tripEnds[i] + epoch;
    const late = lag > 0 && r.net ? dep + shownSeconds(tripSeconds(r.net.meta, metaAt(r.net.meta, profile)), dep, leaves) + lag : -Infinity;
    const end = lag >= LAG_DROPPED ? -Infinity : Math.max(leaves, late);
    if (t < end) break;
    const j = nextTrip(trips, r.tripEnds, r.tripNexts, i);
    if (j < 0) break;
    profile = trips[j * 2];
    dep = trips[j * 2 + 1] + epoch;
  }
  if (profile === sel.profile && dep === sel.dep) return sel;
  return { kind: "train", line: sel.line, profile, dep };
}
