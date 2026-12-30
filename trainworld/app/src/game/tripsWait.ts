import { signal } from "@preact/signals";
import { tickWait, type Wait } from "./loadBarCore";

type Progress = ReturnType<typeof tickWait>;
export const tripsWait = signal<Progress | null>(null);

export interface TripsWait extends Wait {
  queued: boolean;
}

/** Further edits replace the same queued calculation. */
export function addTrips(wait: TripsWait | null) {
  if (wait && !wait.queued) wait.added = true;
}

interface Tick {
  now: number;
  sentAt: number;
  left: number | null;
  measured: boolean;
  followOn: number;
  data: number;
}

/** The wait belongs to the player. A change of worker job, even for the same
 * network, takes its share of the remaining bar until the pool goes idle. */
export function stepTrips(prev: TripsWait | null, t: Tick): { wait: TripsWait; progress: Progress } {
  const wait: TripsWait = { ...(prev ?? { since: t.sentAt, best: 0 }), queued: t.followOn > 0 };
  const left = t.left === null ? null : t.data + t.left + t.followOn;
  const progress = tickWait(wait, { now: t.now, left, measured: t.measured && !wait.queued && !t.data });
  return { wait, progress };
}
