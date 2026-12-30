/** What a landing of ground, streets or water that reprices the network does for its state (T-8381, docs/architecture.md
 * "Order of answers"):
 * - `whole`: the waiting follow-up at once and in one block, then a full state.
 * - `new`: a follow-up of its own, which builds the state in pieces.
 * - `join`: the waiting follow-up's state begins again and brings it.
 * - `after`: the waiting follow-up sends no network: its light state begins again, and a landing's state is asked for after it.
 * - `owe`: the waiting follow-up goes on as it is, and a landing's state is asked for after it. */
export type LandingState = "whole" | "new" | "join" | "after" | "owe";

/** A follow-up begins its state again for this many landings, and goes on through the next, so they can't hold a state back. */
const RESTARTS = 2;

/** `handling`: an edit, a load or a save is under way, and may have set the follow-up aside. `waiting`: the follow-up, if any;
 * `net`: it sends the network; `landings`: those it began again for, 0 with no state begun. `trips`: the landing timed lines again. A state half
 * read would hold both their timetables, so it always begins again; each zone's streets land once. */
export function landingState({ handling, waiting, trips }: { handling: boolean; waiting: { net: boolean; landings: number } | null; trips: boolean }): LandingState {
  if (handling) return "whole";
  if (!waiting) return "new";
  if (waiting.landings >= RESTARTS && !trips) return "owe";
  return waiting.net ? "join" : "after";
}
