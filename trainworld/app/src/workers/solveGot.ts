// What the solving workers have sent for a solve (T-7397). Only the solve in hand holds any: a replaced one stays in
// `DemandClient.log` for its layout, cities and times, and neither its typed arrays, tens of MB, nor its network, about
// 3 MB on a big save, may stay with it.

import type { CityId } from "../game/cities";
import type { BareFigures, ResultPart } from "./demandProtocol";
import { PERIODS } from "../game/periods";
import type { Result, Step } from "./demandClientCores";

/** per round and period, its result once in */
export type ByRound = (Result | null)[][];

export interface SolveGot {
  looks?: { rows: Map<CityId, BareFigures>; queued: boolean };
  /** the newest round every period has reached */
  results: (Result | null)[];
  byRound: ByRound;
  /** T-392: each cluster published ahead of the solve's final, by its cities: its results per
   * round and period as they come in, the last round in from every worker, and when its final
   * round was shown */
  clusterRes?: Map<string, { byRound: ByRound; published: number; at?: number; roundAt?: number[]; steps?: Step }>;
  /** T-3373: the parts of a period's result in so far, by cluster key, round and period */
  partsIn?: Map<string, ResultPart[]>;
}

const noPeriods = (): (Result | null)[] => PERIODS.map(() => null);
/** the free-flow round and `rounds` crowding rounds, none in yet */
export const emptyRounds = (rounds: number): ByRound => Array.from({ length: rounds + 1 }, noPeriods);
export const newGot = (rounds: number): SolveGot => ({ results: noPeriods(), byRound: emptyRounds(rounds) });
/** a solve no worker answers: replaced, or read from the cache */
export const noGot = (): SolveGot => ({ results: [], byRound: [] });

/** `next` takes `old`'s place as the solve in hand. `old` gets a new empty object: its arrays are never cleared in place,
 * since publishes still queued hold them. Its `svc` reads as before while anything else holds that network (a publish
 * queued, `DemandClientPublish.inOrder`; the last final, `settled`), then as undefined. */
export function replaceSolve<S extends { got: SolveGot; svc: object }>(old: S | null, next: S | null): S | null {
  if (old && old !== next) {
    old.got = noGot();
    const svc = new WeakRef(old.svc);
    Object.defineProperty(old, "svc", { get: () => svc.deref() });
  }
  return next;
}
