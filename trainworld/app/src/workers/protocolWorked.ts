// T-5494: the page's demand facts to the clock worker (`demandFeed`), and what the worker works out from them
// (`workedFigures`): the stamps of what its sums include, and the points the score is made from
// (notes/T-5494-design-v2.md).

import type { LineDemand } from "../game/demand";
import type { LinePoints } from "../game/pointsRules";

/** the fields of a line's figures the money, points and region rules read */
export type FedLine = Pick<LineDemand, "ridersPerDay" | "boardings" | "tripStarts" | "backCount" | "loads" | "board" | "alight" | "fareX" | "baseX" | "stops" | "runCost" | "solvedFares">;
/** one kind of day's figures: `lines` only those whose figures changed since the last feed, `order` every line's id */
export interface FedDay { version: number; final: boolean; railTripsPerDay: number; lines: [string, FedLine][]; order: string[] }

export interface DemandFeed {
  kind: "demandFeed";
  /** `gameStamp`: another game's feed is dropped */
  game: number;
  /** the page's world version these facts go with */
  world: number;
  /** counts up with each feed under one `gameStamp` */
  seq: number;
  /** by kind of day (`DAY_KINDS`): absent, unchanged; null, no figures */
  days: (FedDay | null | undefined)[];
  /** each kind of day's rail trips by region (`railTripsByRegion`), the points' trips; absent, unchanged */
  rail: ([string, number][] | undefined)[];
  /** the average day's places as the stars read them (`zoneViews`): [zone, rail share %, final]; absent, unchanged */
  stars?: [string, number, boolean][];
  /** the market's result is still to come (`marketWaiting`), so no star is due yet */
  starsWait: boolean;
  /** by kind of day, whether its own figures are made (`kindMade`); else the plain kind's stand in */
  made: boolean[];
  /** the lines pending as changed, with the world version each first became pending at (`pendingFirst`) */
  pending: [string, number][];
  /** `missingCities` */
  missing: string[];
}

export interface WorkedFigures {
  kind: "workedFigures";
  goals?: [zone: string, share: number][];
  game: number;
  /** the worker's world version the figures were made on */
  world: number;
  /** the last feed's `seq` they include, 0 before any */
  seq: number;
  /** the worker's own input count (money terms, zone outlines) they were made at */
  inputs: number;
  /** each running line's points per game hour by region, those whose entries changed; `pointsOrder` every line's */
  points: LinePoints;
  pointsOrder: number[];
  /** some region earns points before cover (a score of 0 is then its fares paying none of the running cost) */
  beforeCover: boolean;
}
