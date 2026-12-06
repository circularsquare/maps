// T-5494: the page's demand facts to the clock worker (`demandFeed`), and what the worker works out from them
// (`workedFigures`): fare income, region shares, upkeep split, points and the goals reached (notes/T-5494-design-v2.md).

import type { LineDemand } from "../game/demand";
import type { LinePoints } from "../game/pointsRules";
import type { Shares } from "../game/regionRules";

/** the fields of a line's figures the money, points and region rules read */
export type FedLine = Pick<LineDemand, "ridersPerDay" | "boardings" | "loads" | "board" | "fareX" | "baseX" | "stops" | "tph" | "cars" | "solvedFares">;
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
}

/** a line's money as paid: per kind of day, US$M and train rides per game hour in each period */
export interface PaidLine { line: number; perHour: number[][]; rides: number[][] }

export interface WorkedFigures {
  kind: "workedFigures";
  game: number;
  /** the worker's world version the figures were made on */
  world: number;
  /** the last feed's `seq` they include, 0 before any */
  seq: number;
  /** the worker's own input count (money terms, run prices, zone outlines) they were made at */
  inputs: number;
  /** no zone outline asked for was on its way (`zonesSettled`): the page compares only answers made so */
  zonesSettled: boolean;
  /** paid income by kind of day and period, and its train rides */
  perHour: number[][];
  rides: number[][];
  /** the lines whose entries changed since the last reply, `order` every line's number */
  lines: PaidLine[];
  order: number[];
  /** each running line's region shares, the upkeep's split and every goal reached on these figures (`goalsDue` from
   * nothing held, the star's with no `share`); absent, unchanged */
  shares?: [number, { fare: Shares; ride: Shares; run: Shares }][];
  upkeep?: Shares;
  goals?: { zone: string; share?: number }[];
  /** each running line's points per game hour by region, those whose entries changed; `pointsOrder` every line's */
  points: LinePoints;
  pointsOrder: number[];
  /** DEV (T-5494's measure): lines that became pending in this feed: [line, wall ms, game s] since the worker's world at
   * their `first` was posted */
  gaps?: [number, number, number][];
}
