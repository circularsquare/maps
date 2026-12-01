// Pure ordering rules for messages arriving while an edit's follow-up waits (T-1407, T-2404, T-2766, T-3803, T-4272, T-4281).
// Leaf module (types + editTraits only) so Node unit tests can check every message kind against every follow-up state.

import { TRAITS } from "./editTraits";
import type { EditOp, ToClock } from "./protocol";

export type PreviewMsg = Extract<ToClock, { kind: "preview" | "previewEdge" | "previewNode" | "previewNodes" }>;
export const isPreview = (m: ToClock): m is PreviewMsg =>
  m.kind === "preview" || m.kind === "previewEdge" || m.kind === "previewNode" || m.kind === "previewNodes";

/** messages answered ahead of an edit's follow-up: they read the model and change nothing (T-4214: and the delete
 * question's trial of a removal, which a delete clicked right after an edit waited a whole state for) */
export const jumpsAhead = (m: ToClock) =>
  isPreview(m) || m.kind === "previewStation" || (m.kind === "query" && (m.q.what === "removal" || m.q.what === "removalSpans"));

/** an early edit's follow-up held: until when, and whether it is stop clicks' (T-2766), which only stop clicks join */
export interface Held { until: number; stops: boolean }

export const STOP_QUERIES = new Set(["stopTiers", "linePlatforms", "stopGap", "insertStop", "clickPath", "passedStations", "orderGaps"]);
/** the page's money figures from the world each click's rows gave it, and the clock: none reads what the follow-up sends */
export const STOP_KINDS = new Set<ToClock["kind"]>(["income", "points", "regionShares", "chargeShares", "clock"]);
/** demand's results and the clock: money, riders and trips, none of which a blueprint changes */
export const HELD_KINDS = new Set<ToClock["kind"]>(["income", "points", "regionShares", "riders", "transfers", "epoch", "clock"]);
export const HELD_QUERIES = new Set(["today", "lineAccount", "linePeriods", "lineCrowdingDetail", "linesPeriods", "lineWaits", "lineFollowSegments", "lineTrips", "stationDeps", "stationTimetable", "stationDepCounts", "stationWait", "lineHeld"]);

/** T-4272: messages that go at once, a follow-up waiting or not: the page's money figures from the world it holds, a paid
 * edit's split it read off it, and the clock. */
export const passesFollowUp = (m: ToClock) => STOP_KINDS.has(m.kind);

/** T-4272 / T-4281: demand's results, questions not answered ahead, and the page's new hour wait until no follow-up waits. */
export const waitsFollowUp = (m: ToClock, f: { held?: Held }) =>
  m.kind === "riders" || m.kind === "transfers" || (m.kind === "epoch" && !f.held) || (m.kind === "query" && !f.held && !jumpsAhead(m));

/** T-2404 / T-2766: messages a held follow-up stays held for. */
export const passesHeld = (m: ToClock, h: Held) => h.stops
  ? (m.kind === "edit" && !!m.rows) || (m.kind === "query" && STOP_QUERIES.has(m.q.what)) || STOP_KINDS.has(m.kind)
  : (m.kind === "edit" && !!m.early) || (m.kind === "query" && HELD_QUERIES.has(m.q.what)) || HELD_KINDS.has(m.kind);

export interface GoesAheadEnv {
  net: boolean;
  hasPostedNet: boolean;
  hasShift: boolean;
  game: number;
  isService: (op: EditOp) => boolean;
}

/** T-3803: whether edit `m` goes ahead of a follow-up's state, not after it. */
export function goesAheadRule(m: ToClock, env: GoesAheadEnv): boolean {
  // T-4214: a station's name after its edit joins that edit's state, as a rename's rows would
  if (m.kind === "stationName") return env.net && env.hasPostedNet && !env.hasShift && m.game === env.game;
  if (m.kind !== "edit" || !env.net || !env.hasPostedNet || env.hasShift) return false;
  if (m.game !== undefined && m.game !== env.game) return false;
  return !TRAITS[m.op.op].ownState && !env.isService(m.op);
}
