// Pure ordering rules for messages arriving while an edit's follow-up waits (T-1407, T-3803, T-4272, T-4281, T-4463, T-5495).
// Leaf module (types + editTraits only) so Node unit tests can check every message kind against every follow-up state.

import { TRAITS } from "./editTraits";
import type { EditOp, ToClock } from "./protocol";

export type PreviewMsg = Extract<ToClock, { kind: "preview" | "previewEdge" | "previewNode" | "previewNodes" }>;
export const isPreview = (m: ToClock): m is PreviewMsg =>
  m.kind === "preview" || m.kind === "previewEdge" || m.kind === "previewNode" || m.kind === "previewNodes";

/** Follow-up admission class of a clock-worker message:
 * - `preQueue`: handled in `onmessage` before the queue (never reaches follow-up admission).
 * - `pass`: goes at once, whether a follow-up waits or not.
 * - `preview`: answered ahead of a waiting follow-up; starts it right after if idle.
 * - `edit`: may stand aside a waiting follow-up (`goesAheadRule`).
 * - `wait`: kept in order until no follow-up waits.
 * - `flush`: runs any waiting follow-up whole before handling. */
export type ClockMsgClass = "preQueue" | "pass" | "preview" | "edit" | "wait" | "flush";

/** Runtime state for messages that bypass the queue in `onmessage` only in certain states. */
export interface ClockMsgEnv {
  parked?: boolean;
  initWaitingLeave?: boolean;
  /** Worker's current render epoch (start of the game hour, s); an `epoch` at least `EPOCH_OVERDUE_S` ahead flushes instead of waiting. */
  epoch?: number;
}

/** Two game hours ahead of the worker's epoch means the renderer has outrun its buffered trips and must flush. */
export const EPOCH_OVERDUE_S = 7200;

type MsgClassifier<K extends ToClock["kind"]> =
  | ClockMsgClass
  | ((m: Extract<ToClock, { kind: K }>, env?: ClockMsgEnv) => ClockMsgClass);

/** Exhaustive over `ToClock["kind"]` so the typecheck refuses a new message kind until it is classified. */
export const CLOCK_MSG_CLASS: { readonly [K in ToClock["kind"]]: MsgClassifier<K> } = {
  // Handled in onmessage before the queue
  freezeTrace: "preQueue",
  retryGround: "preQueue",
  view: "preQueue",
  shade: "preQueue",
  roomMade: "preQueue",
  roadTiles: "preQueue",
  account: "preQueue",
  turnAnswer: "preQueue",
  turnAct: "preQueue",
  turnShared: "preQueue",
  outlines: "preQueue",
  moneyFrozen: "preQueue",
  previewStale: "preQueue",
  clock: "preQueue",

  // Pass: neither reads what a waiting follow-up sends
  chargeShares: "pass",

  // Preview: read the model and change nothing
  preview: "preview",
  previewEdge: "preview",
  previewNode: "preview",
  previewNodes: "preview",
  previewStation: "preview",

  // Edit: may stand aside a waiting follow-up (`holdCapped`: which of them the hold limit covers)
  edit: "edit",
  stationName: "edit",
  busStopNames: "edit",

  // Wait: demand results, non-preview questions, and the page's new hour
  riders: "wait",
  transfers: "wait",
  trafficWidths: "wait",
  demandFeed: "wait",
  epoch: (m, env) => (env?.parked ? "preQueue" : m.epoch >= (env?.epoch ?? Infinity) + EPOCH_OVERDUE_S ? "flush" : "wait"),
  query: (m) => (m.q.what === "removal" || m.q.what === "deleteStretches" || m.q.what === "busStopTry" ? "preview" : "wait"),

  // Flush: run any waiting follow-up whole first
  init: "flush",
  leave: (_m, env) => (env?.parked || env?.initWaitingLeave ? "preQueue" : "flush"),
  stay: "flush",
  flush: "flush",
  saveSlot: "flush",
  import: "flush",
  export: "flush",
  copyTo: "flush",
  anchor: "flush",
  flipSide: "flush",
  sandbox: "flush",
  modded: "flush",
  drawings: "flush",
  guide: "flush",
  home: "flush",
  legacyAsked: "flush",
  typesAsked: "flush",
  wholeState: "flush",
  diagram: "flush",
  currency: "flush",
  diagramCut: "flush",
  shop: "flush",
  achieve: "flush",
  lineNotes: "flush",
  opened: "flush",
  demandFine: "flush",
  demandCosts: "flush",
  listOrder: "flush",
  lineShape: "flush",
  newHeadway: "flush",
  buildSettings: "flush",
  clearCrossoverOffer: "flush",
  hideLines: "flush",
  debugPanic: "flush",
  debugCash: "flush",
};

/** Classify a clock-worker message. Without `env`, returns its queued follow-up admission class. */
export function clockMsgClass(m: ToClock, env?: ClockMsgEnv): ClockMsgClass {
  const entry = CLOCK_MSG_CLASS[m.kind] as ClockMsgClass | ((msg: ToClock, e?: ClockMsgEnv) => ClockMsgClass);
  return typeof entry === "function" ? entry(m, env) : entry;
}

type MapChange = "change" | "free";
/** Which messages change the map, so are refused while someone else has the turn on a shared one (`gateShut` in slots.ts).
 * `free`: the player's own view, demand's results, a name owed by an edit already taken, questions, saves and the page's own
 * upkeep. Exhaustive as `CLOCK_MSG_CLASS` is. */
const MAP_CHANGE: { readonly [K in ToClock["kind"]]: MapChange | ((m: Extract<ToClock, { kind: K }>) => MapChange) } = {
  edit: "change", drawings: "change", shop: "change", sandbox: "change", flipSide: "change", lineShape: "change", newHeadway: "change",
  // (with `inactive` it saves the cities picked)
  leave: (m) => m.inactive ? "change" : "free",

  currency: "free", hideLines: "free", listOrder: "free", home: "free", diagram: "free", diagramCut: "free", guide: "free",
  buildSettings: "free", clearCrossoverOffer: "free", legacyAsked: "free", typesAsked: "free", opened: "free",
  riders: "free", transfers: "free", trafficWidths: "free", demandFeed: "free", demandFine: "free", demandCosts: "free",
  achieve: "free", lineNotes: "free", chargeShares: "free", stationName: "free", busStopNames: "free",
  preview: "free", previewEdge: "free", previewNode: "free", previewNodes: "free", previewStation: "free", previewStale: "free", query: "free",
  init: "free", stay: "free", flush: "free", saveSlot: "free", import: "free", export: "free", copyTo: "free", account: "free",
  turnAnswer: "free", turnAct: "free", turnShared: "free",
  clock: "free", epoch: "free", anchor: "free", view: "free", shade: "free", wholeState: "free", outlines: "free", roadTiles: "free",
  retryGround: "free", roomMade: "free", moneyFrozen: "free", modded: "free", freezeTrace: "free", debugPanic: "free", debugCash: "free",
};
export function changesMap(m: ToClock): boolean {
  const entry = MAP_CHANGE[m.kind] as MapChange | ((msg: ToClock) => MapChange);
  return (typeof entry === "function" ? entry(m) : entry) === "change";
}

/** How long after a follow-up's first edit later edits may still go ahead of it, wall ms: half a game hour, so the renderer
 * never runs past its buffered trips (this game hour's and the next's). A paused clock, or one slower than 1x (60 game s/s),
 * counts as 1x, so an unbroken run of edits holds at most 30 s of them. */
export const holdLimitMs = (rate: number): number =>
  Math.max(250, Math.floor(1_800_000 / (rate > 60 ? rate : 60)));

/** Whether `holdLimitMs` forces `m` to flush instead of standing aside.
 * Split out from `clockMsgClass(m) === "edit"` because `stationName` is intentionally uncapped
 * (the station edits that send names are themselves capped; changing that is a separate behaviour change). */
export const holdCapped = (m: ToClock): boolean => m.kind === "edit";

/** messages answered ahead of an edit's follow-up: they read the model and change nothing (T-4214: and the delete
 * question's trial of a removal, which a delete clicked right after an edit waited a whole state for) */
export const jumpsAhead = (m: ToClock) => clockMsgClass(m) === "preview";

/** T-4272: messages that go at once, a follow-up waiting or not. */
export const passesFollowUp = (m: ToClock) => clockMsgClass(m) === "pass";

/** T-4272 / T-4281: demand's results, questions not answered ahead, and the page's new hour wait until no follow-up waits. */
export const waitsFollowUp = (m: ToClock, env?: ClockMsgEnv) => clockMsgClass(m, env) === "wait";

/** Drop kept messages superseded by a message about to flush (or bypass) the follow-up: an `epoch` supersedes any older kept `epoch` so it cannot replay behind it and rewind `cs.epoch`. */
export function dropSupersededKept<T extends { m: ToClock }>(kept: T[], flushing: ToClock): T[] {
  return flushing.kind === "epoch" ? kept.filter((k) => k.m.kind !== "epoch") : kept;
}

export interface GoesAheadEnv {
  net: boolean;
  hasPostedNet: boolean;
  game: number;
  isService: (op: EditOp) => boolean;
}

/** T-3803: whether edit `m` goes ahead of a follow-up's state, not after it. */
export function goesAheadRule(m: ToClock, env: GoesAheadEnv): boolean {
  // T-4214: a station's name after its edit joins that edit's state, as a rename's rows would
  if (m.kind === "stationName" || m.kind === "busStopNames") return env.net && env.hasPostedNet && m.game === env.game;
  if (m.kind !== "edit" || !env.net || !env.hasPostedNet) return false;
  if (m.game !== undefined && m.game !== env.game) return false;
  const t = TRAITS[m.op.op];
  return !t.ownState && !t.tidyUp && !env.isService(m.op);
}

/** When an accepted edit is answered (T-8360; docs/architecture.md "Order of answers"):
 * - `early`: at once; the track tool's next ghost needs only the model (T-1407).
 * - `stopRows`: with the rows a task later, which the clicks already queued share; the next reads these stops (T-2766, T-4114).
 * - `stateRows`: with the rows its own state builds, before the trains settle: a stop edit from a panel.
 * - `rows`: after its rows, sent at once: a rename (T-3793), a line edit whose panel and list entries they hold (T-4147).
 * - `patch`: at once, the map the tools pick on holding it; a paid one's with rails in it, which `chargeShares` reads.
 * - `state`: after its full state. */
export type AnswerAt = "early" | "stopRows" | "stateRows" | "rows" | "patch" | "state";

/** The first that fits. `named`: `nameOnly`; `trips`: they change; `patched`: the patch's edges and nodes, undefined without one. */
export function answerAt({ op, early, rows, click, service, named, trips, charge, patched, rowsCanGo }: {
  op: EditOp["op"]; early: boolean; rows: boolean; click: boolean; service: boolean; named: boolean; trips: boolean;
  charge: number; patched: number | undefined; rowsCanGo: boolean;
}): AnswerAt {
  const t = TRAITS[op];
  if (early && !trips) return "early";
  if (service) return "state";
  if (rows) return rowsCanGo ? "stopRows" : "state";
  if (t.lineStops) return "stateRows";
  if (named || t.rowsFirst) return rowsCanGo ? "rows" : "state";
  if (patched !== undefined && (click || t.patchFirst) && (charge <= 0 || patched > 0)) return "patch";
  return "state";
}
