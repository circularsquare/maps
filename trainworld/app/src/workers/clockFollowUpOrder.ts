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

  // Edit: may stand aside a waiting follow-up (see `holdCapped` for the 5 s cap split)
  edit: "edit",
  stationName: "edit",

  // Wait: demand results, non-preview questions, and the page's new hour
  riders: "wait",
  transfers: "wait",
  demandFeed: "wait",
  epoch: (m, env) => (env?.parked ? "preQueue" : m.epoch >= (env?.epoch ?? Infinity) + EPOCH_OVERDUE_S ? "flush" : "wait"),
  query: (m) => (m.q.what === "removal" || m.q.what === "removalSpans" ? "preview" : "wait"),

  // Flush: run any waiting follow-up whole first
  init: "flush",
  leave: (_m, env) => (env?.parked || env?.initWaitingLeave ? "preQueue" : "flush"),
  stay: "flush",
  flush: "flush",
  saveSlot: "flush",
  import: "flush",
  export: "flush",
  newGame: "flush",
  copyTo: "flush",
  anchor: "flush",
  flipSide: "flush",
  sandbox: "flush",
  modded: "flush",
  guide: "flush",
  home: "flush",
  legacyAsked: "flush",
  wholeState: "flush",
  diagram: "flush",
  diagramCut: "flush",
  achieve: "flush",
  lineNotes: "flush",
  opened: "flush",
  demandFine: "flush",
  demandCosts: "flush",
  listOrder: "flush",
  lineShape: "flush",
  newHeadway: "flush",
  bindNew: "flush",
  autoCrossovers: "flush",
  clearCrossoverOffer: "flush",
  levelReach: "flush",
  hideLines: "flush",
  debugPanic: "flush",
  debugCash: "flush",
};

/** Classify a clock-worker message. Without `env`, returns its queued follow-up admission class. */
export function clockMsgClass(m: ToClock, env?: ClockMsgEnv): ClockMsgClass {
  const entry = CLOCK_MSG_CLASS[m.kind] as ClockMsgClass | ((msg: ToClock, e?: ClockMsgEnv) => ClockMsgClass);
  return typeof entry === "function" ? entry(m, env) : entry;
}

/** T-5441: queries priced on blueprint ground that wait for `groundForBlueprint()` outside the queue before enqueueing. */
export const waitsGroundBeforeQueue = (m: ToClock): boolean =>
  m.kind === "query" && (m.q.what === "blueprintQuote" || m.q.what === "lineCost");

/** Cap follow-up hold to half a game hour at fast clock rates so the renderer never runs past its buffered trips. */
export const holdLimitMs = (rate: number, maxMs: number): number =>
  rate > 0 ? Math.min(maxMs, Math.max(250, Math.floor(1_800_000 / rate))) : maxMs;

/** Whether the `HOLD_MS` cap forces `m` to flush instead of standing aside.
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
