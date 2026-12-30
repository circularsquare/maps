// An edit's follow-up queue, and the previews the main thread no longer wants (T-2374).

import { TRAITS } from "./editTraits";
import type { ClockState, EditOp, ToClock } from "./protocol";
import { dropSupersededKept, goesAheadRule, holdCapped, holdLimitMs, isPreview, jumpsAhead, passesFollowUp, waitsFollowUp } from "./clockFollowUpOrder";
import { forget, game, sendRows, sendState, stateSteps } from "./clockMain";
import { isPanic, MODEL_RESTORED, panicLater, recover } from "./clockPanic";
import { postCfg, postDiagram, posted } from "./clockPost";
import { cs, gameNow, lapped, send } from "./clockState";
import { roadsLanding, unbuiltCost } from "./clockGround";
import { editSteps, loadsOwed, scheduleSnapshot, STEP_SLICE_MS } from "./clockDemand";
import { bookTrains } from "./clockMoney";
import { checkEditInvariants } from "./clockInvariants";
import { landingState } from "./groundState";
import { saves } from "./slots";
import { signsWork, underSign } from "./stopSign";

export { holdCapped, holdLimitMs, isPreview, jumpsAhead, passesFollowUp, waitsFollowUp };

// T-1039: previews the main thread no longer wants (`previewStale`, sent outside the queue) are
// answered `stale` without being worked out, or while they wait for masks; `serviceEditMs` is
// wall ms the last train count or headway edit took here.
export const followUpState = { previewStaleSeq: 0, serviceEditMs: 100 };

export const stale = (seq: number) => seq <= followUpState.previewStaleSeq;
export function sendStale(seq: number) {
  send({ kind: "preview", seq, stale: true, ok: false, cost: 0, lengthM: 0, mult: 0, issues: [], verts: new Float64Array(0), pts: new Float32Array(0) });
}

// ---------------------------------------------------------------- an edit's follow-up (T-1407)
//
// An edit's state, trips and boarding hour (and, unless it was answered `early`, its answer) wait
// until the previews asked while it was applied are answered, so the ghost waits for the model's
// change only. Nothing but the previews sees the model ahead of its state: questions, demand's
// results and trips from a timer wait for it (T-4272, T-4281), any other message runs it first.
// Short pieces share a task to avoid nested timer delays. Between tasks an eligible edit
// goes ahead (`goesAhead`), the two edits sharing one state.

/** how long an `early` edit's state waits for the ghost the track tool asks on its answer, ms */
export const EARLY_WAIT_MS = 30;
/** What a follow-up's state is, so two edits' can be one: `net`, the renderer's network built again (not for a train
 * count or a name, T-229, T-3803); `name`, a name edit's (the schematic's graph sent again; a full state after all if
 * the drawn pieces are to move to a new anchor); `service`, a train count's (its lead is timed from `at`, when the edit
 * began); `effectiveAt`, the moment it takes effect (T-1071); `trips` sent with it; `early`, taken after the next
 * paint (`ghostFirst`, T-1407); `path`, a stop click, or its undo or redo, sends its route and is answered before trains catch up;
 * `board`, owed services moved lines whose boarding must catch up before trips */
interface StateAsk { net: boolean; name: boolean; service: boolean; effectiveAt?: number; trips: boolean; path: boolean; early: boolean; at: number; board?: boolean }
/** T-3803: an edit in a follow-up that still waits for a world holding it (its answer, or the page's split of an early
 * answer's money, which it reads off the next state it takes), and what to do once one went */
export interface Waiting { shareRows: boolean; owes: () => boolean; worldSent: () => void }
/** `after`: the edits' work after the state (each answers its edit once). `step`: work that can go ahead of the state
 * a few ms a task (the boarding account's lines), true while more is left; previews asked meanwhile are answered
 * between the steps. `job`: the state being built in slices, `rows` the rows it has built. `carry`: an
 * edit came before the state went, so the next edit's follow-up takes this one in (one state for both). `sign`: the newest
 * edit's, by which the page calls the train work off (workers/stopSign.ts); used up once it did. `landings`: how often
 * ground landing began its state again (`sendStateOutside`). */
interface FollowUp { ask: StateAsk; after: () => void; fail: () => void; waiting: Waiting[]; step?: () => boolean; sign?: string; job?: Generator<void, void, void>; rows?: ClockState; carry?: boolean; landings?: number }
export let followUp: FollowUp | null = null;
export let followTimer = 0;
function schedulePiece(f: FollowUp, next: (f: FollowUp) => void, delay = 0) {
  followTimer = setTimeout(() => {
    if (followUp !== f) return;
    // Let queued edits go first unless the head edit needs this state before the queue can advance.
    if (cs.editsQueued > 0 && !resumeQueue) return schedulePiece(f, next);
    next(f);
  }, delay) as unknown as number;
}
const WORKING_MS = 1000;
let workingAt = -Infinity;
/** after a slice of `f`'s work that left more: the next one, and the page told the worker is not stuck, as the questions
 * kept until the state are answered only after the last slice */
function sliceDone(f: FollowUp, next: (f: FollowUp) => void) {
  const now = performance.now();
  if (now - workingAt >= WORKING_MS) {
    workingAt = now;
    send({ kind: "working" });
  }
  schedulePiece(f, next);
}
export function later(ask: StateAsk, after: () => void, fail: () => void, waiting: Waiting | null, waitMs: number, step?: () => boolean, sign?: string) {
  const prev = followUp;
  // T-3803: an edit was just applied, so nothing built before it may go out: a state begun is begun again
  if (prev) { prev.job = undefined; prev.rows = undefined; }
  let f: FollowUp = { ask, after, fail, waiting: waiting ? [waiting] : [], step, sign };
  if (prev?.carry) f = joined(prev, f);
  else runFollowUp("edit");
  // its state, not begun yet, brings what ground still owed
  if (f.ask.net && owedState?.game === game) {
    f.ask.trips ||= owedState.trips;
    owedState = null;
  }
  clearTimeout(followTimer);
  followUp = f;
  schedulePiece(f, stepThenRun, Math.max(1, waitMs));
}
/** two edits' follow-ups as one, the earlier's work first; the state the later one's, but built in full if either needs
 * it and with the trips if either sends them */
function joined(a: FollowUp, b: FollowUp): FollowUp {
  const x = a.ask, y = b.ask;
  return {
    ask: { net: x.net || y.net, name: x.name || y.name, service: x.service || y.service, effectiveAt: y.effectiveAt ?? x.effectiveAt, trips: x.trips || y.trips, path: x.path || y.path, early: y.early, at: Math.min(x.at, y.at), board: x.board || y.board },
    after: () => { a.after(); b.after(); },
    fail: () => { a.fail(); b.fail(); },
    waiting: [...a.waiting, ...b.waiting],
    step: b.step ?? a.step,
    // (the later edit called the earlier's off as it was posted)
    sign: b.sign,
    landings: Math.max(a.landings ?? 0, b.landings ?? 0),
  };
}
/** T-4442/T-7316: the owed train work's pieces, by name for the worker's laps (`owed_piece`, `settle_owed_step`) */
const SETTLE = "settle: rates and departures"; // i18n-ignore: diagnostics, not shown to players
const SETTLE_PIECES = ["settle: services", "settle: weekend copy", SETTLE, "settle: timing"]; // i18n-ignore: diagnostics, not shown to players
/** One piece of the owed train work, whether more is left. The page may call off the settle, once a sign, so the work always
 * comes to its end, also where the edit that called it off is refused. */
function owedStep(f: FollowUp, model: NonNullable<typeof cs.api>): boolean {
  if (!f.sign || SETTLE_PIECES[model.owed_piece()] !== SETTLE || !signsWork()) return model.settle_owed_step();
  const { out, off } = underSign(model, f.sign, () => model.settle_owed_step());
  if (off) f.sign = undefined;
  return out;
}
/** the follow-up's state, its trips, and its edits' work after it, a piece per `next` */
function* followSteps(f: FollowUp): Generator<void, void, void> {
  cs.timing = import.meta.env.DEV ? { tasks: 1 } : {};
  // (from its first edit's apply to its state begun: the queue and the held wait)
  cs.timing.fromApply = performance.now() - f.ask.at;
  const model = cs.api!;
  const a = f.ask, light = !a.net;
  const state = function* (trips: boolean) {
    const check = !light && postCfg.patchMode === "check", landing = landings, price = check ? unbuiltCost(model) : null;
    yield* stateSteps(light, a.effectiveAt, trips, a.early, true, (s, post) => {
      if (f.waiting.some((w) => w.shareRows)) {
        post();
        worldSent(f);
      } else if (landing === landings) f.rows = s;
    }, a.service ? a.at : undefined);
    // (none is wrong with another still to come: one owed, or a burst of road tiles not over yet)
    if (check && !owedState && !roadsLanding() && (landing !== landings || price !== unbuiltCost(model))) console.error("T-8381 check: a state went that was begun before ground landed"); // i18n-ignore: diagnostics, not shown to players
  };
  // The route is ready. Keep the current trips until the new services and boarding agree.
  if (!light && a.path && model.owes_trains()) {
    yield* state(false);
    worldSent(f);
    yield;
  }
  const settleAt = import.meta.env.DEV ? performance.now() : 0;
  cs.piece = "settle";
  if (model.owes()) {
    model.set_now(gameNow());
    while ((cs.piece = SETTLE_PIECES[model.owed_piece()] ?? "settle", owedStep(f, model))) yield;
  }
  if (settleOwed(f)) yield;
  cs.piece = "board";
  if (f.ask.board) {
    if (cs.api!.has_riders()) for (const step = editSteps(false); step();) yield;
    f.ask.board = false;
  }
  if (import.meta.env.DEV) cs.timing.settleWall = performance.now() - settleAt;
  yield* state(a.trips);
  // the schematic reads its names off the world when a graph comes, so the same graph again
  if (light && a.name && postCfg.diagramOn) postDiagram();
  if (a.service && !loadsOwed()) followUpState.serviceEditMs = performance.now() - a.at;
  f.after();
  checkEditInvariants();
}
/** T-4272: the services answered edits owe worked out (`settle_owed`), or what a refused edit, an undo with nothing to take
 * or a trial worked out of them first, taken in as an edit's would be: the trains they bought on the ledger, the drawn
 * lines they moved forgotten (the edit's own `forget` ran before them), and trips with the state, and the boarding
 * account's steps before it, where they could move a running line's trains or moved a line for demand. Whether there
 * were any. */
function settleOwed(f?: FollowUp): boolean {
  const a = cs.api!;
  if (a.owes()) a.set_now(gameNow());
  const any = a.settle_owed();
  bookTrains(a.take_trains_bought());
  if (!any) return false;
  forget();
  a.take_service_moved();
  // T-4514: or a shared stretch's wait they moved past 5 s (a re-spacing that moves no run time)
  const running = a.take_settled_running(), demand = a.take_settled_demand().length > 0 || a.gaps_moved(a.dirty_lines()).length > 0;
  if (demand) scheduleSnapshot("the services edits owed"); // i18n-ignore: diagnostics, not shown to players
  if (f && (running || demand)) f.ask.trips = f.ask.board = true;
  return true;
}
/** T-4272: what answered edits owe worked out now, and what was worked out of it between edits (a reload, the Build tab's
 * quote) taken in, for a save, which then holds no edit without its services and no car off the ledger (autosave waits
 * for them; a game left while an edit waits for its ground does not) */
export function settleOwedNow(): boolean {
  return !!cs.api?.owed_left() && settleOwed(followUp ?? undefined);
}
function followPanic(err: unknown) {
  if (!isPanic(err)) return false;
  panicLater(err, "an edit's state"); // i18n-ignore
  return true;
}

/** A message that reads the model runs the remaining work first. An edit may come between
 * slices outside the message queue (`standAside`). */
export function stepThenRun(f: FollowUp) {
  if (followUp !== f) return;
  try {
    if (lapped("board", () => f.step?.())) return sliceDone(f, stepThenRun);
  } catch (err) {
    if (followPanic(err)) return;
    send({ kind: "error", message: String(err) });
  }
  f.step = undefined;
  pump(f);
}
function jobForTask(f: FollowUp) {
  if (import.meta.env.DEV && f.job) cs.timing.tasks++;
  return f.job ??= followSteps(f);
}
function pump(f: FollowUp) {
  if (followUp !== f) return;
  // (so nothing in the piece runs it again: the trips at its end run a waiting follow-up first)
  followUp = null;
  let done: boolean;
  const job = jobForTask(f), sign = f.sign;
  try {
    done = lapped(() => cs.piece, () => {
      const start = performance.now();
      do {
        if (job.next().done) return true;
        // (called off, the edit that did it goes before the train work begins again)
      } while (!followUp && f.sign === sign && performance.now() - start < STEP_SLICE_MS);
      return false;
    });
  } catch (err) {
    if (followPanic(err)) return f.fail();
    f.job = undefined;
    if (!followUp) followUp = f;
    send({ kind: "error", message: String(err) });
    return queueFollowUp();
  }
  if (done) return stateWent();
  if (followUp) return;
  followUp = f;
  sliceDone(f, pump);
}
/** T-3803: whether edit `m` goes ahead of follow-up `f`'s state, not after it: an edit of the main path that changes no
 * service (a train count's lead is sized to a train count's state, T-1071) when `f` builds the network and its rows can
 * go as a rows state (a network posted at this anchor) */
export function goesAhead(m: ToClock, f: FollowUp): boolean {
  return goesAheadRule(m, { net: f.ask.net, hasPostedNet: !!posted.net, game, isService: isServiceOp });
}
/** T-1071, T-1073: an edit that changes only the service (a train count takes effect a moment ahead); an undo or redo
 * does when the step it takes back was one */
export function isServiceOp(op: EditOp): boolean {
  const t = TRAITS[op.op].service;
  return t === "step" ? cs.api!.step_is_service(op.op === "redo") : !!t;
}
/** T-3803: an edit came before follow-up `f`'s state went: the rows it built (or new ones) go as a rows state when an
 * edit in it waits for a world holding it, that edit's answer after them, and the rest waits for the new edit's
 * follow-up to take it in (`carry`; on its own again if none does) */
export function standAside(f: FollowUp) {
  clearTimeout(followTimer);
  rowsOwed(f);
  f.job = undefined;
  f.rows = undefined;
  f.carry = true;
}
export function rowsOwed(f = followUp) {
  if (cs.api && f?.waiting.some((w) => w.owes()) && sendRows(f.rows)) worldSent(f);
}
function worldSent(f: FollowUp) {
  for (const w of f.waiting) w.worldSent();
  f.waiting = [];
  f.rows = undefined;
}
/** the follow-up's steps and state from the next task, not waiting out its wait */
export function startNow(f: FollowUp) {
  clearTimeout(followTimer);
  schedulePiece(f, stepThenRun);
}
/** each with the game it came in, as a game opened or rebuilt since (queued ahead of them) clears what they set */
type Kept = { m: ToClock; game: number };
let keptMsgs: Kept[] = [];
let onStateWent: ((msgs: Kept[]) => void) | null = null;
export function keepUntilState(m: ToClock) { keptMsgs.push({ m, game }); }
export function dropKeptSuperseded(flushing: ToClock) { keptMsgs = dropSupersededKept(keptMsgs, flushing); }
/** T-4281: work that needs a waiting follow-up's state before it (trips are drawn on the runs of the state before them),
 * done once none waits instead of running that state whole; dropped if another game opened meanwhile or the model is
 * down, and a panic in it recovered, as a message's (T-4297) */
let afterState: (() => void)[] = [];
export function whenNoneWaits(fn: () => void) { afterState.push(fn); }
async function guardedAfter(fn: () => void, g: number) {
  if (g !== game || !cs.api) return;
  try { lapped("after state", fn); } catch (err) { // i18n-ignore: diagnostics, not shown to players
    if (isPanic(err)) await recover(err, "trips after an edit's state", MODEL_RESTORED); // i18n-ignore
    else send({ kind: "error", message: String(err) });
  }
}
/** `cb` takes the kept messages once no follow-up waits (into the message queue, in order, each dropped there if its
 * game is gone) */
export function whenStateWent(cb: (msgs: Kept[]) => void) { onStateWent = cb; }
// A crossover edit must keep its place ahead of a later undo. Only the head of the message queue can wait here.
let resumeQueue: (() => void) | undefined;
export function waitForState() {
  return new Promise<void>((resolve) => { resumeQueue = resolve; });
}
function resume() {
  resumeQueue?.();
  resumeQueue = undefined;
}
function stateWent() {
  if (followUp) return;
  resume();
  if (afterState.length) {
    const fs = afterState, g = game;
    afterState = [];
    // (each in the message queue, as the kept messages after them, so an edit queued meanwhile still goes first)
    for (const fn of fs) cs.messages = cs.messages.then(() => guardedAfter(fn, g)).catch((err) => send({ kind: "error", message: String(err) }));
  }
  if (!keptMsgs.length) return;
  const msgs = keptMsgs;
  keptMsgs = [];
  onStateWent?.(msgs);
}
/** the waiting follow-up, now (what is left of its state, when it has started); one that throws answers its edits as
 * failed */
export function runFollowUp(why: string) {
  clearTimeout(followTimer);
  const f = followUp;
  followUp = null;
  if (!f) return;
  // (run whole, its train work can't be called off, or edits made without a pause would hold the trains back for good)
  f.sign = undefined;
  const t0 = performance.now();
  try {
    const g = jobForTask(f);
    while (!g.next().done);
  } catch (err) { f.fail(); throw err; } finally {
    const k = "forced:" + why;
    forcedRuns[k] = (forcedRuns[k] ?? 0) + performance.now() - t0;
    stateWent();
  }
}
/** T-4281: the follow-ups run whole in one block since the last edit came, ms by what ran each ("forced:" and a message's
 * kind, a question's `what`, "trips", "edit", "outside"): what that edit waited behind in the worker, in its answer's `ms` */
let forcedRuns: Record<string, number> = {};
export function takeForced(): Record<string, number> {
  const f = forcedRuns;
  forcedRuns = {};
  return f;
}
/** the follow-up into the message queue; a failure there never leaves the queue rejected, which
 * would skip the next message (and an edit's answer with it) */
function queueFollowUp() {
  // The waiting edit will retry the failed follow-up itself before applying.
  if (resumeQueue) return resume();
  cs.messages = cs.messages.then(() => guardedFollowUp("again")).catch((err) => send({ kind: "error", message: String(err) }));
}
export async function guardedFollowUp(why: string) {
  try { runFollowUp(why); } catch (err) {
    if (isPanic(err)) await recover(err, "an edit's state", MODEL_RESTORED); // i18n-ignore
    else send({ kind: "error", message: String(err) });
  }
}
/** ground landings that repriced the network, for `?patch=check` */
let landings = 0;
/** the game whose ground asked for a state after the waiting follow-up's, and whether trips change with it */
let owedState: { game: number; trips: boolean } | null = null;
/** A full state for a change from outside the message queue (ground, water or streets landed and repriced the network);
 * `trips`: it timed lines again. T-8381: it is asked for, never built here, except while a message is handled
 * (`landingState`). A state begun is begun again, or goes out with the change's own still owed. */
export function sendStateOutside(trips = false) {
  // (a game being opened, or built again after a panic, sends its own state once it is in)
  if (cs.midLoad || saves.rebuilding) return;
  landings++;
  const f = followUp;
  const how = landingState({ handling: cs.handling, waiting: f && { net: f.ask.net, landings: f.job ? f.landings ?? 0 : 0 }, trips });
  if (how === "whole") return wholeStateNow(f);
  if (!f) return later({ net: true, name: false, service: false, trips: true, path: false, early: false, at: performance.now() }, () => {}, () => {}, null, 0);
  // (rows from before the change never go ahead of an edit: `rowsOwed` builds new ones)
  f.rows = undefined;
  if (how !== "owe") {
    f.landings = (f.landings ?? 0) + 1;
    f.job = undefined;
    startNow(f);
  }
  if (how === "join") f.ask.trips ||= trips;
  else {
    const owed = owedState?.game === game ? owedState : null;
    owedState = { game, trips: trips || !!owed?.trips };
    // (asked again, not built: a follow-up may wait again by then; `later` takes the mark where its state brings it)
    if (!owed) whenNoneWaits(() => {
      const o = owedState;
      if (o?.game !== game) return;
      owedState = null;
      sendStateOutside(o.trips);
    });
  }
}
/** T-3803: a waiting follow-up goes first, so an edit's own state and answer come before this one (the page splits a paid
 * edit's charge between the world before its state and the one with it). */
function wholeStateNow(f: FollowUp | null) {
  owedState = null;
  if (f) {
    f.job = undefined;
    f.rows = undefined;
    try { runFollowUp("outside"); } catch (err) {
      if (followPanic(err)) return;
      send({ kind: "error", message: String(err) });
    }
  }
  sendState();
}
/** a model rebuilt: the follow-up is dropped (the rebuild posts its own state), its edit answered as failed */
export function dropFollowUp() {
  clearTimeout(followTimer);
  const f = followUp;
  followUp = null;
  f?.fail();
  stateWent();
}
