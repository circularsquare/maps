// An edit's follow-up queue, and the previews the main thread no longer wants (T-2374).

import { TRAITS } from "./editTraits";
import type { ClockState, EditOp, ToClock } from "./protocol";
import { dropSupersededKept, goesAheadRule, holdCapped, holdLimitMs, isPreview, jumpsAhead, passesFollowUp, waitsFollowUp, waitsGroundBeforeQueue } from "./clockFollowUpOrder";
import { forget, game, mainState, sendRows, sendState, stateSteps } from "./clockMain";
import { isPanic, MODEL_RESTORED, panicState, recover } from "./clockPanic";
import { postCfg, postDiagram, posted } from "./clockPost";
import { cs, gameNow, lapped, send } from "./clockState";
import { editSteps, loadsOwed, scheduleSnapshot } from "./clockDemand";
import { bookTrains } from "./clockMoney";
import { checkEditInvariants } from "./clockInvariants";

export { holdCapped, holdLimitMs, isPreview, jumpsAhead, passesFollowUp, waitsFollowUp, waitsGroundBeforeQueue };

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
// T-3803: its state is built a piece a task, and an edit that comes between the pieces goes ahead
// (`goesAhead`), the two edits sharing one state.

/** how long an `early` edit's state waits for the ghost the track tool asks on its answer, ms */
export const EARLY_WAIT_MS = 30;
/** T-3803: an edit this long after a follow-up's first edit neither joins it nor goes ahead of it, so its state still
 * comes at least this often however quickly edits keep coming, ms */
export const HOLD_MS = 5000;
/** What a follow-up's state is, so two edits' can be one: `net`, the renderer's network built again (not for a train
 * count or a name, T-229, T-3803); `name`, a name edit's (the schematic's graph sent again; a full state after all if
 * the drawn pieces are to move to a new anchor); `service`, a train count's (its lead is timed from `at`, when the edit
 * began); `effectiveAt`, the moment it takes effect (T-1071); `trips` sent with it; `early`, taken after the next
 * paint (`ghostFirst`, T-1407); `board`, owed services that moved lines were worked out (T-4272: here, by `standAside`,
 * by the stop clicks' rows or by a save), so the boarding account's lines they moved are stepped before the state */
interface StateAsk { net: boolean; name: boolean; service: boolean; effectiveAt?: number; trips: boolean; early: boolean; at: number; board?: boolean }
/** T-3803: an edit in a follow-up that still waits for a world holding it (its answer, or the page's split of an early
 * answer's money, which it reads off the next state it takes), and what to do once one went */
export interface Waiting { owes: () => boolean; worldSent: () => void }
/** `after`: the edits' work after the state (each answers its edit once). `step`: work that can go ahead of the state
 * a few ms a task (the boarding account's lines), true while more is left; previews asked meanwhile are answered
 * between the steps. `job`: the state being built a piece a task (T-3803), `rows` the rows it has built. `carry`: an
 * edit came before the state went, so the next edit's follow-up takes this one in (one state for both). */
interface FollowUp { ask: StateAsk; after: () => void; fail: () => void; waiting: Waiting[]; step?: () => boolean; job?: Generator<void, void, void>; rows?: ClockState; carry?: boolean }
export let followUp: FollowUp | null = null;
export let followTimer = 0;
export function later(ask: StateAsk, after: () => void, fail: () => void, waiting: Waiting | null, waitMs: number, step?: () => boolean) {
  const prev = followUp;
  // T-3803: an edit was just applied, so nothing built before it may go out: a state begun is begun again
  if (prev) { prev.job = undefined; prev.rows = undefined; }
  let f: FollowUp = { ask, after, fail, waiting: waiting ? [waiting] : [], step };
  if (prev?.carry) f = joined(prev, f);
  else runFollowUp("edit");
  clearTimeout(followTimer);
  followUp = f;
  followTimer = setTimeout(() => stepThenRun(f), Math.max(1, waitMs)) as unknown as number;
}
/** two edits' follow-ups as one, the earlier's work first; the state the later one's, but built in full if either needs
 * it and with the trips if either sends them */
function joined(a: FollowUp, b: FollowUp): FollowUp {
  const x = a.ask, y = b.ask;
  return {
    ask: { net: x.net || y.net, name: x.name || y.name, service: x.service || y.service, effectiveAt: y.effectiveAt ?? x.effectiveAt, trips: x.trips || y.trips, early: y.early, at: Math.min(x.at, y.at), board: x.board || y.board },
    after: () => { a.after(); b.after(); },
    fail: () => { a.fail(); b.fail(); },
    waiting: [...a.waiting, ...b.waiting],
    step: b.step ?? a.step,
  };
}
/** T-4442: the owed train work's pieces, by name for the worker's laps (`owed_piece`, `settle_owed_step`) */
const SETTLE_PIECES = ["settle: trains noted", "settle: services", "settle: weekend copy", "settle: rates and departures", "settle: timing"]; // i18n-ignore: diagnostics, not shown to players
/** the follow-up's state, its trips, and its edits' work after it, a piece per `next` */
function* followSteps(f: FollowUp): Generator<void, void, void> {
  cs.timing = {};
  // (from its first edit's apply to its state begun: the queue and the held wait)
  cs.timing.fromApply = performance.now() - f.ask.at;
  // T-4272: the services stations and deletes answered from what they touch owe, a piece of their own before the state
  // reads them (an edit coming after it goes ahead of the rest), then the boarding account's lines they moved, a few a
  // piece, as an edit's are before its state (`editSteps`), whichever path worked them out (`board`; kept until the
  // steps end, as an edit between them begins this again)
  // T-4442: the owed train work itself in pieces (the trains running noted, the weekdays' services, their weekend copy,
  // the settle and placing, the timing), so a click can come between them: it is owed with the work, which begins again
  // over both
  const model = cs.api!;
  cs.piece = "settle";
  if (model.owes()) {
    model.set_now(gameNow());
    while ((cs.piece = SETTLE_PIECES[model.owed_piece()] ?? "settle", model.settle_owed_step())) yield;
  }
  if (settleOwed(f)) yield;
  cs.piece = "board";
  if (f.ask.board) {
    if (cs.api!.has_riders()) for (const step = editSteps(false); step();) yield;
    f.ask.board = false;
  }
  const a = f.ask, light = !a.net && !(a.name && mainState.shiftFrom);
  yield* stateSteps(light, a.effectiveAt, a.trips, a.early, true, (s) => { f.rows = s; }, a.service ? a.at : undefined);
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
/** a follow-up's steps a task each, then its state a piece a task (T-3803), outside the message queue: a message
 * that reads the model runs what is left of it first, and an edit may come between the pieces (`standAside`) */
export function stepThenRun(f: FollowUp) {
  if (followUp !== f) return;
  try {
    if (lapped("board", () => f.step?.())) { followTimer = setTimeout(() => stepThenRun(f), 0) as unknown as number; return; }
  } catch (err) {
    // a step that throws ends the stepping, never the follow-up: its run (which meets a panic
    // again) still answers the edit
    if (!isPanic(err)) send({ kind: "error", message: String(err) });
  }
  f.step = undefined;
  f.job ??= followSteps(f);
  pump(f);
}
/** one piece of the follow-up's state, the next a task later */
function pump(f: FollowUp) {
  if (followUp !== f || !f.job) return;
  // (so nothing in the piece runs it again: the trips at its end run a waiting follow-up first)
  followUp = null;
  let done: boolean | undefined;
  const job = f.job;
  try { done = lapped(() => cs.piece, () => job.next().done); } catch (err) {
    // the whole follow-up again in the message queue, which meets a panic again and recovers there
    f.job = undefined;
    if (!followUp) followUp = f;
    if (!isPanic(err)) send({ kind: "error", message: String(err) });
    return queueFollowUp();
  }
  if (done) return stateWent();
  if (followUp) return;
  followUp = f;
  followTimer = setTimeout(() => pump(f), 0) as unknown as number;
}
/** T-3803: whether edit `m` goes ahead of follow-up `f`'s state, not after it: an edit of the main path that changes no
 * service (a train count's lead is sized to a train count's state, T-1071) when `f` builds the network and its rows can
 * go as a rows state (a network posted, no anchor move pending) */
export function goesAhead(m: ToClock, f: FollowUp): boolean {
  return goesAheadRule(m, { net: f.ask.net, hasPostedNet: !!posted.net, hasShift: !!mainState.shiftFrom, game, isService: isServiceOp });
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
  if (f.waiting.some((w) => w.owes())) {
    // T-4272: these rows answer an edit, so they hold what answered edits owe (one whose map had no patch waits for its
    // world); rows already built came after them
    if (!f.rows) settleOwed(f);
    sendRows(f.rows);
    for (const w of f.waiting) w.worldSent();
  }
  f.waiting = [];
  f.job = undefined;
  f.rows = undefined;
  f.carry = true;
}
/** the follow-up's steps and state from the next task, not waiting out its wait */
export function startNow(f: FollowUp) {
  clearTimeout(followTimer);
  followTimer = setTimeout(() => stepThenRun(f), 0) as unknown as number;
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
  if (g !== game || panicState.modelDown) return;
  try { lapped("after state", fn); } catch (err) { // i18n-ignore: diagnostics, not shown to players
    if (isPanic(err)) await recover(err, "trips after an edit's state", MODEL_RESTORED, performance.now()); // i18n-ignore
    else send({ kind: "error", message: String(err) });
  }
}
/** `cb` takes the kept messages once no follow-up waits (into the message queue, in order, each dropped there if its
 * game is gone) */
export function whenStateWent(cb: (msgs: Kept[]) => void) { onStateWent = cb; }
function stateWent() {
  if (followUp) return;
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
  const t0 = performance.now();
  try {
    const g = (f.job ??= followSteps(f));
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
  cs.messages = cs.messages.then(() => guardedFollowUp("again")).catch((err) => send({ kind: "error", message: String(err) }));
}
export async function guardedFollowUp(why: string) {
  try { runFollowUp(why); } catch (err) {
    if (isPanic(err)) await recover(err, "an edit's state", MODEL_RESTORED, performance.now()); // i18n-ignore
    else send({ kind: "error", message: String(err) });
  }
}
/** A full state sent outside the message queue (ground or streets fetched, a quote that moved). T-3803: as for trips,
 * a waiting follow-up goes first, so an edit's own state and answer come before it (the page splits a paid edit's
 * charge between the world before its state and the one with it). A state begun is begun again, so none goes out after
 * this one built from rows older than it. */
export function sendStateOutside() {
  const f = followUp;
  if (f) {
    f.job = undefined;
    f.rows = undefined;
    void guardedFollowUp("outside");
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
