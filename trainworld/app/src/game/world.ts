// The newest world snapshot, and the edits the UI can ask for.
//
// `world` is read-only for the UI: components read it, never mutate it. It is replaced each time
// the clock worker sends a new state (workers/clockClient.ts). Edits go to the worker as ops
// (workers/protocol.ts); a refused edit puts its reasons, in plain words, in `notice`.

import { t } from "../i18n";
import { editTrace, trace, tracing } from "./freezeTrace";
import { signal, type Signal } from "@preact/signals";
import type { CrossoverOffer, EditOp } from "../workers/protocol";
import { TRAITS } from "../workers/editTraits";
import { breakDeleteRun } from "./deleteHint";
import type { EditAnswer } from "../workers/clockClient";
import { describeIssues, refusalSpec, type Buys } from "./issues";
import { money } from "./format";
import { vehicleOf, type Vehicle } from "./vehicle";
import { tidyNodes, type FareNode } from "./fareCurve";
import { pendingMoves } from "./trainMove";
import { noteEdit } from "./editCap";
import { asRun, sendingRun } from "./pending";
import type { LineId, LineStats, WorldView } from "./types";
import { loopHalves, MAX_TYPED_VEHICLES } from "./types";
import { linesAtMap, linesById } from "./stops";

export { busStopsById, KEEP_M, lineIndicesAt, linesAtMap, linesById, linesByNum, namedBusStops, namedKeeps, stationNames, stationsById, stationsByNum, stopLabel, stopsById } from "./stops";

export const world = signal<WorldView | null>(null);
/** T-3159: the world just set is a stop click's rows alone (`ClockState.rows`); the network it goes with comes later */
export const worldIsRows = { value: false };
/** T-3297: the game's running side, false where trains and trams keep left (`ClockState.rightHand`) */
export const rightHand = signal(true);
/** T-8405: the side buses keep to, `rightHand` but in some games from a real network (`ClockState.busRightHand`) */
export const busRightHand = signal(true);
/** T-4774: the game has a piece of 3 or more tracks (`ClockState.wide`): the station bar shows its track count */
export const wideTrack = signal(false);
/** T-3297: the last side switch (ui/SideSwitch.tsx): the side it went to, and its sites as the sim gives them (`kind`
 * as `FLIP_*`, `id` the edge, line or node); null in a game not switched since it opened */
export const flipSites = signal<{ right: boolean; sites: { kind: number; id: number }[] } | null>(null);
/** A short message for the player: why an edit was refused, what a construct cost. */
type Notice = { text: string; bad: boolean; at: number; issueNodes?: number[] };
export const notice = signal<Notice | null>(null);

let sink: ((op: EditOp, early?: boolean | "rows" | "click", game?: number) => Promise<EditAnswer>) | null = null;
/** workers/clockClient.ts hands over its edit function. */
export function setEditSink(f: (op: EditOp, early?: boolean | "rows" | "click", game?: number) => Promise<EditAnswer>) {
  sink = f;
}
let editContext: (() => { editingLine: number | null; game: number }) | null = null;
/** workers/clockClient.ts supplies the line currently in Edit stops and the game stamp (T-5049). */
export function setEditContext(f: () => { editingLine: number | null; game: number }) {
  editContext = f;
}
let crossoverOfferHandler: ((offer: CrossoverOffer, accept: () => Promise<EditAnswer>, decline?: () => void) => void) | null = null;
/** workers/clockClient.ts supplies the "Build crossovers" modal + preview handler (T-5054 / T-5055). */
export function setCrossoverOfferHandler(f: (offer: CrossoverOffer, accept: () => Promise<EditAnswer>, decline?: () => void) => void) {
  crossoverOfferHandler = f;
}
/** Stop/route edits whose success supersedes any prior error notice in `ToolNotes` (T-5181). */
const CLEAR_BAD_OPS = new Set<EditOp["op"]>([
  "busHandStop", "acceptCrossoverOffer", "finalizeLineCrossovers",
]);

/** T-1659: told of every refusal (map/buildSound.ts plays the knock). */
let onRefuse: (() => void) | null = null;
export function setRefuseHook(f: () => void) {
  onRefuse = f;
}

/** The refusal knock alone (T-1844): a step the controls refused for a limit, with nothing to explain. */
export function knock() {
  onRefuse?.();
}

/** T-5237: every notice said, newest last, as checks read it (`tw.noticeLog`): a probe that looks after a notice's
 * 7 s still finds it */
export const noticeLog: Notice[] = [];

export function say(text: string, bad = false, issueNodes?: number[]) {
  if (bad) onRefuse?.();
  notice.value = { text, bad, at: performance.now(), issueNodes };
  noticeLog.push(notice.value);
  if (noticeLog.length > 50) noticeLog.shift();
}

/** Clear a stale error notice (e.g. once a stop edit succeeds or the player leaves Edit stops, T-5181). */
export function clearBadNotice() {
  if (notice.peek()?.bad) notice.value = null;
}

/** Edits sent other than fares, undo and redo: a fare change is the last action while this holds
 * still (T-1130, game/fareUndo.ts). */
export const editsSent = signal(0);

/** Moves once the world holds an edit that can bring back track, stations or lines the player did not just build. */
export const broughtBack = signal(0);
const BRINGS_BACK: ReadonlySet<EditOp["op"]> = new Set(["undo", "redo", "pasteClip"]);

/** Told of every edit the worker accepted, with its answer (map/buildSound.ts, T-1683): the sounds of
 * a construct or an upgrade play here, so a refusal for want of cash is heard as the knock alone. */
let afterEdit: ((op: EditOp, a: EditAnswer) => void) | null = null;
export function setAfterEdit(f: (op: EditOp, a: EditAnswer) => void) {
  afterEdit = f;
}

/** T-3731: the line tool's stop clicks, each sent once the one before is answered (it reads the stops that one
 * left), but a plain click (`sendStopEdit`, T-4114). A click is kept when stop editing ends; only a game loaded since
 * drops it. */
let stopQueue: Promise<void> = Promise.resolve();
/** stop clicks made and not yet answered */
export const stopsQueued = signal(0);
/** when the queue last moved (a click made into an empty queue, or one answered) */
let stopsMoved = 0;
/** a waiter gives up on clicks that have had no answer for this long, ms (a worker that never answers holds nothing
 * for ever; clockClient's `stopOut` is as long) */
const STOPS_GIVE_UP_MS = 10000;
export function queueStopEdit(f: () => Promise<void>): Promise<void> {
  if (stopsQueued.peek() === 0) stopsMoved = performance.now();
  stopsQueued.value++;
  chained++;
  const undoes = undoing;
  const p = stopQueue.then(() => undoes).then(f).finally(() => { chained--; stopsQueued.value--; stopsMoved = performance.now(); });
  stopQueue = p.catch(() => {});
  return p;
}
/** queued stop edits not yet answered (`queueStopEdit`) */
let chained = 0;
/** The undos and redos not yet answered, and how many of them still wait for the clicks made before them. */
let undoing: Promise<unknown> = Promise.resolve(), undosWaiting = 0;
/** T-4114: a plain stop click (`toggleStop`, which the worker reads against the stops it holds), sent at once, not after
 * the clicks still out; edits queued after it wait for it as for the others. Behind a queued edit, or an undo that waits, it
 * keeps its place. */
export function sendStopEdit(f: () => Promise<void>): Promise<void> {
  if (chained > 0 || undosWaiting > 0) return queueStopEdit(f);
  if (stopsQueued.peek() === 0) stopsMoved = performance.now();
  stopsQueued.value++;
  const p = f().finally(() => { stopsQueued.value--; stopsMoved = performance.now(); });
  const was = stopQueue;
  stopQueue = Promise.all([was, p.catch(() => {})]).then(() => {});
  return p;
}
const stopsStuck = () => performance.now() - stopsMoved >= STOPS_GIVE_UP_MS;
/** Resolves once every stop click made so far is answered (at once when none is out), or when none has been answered
 * for `STOPS_GIVE_UP_MS`. */
export async function afterStopEdits(): Promise<void> {
  let out = stopsQueued.peek() > 0;
  const sent = stopQueue.then(() => { out = false; });
  while (out && !stopsStuck()) {
    await Promise.race([sent, new Promise((r) => setTimeout(r, STOPS_GIVE_UP_MS - (performance.now() - stopsMoved)))]);
  }
}

/** T-4214: whether a map click waits for the map or is being carried out (map/toolWait.ts) */
let clicksBusy: () => boolean = () => false;
let clickWaiters: (() => void)[] = [];
/** a waiter gives up on the clicks after this long, ms (a click waits for the map at most 5 s, then for its edit's answer) */
const CLICKS_GIVE_UP_MS = 10000;
export function setClicksBusy(f: () => boolean) { clicksBusy = f; }
/** map/toolWait.ts: the clicks moved on */
export function clicksMoved() {
  if (!clickWaiters.length || clicksBusy()) return;
  const w = clickWaiters;
  clickWaiters = [];
  for (const f of w) f();
}
function afterClicks(): Promise<unknown> {
  return Promise.race([new Promise<void>((r) => clickWaiters.push(r)), new Promise((r) => setTimeout(r, CLICKS_GIVE_UP_MS))]);
}

/** T-3731: an undo or redo takes back the last stop click shown, so it waits for the clicks still out; T-4214: and before
 * that for the map clicks waiting for the map or being carried out. A stop edit queued after it names a place on the line it
 * leaves, so that one waits until the undo calls what this gives. */
async function undoTurn(): Promise<() => void> {
  if (clicksBusy()) await afterClicks();
  let done = () => {};
  undoing = Promise.all([undoing, new Promise<void>((r) => (done = r))]);
  undosWaiting++;
  await afterStopEdits().finally(() => undosWaiting--);
  return done;
}

/** Send an edit; a refusal is explained in `notice`. Resolves with the answer either way. `silent`:
 * its sound was played already (the click that sent it, or the one sound of a run of edits). `game`: the game stamp
 * (clockClient `gameStamp`) of an edit sent later than it was made, a queued stop edit's: refused under another. */
export async function edit(op: EditOp, quiet = false, silent = false, early: boolean | "rows" | "click" = false, game?: number): Promise<EditAnswer> {
  if (tracing()) {
    const snapshot = world.peek();
    trace("edit-click", { edit: editTrace(op), version: snapshot?.version,
      lines: snapshot?.save.lines.length, stations: snapshot?.save.stations.length,
      lineStops: "line" in op ? snapshot?.save.lines.find((l) => l.num === op.line)?.stops.slice(0, 256) : undefined });
  }
  breakDeleteRun();
  if (op.op === "stationProps" && world.peek()?.nodes.get(op.node)?.platform === op.platform) silent = true;
  // T-4311: an undo that waits is still sent as the track run that asked (`asRun`)
  const run = sendingRun();
  if (op.op !== "undo" && op.op !== "redo") return sendEdit(op, quiet, silent, early, game, run);
  pendingMoves.value = [];
  const undone = await undoTurn();
  try { return await sendEdit(op, quiet, silent, early, game, run); } finally { undone(); }
}

async function sendEdit(op: EditOp, quiet: boolean, silent: boolean, early: boolean | "rows" | "click", game: number | undefined, run: ReturnType<typeof sendingRun>): Promise<EditAnswer> {
  if (!sink) return { ok: false, issues: [], charge: 0 };
  noteEdit(op, world.peek());
  if (op.op !== "fares" && op.op !== "border" && op.op !== "undo" && op.op !== "redo") editsSent.value++;
  // `early` (T-1407): the answer may come before `world` holds the edit (`a.early`); "rows" (T-2766, a stop click):
  // the answer comes with `world` holding the edit, its network a moment later; "click" (T-4214, a station or a delete
  // clicked on the map): the answer may come once the map the tools pick on holds it (map/clickMap.ts), before `world`
  const ctxBefore = editContext?.();
  const stamp = game ?? ctxBefore?.game;
  const a = await asRun(run, () => sink!(op, early, game));
  if (a.ok && BRINGS_BACK.has(op.op)) broughtBack.value++;
  const wantFinalize = a.ok && early !== "rows" && TRAITS[op.op].lineStops && "line" in op && typeof op.line === "number";
  const shouldFinalizeOutside = () => {
    if (!wantFinalize) return false;
    const ctx = editContext?.();
    const lineId = (op as { line: number }).line;
    return !!(ctx && ctxBefore?.editingLine !== lineId && ctx.editingLine !== lineId && (stamp === undefined || ctx.game === stamp));
  };
  if (a.crossoverOffer && (!a.ok || (a.crossoverOffer.savedS ?? 0) > 0)) {
    clearBadNotice();
    const offer = a.crossoverOffer;
    if (a.ok && !silent) afterEdit?.(op, a);
    // Defer outside-Edit-stops finalization until after the player answers so `finalizeLineCrossovers` cannot clear the pending offer.
    const finalizeAfter = shouldFinalizeOutside();
    const finalizeNow = () => {
      const ctx = editContext?.();
      if (ctx && ctx.editingLine !== offer.line && (stamp === undefined || ctx.game === stamp)) {
        return edit({ op: "finalizeLineCrossovers", line: offer.line }, false, false, false, ctx.game);
      }
      return undefined;
    };
    crossoverOfferHandler?.(
      offer,
      async () => {
        const res = await edit({ op: "acceptCrossoverOffer" }, quiet, silent, false, stamp);
        if (res.ok && finalizeAfter) await finalizeNow();
        return res;
      },
      finalizeAfter ? () => { void finalizeNow(); } : undefined,
    );
  } else if (op.op === "finalizeLineCrossovers" && a.crossovers) {
    if (!quiet) {
      if (a.crossovers.unpaid > 0) say(t("crossovers.notEnoughMoney", { count: a.crossovers.unpaid, price: money(a.crossovers.unpaidCost * 1e6) }), true);
      else if (a.ok && a.crossovers.built > 0) say(t("crossovers.built", { count: a.crossovers.built, price: money(a.crossovers.cost * 1e6) }));
      else if (a.ok) clearBadNotice();
    }
    if (a.ok && !silent) afterEdit?.(op, a);
  } else if (!a.ok && !quiet && a.issues.length) {
    const empty = op.op === "constructAll" && a.issues.length === 1 && a.issues[0] === "NothingToConstruct";
    if (!empty) say(refusalText(op, a.issues), true, a.issueNodes);
  } else if (a.ok) {
    if (TRAITS[op.op].lineStops || CLEAR_BAD_OPS.has(op.op)) clearBadNotice();
    if (!silent) afterEdit?.(op, a);
  }
  // T-5237: never quiet, as `quiet` is the edit's own refusal, which its caller words: the crossovers this builds and
  // charges for are news to that caller too (a stop dragged in the line panel built them without a word)
  if (!a.crossoverOffer && shouldFinalizeOutside()) {
    const ctx = editContext?.();
    if (ctx) await edit({ op: "finalizeLineCrossovers", line: (op as { line: number }).line }, false, false, false, ctx.game);
  }
  return a;
}

/** A refused edit's issues in plain words, as its notice says them (T-5237: and a tag at the pointer). */
export function refusalText(op: EditOp, issues: string[]): string {
  return describeIssues(issues, buysOf(op), false, refusalSpec(op));
}

/** What a refused-for-money edit would have paid for: line edits cost vehicles only, track edits construction. An edit
 * that names no line names no vehicle. */
function buysOf(op: EditOp): Buys | undefined {
  const buys = TRAITS[op.op].buys, line = (op as { line?: number }).line ?? (op as { lines?: number[] }).lines?.[0];
  return buys !== "trains" ? buys : line === undefined ? undefined : lineVehicle(line);
}

const num = (id: LineId) => Number(id);

/** What a line runs, by its id or number (a train where it is unknown), for words that name its vehicle. */
export const lineVehicle = (line: LineId | number): Vehicle => { const st = world.peek()?.lineStats[String(line)]; return st ? vehicleOf(st) : "train"; };

// ---- T-3521: weekend trains (`RowFigs.weekend`): a percent of the weekdays' or counts set by
// hand; the sim settles weekends on the track on their own and buys what the busier kind of day needs.

/** The percents a line's weekends may run at, and the step (sim params.rs `WEEKEND_SHARE_MIN`). */
export const WEEKEND_SHARE_MIN = 10, WEEKEND_SHARE_MAX = 200, WEEKEND_SHARE_STEP = 5;

/** A weekday count at a percent: rounded up (sim world.rs `weekend_counts`). */
export const weekendCount = (n: number, share: number) => Math.ceil((n * share) / 100 - 1e-9);

/** A weekday headway at a weekend percent, to a whole minute from a minute up, and at 100% or under never
 * shorter than the weekdays' (sim `weekend_headway`); never under the floor over round trip `trip`, as
 * its trains are counted. */
export function weekendHeadwayAt(headwayS: number, share: number, trip: number): number {
  if (!(headwayS > 0) || !(share > 0)) return 0;
  const raw = Math.floor((headwayS * 100) / share);
  const tidy = raw >= 60 ? Math.floor(raw / 60) * 60 : Math.max(1, raw);
  return Math.max(headwayFloor(trip), share <= 100 ? Math.max(tidy, headwayS) : tidy);
}

/** Where a weekend headway step (`stepRowWeekendHeadway`) goes from `n` trains: the count and the
 * headway it was stepped to (0 none); null where it cannot step. `dir`'s size is minutes a step, as
 * the weekdays' (Shift, Ctrl). It steps from `shown`, the headway the row shows (the rate settled
 * for weekends, which held trains make longer than the round trip over the count): from the shorter
 * one, + could land below what is shown and read backwards. `least`: as `nextHeadway`'s. */
export function restHeadwayStep(n: number, dir: number, trip: number, loop: boolean, shown: number, least: number): { to: number; h: number } | null {
  if (!(trip > 0) || dir === 0) return null;
  const up = dir > 0;
  const now = shown > 0 ? shown : n > 0 ? trip / n : 0;
  // past the longest headway is no service; at the shortest, minus has nowhere to go
  if (up && now >= HEADWAY_MAX_S) return n > 0 ? { to: 0, h: 0 } : null;
  const h = nextHeadway(now, Math.sign(dir), trip, Math.abs(dir), least);
  // (the shown headway comes from a rate, so it can be a hair off the whole seconds it was set to)
  if (!Number.isFinite(h) || Math.abs(h - now) < 0.5) return null;
  return { to: autoTrainsFor(trip, h, loop), h };
}

/** Run every line's weekends at `share` percent of its weekdays, counts set by hand dropped: one
 * undoable edit. */
export function setWeekendShareAll(share: number): void {
  const s = Math.max(WEEKEND_SHARE_MIN, Math.min(WEEKEND_SHARE_MAX, Math.round(share)));
  void edit({ op: "weekendShareAll", share: s });
}

export { MAX_TYPED_VEHICLES } from "./types";

/** The step of a line's train count: 2 on a loop run both ways, whose trains are half each way (T-798). */
export function trainStep(id: LineId): number {
  const st = world.value?.lineStats[id];
  return st && loopHalves(st) ? 2 : 1;
}

/** The last raise the cash didn't cover: its rows and the cash it needs, US$M. */
export const refusedRaise = signal<{ id: LineId; levs: boolean[]; at: number; need: number } | null>(null);

function noteRefusal(id: LineId, sent: number[], had: readonly number[] | null | undefined, need: number) {
  refusedRaise.value = { id, levs: sent.map((v, i) => v !== had?.[i]), at: performance.now(), need };
}

function noteAnswer(id: LineId, a: EditAnswer, sent: number[], had: readonly number[] | null | undefined) {
  if (a.ok) {
    if (refusedRaise.peek()?.id === id) refusedRaise.value = null;
    return;
  }
  const issue = a.issues.find((k) => k.startsWith("Money:"));
  if (issue) noteRefusal(id, sent, had, Number(issue.split(":")[1]));
}

/** Shows a line's value in `pending` at once and sends it with `send`, one edit in flight per line:
 * a value set meanwhile waits and goes when the edit lands, only the newest. `send` says whether
 * the edit was accepted; a refusal drops what waited and the line goes back to the
 * world's value. */
function folded<V>(pending: Signal<ReadonlyMap<LineId, V>>, send: (id: LineId, v: V) => Promise<boolean>): (id: LineId, v: V) => void {
  const jobs = new Map<LineId, { busy: boolean; next: { v: V } | null }>();
  return (id, v) => {
    const p = new Map(pending.peek());
    p.set(id, v);
    pending.value = p;
    const job = jobs.get(id) ?? { busy: false, next: null };
    jobs.set(id, job);
    job.next = { v };
    if (job.busy) return;
    void (async () => {
      job.busy = true;
      while (job.next) {
        const { v } = job.next;
        job.next = null;
        if (!(await send(id, v))) job.next = null;
      }
      job.busy = false;
      jobs.delete(id);
      // the world now holds the last value sent (or, refused, the one before it)
      const q = new Map(pending.peek());
      q.delete(id);
      pending.value = q;
    })();
  };
}

/** T-1797: what new train counts for a line cost beyond the cash, US$M, or null when the cash
 * covers them (game/money.ts sets it; the worker applies the same rule when it gets the edit). */
let trainBuyCheck: ((id: LineId, trains: readonly number[]) => { need: number; have: number } | null) | null = null;
export function setTrainBuyCheck(f: typeof trainBuyCheck) {
  trainBuyCheck = f;
}

/** T-1844: the same for cars a longer train needs: the cash short for `more` cars on line `id`, or null. */
let carBuyCheck: ((id: LineId, more: number) => { need: number; have: number } | null) | null = null;
export function setCarBuyCheck(f: typeof carBuyCheck) {
  carBuyCheck = f;
}
const sayShort = (id: LineId, short: { need: number; have: number }) => say(describeIssues([`Money:${short.need.toFixed(1)}:${short.have.toFixed(1)}`], lineVehicle(id)), true); // i18n-ignore

/** T-1526: a line's train length asked for but not yet in `world`, folded like the train counts: a
 * click counts from it, not from the old length. `to` is the cars shown, `cap` what the line's
 * shortest platform fits (the most that fits is stored as 0, so the line follows its platforms). */
export const pendingCars = signal<ReadonlyMap<LineId, { to: number; cap: number }>>(new Map());
const sendCars = folded(pendingCars, async (id, v) => {
  const a = await edit({ op: "lineCars", line: num(id), cars: v.to >= v.cap ? 0 : v.to });
  return a.ok;
});

/** Relative clicks count from the pending length so rapid clicks add up. */
export function stepLineCars(id: LineId, shown: number, cap: number, by: number): boolean | Promise<boolean> {
  const now = pendingCars.peek().get(id)?.to ?? shown;
  return setLineCars(id, shown, cap, now + by);
}

/** Typed lengths and platform expansions have an absolute target. The stepper distinguishes
 * a limit (false) from a cash refusal that already gave notice (a promise of false). */
export function setLineCars(id: LineId, shown: number, cap: number, target: number, checkCash = true): boolean | Promise<boolean> {
  const now = pendingCars.peek().get(id)?.to ?? shown;
  const to = Math.max(1, Math.min(cap, target));
  if (to === now) return false;
  const st = world.peek()?.lineStats[id];
  const short = checkCash && st && to > st.cars ? carBuyCheck?.(id, (to - st.cars) * fleetOf(st)) : null;
  if (short) {
    sayShort(id, short);
    return Promise.resolve(false);
  }
  sendCars(id, { to, cap });
  return true;
}

/** The longest headway, the shortest stretch of one demand level in the day (20:00 to 24:00,
 * `level_stretches`): the timetable lays at least one departure in each stretch, so a longer headway
 * would run more trains than it asks for. */
export const HEADWAY_MAX_S = 14400;
const LONG_HEADWAY_S = 3600, LONG_STEP_MIN = 15;
/** The shortest headway over round trip `trip`: what the most vehicles give, so Headway reaches all a
 * count can; whole seconds, as a headway is stored (sim `fleet_for`). 0 while the round trip is
 * unknown, and then nothing goes under a minute by a step and a stored headway stays. */
export function headwayFloor(trip: number): number {
  return trip > 0 && Number.isFinite(trip) ? Math.max(1, Math.ceil(trip / MAX_TYPED_VEHICLES)) : 0;
}
/** The step from one headway to the next (T-1872): to the whole minute above or below, so 5.37 min
 * goes to 6 or 5 and 5 min to 6 or 4; with `minutes` 5 (shift-click, T-1888) to the multiple of 5, so
 * 7 goes to 5 or 10. From 1 hour up the step is a multiple of 15 minutes (T-2519). From 1 minute down
 * a click halves or doubles, down to `headwayFloor`. From no service (0), plus gives 15 minutes and
 * minus 5; no step down leads back to it. A line on full track may run less often than the longest, and plus stays there. `least`: the shortest headway the track has room for (`Limit.s`), which
 * stops a step down and one from no service; Infinity from no service on full track. */
export function nextHeadway(s: number, dir: number, trip: number, minutes = 1, least = 0): number {
  const floor = headwayFloor(trip);
  if (s <= 0) return Math.max(floor, least, dir > 0 ? 900 : 300);
  const long = dir > 0 ? s >= LONG_HEADWAY_S : s > LONG_HEADWAY_S;
  const k = Math.max(long ? LONG_STEP_MIN : 1, minutes), m = s / 60 / k, near = Math.round(m), whole = Math.abs(m - near) < 1e-6;
  if (dir > 0) return Math.max(floor, s < 60 ? Math.min(60, Math.round(s * 2)) : Math.min(Math.max(HEADWAY_MAX_S, s), (whole ? near + 1 : Math.ceil(m)) * k * 60));
  const down = s <= 60 ? Math.round(s / 2) : Math.max(60, (whole ? near - 1 : Math.floor(m)) * k * 60);
  return Math.min(s, Math.max(floor || 60, least, down));
}
/** The fewest trains that keep a headway over a round trip, as the sim works it out (`fleet_for`),
 * with no track-limit clamp. A loop (T-798) keeps it each way over half its round trip with half its trains. */
export function autoTrainsFor(roundTripS: number, headwayS: number, loop = false): number {
  const h = headwayS > 0 ? Math.max(headwayS, headwayFloor(roundTripS)) : 0;
  if (loop) return 2 * autoTrainsFor(roundTripS / 2, h);
  return h > 0 && roundTripS > 0 ? Math.ceil(roundTripS / (h * AUTO_SLACK) - 1e-6) : 0;
}
/** `AUTO_SLACK` in sim/src/track/world.rs */
export const AUTO_SLACK = 1.005;
/** A typed number of minutes as seconds inside the limits over round trip `trip`, to 5 s from a minute
 * up and to the second under it; 0 or less is no service. Null, keeping the stored headway, for one
 * that rounds to no seconds while there is no floor to raise it to. */
export function headwayFromMinutes(min: number, trip: number): number | null {
  if (!(min > 0)) return 0;
  const s = min * 60, to = s < 60 ? Math.round(s) : Math.round(s / 5) * 5;
  return Math.max(headwayFloor(trip), Math.min(HEADWAY_MAX_S, to)) || null;
}

/** T-1800: each row's shortest headway the line's inspector last read (`lineHeld`), 0 where none. */
const headwayLimits = new Map<LineId, readonly number[]>();
export function noteHeadwayLimits(id: LineId, s: readonly number[]) {
  headwayLimits.set(id, s);
}

/** The headway `k` trains give over round trip `trip`, rounded to the coarsest of 1 minute, 30, 10 or
 * 5 seconds that keeps them; 0 for none. */
function headwayOfTrains(st: LineStats, trip: number, k: number): number {
  if (!(k > 0) || !(trip > 0)) return 0;
  const exact = Math.ceil(trip / k);
  for (const step of [60, 30, 10, 5]) {
    const h = Math.ceil(exact / step) * step;
    if (autoTrainsFor(trip, h, loopHalves(st)) === k) return h;
  }
  return exact;
}

// ---- T-3542: rows. A line sets its trains in 3, 4 or 5 rows (game/periods.ts `ROWS_OF`), through the row edits
// (`setRowTrains`, `setRowHeadways`, `rowWeekend`), every value an array in the day's order. The functions below take
// a row index.

/** A line's busiest row's trains: the fleet it runs. */
export const fleetOf = (st: LineStats): number => Math.max(...st.rows.trains);

/** A line's rows as its panels show them (3, 4 or 5). */
export const rowCount = (st: LineStats | undefined): number => st?.periods ?? 3;

/** Train counts asked for but not yet in `world` (T-229): the stepper shows them at once, and a second click before
 * the first edit lands counts from them, not from the old figure. Headways and weekends are held the same way. */
const pendingRowTrains = signal<ReadonlyMap<LineId, number[]>>(new Map());
/** T-625: null is a switch back to counts set by hand (T-747) */
const pendingRowHeadway = signal<ReadonlyMap<LineId, number[] | null>>(new Map());
const pendingRowWeekend = signal<ReadonlyMap<LineId, WeekendRows>>(new Map());

/** A line's trains per row as the player last set them. */
export function rowTrainsShown(id: LineId): number[] | null {
  const st = world.value?.lineStats[id];
  if (!st) return null;
  const p = pendingRowTrains.value.get(id);
  return p && p.length === st.periods ? p : st.rows.trains;
}

/** A line's headways per row in seconds as last set, or null when its trains are counted by hand. */
export function rowHeadwayShown(id: LineId): number[] | null {
  const w = world.value, st = w?.lineStats[id];
  if (!st) return null;
  const p = pendingRowHeadway.value;
  if (p.has(id)) {
    const v = p.get(id) ?? null;
    if (!v || v.length === st.periods) return v;
  }
  return st.rows.auto;
}

const sendRowTrains = folded(pendingRowTrains, async (id, trains) => {
  const had = world.peek()?.lineStats[id]?.rows.trains;
  const a = await edit({ op: "setRowTrains", line: num(id), trains });
  noteAnswer(id, a, trains, had);
  return a.ok;
});
const sendRowHeadway = folded(pendingRowHeadway, async (id, secs) => {
  const had = world.peek()?.lineStats[id]?.rows.auto;
  const a = await edit(secs ? { op: "setRowHeadways", line: num(id), seconds: secs } : { op: "setHeadway", line: num(id), seconds: null });
  if (secs) noteAnswer(id, a, secs, had);
  return a.ok;
});

/** A line's new counts. A count the cash
 * cannot cover is refused here, with the knock alone and nothing sent. */
function setRowCounts(id: LineId, trains: number[]) {
  const was = rowTrainsShown(id);
  const short = trainBuyCheck?.(id, trains);
  if (short) {
    noteRefusal(id, trains, was, short.need);
    return sayShort(id, short);
  }
  sendRowTrains(id, trains);
}

/** False when the count could not move (none to take away): the stepper shakes (T-1844). */
function changeRow(id: LineId, row: number, to: (now: number, step: number) => number): boolean {
  const base = rowTrainsShown(id);
  if (!base) return true;
  const t = [...base], k = trainStep(id);
  t[row] = to(t[row], k);
  if (t[row] === base[row]) return false;
  setRowCounts(id, t);
  return true;
}

/** Step a line's trains in row `row`, `by` from what it shows now (T-229). Clicks while an edit is in flight are folded
 * into one edit sent when it lands, so fast clicking never queues a recompute per click. */
export function stepRowCount(id: LineId, row: number, by: number): boolean {
  return changeRow(id, row, (now, k) => Math.max(0, Math.round(now / k + by) * k));
}
/** Set a line's trains in row `row`. */
export function setRowCount(id: LineId, row: number, trains: number): boolean {
  return changeRow(id, row, (_, k) => Math.max(0, Math.ceil(Math.round(trains) / k) * k));
}

/** T-1800: the trains a headway edit will leave each row with, as far as the panel can tell, or null when it cannot. A
 * row kept as it is keeps its trains. A headway at or over the row's shortest is the round trip over the headway, as
 * `autoTrainsFor`; a shorter one is trimmed by the sim to what the track takes, over several rounds the panel cannot
 * reproduce, and a line whose limits the panel has not read (a bus line's too) is unknown, so the worker decides. */
function rowHeadwayTrains(id: LineId, secs: readonly number[], was: readonly number[] | null): number[] | null {
  const st = world.peek()?.lineStats[id], lim = headwayLimits.get(id);
  if (!st || st.bus || !lim) return null;
  const r = st.rows;
  const out: number[] = [];
  for (let i = 0; i < secs.length; i++) {
    if (secs[i] === was?.[i]) out.push(r.trains[i]);
    else if (secs[i] * AUTO_SLACK < lim[i]) return null;
    else out.push(autoTrainsFor(r.roundTrip[i], secs[i], loopHalves(st)));
  }
  return out;
}
/** A headway whose trains the cash cannot cover is refused here, with the knock alone
 * and nothing sent (T-1800, as `setRowCounts`). */
function queueRowHeadway(id: LineId, secs: number[] | null) {
  const was = rowHeadwayShown(id);
  if (JSON.stringify(secs) === JSON.stringify(was)) return;
  const trains = secs && trainBuyCheck ? rowHeadwayTrains(id, secs, was) : null;
  if (trains) {
    const short = trainBuyCheck!(id, trains);
    if (short) {
      noteRefusal(id, secs!, was, short.need);
      return sayShort(id, short);
    }
  }
  sendRowHeadway(id, secs);
}

/** Set a line's headway in row `row`; false when that changes nothing. */
function setRowHeadway(id: LineId, row: number, seconds: number): boolean {
  const base = rowHeadwayShown(id);
  if (!base) return true;
  if (!Number.isFinite(seconds) || seconds === base[row]) return false;
  const h = [...base];
  h[row] = seconds;
  queueRowHeadway(id, h);
  return true;
}
/** A typed headway, minutes, no shorter than `least` (`nextHeadway`); false when the row can't have it. */
export function typeRowHeadway(id: LineId, row: number, minutes: number, least: number): boolean {
  const trip = world.peek()?.lineStats[id]?.rows.roundTrip[row] ?? 0;
  const want = headwayFromMinutes(minutes, trip);
  if (want === null) return false;
  const to = want && Math.max(want, least);
  return setRowHeadway(id, row, to) && to === want;
}
/** Step a line's headway in row `row`; false when it is at its limit already (T-1844): the stepper shakes. `dir`'s size
 * is the step in minutes (the stepper's 1, 5 or 20), its sign the direction; `least` as `nextHeadway`'s. */
export function stepRowHeadway(id: LineId, row: number, dir: number, least: number): boolean {
  const base = rowHeadwayShown(id);
  if (!base) return true;
  const trip = world.value!.lineStats[id].rows.roundTrip[row];
  return setRowHeadway(id, row, nextHeadway(base[row], Math.sign(dir), trip, Math.abs(dir), least));
}
/** Every row's headway at once, as one edit (T-3767: a default's); a line on counts is switched to Headway by it. */
export function setRowHeadways(id: LineId, secs: readonly number[]) {
  queueRowHeadway(id, [...secs]);
}
/** The headways per row a line's trains give now, so a switch to Headway changes no train (T-3588 shares it). */
export function rowHeadwaysOfTrains(id: LineId): number[] | null {
  const st = world.value?.lineStats[id];
  if (!st) return null;
  const n = rowTrainsShown(id) ?? st.rows.trains;
  return n.map((k, i) => headwayOfTrains(st, st.rows.roundTrip[i], k));
}
/** Switch a line between counting its trains by hand and keeping a headway: it starts with the headway its trains give
 * now, so no train comes or goes. */
export function setRowAuto(id: LineId, on: boolean) {
  if (!world.value?.lineStats[id]) return;
  if (!on) return queueRowHeadway(id, null);
  queueRowHeadway(id, rowHeadwaysOfTrains(id)!);
}

/** A line's weekends per row as they show: its percent, whether its counts are set by hand (the percent then no longer
 * says what runs), its whole trains per row on weekends and the headways stepped to. */
export interface WeekendRows { share: number; custom: boolean; counts: number[]; headways?: number[] }

export const weekendCountsOf = (st: LineStats) => st.rows.weekend.slice(2, 2 + st.periods);

/** A line's weekends as they show, per row; null without figures. A count line following its weekdays at a percent
 * follows a weekday count still on its way too. */
export function rowWeekendShown(id: LineId): WeekendRows | null {
  const st = world.value?.lineStats[id];
  if (!st) return null;
  const p = pendingRowWeekend.value.get(id);
  if (p && p.counts.length === st.periods) return p;
  const n = st.periods, x = st.rows.weekend, wk = rowTrainsShown(id) ?? st.rows.trains;
  const share = x[0] ?? 100, custom = x[1] === 1, counts = weekendCountsOf(st), hw = x.slice(2 + n, 2 + 2 * n);
  if (custom || st.rows.auto || !pendingRowTrains.value.has(id)) return { share, custom, counts, headways: hw.some(Boolean) ? hw : undefined };
  return { share, custom, counts: wk.map((k) => weekendCount(k, share)) };
}

function sendRowWeekend(id: LineId, next: WeekendRows, op: EditOp) {
  pendingRowWeekend.value = new Map(pendingRowWeekend.value).set(id, next);
  void edit(op).finally(() => {
    if (pendingRowWeekend.peek().get(id) !== next) return;
    const m = new Map(pendingRowWeekend.peek());
    m.delete(id);
    pendingRowWeekend.value = m;
  });
}

/** Run a line's weekends at `share` percent of its weekdays (kept between the stepper's ends), its counts set by hand
 * dropped; false when that changes nothing (the stepper shakes). */
export function setRowWeekendShare(id: LineId, share: number): boolean {
  const cur = rowWeekendShown(id), wk = rowTrainsShown(id);
  if (!cur || !wk) return false;
  const s = Math.max(WEEKEND_SHARE_MIN, Math.min(WEEKEND_SHARE_MAX, Math.round(share)));
  if (s === cur.share && !cur.custom) return false;
  sendRowWeekend(id, { share: s, custom: false, counts: wk.map((n) => weekendCount(n, s)) }, { op: "weekendShare", line: num(id), share: s });
  return true;
}

/** Set a line's weekend trains in row `row` by hand, kept between none and `most` (the panel's cap, as for a weekday count);
 * false when that changes nothing. */
export function setRowWeekendCount(id: LineId, row: number, want: number, most: number): boolean {
  const cur = rowWeekendShown(id);
  if (!cur) return false;
  const to = Math.max(0, Math.min(most, want));
  if (to === cur.counts[row]) return false;
  const counts = [...cur.counts];
  counts[row] = to;
  // a headway stepped to stays at the rows this leaves alone (sim `set_line_row_weekend`)
  const headways = cur.headways?.map((h, k) => (k === row ? 0 : h));
  sendRowWeekend(id, { share: cur.share, custom: true, counts, headways: headways?.some(Boolean) ? headways : undefined }, { op: "rowWeekend", line: num(id), counts, headways: [] });
  return true;
}
/** Step a line's weekend trains in row `row` by `by` steps (`trainStep`). */
export function stepRowWeekendCount(id: LineId, row: number, by: number, most: number): boolean {
  const n = rowWeekendShown(id)?.counts[row];
  return n !== undefined && setRowWeekendCount(id, row, n + by * trainStep(id), most);
}

/** The trains an hour a line's weekend row `row` shows with `n` trains. On a headway line it is the stepped headway the
 * weekends are asked to run, as the weekdays' row shows its stored one: the hand-set headway, or the weekday headway at
 * the percent (sim `weekend_headway`). The settled rate (`RowFigs.restTph`) is a decimal wherever the train count cannot
 * hit the headway, and the round trip over a count still on its way is another; neither is shown there (T-3603). */
export function restRowTphShown(id: LineId, st: LineStats, row: number, n: number): number {
  if (!(n > 0)) return 0;
  const r = st.rows;
  const trip = r.roundTrip[row], wk = rowWeekendShown(id), auto = rowHeadwayShown(id);
  if (n > 0 && wk) {
    const given = wk.custom ? wk.headways?.[row] ?? 0 : auto ? weekendHeadwayAt(auto[row], wk.share, trip) : 0;
    if (given > 0) return 3600 / given;
  }
  const ran = r.weekend[2 + row];
  if (!pendingRowWeekend.value.has(id) && n === ran) return r.restTph[row];
  return trip > 0 ? (n * 3600) / trip : 0;
}

/** Set a line's weekend trains in row `row` to `to` and the headway they run (seconds, 0 none): the weekends then run
 * that headway (T-3557). A row left alone keeps the headway it shows, in whole minutes, not the count's round trip
 * share (T-3588). False when that changes nothing. */
function setRowWeekendHeadway(id: LineId, row: number, to: number, h: number, most: number): boolean {
  const st = world.value?.lineStats[id], cur = rowWeekendShown(id);
  if (!st || !cur) return false;
  const n = Math.max(0, Math.min(most, to)), sec = n > 0 ? Math.round(h) : 0;
  if (cur.custom && n === cur.counts[row] && sec === (cur.headways?.[row] ?? 0)) return false;
  const counts = [...cur.counts];
  counts[row] = n;
  const shown = (k: number, c: number) => { const tph = c > 0 ? restRowTphShown(id, st, k, c) : 0, s = tph > 0 ? 3600 / tph : 0; return s >= 60 ? Math.round(s / 60) * 60 : Math.round(s); };
  const headways = cur.counts.map((c, k) => cur.headways?.[k] || shown(k, c));
  headways[row] = sec;
  sendRowWeekend(id, { share: cur.share, custom: true, counts, headways }, { op: "rowWeekend", line: num(id), counts, headways });
  return true;
}
/** Step the headway a line's weekend count gives in row `row` (`dir` 1 longer, -1 shorter), by the weekdays' headway
 * steps (`nextHeadway`), to the count that keeps it at the weekdays' round trip `trip` (`autoTrainsFor`), and sends the
 * headway with them so the weekends run it (T-3557). */
export function stepRowWeekendHeadway(id: LineId, row: number, dir: number, trip: number, loop: boolean, most: number, shown: number, least: number): boolean {
  const n = rowWeekendShown(id)?.counts[row];
  const step = n === undefined ? null : restHeadwayStep(n, dir, trip, loop, shown, least);
  return step !== null && setRowWeekendHeadway(id, row, step.to, step.h, most);
}
/** A weekend headway typed in minutes in row `row`: it runs that headway (to 5 s, as the weekdays'), with
 * the count it needs; 0 or less is no service. Weekends store a count with the headway, so with the round
 * trip unknown only a typed 0 goes through. As `typeRowHeadway`. */
export function typeRowWeekendHeadway(id: LineId, row: number, minutes: number, trip: number, loop: boolean, most: number, least: number): boolean {
  const want = headwayFromMinutes(minutes, trip);
  if (want === null || (want && !(trip > 0))) return false;
  const h = want && Math.max(want, least);
  return Number.isFinite(h) && setRowWeekendHeadway(id, row, autoTrainsFor(trip, h, loop), h, most) && h === want;
}

/** The number row `row` had before full track lowered it (`RowFigs.was`): trains, a headway as negative seconds, 0 none. */
export const rowWas = (st: LineStats, row: number, weekend: boolean): number => st.rows.was?.[row + (weekend ? st.periods : 0)] ?? 0;
/** Put a row back to the number it had before full track lowered it. Sent exact, past the track's limit too: the sim gives
 * the row what fits, and keeps the old number only while it is the one asked for. */
export function setRowBack(id: LineId, row: number, weekend: boolean) {
  const st = world.value?.lineStats[id], was = st ? rowWas(st, row, weekend) : 0;
  if (!st || !was) return;
  if (!weekend) {
    if (was < 0) setRowHeadway(id, row, -was);
    else changeRow(id, row, () => was);
  } else if (was < 0) setRowWeekendHeadway(id, row, Math.max(1, autoTrainsFor(st.rows.roundTrip[row], -was, loopHalves(st))), -was, Infinity);
  else setRowWeekendCount(id, row, was, Infinity);
}

/** Set the game's rows (`line` undefined) or line `line`'s own (0: the game's). */
export function setPeriods(rows: number, line?: LineId) {
  void edit(line === undefined ? { op: "setPeriods", rows } : { op: "setPeriods", line: num(line), rows });
}

/** T-3542: set the game's hours (`line` undefined) or line `line`'s own (five, game/periods.ts `Cuts`). */
export function setHours(cuts: number[], line?: LineId) {
  void edit(line === undefined ? { op: "setHours", cuts } : { op: "setHours", line: num(line), cuts });
}

/** The fare curve for the whole network (T-883, game/fareCurve.ts): its nodes, km and US$. */
export function setFares(nodes: FareNode[]) {
  return edit({ op: "fares", nodes: tidyNodes(nodes) });
}
export function setFarePerStop(perStop: number) {
  return edit({ op: "fares", perStop });
}

/** T-4617: a sandbox's border multiplier for pair `pair` ("DE|FR"), null for the pair's own; through game/fareUndo.ts */
export function setBorder(pair: string, value: number | null) {
  return edit({ op: "border", pair, value });
}
/** T-1277: a country's fare scale, null for its income's. */
export function setFareScale(country: string, scale: number | null) {
  return edit({ op: "fareScale", country, scale });
}
/** T-3766: a city's fare scale (zone id), null for its default. */
export function setFareCityScale(city: string, scale: number | null) {
  return edit({ op: "fareCityScale", city, scale });
}
/** T-3766: fares by city (true) or by country. */
export function setFareByCity(on: boolean) {
  return edit({ op: "fareByCity", on });
}
/** T-2679: the reference country, whose fares the Money tab's multiples are of. */
export function setFareRef(country: string) {
  return edit({ op: "fareRef", country });
}
/** T-1626: the fare multiplier on high-speed lines. */
export function setRailFare(railFare: import("./fareCurve").RailFare, mul: number) {
  return edit({ op: "fareRail", railFare, mul });
}
/** T-2194: the fare multiplier on ferry lines; T-3892: on those of one boat size (Medium unless given). */
export function setFareFerry(mul: number, boat: 0 | 1 | 2 = 1) {
  return edit({ op: "fareFerry", mul, ...(boat !== 1 ? { boat } : {}) });
}
/** T-3028: the fare multiplier on bus lines; T-3915: on BRT lines with `brt`. */
export function setFareBus(mul: number, brt = false) {
  return edit({ op: "fareBus", mul, ...(brt ? { brt: true as const } : {}) });
}
/** T-3567: line `line`'s own fare multiplier. */
export function setLineFare(line: number, mul: number) {
  return edit({ op: "fareLine", line, mul });
}
/** T-1801: the transfer fare, in the curve's units. */
export function setFareTransfer(usd: number) {
  return edit({ op: "fareTransfer", usd });
}

/** T-1661: take a loan of `amount` US$M, or repay the one out; the answer says whether it was done. */
export function borrow(amount: number) {
  return edit({ op: "borrow", amount }, true, true);
}
export function repay() {
  return edit({ op: "repay" }, true, true);
}

export function renameLine(id: LineId, name: string) {
  const n = name.trim();
  const l = lineById(id);
  if (n && l) void edit({ op: "lineLook", line: num(id), name: n });
}

export const undo = () => edit({ op: "undo" }, true);
export const redo = () => edit({ op: "redo" }, true);

export const lineById = (id: LineId) => (world.value ? linesById(world.value).get(id) : undefined);
export const linesAt = (station: string) => (world.value ? linesAtMap(world.value).get(station) : undefined) ?? [];

