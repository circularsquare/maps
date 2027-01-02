// Rust panics (T-1007): the model's recovery, and the failures that name one (T-2374).

import type { MessageKey } from "../i18n"; // type only: this worker sends keys, the page words them (docs/localization.md "Workers")
import { failed_alloc, last_panic, TrackApi } from "../wasm/track/sim"; // the track model only (T-051)
import { NEW_GAME_FRAME } from "../game/cities";
import { timeZoneTable } from "../game/localTime";
import { FLEET_FIELDS, SAVE_DAMAGED, START_CASH, StorageReadError } from "./saveFile";
import { isMemoryFailure, loadFailKey } from "../game/loadText";
import { allocFailed } from "./deviceMemory";
import { letGoSlot, saves } from "./slots";
import { TRAITS } from "./editTraits";
import { LATE_MAX_S, PROFILE_VARS, SLOTS } from "../map/profiles";
import { demandState, scheduleBoarding } from "./clockDemand";
import { dropFollowUp, followUp, settleOwedNow } from "./clockFollowUp";
import { blocksIn, forgetTrackGround, groundState, masksIn, openNetwork, roadFeed, streetsIn } from "./clockGround";
import { restart } from "./clockMain";
import { renumberLineRecords } from "./clockEdits";
import { bindCashSync, cs, gameNow, mode, send, setMode, wasmMB } from "./clockState";
import { forgetEnds } from "./clockRunEnds";
import type { EditOp, FromClock } from "./protocol";
import { LINE_COL, LINE_INFO_STRIDE } from "./infoRows";

// ---------------------------------------------------------------- Rust panics (T-1007)
//
// A panic in the track model aborts the call and leaves wasm-bindgen's borrow on the `TrackApi`
// held, so every later call on it throws. The worker then makes a new `TrackApi` and opens the
// network in it as a load does, from the network as it was after the last load or edit (`kept`;
// an edit's panic always goes back to it, any other panic to the live network when it can still be
// read). The main thread logs the panic and tells the player ("recovered").
//
// A model that ran out of memory is never rebuilt: the memory stays full, and a new model would go in beside the old
// one. It is stopped at once, and only a page reload gives the memory back.

export const EDIT_UNDONE: MessageKey = "issues.internal";
export const MODEL_RESTORED: MessageKey = "clockWorker.modelRestored";
export const MODEL_DOWN: MessageKey = "clockWorker.modelDown";
const MODEL_RESTORED_LOST: MessageKey = "clockWorker.modelRestoredLost";
export const SAVE_PANIC: MessageKey = "clockWorker.savePanic";
/** more panics than this in a minute, or in all, and the model is left down: it is failing for a reason a rebuild does not cure */
const MAX_PANICS_PER_MINUTE = 3;
const MAX_PANICS = 8;

type Counts = { cash: number; fleets: Uint32Array };
/** the network as of the last whole copy (`journal` holds the edits after it), and cash and fleet as of the last edit */
type Kept = Counts & { net: Uint8Array } & ReturnType<typeof savedLines>;
export let kept: Kept | null = null;
bindCashSync((cash) => { if (kept) kept.cash = cash; });
function countsNow(a: TrackApi): Counts {
  return { cash: a.cash(), fleets: a.fleets() };
}
/** T-4713: the id each live line has after a load: a save numbers lines densely (sim save.rs), so a line deleted
 * earlier moves every later line down by one. null when the model cannot answer, so ids stay as they are. */
export function savedLines(a: TrackApi) {
  try {
    const info = a.lines_info(), lineIds = new Map<string, string>(), running: number[] = [];
    for (let i = 0; i < info.length; i += LINE_INFO_STRIDE) {
      // Like load_changes, count built service even in an inactive city.
      if (info[i + LINE_COL.built] === 1) running.push(lineIds.size);
      lineIds.set(String(info[i + LINE_COL.id]), String(lineIds.size));
    }
    return { lineIds, running };
  } catch { return { lineIds: null, running: undefined }; }
}
function modelNow(a: TrackApi): Kept {
  return { net: a.save(), ...savedLines(a), ...countsNow(a) };
}

// ---------------------------------------------------------------- the crash copy (T-4457)
//
// A whole copy of the network (3-20 ms, 74-99 now and then, on her Asia save) after every edit made the next click
// wait behind it. An edit that only changes track and stops is instead written down (`journal`, with the game time
// it was made at) and the whole copy is taken at a quiet moment (`keepIfDue`, from the worker's once-a-second tick),
// or once the journal is long. A recovery opens the last copy and makes the journalled edits again, in order. Every
// other edit takes a whole copy where it always did, so the journal never holds an edit after one it cannot replay.

interface Journalled { op: EditOp; at: number }
let journal: Journalled[] = [];
/** edits applied so far (`noteApplied`), and how many the last whole copy holds: an edit whose follow-up ends after a
 * copy that already holds it is not written down again */
let applies = 0;
let copyHolds = 0;
/** the last edit written down: a follow-up's end that runs again (a throw part way, T-4457 review F6) writes nothing more */
let lastJournalled = 0;
/** a change to the model that is in neither the copy nor the journal went in (a fare, or an edit whose whole copy failed): the
 * next copy is a whole one */
let unjournalled = false;
/** the last whole copy can be opened and the journal made again on it. A save renumbers densely. A journalled edit's nodes
 * and edges are named by id, so with a gap in those (`save_keeps_ids`) the journal is off until a whole copy is taken
 * without one; its line is taken to the copy's number by `Kept.lineIds` (`adoptCopy`), so there must be one. */
let copyKeepsIds = false;
/** after this many journalled edits the next one takes a whole copy, so a run of clicks with no quiet moment has a bound */
const MAX_JOURNAL = 40;
/** wall ms with no edit before the whole copy and the autosave are taken */
export const QUIET_MS = 1500;
export function noteApplied(): number { return ++applies; }
export function noteUnjournalled() { unjournalled = true; }
/** owned panic/recovery state: replay hook, model-down flags, and dev-only panic probes */
export const panicState = {
  replayEdit: null as ((op: EditOp, at: number) => Promise<boolean>) | null,
  modelDown: false,
  /** A preview can trigger only one repair per track version, outside both panic limits. */
  previewsOffAt: -1,
  lastEdit: "",
  /** the page has been sent the stopped notice, so an edit after it is refused with nothing more said (T-4109) */
  downTold: false,
  /** `?debug=1` probes (dev server only): the next edit panics after it is applied */
  panicAfterEdit: false,
  panicOnPreview: false,
};

/** Take the crash copy. With `edit` (the edit's follow-up ended): a network-only edit is written down and only the cash and
 * fleet are read; any other edit, and a call with none, takes the whole copy. */
export function keep(edit?: { op: EditOp; n: number; at: number }) {
  try {
    if (edit && kept && copyKeepsIds && !unjournalled && TRAITS[edit.op.op].replayable && cs.api!.save_keeps_ids()) {
      if (edit.n > copyHolds && edit.n > lastJournalled) {
        journal.push({ op: edit.op, at: edit.at });
        lastJournalled = edit.n;
      }
      if (journal.length <= MAX_JOURNAL) {
        Object.assign(kept, countsNow(cs.api!));
        return;
      }
    }
    unjournalled = true; // until the copy is made: after a failed one the old copy lacks this edit, so no later edit may follow it in the journal
    const copy = modelNow(cs.api!), keepsIds = cs.api!.save_keeps_ids(); // a panic in either leaves the last copy with its journal
    kept = copy;
    copyKeepsIds = !!copy.lineIds && keepsIds;
    journal = [];
    copyHolds = applies;
    unjournalled = false;
  } catch (err) { if (isPanic(err)) throw err; }
}

/** Saves, drawn checks and demand snapshots can block a click, so wait out queued edits and their follow-ups. */
export function quiet(ms = QUIET_MS): boolean {
  return !!cs.api && !saves.rebuilding && !cs.editsQueued && !followUp && !cs.api.owed_left() && Date.now() - saves.changedAt >= ms;
}
/** The whole copy the journal waits for, when the worker is quiet. */
export function keepIfDue() {
  if ((journal.length || unjournalled) && quiet()) keep();
}

/** T-4764: a recovery's model is half made (the network in, the journal's edits not yet): a save made then waits for the end */
let rebuilt: Promise<void> | null = null;
let endRebuild: () => void = () => {};
let rebuildFailed = false;
/** Called by what reads the model for a save or its card: waits out a rebuild in progress, and throws if it did not make a model (an empty one must not be saved) */
export async function afterRebuild() {
  if (rebuilt) await rebuilt;
  if (!cs.api || rebuildFailed) throw new Error("the model was not rebuilt");
}

const panicTimes: number[] = [];
let repairs = 0;

export function panicDetail(err: unknown, what: string) {
  const edit = panicState.lastEdit && !what.startsWith("edit ") ? `, last edit ${panicState.lastEdit}` : ""; // i18n-ignore
  return `Rust panic in ${what}${edit}: ${panicWhy(err).slice(0, 400)}${err instanceof Error && err.stack ? `\n${err.stack}` : ""}`; // i18n-ignore
}

/** Detach the model so even callbacks already waiting for data see no model. */
export function stopModel(reason: string, detail: string) {
  cs.api = null;
  panicState.modelDown = true;
  const [cause, ...stack] = detail.split("\n");
  return [cause, `repairs attempted: ${repairs}, not rebuilt: ${reason.slice(0, 240)}`, ...stack].join("\n"); // i18n-ignore
}

export function isPanic(err: unknown): boolean {
  return err instanceof WebAssembly.RuntimeError || (err instanceof Error && /recursive use of an object|null pointer passed to rust/.test(err.message));
}

/** The track module's failed allocation in words, null if it has not run out of memory. */
function ranOut(): string | null {
  const bytes = failed_alloc();
  return bytes > 0 ? `${allocFailed(bytes)}, ${wasmMB()} MB held` : null; // i18n-ignore
}
/** Asked before every rebuild, so one that ran out on the way, in a call whose error was dropped, stops there too. */
function refuseIfRanOut() {
  const why = ranOut();
  if (why) throw new Error(why);
}

/** T-2820: a panic's real message. "recursive use of an object" is only the error of the next call on
 * a model a panic has already stopped, so the Rust panic's own text comes first when there is one. A failed
 * allocation leaves no text (it aborts as a bare "unreachable"), so it is asked before any older panic's. */
export function panicWhy(err: unknown): string {
  let rust = "";
  try { rust = ranOut() ?? last_panic(); } catch { /* the module did not start */ }
  return (rust || (err instanceof Error ? err.message : String(err))).replace(/\s+/g, " ").trim();
}

export function panicNow() {
  cs.api!.debug_panic();
}

/** Gives `a` the player's settings that building reads; opening a save reads them too. */
export function useBuildSettings(a: TrackApi) {
  if (!cs.build) return;
  a.set_bind_new(cs.build.bindNew);
  a.set_level_reach(cs.build.levelReach);
  a.set_auto_crossovers(cs.build.autoCrossovers);
  a.set_quad_by_direction(cs.build.quadByDirection);
}

/** A new track model over the same WASM instance, set up as the first one is (a panic leaves the
 * old one's borrow held for ever; its memory is left where it is, since freeing a model that
 * stopped half way through a change is not safe). */
export function newModel(): TrackApi {
  const a = new TrackApi(NEW_GAME_FRAME.lon, NEW_GAME_FRAME.lat, true);
  cs.api = a;
  // T-3542: trips name profiles by map/profiles.ts's stride, the sim's `params::SLOTS`
  if (a.profile_slots() !== SLOTS) console.error("clock: map/profiles.ts SLOTS disagrees with sim/src/track/params.rs SLOTS", a.profile_slots()); // i18n-ignore
  if (a.late_max_s() !== LATE_MAX_S) console.error("clock: map/profiles.ts LATE_MAX_S disagrees with sim/src/track/service.rs LATE_MAX_S", a.late_max_s()); // i18n-ignore
  const fleets = a.fleets().length;
  if (fleets !== FLEET_FIELDS.length) console.error("clock: saveFile.ts FLEET_FIELDS disagrees with money.rs FLEET_ROWS", fleets); // i18n-ignore
  // T-3346 stage 2: and each slot's train-by-train variants, the sim's `timing::PROFILE_VARS`
  if (a.profile_vars() !== PROFILE_VARS) console.error("clock: map/profiles.ts PROFILE_VARS disagrees with sim/src/track/timing.rs PROFILE_VARS", a.profile_vars()); // i18n-ignore
  demandState.xferSet = null;
  groundState.worldWaterIn = false;
  groundState.terrainIndexIn = false;
  blocksIn.clear();
  forgetTrackGround();
  roadFeed.reset();
  // T-309: each region's local time, kept across loads
  a.set_time_zones(timeZoneTable());
  a.clear_water();
  a.set_cash(START_CASH);
  useBuildSettings(a);
  return a;
}

/** A new, empty model in place of one a panic left unusable. */
function replaceModel(old = cs.api!) {
  refuseIfRanOut();
  (old as unknown as { __destroy_into_raw(): number }).__destroy_into_raw();
  newModel();
  masksIn.clear();
  streetsIn.clear();
  forgetEnds();
  send({ kind: "townClear" });
  cs.rowsSent = ""; cs.holidaysSent = "";
}

/** T-2820: a panic while a game opens: nothing more is asked of the stopped model, and what comes
 * next (the slot it was opened over, a new game, the failure screen) starts on a new one, or after a failed allocation
 * on none (`cs.api` null): the page reloads into the start menu. */
export function afterLoadPanic(err: unknown): string {
  const why = panicWhy(err);
  console.error("Rust panic while opening a game:", why); // i18n-ignore
  if (ranOut()) stopModel(why, why);
  else replaceModel();
  return why;
}

/** T-3773: what a game that failed to open says (`panicked`: its panic's message): a failed allocation, as a panic
 * or a JS error, is the device's out-of-memory line, so its card tells "won't open here" from damaged */
export function openFailReason(err: unknown, panicked: string | null, otherwise: string): { error: string; why?: string } {
  const text = panicked ?? String(err);
  if (isMemoryFailure(text)) return { error: loadFailKey(text) };
  // T-6420: a record the browser cannot read is listed as a damaged one (`listSlots`), so it fails as one
  if (err instanceof StorageReadError) return { error: SAVE_DAMAGED };
  return panicked !== null ? { error: SAVE_PANIC, why: panicked } : { error: otherwise };
}

/** The journal with each edit's line under the number `ids` gives it, up to the first edit whose line has none: that one
 * cannot be made again, nor can the ones after it. */
function renumberJournal(ids: ReadonlyMap<string, string>): Journalled[] {
  const out: Journalled[] = [];
  for (const e of journal) {
    if (!("line" in e.op) || typeof e.op.line !== "number") { out.push(e); continue; }
    const line = ids.get(String(e.op.line));
    if (line === undefined) {
      console.error(`clock: the edit "${e.op.op}" after a panic names a line the copy does not have; it and the ones after it are lost`); // i18n-ignore
      break;
    }
    out.push({ ...e, op: { ...e.op, line: Number(line) } as EditOp });
  }
  return out;
}

/** Copy `k` has just been opened in the new model: what the worker holds by line goes to its numbers, the records (T-4764)
 * and the journal both, and `k` is the kept copy, its own numbers now the live ones. All of it before anything else can
 * run or fail, so a second panic at any later point finds one numbering and nothing translates twice. */
function adoptCopy(k: Kept) {
  if (k !== kept) { kept = k; journal = []; copyHolds = applies; copyKeepsIds = false; unjournalled = false; }
  if (!k.lineIds) return;
  renumberLineRecords(k.lineIds);
  journal = renumberJournal(k.lineIds);
  k.lineIds = new Map([...k.lineIds.values()].map((id) => [id, id]));
}

/** Rebuild from the kept copy (or the live model's own, when it can still be read). Returns how many journalled edits
 * could not be made again; the slot is then left as it is until the next edit (the rebuilt game holds less than it). */
async function rebuildModel(old: TrackApi, fromKept: boolean): Promise<number> {
  let k = kept;
  if (!fromKept) {
    try { k = modelNow(old); } catch { /* held: use what was kept (`replaceModel` refuses if the copy ran out of memory) */ }
  }
  if (!k) throw new Error("no network was kept");
  // a copy read from the live model holds every edit; the one kept, those before the journal's
  const owed = k === kept ? journal.length : 0;
  // the tick's autosave and whole copy wait: the model is half made until the replay ends
  saves.rebuilding = true;
  rebuilt = new Promise<void>((done) => { endRebuild = done; });
  rebuildFailed = true;
  try {
    replaceModel(old);
    await openNetwork(k.net);
    adoptCopy(k);
    let made = 0;
    for (const e of journal) {
      let ok = false;
      try { ok = !!panicState.replayEdit && await panicState.replayEdit(e.op, e.at); } catch (err) {
        // a panic leaves the new model's borrow held: open the copy again, without the journal
        replaceModel();
        console.error("clock: an edit made again after a panic threw; the copy is opened without the edits after it:", err); // i18n-ignore
        await openNetwork(k.net);
        made = 0;
        break;
      }
      if (!ok) { console.error(`clock: the edit "${e.op.op}" could not be made again after a panic; the ones after it are lost`); break; } // i18n-ignore
      made++;
    }
    journal = journal.slice(0, made);
    reopened(k, made);
    rebuildFailed = false;
    return owed - made;
  } finally {
    saves.rebuilding = false;
    endRebuild(); rebuilt = null;
  }
}

function reopened(k: Kept, made: number) {
  const a = cs.api!;
  a.set_fleets(k.fleets);
  a.set_cash(k.cash);
  setMode(mode);
  if (made) settleOwedNow(); // what the edits made again owe: their trains are in the fleet already
  restart(gameNow(), "autosave", "rebuilt");
}

/** Only the repair owns the poisoned model and its first error. */
function takePanic(err: unknown, what: string) {
  const old = cs.api;
  if (!old) return;
  const detail = panicDetail(err, what);
  cs.api = null;
  dropFollowUp();
  return { old, detail };
}

export async function recover(err: unknown, what: string, notice: string, fromKept = false, preview = false) {
  const panic = takePanic(err, what);
  if (panic) await repair(panic, notice, fromKept, preview);
}

async function repair({ old, detail }: { old: TrackApi; detail: string }, notice: string, fromKept = false, preview = false) {
  if (panicState.modelDown) return;
  try {
    refuseIfRanOut();
    if (preview) panicState.previewsOffAt = cs.trackVersion;
    else {
      const now = Date.now();
      panicTimes.push(now);
      while (panicTimes[0] < now - 60_000) panicTimes.shift();
      if (panicTimes.length > MAX_PANICS_PER_MINUTE || repairs >= MAX_PANICS) throw new Error("too many panics");
      repairs++;
    }
    const lost = await rebuildModel(old, fromKept);
    scheduleBoarding();
    saves.dirty = !lost;
    send({ kind: "recovered", detail: lost ? `${detail}\n${lost} journalled edits not made again` : detail, notice: lost ? MODEL_RESTORED_LOST : notice }); // i18n-ignore
  } catch (e) {
    panicState.downTold = true;
    const reason = isPanic(e) ? panicWhy(e) : String(e);
    send({ kind: "recovered", detail: stopModel(reason, detail), notice: MODEL_DOWN, down: true });
  }
}

/** A leave already queued when a timer panics cannot wait for a repair behind it.
 * The next message takes the repair first, or the queue itself does if no message waits. */
let pendingRepair: ReturnType<typeof takePanic>;
export function repairPending() {
  const panic = pendingRepair;
  pendingRepair = undefined;
  return panic && repair(panic, MODEL_RESTORED);
}

export function panicLater(err: unknown, what: string) {
  const panic = takePanic(err, what);
  if (!panic) return;
  pendingRepair = panic;
  cs.messages = cs.messages.then(repairPending)
    .catch((error) => send({ kind: "error", message: String(error) }));
}
/** A game that did not open: no slot is held and the page goes to the start menu with the reason (T-3773, T-3788).
 * `slot` is read by the caller, since letting go clears the active one; `panicked` is passed by a caller that has already
 * dealt with its panic. Returns the panic's message, null for an ordinary error (which the caller may log). */
export function failOpen(err: unknown, from: Extract<FromClock, { kind: "openFailed" }>["from"], name: string,
  { slot, otherwise = loadFailKey(String(err)), panicked = isPanic(err) ? afterLoadPanic(err) : null }: { slot?: string; otherwise?: string; panicked?: string | null } = {}): string | null {
  letGoSlot();
  send({ kind: "openFailed", from, slot, name, ...openFailReason(err, panicked, otherwise) });
  return panicked;
}
