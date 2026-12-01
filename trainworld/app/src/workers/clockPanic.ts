// Rust panics (T-1007): the model's recovery, and the failures that name one (T-2374).

import type { MessageKey } from "../i18n"; // type only: this worker sends keys, the page words them (docs/localization.md "Workers")
import { last_panic, TrackApi } from "../wasm/track/sim"; // the track model only (T-051)
import { NEW_GAME_FRAME } from "../game/cities";
import { frameKindNumber } from "../game/frame";
import { timeZoneTable } from "../game/localTime";
import { START_CASH } from "./saveFile";
import { isMemoryFailure, loadFailKey } from "../game/loadText";
import { letGoSlot, saves } from "./slots";
import { TRAITS } from "./editTraits";
import { PROFILE_VARS, SLOTS } from "../map/profiles";
import { putXferSet } from "./clockDemand";
import { dropFollowUp, followUp, settleOwedNow } from "./clockFollowUp";
import { blocksIn, masksIn, openNetwork, putTerrainIndexIn, putWorldWaterIn, roadFeed, streetsIn } from "./clockGround";
import { restart } from "./clockMain";
import { renumberLineRecords } from "./clockEdits";
import { api, bindCashSync, gameNow, messages, mode, putApi, putHolidaysSent, putMessages, putRowsSent, rowsSent, send, setMode, syncFrame } from "./clockState";
import { forgetEnds } from "./clockRunEnds";
import type { EditOp } from "./protocol";
import { LINE_INFO_STRIDE } from "./infoRows";

// ---------------------------------------------------------------- Rust panics (T-1007)
//
// A panic in the track model aborts the call and leaves wasm-bindgen's borrow on the `TrackApi`
// held, so every later call on it throws. The worker then makes a new `TrackApi` and opens the
// network in it as a load does, from the network as it was after the last load or edit (`kept`;
// an edit's panic always goes back to it, any other panic to the live network when it can still be
// read). The main thread logs the panic and tells the player ("recovered").

export const EDIT_UNDONE: MessageKey = "issues.internal";
export const MODEL_RESTORED: MessageKey = "clockWorker.modelRestored";
export const MODEL_DOWN: MessageKey = "clockWorker.modelDown";
const MODEL_RESTORED_LOST: MessageKey = "clockWorker.modelRestoredLost";
export const SAVE_PANIC: MessageKey = "clockWorker.savePanic";
/** more panics than this in a minute, or in all, and the model is left down: it is failing for a reason a rebuild does not cure */
const MAX_PANICS_PER_MINUTE = 3;
const MAX_PANICS = 8;

type Counts = { cash: number; fleet: number; fleetFast: number; fleetBus: number; fleetFerry: number; fleetFerrySmall: number; fleetFerryLarge: number; fleetTram: number };
/** the network as of the last whole copy (`journal` holds the edits after it), and cash and fleet as of the last edit */
type Kept = Counts & { net: Uint8Array; lineIds: Map<string, string> | null };
export let kept: Kept | null = null;
bindCashSync((cash) => { if (kept) kept.cash = cash; });
function countsNow(a: TrackApi): Counts {
  return { cash: a.cash(), fleet: a.fleet(), fleetFast: a.fleet_fast(), fleetBus: a.fleet_bus(), fleetFerry: a.fleet_ferry(), fleetFerrySmall: a.fleet_ferry_small(), fleetFerryLarge: a.fleet_ferry_large(), fleetTram: a.fleet_tram() };
}
/** T-4713: the id each live line has after a load: a save numbers lines densely (sim save.rs), so a line deleted
 * earlier moves every later line down by one. null when the model cannot answer, so ids stay as they are. */
export function loadedLineIds(a: TrackApi): Map<string, string> | null {
  try {
    const info = a.lines_info(), ids = new Map<string, string>();
    for (let i = 0; i < info.length; i += LINE_INFO_STRIDE) ids.set(String(info[i]), String(ids.size));
    return ids;
  } catch { return null; }
}
function modelNow(a: TrackApi): Kept {
  return { net: a.save(), lineIds: loadedLineIds(a), ...countsNow(a) };
}

// ---------------------------------------------------------------- the crash copy (T-4457)
//
// A whole copy of the network (3-20 ms, 74-99 now and then, on her Asia save) after every edit made the next click
// wait behind it. An edit that only changes track and stops is instead written down (`journal`, with the game time
// it was made at) and the whole copy is taken at a quiet moment (`keepIfDue`, from the worker's once-a-second tick),
// or once the journal is long. A recovery opens the last copy and makes the journalled edits again, in order. Every
// other edit takes a whole copy where it always did, so the journal never holds an edit after one it cannot replay.

/** edits that change only the network, with no money or worker state of their own: made again by `apply` alone (a
 * stop edit with `autoFast` swaps a line's type and settles owed services, so it is not one) */
function replayable(op: EditOp): boolean {
  return !!TRAITS[op.op].replayable && !("autoFast" in op && op.autoFast);
}
interface Journalled { op: EditOp; at: number }
let journal: Journalled[] = [];
/** edits applied so far (`noteApplied`), and how many the last whole copy holds: an edit whose follow-up ends after a
 * copy that already holds it is not written down again */
let applies = 0;
let copyHolds = 0;
/** the last edit written down: a follow-up's end that runs again (a throw part way, T-4457 review F6) writes nothing more */
let lastJournalled = 0;
/** a change to the model that is no edit in the journal went in (a fare): the next copy is a whole one */
let unjournalled = false;
/** the last whole copy opens with the live ids (`save_keeps_ids`): a journalled edit names its nodes, edges and lines by id,
 * and a save renumbers them densely, so with a gap the journal is off until a whole copy is taken without one */
let copyKeepsIds = false;
/** after this many journalled edits the next one takes a whole copy, so a run of clicks with no quiet moment has a bound */
const MAX_JOURNAL = 40;
/** wall ms with no edit before the whole copy and the autosave are taken */
export const QUIET_MS = 1500;
export function noteApplied(): number { return ++applies; }
export function noteUnjournalled() { unjournalled = true; }
/** makes one journalled edit again in the new model (the clock worker's: the masks its geometry needs, then `apply`); false if it was refused */
let replayEdit: ((op: EditOp, at: number) => Promise<boolean>) | null = null;
export function putReplay(f: typeof replayEdit) { replayEdit = f; }

/** Take the crash copy. With `edit` (the edit's follow-up ended): a network-only edit is written down and only the cash and
 * fleet are read; any other edit, and a call with none, takes the whole copy. */
export function keep(edit?: { op: EditOp; n: number; at: number }) {
  try {
    if (edit && kept && copyKeepsIds && !unjournalled && replayable(edit.op) && api!.save_keeps_ids()) {
      if (edit.n > copyHolds && edit.n > lastJournalled) {
        journal.push({ op: edit.op, at: edit.at });
        lastJournalled = edit.n;
      }
      if (journal.length <= MAX_JOURNAL) {
        Object.assign(kept, countsNow(api!));
        return;
      }
    }
    kept = modelNow(api!);
    copyKeepsIds = api!.save_keeps_ids();
    journal = [];
    copyHolds = applies;
    unjournalled = false;
  } catch { /* the model is down; the next panic recovery says so */ }
}

/** No edit for QUIET_MS, none waiting for its follow-up and no train work owed: no click is about to wait for whole-save work. */
export function quiet(): boolean {
  return !!api && !saves.rebuilding && !followUp && !api.owed_left() && Date.now() - saves.editAt >= QUIET_MS;
}
/** The whole copy the journal waits for, when the worker is quiet. */
export function keepIfDue() {
  if ((journal.length || unjournalled) && !modelDown && quiet()) keep();
}

/** T-4764: a recovery's model is half made (the network in, the records not yet moved to its ids): a save made then waits for the end */
let rebuilt: Promise<void> | null = null;
let endRebuild: () => void = () => {};
let rebuildFailed = false;
/** Called by what reads the model for a save or its card: waits out a rebuild in progress, and throws if it did not make a model (an empty one must not be saved) */
export async function afterRebuild() {
  if (!rebuilt) return;
  await rebuilt;
  if (rebuildFailed) throw new Error("the model was not rebuilt");
}

const panicTimes: number[] = [];
let panicCount = 0;
export let modelDown = false;
/** the page has been sent the stopped notice, so an edit after it is refused with nothing more said (T-4109) */
export let downTold = false;
export function putDownTold(v: boolean) { downTold = v; }
/** when the last recovery ended; an error raised before it came from the model it replaced */
let recoveredAt = 0;
/** `?debug=1` probes (dev server only): the next edit panics after it is applied */
export let panicAfterEdit = false;
/** T-3773 probes (dev server only): the next game opened panics after its decode (`?debug=1&loadPanic=1`) */
export let panicOnLoad = false;

export function isPanic(err: unknown): boolean {
  return err instanceof WebAssembly.RuntimeError || (err instanceof Error && /recursive use of an object|null pointer passed to rust/.test(err.message));
}

/** T-2820: a panic's real message. "recursive use of an object" is only the error of the next call on
 * a model a panic has already stopped, so the Rust panic's own text comes first when there is one. */
export function panicWhy(err: unknown): string {
  let rust = "";
  try { rust = last_panic(); } catch { /* the module did not start */ }
  return (rust || (err instanceof Error ? err.message : String(err))).replace(/\s+/g, " ").trim();
}

/** Panic from a call that panics: an id no model has (a `&mut self` call, so the borrow stays held). */
export function panicNow() {
  api!.set_node(0xffffffff, 0, 0, 0, false);
}

/** A new track model over the same WASM instance, set up as the first one is (a panic leaves the
 * old one's borrow held for ever; its memory is left where it is, since freeing a model that
 * stopped half way through a change is not safe). */
export function newModel(): TrackApi {
  const a = new TrackApi(NEW_GAME_FRAME.lon, NEW_GAME_FRAME.lat, true);
  putApi(a);
  // T-3542: trips name profiles by map/profiles.ts's stride, the sim's `params::SLOTS`
  if (a.profile_slots() !== SLOTS) console.error("clock: map/profiles.ts SLOTS disagrees with sim/src/track/params.rs SLOTS", a.profile_slots()); // i18n-ignore
  // T-3346 stage 2: and each slot's train-by-train variants, the sim's `timing::PROFILE_VARS`
  if (a.profile_vars() !== PROFILE_VARS) console.error("clock: map/profiles.ts PROFILE_VARS disagrees with sim/src/track/timing.rs PROFILE_VARS", a.profile_vars()); // i18n-ignore
  putXferSet(null);
  putWorldWaterIn(false);
  putTerrainIndexIn(false);
  blocksIn.clear();
  roadFeed.reset();
  // T-309: each region's local time, kept across loads
  a.set_time_zones(timeZoneTable());
  a.set_empty_frame(frameKindNumber(NEW_GAME_FRAME.kind));
  syncFrame();
  a.clear_water();
  a.set_cash(START_CASH);
  return a;
}

/** A new, empty model in place of one a panic left unusable. */
function replaceModel() {
  (api as unknown as { __destroy_into_raw(): number }).__destroy_into_raw();
  newModel();
  masksIn.clear();
  streetsIn.clear();
  forgetEnds();
  send({ kind: "townClear" });
  putRowsSent(""); putHolidaysSent(rowsSent);
}

/** T-2820: a panic while a game opens: nothing more is asked of the stopped model, and what comes
 * next (the slot it was opened over, a new game, the failure screen) starts on a new one. */
export function afterLoadPanic(err: unknown): string {
  const why = panicWhy(err);
  console.error("Rust panic while opening a game:", why); // i18n-ignore
  replaceModel();
  return why;
}

/** T-3773: what a game that failed to open says (`panicked`: its panic's message): a failed allocation, as a panic
 * or a JS error, is the device's out-of-memory line, so its card tells "won't open here" from damaged */
export function openFailReason(err: unknown, panicked: string | null, otherwise: string): { error: string; why?: string } {
  const text = panicked ?? String(err);
  if (isMemoryFailure(text)) return { error: loadFailKey(text) };
  return panicked !== null ? { error: SAVE_PANIC, why: panicked } : { error: otherwise };
}

/** Rebuild from the kept copy (or the live model's own, when it can still be read). Returns how many journalled edits
 * could not be made again; the slot is then left as it is until the next edit (the rebuilt game holds less than it). */
async function rebuildModel(fromKept: boolean): Promise<number> {
  const old = api!;
  let k = kept;
  if (!fromKept) {
    try { k = modelNow(old); } catch { /* held: use what was kept */ }
  }
  if (!k) throw new Error("no network was kept");
  // a copy read from the live model holds every edit; the one kept, those before the journal's
  const again = k === kept ? journal.slice() : [];
  // the tick's autosave and whole copy wait: the model is half made until the replay ends
  saves.rebuilding = true;
  rebuilt = new Promise<void>((done) => { endRebuild = done; });
  rebuildFailed = true;
  try {
    replaceModel();
    await openNetwork(k.net);
    let made = 0;
    for (const e of again) {
      let ok = false;
      try { ok = !!replayEdit && await replayEdit(e.op, e.at); } catch (err) {
        // a panic leaves the new model's borrow held: open the copy again, without the journal
        console.error("clock: an edit made again after a panic threw; the copy is opened without the edits after it:", err); // i18n-ignore
        replaceModel();
        await openNetwork(k.net);
        made = 0;
        break;
      }
      if (!ok) { console.error(`clock: the edit "${e.op.op}" could not be made again after a panic; the ones after it are lost`); break; } // i18n-ignore
      made++;
    }
    // T-4764: the copy numbers lines densely, the worker's per-line records are still under the old ids
    if (k.lineIds) {
      renumberLineRecords(k.lineIds);
      // the records now follow the copy's own numbering: it is the copy from here on, so no later read applies the map again
      k.lineIds = new Map([...k.lineIds.values()].map((id) => [id, id]));
      if (k !== kept) { kept = k; journal = []; copyHolds = applies; copyKeepsIds = false; unjournalled = false; }
    }
    reopened(k, made);
    rebuildFailed = false;
    return again.length - made;
  } finally {
    saves.rebuilding = false;
    endRebuild(); rebuilt = null;
  }
}

function reopened(k: Kept, made: number) {
  api!.set_fleet(k.fleet);
  api!.set_fleet_fast(k.fleetFast);
  api!.set_fleet_bus(k.fleetBus);
  api!.set_fleet_ferry(k.fleetFerry);
  api!.set_fleet_ferry_small(k.fleetFerrySmall);
  api!.set_fleet_ferry_large(k.fleetFerryLarge);
  api!.set_fleet_tram(k.fleetTram);
  api!.set_cash(k.cash);
  setMode(mode);
  if (made) settleOwedNow(); // what the edits made again owe: their trains are in the fleet already
  restart(gameNow(), "autosave", "rebuilt");
}

/** Rebuild the track model after a panic and tell the main thread. `at`: when the error was raised. */
export async function recover(err: unknown, what: string, notice: string, at: number, fromKept = false) {
  if (modelDown || at <= recoveredAt) return;
  dropFollowUp();
  const now = Date.now();
  panicTimes.push(now);
  while (panicTimes[0] < now - 60_000) panicTimes.shift();
  panicCount++;
  const detail = `Rust panic in ${what}: ${panicWhy(err)}${err instanceof Error && err.stack ? `\n${err.stack}` : ""}`; // i18n-ignore
  try {
    if (panicTimes.length > MAX_PANICS_PER_MINUTE || panicCount > MAX_PANICS) throw new Error("too many panics");
    const lost = await rebuildModel(fromKept);
    saves.dirty = !lost;
    send({ kind: "recovered", detail: lost ? `${detail}\n${lost} journalled edits not made again` : detail, notice: lost ? MODEL_RESTORED_LOST : notice }); // i18n-ignore
  } catch (e) {
    modelDown = true;
    downTold = true;
    send({ kind: "recovered", detail: `${detail}\nnot rebuilt: ${e}`, notice: MODEL_DOWN, down: true }); // i18n-ignore
  }
  recoveredAt = performance.now();
}

/** A panic found outside a message (a timer, a save), rebuilt in turn with the messages. */
export function panicLater(err: unknown, what: string) {
  const at = performance.now();
  putMessages(messages.then(() => recover(err, what, MODEL_RESTORED, at)));
}
/** T-3788: a load into the running game failed (the slot is untouched): the same ending as an open that failed */
export function failInPlace(err: unknown, name: string) {
  const panicked = isPanic(err) ? afterLoadPanic(err) : null;
  const slot = saves.activeSlot;
  letGoSlot();
  send({ kind: "openFailed", from: "slot", slot, name, ...openFailReason(err, panicked, loadFailKey(String(err))) });
  if (panicked === null) console.error("account copy did not load:", err);
}
export function putModelDown(v: typeof modelDown) { modelDown = v; }
export function putPanicAfterEdit(v: typeof panicAfterEdit) { panicAfterEdit = v; }
export function putPanicOnLoad(v: typeof panicOnLoad) { panicOnLoad = v; }
