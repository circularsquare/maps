// The save slot of the game in hand (T-3734): which slot it is in and whether it may be written there, autosave and
// the save by hand, the saves panel's actions, the slot's lease against other tabs, and the game's copy on the
// account (the cloud queue). The clock worker plays the game; it registers what this needs of it (`bindSlots`) and
// calls in. The storage itself is saveFile.ts, the account cloud.ts, a shared map's turn and its saves turnInHand.ts.

import type { MessageKey } from "../i18n"; // type only: this worker sends keys, the page words them (docs/localization.md "Workers")
import type { TrackApi } from "../wasm/track/sim";
import { LEGACY_SAVE_CITY as city, hasGameContent, listSlots, fillEarned, writeSlot, SlotTakenError, renameSlot, leaseSlot, ORIGINAL_SLOT, readStored, listBackups, writeBackup, dropOldBackups, backupSlot, BACKUP_STEPS, slotName, writePending, readSync, writeSync, withRoom, lastSync, deleteClipsOf, type PendingLoad, type SlotBackup, type SlotLease, type SlotSummary, type StoredSave } from "./saveFile";
import type { FromClock, ToClock, WriteBlock } from "./protocol";
import { claim, editedHere, editedThere, fetchGame, GAP_MS, lastListFailure, listGames, newGameId, onTokenGone, removeSlot, sendDeletes, settle as settleCloud, splitOff, tieNew, tiedTo, upload, writeFetched, type AccountList, type CloudContext } from "./cloud";
import { editOf, slotOrigins, syncedEditOf } from "./versions";
import { panicState } from "./clockPanic";
import { becomeShared, mapEdited, mapFlush, mapHeldAgain, mapInHand, mapLeaving, mapLeft, mapLockLost, mapSavedByHand, mapWritten, turnReason } from "./turnInHand";
import { saveDb } from "../game/trackBuild";

/** What this module needs of the clock worker: the game in hand, its model and its message queue. */
export interface SlotHost {
  api(): TrackApi | null;
  drawings(): number[][];
  /** the worker's load count (`game`), which only its `restart` moves */
  game(): number;
  send(msg: FromClock): void;
  gameNow(): number;
  /** `taken` is called at the moment the network is, so what goes with the bytes can be read then */
  saveBytes(taken?: () => void): Promise<Uint8Array>;
  slotSummary(): Promise<SlotSummary>;
  /** T-3869: `make` tried again while it fails for want of memory, the page's demand workers replaced first
   * (`always`: whenever it comes to that, else at most once in ten minutes) */
  roomFor<T>(make: () => Promise<T>, always: boolean): Promise<T>;
  /** T-3869: a failure for want of memory */
  outOfRoom(err: unknown): boolean;
  loadGame(bytes: Uint8Array, from: "autosave" | "file" | "new"): Promise<boolean>;
  /** `f` run in the game's own message queue, after the messages queued before it */
  inQueue(f: () => Promise<void>): Promise<void>;
  isPanic(err: unknown): boolean;
  panicLater(err: unknown, what: string): void;
  /** T-3788: the game in hand failed to load in place: no slot is held, the page goes to the start menu */
  openFailed(err: unknown, name: string): void;
  /** what the edits taken so far still owe, done now, and the temporary crossovers on `line` finished, the gate shut or not
   * (inside `inQueue`) */
  finishEdits(line?: number): Promise<void>;
  /** a station placed still waits for its name */
  nameOwed(): boolean;
  /** the game in hand counts as modded */
  modded(): boolean;
}
let host: SlotHost;
export function bindSlots(h: SlotHost) { host = h; }
export const slotHost = () => host;
const send = (msg: FromClock) => host.send(msg);
const gameNow = () => host.gameNow();
const saveBytes = (taken?: () => void) => host.saveBytes(taken);
const slotSummary = () => host.slotSummary();
const loadGame = (bytes: Uint8Array, from: "autosave" | "file" | "new") => host.loadGame(bytes, from);
const isPanic = (err: unknown) => host.isPanic(err);
const panicLater = (err: unknown, what: string) => host.panicLater(err, what);

/** The slot's state, which the clock worker reads and writes too (a player's change marks it `dirty`, `edited`). */
export const saves = {
  /** T-744, T-1826: the backup tiers' steps (`BACKUP_STEPS`), scaled down by `?backupMs=` for checks */
  backupSteps: BACKUP_STEPS,
  /** T-3734: the `game` the active slot holds, sent with the slot list. It moves when a load into the active slot itself
   * starts a game (`restart`), and for a load into another slot or a view only once that one is made active, so a
   * slot list sent during the load names the game being left. */
  slotGame: 0,
  /** something to autosave; when the last autosave was written */
  dirty: false,
  savedAt: Date.now(),
  saveInFlight: null as Promise<boolean> | null,
  /** the next autosave is a save by hand: it goes to the account at once, with `force` (T-988) */
  byHandNext: false,
  /** T-4457: a paid edit wants a save, which waits for a quiet moment (clock.worker.ts `tick`) */
  due: false,
  /** T-4457: a panic recovery is making the model again: no autosave writes the half-made one */
  rebuilding: false,
  activeSlot: ORIGINAL_SLOT,
  activeLease: null as SlotLease | null,
  /** another tab saved this slot by hand and took its lease (T-1251): autosave stays off here */
  leaseTaken: false,
  /** the start menu's new game (T-677): its slot's name, given at its first write */
  newSlotName: null as { key: string; name: string } | null,
  /** the active slot while nothing is stored under it (a new game's, T-677) */
  unwritten: null as string | null,
  storageReady: true,
  /** `?new=1` (T-320): no slot is written until "Save as a copy" gives the game a slot of its own, and
   * it has no active slot ("") and reads none */
  testPage: false,
  /** T-3257: the game in hand is a network viewed from Community: it has no slot and nothing writes it until Save
   * gives it one under this name, after which it is a game like any other; null otherwise */
  viewing: null as string | null,
  /** T-3257: the viewed game's card for the saves panel (its picture and facts), drawn when it opens and again each
   * time the panel asks */
  viewCard: null as SlotSummary | null,
  saveFailure: undefined as string | undefined,
  /** while the game is being swapped for another slot's (T-743): nothing autosaves */
  switching: false,
  /** T-2552: the slot a game is being loaded into, which becomes the active one only after; for the "loaded" message */
  loadingInto: null as string | null,
  /** T-1826: a player's change (an edit, a list order, sandbox) not yet written, for the page's
   * "leave page?" prompt; the clock's own settling is not one */
  edited: false,
  /** T-5433: the last load lowered counts over their caps (clockMain `restart`), the game's own change like the clock's
   * settling: the slot is written (an open's `dirty` starts from it), but neither `edited` nor `editAt` moves, so an
   * open of another tab's slot asks nothing and a newer account copy is still taken (each load lowers it alike) */
  loadLowered: false,
  unsavedSent: false,
  /** T-7505: the inactive cities the player picked, for the one save the page reloads into; the game running never uses
   * them. `edit`: the pick's time, a player's change like any other; `was`: `editAt` before it */
  nextInactive: undefined as { ids: string[]; edit: number; was: number } | undefined,
  /** T-2037: the game's origin (versions.ts), the time of its latest player change (T-2030: the
   * clock's own saves leave it; `editTime`), and the slot's latest change as this page last read or wrote it, so a
   * save by hand can tell another tab's change it would write over */
  gameOrigin: undefined as string | undefined,
  editAt: 0,
  seenEdit: 0,
  /** Date.now() of that change here, for how long ago it was: `editAt` can be ahead of this computer's clock */
  changedAt: 0,
  /** T-1829: the playing slot's name as last listed, kept should the database be cleared under it */
  activeName: null as { key: string; name: string } | null,
  cloudCtx: null as CloudContext | null,
  /** the slot whose game this page has claimed (or uploaded) on the account */
  cloudClaimed: "",
  /** the slot another device opened: autosave is off here until a save by hand takes it back */
  cloudTaken: "",
  cloudQueue: Promise.resolve() as Promise<unknown>,
  /** the game's first load is done: the claim can follow */
  initDone: false,
  /** T-2614: when the game in hand, whose change did not reach the account, is sent again (0: nothing
   * owed). Autosave sends it too while the game runs; this covers a paused game. */
  cloudRetryAt: 0,
  /** the turn on a shared map, as this page has it; null: it may build (a game that isn't shared). Moved by `setTurn` */
  turn: null as Turn | null,
};

/** `handing`: the turn is being handed over, so nothing more changes the map and its slot is still written;
 * `watching`: someone else may build, and nothing here is saved */
type Turn = "handing" | "watching";
/** whether a change to the map is refused now (`changesMap`) */
export const gateShut = () => saves.turn !== null;
let letGoEdit: (() => void) | null = null;
export function setTurn(turn: Turn | null) {
  saves.turn = turn;
  if (gateShut()) letGoEdit?.();
}
/** For the edit at the head of the queue, which may wait for a download: `letGo` resolves once the gate shuts, and `gone`
 * stays true from then on, also when the gate opens again before that download ends. */
export function holdEdit(): { letGo: Promise<void>; gone: () => boolean } {
  let gone = false;
  const letGo = new Promise<void>((r) => (letGoEdit = () => { gone = true; r(); }));
  if (gateShut()) letGoEdit!();
  return { letGo, gone: () => gone };
}

export function hold(lease: SlotLease | null) {
  saves.activeLease = lease;
  saves.leaseTaken = false;
  void lease?.lost.then(() => {
    if (saves.activeLease !== lease) return;
    saves.activeLease = null;
    saves.leaseTaken = true;
    mapLockLost();
    void publishSlots();
  });
}

/** T-2703, T-3773: a start or an open that failed holds no slot (`writeBlock` "noLease"), so nothing it does
 * afterwards can write one */
export function letGoSlot() {
  saves.activeLease?.release();
  hold(null);
  saves.activeSlot = "";
  saves.unwritten = null;
  saves.newSlotName = null;
  mapLeft();
}

let slotChanges: BroadcastChannel | null = null;
/** T-5215: opened after init sets the channel so beta uses its own BroadcastChannel even when detected from <meta>. */
export function initSlotChannel() {
  if (slotChanges || typeof BroadcastChannel === "undefined") return;
  slotChanges = new BroadcastChannel(`${saveDb()}-save-slots`);
  slotChanges.addEventListener("message", () => { if (host.api()) void publishSlots(); });
}
/** T-3869: a save or download that found no memory even after the demand workers were replaced */
export const NO_MEMORY_TO_SAVE: MessageKey = "clockWorker.noMemoryToSave";
/** What the player is told of a slot write that failed: the browser's own message can be empty (storage full), and an
 * empty one would read as saved. T-3869: short of memory even after the demand workers were replaced, Download needs
 * memory too, so the player is told to free some rather than sent to it. */
function writeFailed(err: unknown): MessageKey {
  console.error("the game could not be saved:", err); // i18n-ignore
  return host.outOfRoom(err) ? NO_MEMORY_TO_SAVE : "clockWorker.browserCouldNotSave";
}

/** T-2037: the game in hand is now `s`'s (a slot opened, a copy taken in) */
export function heldFrom(s: { origin?: string; edit?: number; at: number }) {
  saves.gameOrigin = s.origin;
  saves.editAt = saves.seenEdit = editOf(s);
}
/** T-2037: a game that starts here (a new game, a file opened): an origin of its own */
export function heldNew() {
  saves.gameOrigin = newGameId();
  saves.editAt = saves.changedAt = Date.now();
  saves.seenEdit = 0;
}
/** The time of a player's change made now. Two changes are told apart by it alone, so it never repeats or goes back, whatever
 * the computer's clock does. */
function editTime(): number {
  saves.changedAt = Date.now();
  return Math.max(saves.changedAt, saves.editAt + 1, saves.seenEdit + 1);
}
/** Mark the active game dirty/edited now, so autosave and cloud sync pick up the change. Not while watching, when
 * nothing here is saved; while the turn is handed over the last write still takes in the name of a station just built. */
export function markEdited() {
  if (saves.turn === "watching") return;
  saves.dirty = saves.edited = true;
  saves.editAt = editTime();
  mapEdited();
}

/** Why the game in hand may not be written to its slot now, first match in the order the saves panel names it; null if
 * it may. `attempting`: for a write about to be tried, which is itself the retry of a failed write or
 * of missing storage, so those two do not block it. */
function writeBlock(attempting = false): WriteBlock | null {
  if (saves.turn === "watching") return "watching";
  if (!attempting && saves.saveFailure) return "failed";
  if (!attempting && !saves.storageReady) return "storage";
  if (saves.activeSlot && saves.cloudTaken === saves.activeSlot) return "otherDevice";
  // T-6420: a page started on a picked file or backup holds no slot until it has opened
  if (!saves.activeLease) return saves.viewing !== null ? "viewing" : saves.testPage ? "testPage" : saves.leaseTaken ? "otherTab" : saves.switching ? "switching" : "noLease";
  if (saves.switching) return "switching";
  return null;
}
/** the slot is someone else's to write, or nobody's: leaving loses only a player's change */
const NOT_MINE: ReadonlySet<WriteBlock | null> = new Set(["watching", "otherDevice", "viewing", "testPage", "otherTab", "noLease"]);
const BLOCK_REASON: Record<Exclude<WriteBlock, "watching" | "failed" | "switching">, MessageKey> = {
  storage: "clockWorker.noStorage", otherDevice: "clockWorker.otherDevice", viewing: "clockWorker.viewing",
  testPage: "clockWorker.testPage", otherTab: "clockWorker.otherTabSaved", noLease: "clockWorker.otherTabOpened",
};
/** a swap lasts a moment and the slot stays this page's, so the page is told it is writable meanwhile */
function writableNow(): boolean {
  const b = writeBlock();
  return b === null || b === "switching";
}
/** T-1826: tell the page whether closing it would lose a change: one made while nothing can write it. */
export function noteUnsaved() {
  const on = saves.edited && !writableNow();
  if (on !== saves.unsavedSent) send({ kind: "unsaved", on: (saves.unsavedSent = on) });
}

export async function publishSlots(error?: string) {
  mapLeft();
  let slots: Awaited<ReturnType<typeof listSlots>> = [];
  let backups: SlotBackup[] = [];
  try {
    slots = await listSlots(); saves.storageReady = true;
    if (saves.activeSlot) backups = await listBackups(saves.activeSlot);
  } catch { saves.storageReady = false; }
  const mine = slots.find((s) => s.key === saves.activeSlot);
  if (mine) saves.activeName = { key: mine.key, name: mine.name };
  const block = writeBlock();
  const writable = writableNow();
  noteUnsaved();
  const reason: MessageKey | string | undefined = block === null || block === "switching" ? undefined
    : block === "failed" ? saves.saveFailure
    : block === "watching" ? turnReason()
    : block === "noLease" && !navigator.locks ? "clockWorker.noLocks"
    : BLOCK_REASON[block];
  const view = saves.viewing !== null ? { viewing: { ...saves.viewCard, key: "", name: saves.viewing, at: 0, day: Math.floor(gameNow() / 86400) } } : {};
  send({ kind: "saveSlots", slots, active: saves.activeSlot, game: saves.slotGame, writable, at: slots.find(s => s.key === saves.activeSlot)?.at ?? 0, block: block ?? undefined, reason, error, backups, ...view });
}

async function flushBeforeSwitch() {
  // T-3257: a viewed game is let go unsaved (the page asked the player first)
  if (saves.viewing !== null) return;
  // T-1826, T-2843 finding 4: a slot this page may not write is left as it was; only a change the player made here
  // would be lost (the clock's own settling is not one)
  if (NOT_MINE.has(writeBlock(true))) {
    if (saves.edited) throw new Error("clockWorker.copyBeforeLeaving" satisfies MessageKey);
    return;
  }
  // A permanently stopped game can only leave on its last autosave.
  if (!await autosave() && !panicState.modelDown) throw new Error("clockWorker.couldNotSaveLeaving" satisfies MessageKey);
}

/** T-743: Open a file and a backup's restore each put the game in a slot of its own, named `name`, written at once; the
 * game being played is saved first and keeps its slot. `load` replaces the game (throwing changes nothing). A test page
 * has no slot to keep: the game is replaced in the page and owns none. */
export async function intoNewSlot(name: string, load: () => Promise<unknown> | void, version?: { origin?: string; edit: number; at: number }) {
  // T-2037: a backup opened is a version of its game (`version`); a file starts one
  const held = () => { if (version) { heldFrom(version); saves.gameOrigin ??= newGameId(); saves.seenEdit = 0; } else heldNew(); };
  if (saves.testPage) {
    await load();
    held();
    saves.activeLease?.release();
    saves.activeSlot = "";
    saves.activeLease = null;
    saves.dirty = true;
    await publishSlots();
    return;
  }
  await flushBeforeSwitch();
  const key = "slot-" + crypto.randomUUID();
  const lease = await leaseSlot(key);
  saves.switching = true;
  saves.loadingInto = key;
  try {
    await load();
  } catch (err) { lease?.release(); throw err; } finally { saves.switching = false; saves.loadingInto = null; }
  held();
  saves.activeLease?.release();
  saves.activeSlot = key;
  saves.slotGame = host.game();
  hold(lease);
  saves.viewing = saves.viewCard = null;
  saves.unwritten = key;
  saves.newSlotName = { key, name };
  saves.saveFailure = undefined;
  saves.dirty = true;
  saves.savedAt = Date.now();
  // T-3687: an empty game is not written (autosave), and the page must still hear which slot it is in
  if (!await autosave() || saves.unwritten === key) await publishSlots();
  slotChanges?.postMessage({ key });
}

/** T-3257: a network viewed from Community replaces the game in hand (saved first) and is held in no slot: it plays
 * as any game, and nothing writes it until Save (`saveView`) gives it a slot named `name`. */
export async function intoView(name: string, load: () => Promise<unknown>) {
  await flushBeforeSwitch();
  saves.switching = true;
  saves.loadingInto = ""; // the "loaded" it sends names no slot
  try { await load(); } finally { saves.switching = false; saves.loadingInto = null; }
  heldNew();
  saves.activeLease?.release();
  hold(null);
  saves.activeSlot = "";
  saves.slotGame = host.game();
  saves.activeName = null;
  saves.unwritten = null;
  saves.newSlotName = null;
  saves.saveFailure = undefined;
  saves.dirty = saves.edited = false;
  saves.viewing = name;
  saves.viewCard = await slotSummary().catch(() => null);
  await publishSlots();
}

/** T-3257: Save on a viewed game: a slot of its own under the view's name, a game like any other from then on. Throws
 * why it could not be saved. */
async function saveView() {
  await saveCopy(saves.viewing ?? undefined);
  send({ kind: "savedByHand", at: saves.savedAt });
}

// T-988: games on the account (workers/cloud.ts, notes/T-988.md). The main thread posts the account;
// each slot write goes up after it (a save by hand at once, autosaves at most every GAP_MS), and the
// game opened is claimed on the account. All of it runs in one queue of its own, so the game's
// messages never wait on the network; only the swap of the game in hand goes through theirs.
const cloudTimers = new Map<string, ReturnType<typeof setTimeout>>();
function cloudRun(f: () => Promise<unknown>): Promise<unknown> {
  saves.cloudQueue = saves.cloudQueue.then(f).catch(() => {});
  return saves.cloudQueue;
}
onTokenGone((token) => send({ kind: "accountGone", token }));

/** After slot `key` was written: up now (`force`, a save by hand), or once the gap since its last
 * upload has passed. `fresh`: the slot's first write, which ties it to the account signed in. */
export async function cloudAfterWrite(key: string, force: boolean, fresh: boolean) {
  if (mapInHand()?.key === key) return mapWritten(force);
  const ctx = saves.cloudCtx;
  if (!ctx || saves.testPage) return;
  let rec = await readSync(key);
  if (!rec && fresh) rec = await tieNew(ctx, key);
  if (!tiedTo(rec, ctx) || !ctx.on) return;
  const wait = force ? 0 : (rec.upAt ?? 0) + GAP_MS - Date.now();
  if (wait > 0) {
    if (!cloudTimers.has(key)) cloudTimers.set(key, setTimeout(() => { cloudTimers.delete(key); void cloudUp(key); }, wait));
    return;
  }
  clearTimeout(cloudTimers.get(key));
  cloudTimers.delete(key);
  await cloudUp(key, force);
}

/** Slot `key` up as stored. The game in hand is claimed first; a 409 "elsewhere" on it means another
 * device opened it, and this page gives way (a save by hand sends `force` and takes it back). */
export function cloudUp(key: string, force = false): Promise<unknown> {
  return cloudRun(() => upNow(key, force));
}
async function upNow(key: string, force: boolean) {
  const ctx = saves.cloudCtx;
  if (!ctx?.on || saves.testPage || mapInHand()?.key === key) return;
  if (key === saves.activeSlot && !force && saves.cloudClaimed !== key) { await openOnAccount(ctx); await publishSlots(); return; }
  const [s, rec] = await Promise.all([readStored(key), readSync(key)]);
  // T-2030: the clock's own saves go up with the next player change, a save by hand or a rename
  if (!force && (!s || !rec || !editedHere(s, rec))) { if (key === saves.activeSlot) upFailed(false); return; }
  let map: string | undefined;
  const there = async () => {
    const list = s && tiedTo(rec, ctx) ? await listGames(ctx) : null;
    map = sharedIn(list, rec?.id);
    return list?.games.find((g) => g.id === rec!.id);
  };
  let r: Awaited<ReturnType<typeof upload>>;
  const g = force ? await there() : undefined;
  if (map && key === saves.activeSlot) return becomeShared(key, map);
  // T-2037: a save by hand never writes over a player change made elsewhere: this version splits off
  if (g && editedThere(g, rec!)) r = await splitOff(ctx, key);
  else r = await upload(ctx, key, force);
  if (r === "elsewhere") {
    // T-2030: a device that opened the game but changed nothing this one lacks does not take it
    const w = await there();
    if (map && key === saves.activeSlot) return becomeShared(key, map);
    if (w && !map && !editedThere(w, rec!) && editedHere(s!, rec!)) r = await upload(ctx, key, true);
  }
  if (key === saves.activeSlot && r === "ok") { saves.cloudClaimed = key; if (saves.cloudTaken === key) saves.cloudTaken = ""; }
  if (key === saves.activeSlot && r === "elsewhere") await giveWay(key);
  if (key === saves.activeSlot) upFailed(r === "failed");
  await publishSlots();
}
/** The shared map the account's game `id` is, by its list of games. */
const sharedIn = (list: AccountList | null, id: string | undefined) => list?.shared?.mine.find((m) => m.game === id)?.map;

export const CLOUD_RETRY_MS = 60_000;
function upFailed(failed: boolean) {
  saves.cloudRetryAt = failed ? Date.now() + CLOUD_RETRY_MS : 0;
}

async function giveWay(key: string) {
  saves.cloudTaken = key;
  saves.cloudClaimed = "";
  const rec = await readSync(key);
  if (rec) await writeSync(key, { ...rec, gaveWay: true });
}

/** The page hides or closes: anything waiting for the gap goes now (best effort, a closing page can cut it). */
export function cloudFlush(closing = false) {
  for (const [key, t] of cloudTimers) { clearTimeout(t); cloudTimers.delete(key); void cloudUp(key); }
  if (mapInHand()) return closing ? void mapLeaving() : mapFlush();
  if (saves.activeSlot && saves.cloudTaken !== saves.activeSlot) void cloudUp(saves.activeSlot);
}

/** Settle every other slot this page can lock, then claim the game in hand. */
export function cloudKick(): Promise<unknown> {
  return cloudRun(async () => {
    const ctx = saves.cloudCtx;
    if (!ctx?.on || saves.testPage || !saves.initDone) return;
    await settleCloud(ctx, saves.activeSlot);
    await openOnAccount(ctx);
    await publishSlots();
  });
}

/** The game in hand claimed on the account. A newer account copy replaces it if nothing changed here
 * (the page loads it in place), else this browser's version carries on as a fork in a new slot and
 * the old slot takes the account's. Offline it plays on and claims when back. */
async function openOnAccount(ctx: CloudContext) {
  const key = saves.activeSlot;
  if (!key || mapInHand() || !saves.activeLease || saves.cloudClaimed === key || saves.cloudTaken === key) return;
  let [stored, rec] = await Promise.all([readStored(key), readSync(key)]);
  if (!stored || !tiedTo(rec, ctx)) return; // a new game not written yet, or not on this account
  const list = await listGames(ctx);
  // T-2030: a player change here, written or not; the clock's own saves are not one
  const changed = () => editedHere(stored!, rec!) || (saves.dirty && saves.editAt > syncedEditOf(rec!));
  if (!list) {
    // unreachable: the game plays on, "Not on your account yet" while it has changed here
    if (saves.activeSlot === key && editedHere(stored, rec)) { upFailed(true); await writeSync(key, { ...rec, error: lastListFailure() }); await publishSlots(); }
    return;
  }
  if (saves.activeSlot !== key) return;
  const map = sharedIn(list, rec!.id);
  if (map) return becomeShared(key, map);
  const g = list.games.find((x) => x.id === rec!.id);
  if (!g) {
    if (list.tombstones.some((t) => t.id === rec!.id)) {
      // deleted on another device: a game changed here is kept as a new account game; one not
      // changed stays in this browser only, so playing it brings back nothing the player deleted
      if (!changed()) { await writeSync(key, { ...rec, acct: undefined, local: true }); return; }
      rec = { ...rec, id: newGameId(), rev: 0, syncedAt: 0, edit: undefined };
      await writeSync(key, rec);
    }
    const r = await upload(ctx, key);
    if (r === "ok") saves.cloudClaimed = key;
    upFailed(r === "failed");
    return;
  }
  if (g.rev < rec.rev) { rec = { ...rec, rev: g.rev }; await writeSync(key, rec); }
  if (g.rev === rec.rev) {
    const c = await claim(ctx, rec);
    if (c !== "ok") { if (c === "failed" && editedHere(stored, rec)) upFailed(true); return; } // tried again at the next save
    saves.cloudClaimed = key;
    rec = (await readSync(key)) ?? rec;
    if (rec.gaveWay) await writeSync(key, rec = { ...rec, gaveWay: undefined });
    if (editedHere((await readStored(key)) ?? stored, rec)) upFailed(await upload(ctx, key) === "failed");
    return;
  }
  if (changed()) {
    // T-2037: changed on both sides, this game in hand stays as it is: saved over a copy the clock alone
    // moved on (T-2030), else split off as a version of its own beside the account's
    if (!await autosave()) { upFailed(true); return; }
    const r = editedThere(g, rec) ? await splitOff(ctx, key) : await upload(ctx, key, true);
    if (r === "ok" && saves.activeSlot === key) saves.cloudClaimed = key;
    if (saves.activeSlot === key) upFailed(r === "failed");
    return;
  }
  if (rec.badRev === g.rev) return; // T-3788: this copy did not load here
  const got = await fetchGame(ctx, g);
  if (!got) return;
  let took = false;
  // through the game's own queue: nothing edits the game while it is swapped
  await host.inQueue(async () => {
    if (saves.activeSlot !== key || !saves.activeLease) return;
    stored = (await readStored(key)) ?? stored;
    if (changed()) return; // a change came meanwhile: settled at the next save
    // T-3788: the slot is replaced only once the copy has loaded; a copy that fails leaves it as it was
    saves.switching = true;
    try { await loadGame(got.stored.bytes, "autosave"); }
    catch (err) {
      await writeSync(key, { ...rec!, badRev: g.rev }).catch(() => {});
      host.openFailed(err, slotName(key, stored));
      return;
    } finally { saves.switching = false; }
    saves.dirty = saves.loadLowered;
    try { await writeFetched(ctx, key, got); } catch { saves.dirty = true; } // the game in hand is the account's: autosave writes it
    heldFrom(got.stored);
    saves.savedAt = got.stored.at;
    took = true;
  });
  if (took && saves.activeSlot === key) {
    const now = await readSync(key);
    if (now && await claim(ctx, now) === "ok") saves.cloudClaimed = key;
  }
}

/** T-1196: a file or backup picked before the page reloaded */
type PickedLoad = Exclude<PendingLoad, { kind: "new" }>;
/** The name of the slot a picked game goes into. */
export const pendingName = (p: PickedLoad): string => p.name || (p.kind === "import" ? "Loaded game" : slotName(backupSlot(p.key))); // i18n-ignore: a stored name
/** A picked game's bytes and (T-2037) the game it is a version of. T-6420: a backup opens from its own record alone, as
 * the slot it backs up may be one the browser cannot read; one that cannot be read itself, or has gone, throws. */
export async function pendingGame(p: PickedLoad): Promise<{ bytes: Uint8Array; version?: { origin?: string; edit: number; at: number } }> {
  if (p.kind === "import") return { bytes: p.bytes, version: p.origin ? { origin: p.origin, edit: p.edit ?? Date.now(), at: p.edit ?? Date.now() } : undefined };
  const backup = await readStored(p.key);
  if (!backup) throw new Error("That backup no longer exists.");
  return { bytes: backup.bytes, version: { origin: backup.origin ?? p.origin, edit: editOf(backup), at: backup.at } };
}

/** T-1196: the page reloads into another game, which frees all of this one's memory: the game in
 * hand is saved and its slot let go (the reloaded page's worker takes the next) */
export function leave(msg: Extract<ToClock, { kind: "leave" }>, opening = false): Promise<void> {
  return (lastLeave = leaveNow(msg, opening));
}
/** the latest leave, which a `stay` waits for (a leave of a game still opening is not queued behind the others) */
let lastLeave: Promise<void> = Promise.resolve();
async function leaveNow(msg: Extract<ToClock, { kind: "leave" }>, opening: boolean) {
  try {
    // T-3478: a game still opening has nothing changed to save (its edits wait behind the load), and
    // its model may hold an empty network between steps, so it is let go as it is in storage
    if (msg.inactive) {
      // (asked here, as a leave can come ahead of the queue)
      if (gateShut()) throw new Error(turnReason());
      const failed = "clockWorker.couldNotSaveLeaving" satisfies MessageKey;
      if (opening || panicState.modelDown) throw new Error(failed);
      while (saves.saveInFlight) await saves.saveInFlight; // that one is of the game as it is
      saves.nextInactive = { ids: msg.inactive, edit: editTime(), was: saves.editAt };
      saves.editAt = saves.nextInactive.edit;
      saves.dirty = true;
      if (saves.viewing !== null) await saveCopy(saves.viewing); // T-7740: the pick needs a slot to be saved in
      else if (!await autosave()) throw new Error(failed);
    } else if (opening) saves.switching = true;
    else if (!saves.testPage) await flushBeforeSwitch();
    if (msg.pending) {
      try { await writePending(msg.pending); }
      catch { throw new Error("Browser storage is unavailable. Download this game as a file to keep it."); }
    }
    if (!opening) await mapLeaving();
    saves.activeLease?.release();
    saves.activeLease = null;
    send({ kind: "left" });
  } catch (err) {
    dropNextInactive();
    send({ kind: "left", error: (err as Error).message });
  }
}
/** The game plays on with the inactive cities it has, and its slot is written so again. */
function dropNextInactive() {
  const next = saves.nextInactive;
  if (!next) return;
  // written already, and maybe on the account: going back is a change after it. Never written: there was none
  if (saves.editAt === next.edit) saves.editAt = saves.seenEdit === next.edit ? editTime() : next.was;
  saves.nextInactive = undefined;
  saves.dirty = true;
}

/** T-4408: the page stopped waiting for a leave and plays on (`stayInSlot`): the slot it let go is held again, unless
 * another tab has taken it meanwhile (then the page says so), so autosave goes on. Handled after that leave, as the
 * worker takes messages in order. */
export async function stay() {
  await lastLeave;
  saves.switching = false;
  dropNextInactive();
  if (saves.activeLease) mapHeldAgain(); // the turn may have been given back all the same
  else if (saves.activeSlot && !saves.leaseTaken && saves.viewing === null && !saves.testPage) {
    const lease = await leaseSlot(saves.activeSlot);
    if (lease) { hold(lease); mapHeldAgain(); }
    else { saves.leaseTaken = true; mapLockLost(); }
  }
  await publishSlots();
}

/** T-1852: the game being played is deleted (its backups and account copy with it); nothing may write
 * the slot again, and the page then reloads to the start menu on "left". */
async function deletePlaying() {
  const key = saves.activeSlot;
  try {
    if (!saves.activeLease) throw new Error("That slot is open in another tab. Close it before changing this save.");
    if (mapInHand()?.lent) { // the map goes on without this player, with what they built
      await mapLeaving();
      await flushBeforeSwitch(); // what the server didn't get is kept from the slot (`removeSlot`)
    }
    saves.switching = true; // autosave stands off from here
    if (saves.saveInFlight) await saves.saveInFlight;
    saves.dirty = saves.edited = false;
    saves.byHandNext = false;
    saves.unwritten = null;
    saves.newSlotName = null;
    const origin = slotOrigins(await listSlots().catch(() => [])).get(key);
    await removeSlot(key);
    if (origin) await deleteClipsOf(origin);
    saves.activeLease.release();
    hold(null);
    saves.activeSlot = "";
    saves.activeName = null;
    const ctx = saves.cloudCtx;
    // the account's copy goes before the page reloads, or the next menu lists it as a game only online
    if (ctx) await Promise.race([cloudRun(() => sendDeletes(ctx)), new Promise((go) => setTimeout(go, 5000))]);
    await publishSlots();
    slotChanges?.postMessage({ key });
    send({ kind: "left" });
  } catch (err) {
    saves.switching = false;
    await publishSlots((err as Error).message);
    send({ kind: "left", error: (err as Error).message });
  }
}

/** T-1447: clips pasted into the game in hand since its last slot write began, deleted in the transaction of the
 * first write holding them (`takeClips`). Another game put in hand starts a new box (`newClipBox`), so a paste never
 * saved stays waiting for its game, and a write that fails puts its clips back in the box it took them from. */
let clipBox: string[] = [];
export function notePasted(key: string) { clipBox.push(key); }
export function newClipBox() { clipBox = []; }
export function takeClips(): { keys: string[]; putBack: () => void } {
  const box = clipBox, keys = box.splice(0);
  return { keys, putBack: () => { box.unshift(...keys); } };
}

/** T-7596: old backups are looked for once a day on a page left open, in one game after each autosave (`dropping`) */
let nextDrop = 0, dropping: AsyncGenerator<number, void> | null = null;
async function dropOld(key: string) {
  if (!dropping) {
    if (Date.now() < nextDrop) return;
    nextDrop = Date.now() + 86400_000;
    dropping = dropOldBackups(Date.now());
  }
  const step = await dropping.next().catch(() => null); // a list that could not be read ends it for the day
  if (!step || step.done) dropping = null;
  if (!step?.value) return;
  await publishSlots();
  slotChanges?.postMessage({ key });
}

/** The game in hand as a slot's record. Changes go on while it is made, so `edit` is the last one in its bytes. */
export async function gameRecord(name?: string): Promise<StoredSave> {
  const day = Math.floor(gameNow() / 86400);
  let edit = 0;
  const [bytes, summary] = await Promise.all([saveBytes(() => { edit = saves.editAt; }), slotSummary()]);
  // T-2037: a game from before T-2037 is given its origin by `stampAll`, kept by writeSlot meanwhile
  return { bytes, at: Date.now(), day, city, ...summary, name, origin: saves.gameOrigin, edit: edit || undefined };
}
/** Other tabs list slot `key` again. */
export const tellTabs = (key: string) => slotChanges?.postMessage({ key });

export function autosave(): Promise<boolean> {
  if (saves.saveInFlight) return saves.saveInFlight.then(ok => saves.dirty && ok ? autosave() : ok);
  if (!saves.dirty) return Promise.resolve(true);
  const api = host.api();
  if (!api || saves.rebuilding || writeBlock(true)) return Promise.resolve(false);
  if (saves.unwritten === saves.activeSlot && !hasGameContent(host.drawings(), () => !!api.nodes_info().length || !!api.lines_info().length)) {
    saves.dirty = saves.edited = false;
    return Promise.resolve(true);
  }
  const key = saves.activeSlot; // an in-flight write must never move to the next slot
  const lease = saves.activeLease;
  const force = saves.byHandNext;
  const wasEdited = saves.edited;
  saves.byHandNext = false;
  saves.due = false;
  saves.dirty = saves.edited = false;
  const clips = takeClips(), clipsIn = clips.keys;
  const map = mapInHand();
  saves.saveInFlight = (async () => {
    try {
      // T-3869: made and written again while it fails for want of memory, the page's demand workers replaced first
      const { record: { name, ...record }, fresh } = await host.roomFor(async () => {
        const record = await gameRecord(saves.newSlotName?.key === key ? saves.newSlotName.name : undefined);
        const lastName = saves.activeName?.key === key ? saves.activeName.name : undefined;
        // T-1829: a failed write tries once more, on a connection opened again and, when the browser
        // is out of room, with the demand caches dropped
        // T-3611: the lease may have been taken while the save was built, and the message saying so may not have
        // arrived: the write itself refuses a slot another tab saved since this one read it
        const ids = map && { seen: map.write, next: newGameId() };
        const write = () => { if (saves.activeLease !== lease) throw new SlotTakenError(); return writeSlot(key, record, lastName, saves.seenEdit, { drop: clipsIn, write: ids ?? undefined }); };
        const fresh = await withRoom(write);
        if (ids) { map.write = ids.next; map.written = { edit: editOf(record), at: record.at }; }
        return { record, fresh };
      }, force || !!saves.nextInactive);
      // T-1829: a slot this game had written found gone (the browser's storage cleared under it):
      // the game is written again above, and its tie to the account put back
      const first = fresh && saves.unwritten === key;
      const rec = fresh && !first ? lastSync(key) : null;
      if (rec) await writeSync(key, rec);
      if (name) saves.newSlotName = null;
      if (saves.unwritten === key) saves.unwritten = null;
      await writeBackup(key, record, saves.backupSteps);
      void cloudAfterWrite(key, force, first); // T-988
      saves.savedAt = record.at;
      saves.seenEdit = editOf(record);
      saves.saveFailure = undefined;
      send({ kind: "saved", at: record.at });
      await publishSlots();
      slotChanges?.postMessage({ key });
      void dropOld(key).catch(() => {});
      return true;
    } catch (err) {
      saves.dirty = true;
      saves.edited ||= wasEdited;
      clips.putBack();
      if (err instanceof SlotTakenError && map) {
        map.strange = true;
        return false;
      }
      if (err instanceof SlotTakenError) {
        // another tab holds the slot now: autosave stays off here until a save by hand takes it back
        if (saves.activeLease === lease) { saves.activeLease = null; saves.leaseTaken = true; }
        await publishSlots();
        return false;
      }
      if (isPanic(err)) { panicLater(err, "autosave"); return false; } // not the browser's fault, and rebuilt then saved
      saves.savedAt = Date.now(); // retry on the next autosave interval, rather than every tick
      saves.saveFailure = writeFailed(err);
      await publishSlots(saves.saveFailure);
      return false;
    } finally { saves.saveInFlight = null; }
  })();
  return saves.saveInFlight;
}

/** T-2037: before this tab writes over slot `key` (whose lease it just took), a player change another
 * tab wrote there that this one never read moves to a slot of its own, a version of the same game
 * still tied to the account game it went up as; this slot is tied to a new one. */
async function keepOtherTabs(key: string) {
  const [stored, rec] = await Promise.all([readStored(key), readSync(key)]);
  if (!stored || editOf(stored) <= saves.seenEdit) return;
  saves.seenEdit = editOf(stored); // read here now: this tab's next save is meant to replace it
  const to = "slot-" + crypto.randomUUID();
  const lease = await leaseSlot(to);
  try {
    await writeSlot(to, { ...stored, origin: stored.origin ?? saves.gameOrigin });
    if (rec) await writeSync(to, rec);
  } finally { lease?.release(); }
  if (rec?.acct) await writeSync(key, { id: newGameId(), acct: rec.acct, rev: 0, syncedAt: 0 });
  else if (rec) await writeSync(key, { ...rec, id: newGameId() });
  slotChanges?.postMessage({ key: to });
}

/** T-1251: the slot written now, autosave on or off. A tab without the slot's lease takes it from
 * the tab holding it, whose autosave then stops; an empty new game is written too. */
async function saveByHand() {
  try {
    if (writeBlock(true) === "watching") throw new Error(turnReason());
    if (saves.viewing !== null) return await saveView();
    if (saves.testPage || !saves.activeSlot) throw new Error("This test page keeps no saved game. Make a copy to keep it.");
    if (!saves.activeLease) {
      const lease = await leaseSlot(saves.activeSlot, true);
      if (!lease) throw new Error("This browser cannot protect save slots. Download the game as a file instead.");
      hold(lease);
      await keepOtherTabs(saves.activeSlot);
    }
    // T-988: a game another device opened is taken back, the account's copy kept there as a backup
    if (saves.cloudTaken === saves.activeSlot) saves.cloudTaken = "";
    if (saves.unwritten === saves.activeSlot) saves.unwritten = null;
    saves.saveFailure = undefined;
    saves.dirty = true;
    saves.byHandNext = true;
    // T-3698: a write refused because another tab saved the slot meanwhile; the next save by hand takes it back
    if (!await autosave()) throw new Error(writeBlock(true) === "otherTab" ? "clockWorker.savedInOtherTab" : saves.saveFailure ?? "clockWorker.couldNotSave");
    send({ kind: "savedByHand", at: saves.savedAt });
    mapSavedByHand();
  } catch (err) {
    send({ kind: "savedByHand", error: (err as Error).message });
    await publishSlots((err as Error).message);
  }
}

/** The game in hand written to a new slot named `name`, which it is in from then on. */
async function saveCopy(name?: string) {
  const key = "slot-" + crypto.randomUUID();
  const lease = await leaseSlot(key);
  if (!lease) throw new Error("This browser cannot protect save slots. Download the game as a file instead.");
  // T-1447: a write already out holds the pastes it took, and puts them back if it fails: the copy takes them after
  if (saves.saveInFlight) await saves.saveInFlight.catch(() => false);
  const clips = takeClips();
  try {
    // T-2037: a copy is another version of the same game
    saves.gameOrigin ??= newGameId();
    // T-3869: made and written again while it fails for want of memory, as a save by hand is
    const record = await host.roomFor(async () => {
      const record = await gameRecord(name?.trim() || "Saved game"); // i18n-ignore: a stored name
      await withRoom(() => writeSlot(key, record, undefined, undefined, { drop: clips.keys }));
      return record;
    }, true).catch((err) => { throw new Error(writeFailed(err)); });
    saves.seenEdit = editOf(record);
    void cloudAfterWrite(key, false, true); // T-988: a new game on the account
    // Finish earlier writes before releasing the old slot's guard. The new copy is already safe.
    if (saves.activeLease) await autosave();
    saves.activeLease?.release();
    saves.activeSlot = key;
    hold(lease);
    setTurn(null); // the copy is the player's own
    saves.viewing = saves.viewCard = null;
    saves.saveFailure = undefined;
    saves.dirty = true;
    saves.edited = saves.editAt > editOf(record); // the copy has the changes up to its bytes: leaving it loses none of those
    saves.savedAt = Date.now();
  } catch (err) { clips.putBack(); lease.release(); throw err; }
  await publishSlots();
  slotChanges?.postMessage({ key: saves.activeSlot });
}

let fillingEarned = false;
async function refreshEarned() {
  if (fillingEarned) return;
  fillingEarned = true;
  try {
    if (await fillEarned()) {
      await publishSlots();
      slotChanges?.postMessage({ key: saves.activeSlot });
    }
  } catch { /* Storage may be unavailable. Keep this game's medals usable. */ }
  finally { fillingEarned = false; }
}

export async function manageSlot(msg: Extract<ToClock, { kind: "saveSlot" }>) {
  if (msg.action === "earned") return void refreshEarned();
  try {
    if (msg.action === "refresh") {
      if (saves.viewing !== null) saves.viewCard = await slotSummary().catch(() => saves.viewCard);
      await publishSlots();
      return;
    }
    if (msg.action === "save") { await saveByHand(); return; }
    if (msg.action === "create") return await saveCopy(msg.name);
    const key = msg.key;
    if (!key) throw new Error("Choose a save slot first.");
    if (msg.action === "delete" && key === saves.activeSlot) { await deletePlaying(); return; }
    const temporary = key === saves.activeSlot ? null : await leaseSlot(key);
    if (key === saves.activeSlot ? !saves.activeLease : !temporary) throw new Error("That slot is open in another tab. Close it before changing this save.");
    try {
      if (msg.action === "rename") {
        // a shared map's name goes with a save, which takes the turn, and it is the owner's to give
        const map = mapInHand();
        if ((await readSync(key))?.shared && (map?.key !== key || map.lent || gateShut())) throw new Error(turnReason());
        await renameSlot(key, msg.name ?? "");
        if (map?.key === key) { markEdited(); saves.byHandNext = true; void autosave(); }
      } else await removeSlot(key); // T-988: from the account too
    } finally { temporary?.release(); }
    // T-988: a rename goes up at once; a deletion now, or at the next chance
    const ctx = saves.cloudCtx;
    if (ctx && msg.action === "rename") void cloudRun(async () => { if (await upload(ctx, key) === "ok" && key === saves.activeSlot) saves.cloudClaimed = key; await publishSlots(); });
    else if (ctx) void cloudRun(() => sendDeletes(ctx));
    await publishSlots();
    slotChanges?.postMessage({ key: saves.activeSlot });
  } catch (err) { await publishSlots((err as Error).message); }
}
