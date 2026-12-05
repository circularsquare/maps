// Save-slot, export/import, shared-view, and game-switch / reload helpers (extracted from clockClient.ts, T-5109).

import { t } from "../i18n";
import { signal } from "@preact/signals";
import { ask } from "../game/ui";
import { afterStopEdits, say, stopsQueued, world } from "../game/world";
import type { FromClock, ToClock } from "./protocol";
import { loadFailText } from "../game/loadText";
import { decodeSave, isDamagedError, isNewerError, isUncheckedError, readStored, writePending, type NewGameSpec, type PendingLoad, type SaveSlot } from "./saveFile";
import { markDownloaded } from "../game/keepState";
import { saveRefusal } from "../game/memoryCheck";

/** Narrow handle to the live `ClockClient` (set by `ClockClient`'s constructor). */
export interface ClockHost {
  readonly running: boolean;
  readonly canLeave: boolean;
  post(msg: ToClock, transfer?: Transferable[]): void;
  leave(pending: PendingLoad | undefined, then: () => void, instead?: ToClock, failed?: () => void): void;
  abandonLeave(): void;
}

let host: ClockHost | null = null;
export function setClockHost(h: ClockHost) { host = h; }

export const saveSlotsState = signal<Omit<Extract<FromClock, { kind: "saveSlots" }>, "kind">>({ slots: [], active: "autosave", game: 0, writable: true, at: 0, backups: [] });
/** When the game was last saved by hand in this page (T-1251). */
export const savedByHand = signal<number | null>(null);
/** T-3734: the stamp of the game in hand, `loaded`'s `game` (the worker's load count): per-game page state starts
 * again when it moves (T-2124), and work taken under one stamp is dropped under another (T-3731's stop clicks) */
export const gameStamp = signal(0);

/** Which game the page opens (T-677). */
export interface GameChoice {
  /** `?new=1`: a new game that owns no slot (T-320) */
  fresh?: boolean;
  /** the slot to open; absent, the one opened last */
  slot?: string;
  /** the start menu's New game beside saved games: a new slot of this name */
  newSlot?: string;
  /** a new game: demand opens the viewed zone bare from the start (T-351) */
  newGame?: boolean;
  /** how the new game starts (T-728) */
  game?: NewGameSpec;
  /** T-1196: the game is the one the saves panel left in storage before the page reloaded */
  pending?: boolean;
  /** T-3851: `?trips=off`: the game opens without calculating trips (no demand pool) */
  noTrips?: boolean;
}

export function manageSaveSlot(action: Extract<ToClock, { kind: "saveSlot" }>["action"], key?: string, name?: string) {
  // T-1196: a game opened or restored reloads the page into it, T-1197: if it fits
  if (action === "open" && key && key !== saveSlotsState.peek().active) return void ifItFits({ key }, () => switchGame({ slot: key }));
  if (action === "restore" && key) return void ifItFits({ key }, () => switchGame({ load: "restore" }, { kind: "restore", key, from: saveSlotsState.peek().active }));
  // T-1852: deleting the game being played ends it; the page then goes back to the start menu
  if (action === "delete" && key && key === saveSlotsState.peek().active && host?.running) {
    return void host.leave(undefined, toStartMenu, { kind: "saveSlot", action, key });
  }
  // T-3731: a save waits for the stop clicks still being sent, so it holds them
  if (stopsQueued.peek() > 0) return void afterStopEdits().then(() => host?.post({ kind: "saveSlot", action, key, name }));
  host?.post({ kind: "saveSlot", action, key, name });
}

/** Download the game as a file (T-029). */
export function exportGame() {
  host?.post({ kind: "export" });
}
/** T-1447: the picked track and stations copied into game `origin` as blueprint waiting for its next load, named after
 * `from`; `left`: picked pieces and stations the copy left out, `why` (T-5458) the refusals that did. Not ok with no
 * game, nothing copyable or no storage. */
export type Copied = { ok: boolean; left: number; why: string[] };
const copies = new Map<number, (a: Copied) => void>();
let copySeq = 0;
export function resolveCopy(seq: number, a: Copied) {
  copies.get(seq)?.(a);
}
export function copyTo(origin: string, from: string, edges: number[], stations: number[]): Promise<Copied> {
  if (!host) return Promise.resolve({ ok: false, left: 0, why: [] });
  const seq = ++copySeq;
  return new Promise((done) => {
    const late = setTimeout(() => copies.get(seq)?.({ ok: false, left: 0, why: [] }), 60_000);
    copies.set(seq, (a) => { clearTimeout(late); copies.delete(seq); done(a); });
    host!.post({ kind: "copyTo", seq, origin, from, edges, stations });
  });
}
/** T-3115: the game in hand's save bytes, for a Community share; null with no game. */
let shareExport: ((bytes: Uint8Array | null) => void) | null = null;
export function resolveShareExport(bytes: Uint8Array | null) {
  shareExport?.(bytes);
}
export function exportForShare(): Promise<Uint8Array | null> {
  if (!host || shareExport) return Promise.resolve(null);
  return new Promise((done) => {
    const late = setTimeout(() => shareExport?.(null), 60_000);
    shareExport = (b) => { clearTimeout(late); shareExport = null; done(b); };
    host!.post({ kind: "export", share: true });
  });
}
/** T-3257: view a shared network (bytes `game/sharedSave.ts` checked): the game in hand is saved and the page reloads
 * into the network, held in no slot until the player saves it as `name` (T-3115 opened it as a copy in a new slot);
 * from the start menu, with no game in hand, it waits in storage for the reloaded page. A reason to show when it
 * cannot go, "" once it goes, null when the player chose to stay on a viewed game.
 * T-3851: `trips` false opens it without calculating trips (`?trips=off`), so no memory check: the demand workers
 * are what a big game's memory goes to. `ask` false skips the question before leaving a viewed game (the same
 * network calculated). */
export async function openView(bytes: Uint8Array, name: string, trips = true, askUser = true): Promise<string | null> {
  if (trips) {
    const why = await saveRefusal({ bytes });
    if (why && !why.soft) return why.text;
  }
  if (askUser && !await leaveViewed()) return null;
  const pending: PendingLoad = { kind: "import", bytes, name, from: saveSlotsState.peek().active, view: true };
  // T-4002: a viewed network opens paused
  const params: Record<string, string> = trips ? { load: "file", paused: "1" } : { load: "file", trips: "off", paused: "1" };
  if (host?.running) { switchNow(params, pending); return ""; }
  if (!await writePending(pending)) return t("clockClient.noStorage");
  location.replace(pageWith(params));
  return "";
}
/** T-3851: the game in hand, opened without calculating trips, opened again with them: a viewed network goes with its
 * edits, a saved game is saved and reopened. A reason to show when it cannot go, "" once it goes. */
export async function calculateTrips(): Promise<string> {
  const v = saveSlotsState.peek().viewing;
  if (!v) {
    const key = saveSlotsState.peek().active;
    if (!key) return t("clockClient.noStorage");
    const why = await saveRefusal({ key });
    if (why && !why.soft) return why.text;
    switchNow({ slot: key });
    return "";
  }
  const bytes = await exportForShare();
  if (!bytes) return t("clockClient.reopenFailed");
  return await openView(bytes, v.name, true, false) ?? "";
}
/** T-3257: before a viewed network (never saved) gives way to another game or the start menu, the player is asked;
 * true to go on. True at once for any other game. */
export function leaveViewed(): Promise<boolean> {
  const v = saveSlotsState.peek().viewing;
  // a network not edited since it opened loses nothing
  if (!v || !host?.running || !world.peek()?.canUndo) return Promise.resolve(true);
  return new Promise((done) => {
    ask.value = { text: t("clockClient.leaveView", { name: v.name }), yes: t("clockClient.leaveViewYes"), no: t("clockClient.leaveViewNo"), run: () => done(true), stay: () => done(false) };
  });
}
/** A save's bytes, in parts (T-3869: put in the file one by one, never joined here), downloaded as
 * "trainsworld-<name>-day-<day>.save". */
export function downloadSave(parts: Uint8Array[], name: string, day: number, slot?: string) {
  markDownloaded(slot); // T-1832: the "saved in this browser only" card has nothing more to say
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob(parts as BlobPart[], { type: "application/octet-stream" }));
  const named = name.toLowerCase().normalize("NFKD").replace(/[\u0300-\u036f]/g, "")
    .replace(/\s+/g, "-").replace(/[^a-z0-9-]/g, "").replace(/-+/g, "-").replace(/^-|-$/g, "");
  a.download = `trainsworld-${named || "game"}-day-${day}.save`; // i18n-ignore
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 10_000);
}
/** T-1395: a saved game not being played downloaded as its last save in this browser; false if it
 * could not be read. */
export async function exportSlot(slot: SaveSlot): Promise<boolean> {
  const stored = await readStored(slot.key).catch(() => null);
  if (!stored) return false;
  downloadSave([stored.bytes], slot.name, stored.day, slot.key);
  return true;
}
/** Load a save file the player picked, into a new slot named after the file (T-743).
 * `version`: the file is a version of that game (an account backup, T-2037), else a game of its own. */
export async function importGame(file: File, version?: { origin: string; edit: number }) {
  const bytes = new Uint8Array(await file.arrayBuffer());
  if (await ifItFits({ bytes })) switchGame({ load: "file" }, { kind: "import", bytes, name: file.name.replace(/\.save$/i, ""), from: saveSlotsState.peek().active, ...version });
}
/** T-1612: a save file picked on the start menu, where no game is in hand to reload from: its game is
 * left in storage as after `switchGame`, and the menu's pick is `{ pending: true }`. A reason (to show)
 * when the file cannot open. */
export async function fileChoice(file: File, version?: { origin: string; edit: number }, warn?: boolean): Promise<GameChoice | string | { warn: string }> {
  const bytes = new Uint8Array(await file.arrayBuffer());
  try { await decodeSave(bytes); } catch (err) { return isDamagedError(err) ? t("clockWorker.saveDamaged") : isNewerError(err) ? t("clockWorker.newer") : isUncheckedError(err) ? loadFailText(String(err)) : t("clockClient.notSave"); }
  const why = await saveRefusal({ bytes }, warn);
  if (why) return why.soft ? { warn: why.text } : why.text;
  if (!await writePending({ kind: "import", bytes, name: file.name.replace(/\.save$/i, ""), from: "", ...version })) return t("clockClient.noStorage");
  return { pending: true };
}
/** T-2037: a backup of slot `from` opened from the start menu, as `fileChoice` does a file. */
export async function backupChoice(key: string, from: string): Promise<GameChoice | string> {
  const why = await saveRefusal({ key });
  if (why) return why.text;
  if (!await writePending({ kind: "restore", key, from })) return t("clockClient.noStorage");
  return { pending: true };
}
/** Start a new game in a new slot (T-743), named after its start (T-728) unless `name` is given. T-3478: the
 * game in hand is saved and the page goes to the start menu (`?next=new`), which starts the new game as its
 * own New game does, so a start that fails ends there, never in the game left. */
export function newGame(game?: NewGameSpec, name = "", at?: { center: [number, number]; zoom: number } | null) {
  const spec = game ?? { mode: "normal" };
  switchGame({ next: "new", mode: spec.mode, ...(spec.start ? { city: spec.start } : {}), ...(spec.real ? { real: "1" } : {}), ...(at ? { at: [...at.center, at.zoom].join(",") } : {}) }, { kind: "new", spec, name });
}

/** T-1196: the URL switches that say which game a page opens (ui/StartMenu.tsx `choiceFromUrl`) */
export const CHOICE_PARAMS = ["new", "city", "mode", "synth", "demandTest", "continue", "slot", "load", "real", "next", "at", "trips"];
/** This page's URL with `params` in place of its game switches; none: the start menu (`?paused=1`, a
 * check's paused clock, stays with a game and goes with the menu). */
export function pageWith(params: Record<string, string>): string {
  const u = new URL(location.href);
  for (const k of CHOICE_PARAMS) u.searchParams.delete(k);
  if (!Object.keys(params).length) u.searchParams.delete("paused");
  for (const [k, v] of Object.entries(params)) u.searchParams.set(k, v);
  return u.href;
}
/** T-1196: another game replaces this one by reloading the page into it, which frees everything the
 * last one held (its demand workers' memory never shrinks while they live: 2.5 GB each after all of
 * China). The game in hand is saved first; if it cannot be, the player is told and stays. */
export function switchGame(params: Record<string, string>, pending?: PendingLoad) {
  void leaveViewed().then((go) => { if (go) switchNow(params, pending); });
}
function switchNow(params: Record<string, string>, pending?: PendingLoad) {
  host?.leave(pending, () => location.replace(pageWith(params)));
}
/** T-3932: whether `reloadIntoGame` can reload back into this exact game (false while the slot state is still
 * arriving so a shared network's `viewing` flag is known, while viewing a shared network, or on an empty unwritten new
 * game that has nothing saved yet). */
export function canReloadIntoGame(): boolean {
  const st = saveSlotsState.value;
  if (gameStamp.value === 0 || st.game !== gameStamp.value || st.viewing) return false;
  if (st.active) {
    if (st.at > 0 || st.slots.some((s) => s.key === st.active)) return true;
    const w = world.value;
    return !!w && (w.nodes.size > 0 || w.save.lines.length > 0);
  }
  const q = new URLSearchParams(location.search);
  return CHOICE_PARAMS.some((k) => q.has(k));
}
/** T-2867, T-3932: save and reload back into the same game through `leave()` (waits for the real write, refuses with
 * the save-failure notice if blocked or failed, and reloads with this game's own `?slot=` rather than `?continue=1`).
 * `before` runs only once the save has succeeded, right before navigating. */
export function reloadIntoGame(before?: () => void, tolerant = false) {
  const st = saveSlotsState.peek();
  const q = new URLSearchParams(location.search);
  const test = q.get("new") === "1" || q.get("synth") === "1" || q.get("demandTest") === "1";
  const w = world.peek();
  const hasSlot = !!st.active && !st.viewing && !test && (st.at > 0 || st.slots.some((s) => s.key === st.active) || !!w && (w.nodes.size > 0 || w.save.lines.length > 0));
  const to = hasSlot ? pageWith({ slot: st.active }) : location.href;
  const go = () => {
    before?.();
    if (to === location.href) location.reload();
    else location.replace(to);
  };
  if (tolerant) saveOrGo(go);
  else if (host?.running) host.leave(undefined, go);
  else go();
}
/** T-4408: the failure screen's buttons must never do worse than a plain reload: the game is saved through `leave()`
 * only if the worker can hear it, and `go` runs at once if the save fails (its notice is up) or after 10 s of no answer. */
const SAVE_WAIT_MS = 10_000;
function saveOrGo(go: () => void) {
  if (!host?.canLeave) return go();
  let gone = false;
  const once = () => { if (!gone) { gone = true; go(); } };
  host.leave(undefined, once, undefined, once);
  setTimeout(once, SAVE_WAIT_MS);
}
/** T-4408: the page gave up waiting for a `saveThen` and plays on: the clock worker holds its slot again, after that
 * leave has let it go. */
export function stayInSlot() {
  host?.abandonLeave();
  host?.post({ kind: "stay" });
}
/** T-4408: `go` runs once the game in hand is saved through `leave()`; `failed` runs instead if it could not be (the
 * notice is up). With no game running yet, `go` runs at once. */
export function saveThen(go: () => void, failed?: () => void) {
  if (host?.running) host.leave(undefined, go, undefined, failed);
  else go();
}
/** The page reloads to the start menu; a page already at that address (it came without a game switch) is reloaded, since replacing it with itself would not be (T-1852). */
export function toStartMenu() {
  const to = pageWith({});
  if (to === location.href) location.reload();
  else location.replace(to);
}
/** T-988: the page goes to the start menu, the game in hand saved and let go first; `then` runs just
 * before the reload, and only if the game could be saved. */
export function leaveToMenu(then: () => void, tolerant = false) {
  const go = () => { then(); toStartMenu(); };
  if (host) void leaveViewed().then((ok) => { if (!ok) return; if (tolerant) saveOrGo(go); else host?.leave(undefined, go); });
  else go();
}
/** T-1197: whether the save fits in this device's memory; if not the player is told why. `then` runs if it does. */
async function ifItFits(src: { bytes: Uint8Array } | { key: string }, then?: () => void): Promise<boolean> {
  const why = await saveRefusal(src);
  if (why) say(why.text, true);
  else then?.();
  return !why;
}
