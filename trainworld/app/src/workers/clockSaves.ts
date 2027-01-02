// Save-slot, export/import, shared-view, and game-switch / reload helpers (extracted from clockClient.ts, T-5109).

import { t } from "../i18n";
import { signal } from "@preact/signals";
import { drawings } from "../game/drawings";
import { ask, display } from "../game/ui";
import { otherChannelHref } from "../game/trackBuild";
import { afterStopEdits, say, stopsQueued, world } from "../game/world";
import type { WorldView } from "../game/types";
import type { FromClock, ToClock } from "./protocol";
import { loadFailText } from "../game/loadText";
import { newerKey, hasGameContent, decodeSave, dropPending, isDamagedError, isNewerError, isUncheckedError, newPending, readStored, writePending, type NewGameSpec, type Pending, type SaveSlot } from "./saveFile";
import { markDownloaded } from "../game/keepState";
import { memoryRefusal, saveRefusal, zonesOf } from "../game/memoryCheck";
import { stepBack } from "../game/lighter";

export interface LeaveRequest {
  go: () => void;
  failed?: (error: string) => void;
  pending?: Pending;
  instead?: ToClock;
  tolerant?: boolean;
  /** T-7505: the inactive cities the game opens with next */
  inactive?: string[];
}

/** Narrow handle to the live `ClockClient` (set by `ClockClient`'s constructor). */
export interface ClockHost {
  readonly running: boolean;
  post(msg: ToClock, transfer?: Transferable[]): void;
  leave(request: LeaveRequest): void;
  abandonLeave(): void;
}

let host: ClockHost | null = null;
export function setClockHost(h: ClockHost) { host = h; }

export const saveSlotsState = signal<Omit<Extract<FromClock, { kind: "saveSlots" }>, "kind">>({ slots: [], active: "autosave", game: 0, writable: true, at: 0, backups: [] });
/** The game in hand is being saved to leave it (`ClockHost.leave`): on until that fails or is given up on, so it stays on
 * while the page goes. */
export const leavingGame = signal(false);
/** When the game was last saved by hand in this page (T-1251). */
export const savedByHand = signal<number | null>(null);
/** T-3734: the stamp of the game in hand, `loaded`'s `game` (the worker's load count): per-game page state starts
 * again when it moves (T-2124), and work taken under one stamp is dropped under another (T-3731's stop clicks) */
export const gameStamp = signal(0);
/** The `gameStamp` its lines and stations were numbered at: a load or a repair numbers them again, a side switch doesn't. Set
 * before `gameStamp`. */
export const numberedAt = signal(0);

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
  /** T-1196: the game is the one the saves panel left in storage before the page reloaded, under this id (T-6180) */
  pending?: string;
  /** T-3851: the game opens without calculating trips (no demand pool): `?trips=off`, or oomRetry.ts */
  noTrips?: boolean;
  /** T-6180: the address the choice was read from, before the page stripped its game switches */
  url?: string;
}

/** The slot a choice that names none opens: the one opened last in this browser. */
export function lastSlot(): string {
  try { return localStorage.getItem("anitabuilder-save-slot") || "autosave"; } catch { return "autosave"; }
}

/** T-6180: the address that opens the page's game again while that game lives only in storage's pending load `id`
 * ("" for none): from the start of the open until it is answered (`openingDone`), so a Try again finds it, and for a
 * viewed network (`viewed`, in no slot) until it is saved or left. The answer is the worker's start ending ("openEnded",
 * "openFailed") or the player going elsewhere, never a message only some opens send (`loaded` comes before a file's
 * slot is written, and an empty start sends none). */
let opening: { url: string | null; id: string; viewed: boolean } | null = null;
/** the last pending load's delete, which a navigation waits for */
let dropping: Promise<void> = Promise.resolve();
function againUrl(c: GameChoice): string | null {
  if (c.url) return c.url;
  if (c.slot) return pageWith({ slot: c.slot });
  // any `load` but "new" reads the pending whatever its kind; a menu New game's spec is not in storage
  if (c.pending) return pageWith({ load: "file", p: c.pending, ...(c.noTrips ? { trips: "off" } : {}) });
  return null;
}
/** The page starts opening `c` (`ClockClient.start`). A check's page (`fresh`) never touches storage (T-320). */
export function openingFrom(c: GameChoice) {
  opening = c.fresh ? null : { url: againUrl(c), id: c.pending ?? "", viewed: false };
}
/** The game no longer lives only in the pending load, which goes. Resolves once that delete is done, also when called
 * again. */
export function openingDone(): Promise<void> {
  const was = opening;
  opening = null;
  if (was?.id) dropping = dropPending(was.id);
  return dropping;
}
/** The worker's start ended without throwing: a viewed network keeps its pending as the way to open it again. */
export function openEnded() {
  if (opening?.id && saveSlotsState.peek().viewing) opening.viewed = true;
  else void openingDone();
}
/** A slot list: a viewed network saved into a slot of its own no longer needs its pending. */
export function openingSlots(st: typeof saveSlotsState.value) {
  if (opening?.viewed && !st.viewing) void openingDone();
}
/** `go` (a navigation, which could cut a delete short) once any pending delete is done, or after 2 s: a stuck store
 * must not hold the page. */
function afterDrops(go: () => void) {
  void Promise.race([dropping, new Promise((r) => setTimeout(r, 2000))]).then(go);
}
/** The page leaves the game in hand for another, or the start menu: its pending goes first. */
export function endOpening(go: () => void) {
  void openingDone();
  afterDrops(go);
}

export function manageSaveSlot(action: Extract<ToClock, { kind: "saveSlot" }>["action"] | "open", key?: string, name?: string) {
  // T-1196: a game opened reloads the page into it, T-1197: if it fits; the one being played is open already
  if (action === "open") {
    if (key && key !== saveSlotsState.peek().active) void ifItFits({ key }, () => switchGame({ slot: key }));
    return;
  }
  // T-1852: deleting the game being played ends it; the page then goes back to the start menu
  if (action === "delete" && key && key === saveSlotsState.peek().active && host?.running) {
    return host.leave({ go: () => endOpening(toStartMenu), instead: { kind: "saveSlot", action, key } });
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
let exported: Promise<unknown> = Promise.resolve();
export function exportForShare(): Promise<Uint8Array | null> {
  // one at a time: a share pressed while a daily update's export is out waits for its own, of the game as it is then
  const next = exported.then(() => !host ? null : new Promise<Uint8Array | null>((done) => {
    const late = setTimeout(() => shareExport?.(null), 60_000);
    shareExport = (b) => { clearTimeout(late); shareExport = null; done(b); };
    host!.post({ kind: "export", share: true });
  }));
  exported = next;
  return next;
}
// A shared network has no slot until saved. Without a running clock the menu must
// persist it before navigating. Without trips it needs no demand worker memory check.
export async function prepareView(bytes: Uint8Array, name: string, trips: boolean, askUser = true) {
  if (trips) {
    const why = await saveRefusal({ bytes });
    if (why) return why.text;
  }
  if (askUser && !await leaveViewed()) return null;
  const pending = newPending({ kind: "import", bytes, name, view: true });
  const params: Record<string, string> = { load: "file", paused: "1" };
  if (!trips) params.trips = "off";
  if (host?.running) return { open: () => switchNow(params, pending) };
  return {
    write: () => writePending(pending),
    open: () => location.replace(pageWith({ ...params, p: pending.id })),
  };
}

export function storageErrorText(err: unknown, menu: boolean) {
  if ((err as Error)?.name === "QuotaExceededError") return t("savesPanel.storageFull");
  return t(menu ? "clockClient.noStorage" : "savesPanel.noStorage");
}

export async function openView(bytes: Uint8Array, name: string, trips = true, askUser = true): Promise<string | null> {
  const ready = await prepareView(bytes, name, trips, askUser);
  if (typeof ready === "string" || !ready) return ready;
  try { await ready.write?.(); }
  catch (err) { return storageErrorText(err, !host?.running); }
  ready.open();
  return "";
}
/** T-3851: the game in hand, opened without calculating trips, opened again with them: a viewed network goes with its
 * edits, a saved game is saved and reopened. A reason to show when it cannot go; a saved game that goes
 * takes the page with it, so nothing comes back. */
export async function calculateTrips(): Promise<string> {
  const v = saveSlotsState.peek().viewing;
  if (!v) {
    const key = saveSlotsState.peek().active;
    if (!key) return t("clockWorker.noStorage");
    const why = await saveRefusal({ key });
    if (why && !why.soft) return why.text;
    return new Promise((failed) => switchNow({ slot: key }, undefined, { saved: () => stepBack(key, display.peek().intercityTrips), failed }));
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
export async function exportSlot(slot: SaveSlot) {
  const stored = await readStored(slot.key).catch(() => null);
  return stored && (() => downloadSave([stored.bytes], slot.name, stored.day, slot.key));
}

export const readFailed = (menu: boolean) => t(menu ? "savesPanel.readFailed" : "savesPanel.readFailedPlaying");

export async function slotReady(key: string, menu = false) {
  const stored = await readStored(key);
  if (!stored?.bytes) return readFailed(menu);
  const why = await saveRefusal(stored, menu);
  return why && !why.soft ? why.text : { warn: why?.text };
}

type FileVersion = { origin: string; edit: number };
export async function filePending(file: File, version?: FileVersion, menu = false) {
  const data = await file.arrayBuffer().catch(() => null);
  if (!data) return readFailed(menu);
  const bytes = new Uint8Array(data);
  try {
    const { header } = await decodeSave(bytes);
    const why = memoryRefusal(zonesOf(header), menu);
    if (why && !why.soft) return why.text;
    return { pending: newPending({ kind: "import", bytes, name: file.name.replace(/\.save$/i, ""), ...version }), warn: why?.text };
  } catch (err) {
    if (isDamagedError(err)) return t("clockWorker.saveDamaged");
    if (isNewerError(err)) return t(menu ? newerKey() : "savesPanel.releaseNewer");
    if (isUncheckedError(err)) return menu ? loadFailText(String(err)) : readFailed(false);
    return t("clockClient.notSave");
  }
}

export async function backupPending(key: string, name: string, origin: string, menu = false) {
  const ready = await slotReady(key, menu);
  return typeof ready === "string" ? ready : { ...ready, pending: newPending({ kind: "restore", key, name, origin }) };
}

export async function importGame(file: File, version?: FileVersion) {
  const ready = await filePending(file, version);
  if (typeof ready === "string") say(ready, true);
  else switchGame({ load: "file" }, ready.pending);
}
/** Start a new game in a new slot (T-743), named after its start (T-728) unless `name` is given. T-3478: the
 * game in hand is saved and the page goes to the start menu (`?next=new`), which starts the new game as its
 * own New game does, so a start that fails ends there, never in the game left. */
export function newGame(game?: NewGameSpec, name = "", at?: { center: [number, number]; zoom: number } | null) {
  const spec = game ?? { mode: "normal" };
  switchGame({ next: "new", mode: spec.mode, ...(spec.start ? { city: spec.start } : {}), ...(spec.real ? { real: "1" } : {}), ...(at ? { at: [...at.center, at.zoom].join(",") } : {}) }, newPending({ kind: "new", spec, name }));
}

/** T-1196: the URL switches that say which game a page opens (ui/StartMenu.tsx `choiceFromUrl`) */
export const CHOICE_PARAMS = ["new", "city", "mode", "continue", "slot", "load", "real", "next", "at", "trips", "p"];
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
export function switchGame(params: Record<string, string>, pending?: Pending) {
  void leaveViewed().then((go) => { if (go) switchNow(params, pending); });
}
/** `saved` runs once the game in hand is saved, just before the page goes; `failed` if it could not be, and the page stays. */
export function switchNow(params: Record<string, string>, pending?: Pending, on: { saved?: () => void; failed?: (error: string) => void } = {}) {
  const to = pageWith(pending ? { ...params, p: pending.id } : params);
  host?.leave({ pending, failed: on.failed, go: () => { on.saved?.(); endOpening(() => location.replace(to)); } });
}
/** T-3932: whether `reloadIntoGame` can reload back into this exact game (false while the slot state is still
 * arriving so a shared network's `viewing` flag is known, while viewing a shared network, or on an empty unwritten new
 * game that has nothing saved yet). */
export function canReloadIntoGame(): boolean {
  const st = saveSlotsState.value;
  if (gameStamp.value === 0 || st.game !== gameStamp.value || st.viewing) return false;
  if (st.active) return slotToReload(st, () => world.value);
  const q = new URLSearchParams(location.search);
  return CHOICE_PARAMS.some((k) => q.has(k));
}
/** Whether the game in hand is in a slot a reload can open: written, listed, or a new game with something in it.
 * `w` is read last (a signal read subscribes). */
function slotToReload(st: typeof saveSlotsState.value, w: () => WorldView | null): boolean {
  if (!st.active || st.viewing) return false;
  if (st.at > 0 || st.slots.some((s) => s.key === st.active)) return true;
  return hasGameContent(drawings.value, () => {
    const v = w();
    return !!v && (v.nodes.size > 0 || v.save.lines.length > 0);
  });
}
/** T-2867, T-3932, T-7121: save and reload back into the same game through `leave()` (waits for the real write, refuses
 * with the save-failure notice if blocked or failed, and reloads with this game's own `?slot=` rather than `?continue=1`).
 * `before` runs only once the save has succeeded, right before navigating. `{ save: false }` skips `leave()` (when the
 * model is down or setup failed before a game started) and goes straight to `reloadTarget()`. T-6180: the target is read
 * at navigation, since a tolerant wait can outlast the open; `before` may return another. */
export function reloadIntoGame(before?: (() => string | void) | { save?: boolean; before?: () => string | void; tolerant?: boolean; inactive?: string[] }, tolerant = false) {
  const opts = typeof before === "function" ? { before, tolerant } : { tolerant, ...before };
  const go = () => {
    const to = opts.before?.() || reloadTarget();
    afterDrops(() => { if (to === location.href) location.reload(); else location.replace(to); });
  };
  if (opts.save !== false && host) host.leave({ go, tolerant: opts.tolerant, inactive: opts.inactive });
  else go();
}
/** The one address every in-game reload uses: the game being opened or viewed (`opening`), else the game in hand's slot,
 * else this address (a check's `?new=1` page, or no choice: the start menu). */
export function reloadTarget(): string {
  if (opening?.url) return opening.url;
  const st = saveSlotsState.peek();
  const test = new URLSearchParams(location.search).get("new") === "1";
  return !test && slotToReload(st, () => world.peek()) ? pageWith({ slot: st.active }) : location.href;
}
/** T-4408: the page gave up waiting for a `saveThen` and plays on: the clock worker holds its slot again, after that
 * leave has let it go. */
export function stayInSlot() {
  host?.abandonLeave();
  host?.post({ kind: "stay" });
}
/** T-4408: `go` runs once the game in hand is saved through `leave()`; `failed` runs instead if it could not be (the
 * notice is up). With no game running yet, `go` runs at once. */
export function saveThen(go: () => void, failed?: (error: string) => void) {
  if (host) host.leave({ go, failed });
  else go();
}
export function toOtherChannel() {
  location.assign(otherChannelHref());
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
  // T-6180: an open given up on leaves no pending load behind
  const go = () => { then(); endOpening(toStartMenu); };
  if (host) void leaveViewed().then((ok) => { if (ok) host?.leave({ go, tolerant }); });
  else go();
}
/** T-1197: whether the save fits in this device's memory; if not the player is told why. `then` runs if it does. */
async function ifItFits(src: { bytes: Uint8Array } | { key: string }, then?: () => void): Promise<boolean> {
  const why = await saveRefusal(src);
  if (why) say(why.text, true);
  else then?.();
  return !why;
}
