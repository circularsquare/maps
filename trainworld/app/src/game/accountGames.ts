// T-988: the account's games on the main thread (notes/T-988.md): the list the start menu and the
// saves panel draw the account's other games from, their pictures, the start menu's settling before
// the clock worker starts, downloading and deleting an account game, the sign-in question, adding a
// game kept here only, the account's backups, and removing the account's games here at sign-out.

import { effect, signal } from "@preact/signals";
import { accountOpen, accountState, cloudContext, deviceId, forgetScoreSlots, session, signOut } from "./account";
import { answerMerge, changedHere, damagedGames, downloadGame, ELSEWHERE_MS, fetchBackup, fetchGame, fetchGameBytes, fetchPinned, gamePicture, is04AccountGame, isBetaAccountGame, listGames, onDamagedGame, owe, owedDeletes, removeSlot, sendDeletes, settle, stampAll, tiedTo, untied, type AccountBackup, type AccountGame, type AccountList, type Fetched } from "../workers/cloud";
import { deleteSlot, leaseSlot, listOtherDbCloudIds, listSlots, readStored, readSync, removeOtherDbAccountSlots, type SaveSlot } from "../workers/saveFile";
import type { Version } from "../workers/versions";
import { t } from "../i18n";
import { clockRunning, downloadSave, importGame, leaveToMenu, postAccount, saveSlotsState } from "../workers/clockClient";
import { BETA_BUILD, OTHER_SAVE_DB, SAVE_DB } from "./trackBuild";

/** The account's games and tombstones, as last listed; null signed out or unreachable. */
export const accountList = signal<AccountList | null>(null);
/** Pictures by game id and picture rev ("id:rev"), as data URLs. */
export const accountPictures = signal<Record<string, string>>({});
/** Pictures whose fetch is over, found or not (T-2569): a card without one reads "Loading..." until then. */
const picturesTried = signal<Record<string, true>>({});
/** The slots the sign-in question is about; null when there is nothing to ask. */
export const mergeAsk = signal<SaveSlot[] | null>(null);
/** Moves on whenever this browser's slots changed under the start menu (it lists them again). */
export const slotsChanged = signal(0);
/** The start menu's sync left deletions owed to the account (it could not be reached). */
export const deleteOwed = signal(false);

/** T-3395: the account games whose copy failed the check when downloaded on this page, by id. */
export const damagedAccount = signal<ReadonlySet<string>>(new Set());
onDamagedGame(() => { damagedAccount.value = new Set(damagedGames.keys()); });

/** Whether the account's games are in use on this page (signed in, a server that keeps them). */
export const gamesOn = () => !!cloudContext()?.on;

/** The account's games not in this browser (no slot here holds their id), newest first.
 * T-5215: in beta, 0.4 account games stay out of the main list (shown only under "Copy from 0.4") so they cannot be
 * deleted or duplicated from the main list; in live, beta account games (`facts.channel === "beta"`) and games already
 * held in the beta DB stay out of the main list so they appear only under "Copy from beta" and can never be deleted
 * across channels or tied twice on the same device (and while the beta DB's sync ids are still loading, no account-only
 * cards are exposed). */
export function accountOnly(slots: SaveSlot[], otherIds?: ReadonlySet<string> | null): AccountGame[] {
  if (!BETA_BUILD && OTHER_SAVE_DB && otherIds == null) return [];
  const here = new Set(slots.map((s) => s.cloud?.id).filter(Boolean));
  if (!BETA_BUILD && otherIds) for (const id of otherIds) here.add(id);
  return (accountList.value?.games ?? []).filter((g) => !here.has(g.id) && !(BETA_BUILD ? is04AccountGame(g) : isBetaAccountGame(g)));
}

/** T-5215: other-channel games on the account not already present in the local other-channel DB, shown under
 * "Copy from 0.4" (in beta) or "Copy from beta" (in live) with no delete button. */
export function accountOtherOnly(otherSlots: SaveSlot[], otherIds?: ReadonlySet<string> | null): AccountGame[] {
  if (!OTHER_SAVE_DB) return [];
  if (!BETA_BUILD && otherIds == null) return [];
  const here = new Set(otherSlots.map((s) => s.cloud?.id).filter(Boolean));
  if (otherIds) for (const id of otherIds) here.add(id);
  return (accountList.value?.games ?? []).filter((g) => (BETA_BUILD ? is04AccountGame(g) : isBetaAccountGame(g)) && !here.has(g.id));
}

/** Fetch an account game's bytes/metadata without writing a slot yet (so memory checks run before cloning). */
export async function fetchAccountGame(g: AccountGame): Promise<Fetched | null> {
  const ctx = cloudContext();
  return ctx?.on ? fetchGame(ctx, g) : null;
}

/** When another device opened or saved slot's game in the last ten minutes: that time, else 0. */
export function elsewhereAt(slot: SaveSlot): number {
  const ctx = cloudContext(), g = ctx && tiedTo(slot.cloud, ctx) ? accountList.value?.games.find((x) => x.id === slot.cloud!.id) : undefined;
  if (!g || g.writer === deviceId()) return 0;
  const at = g.writerAt * 1000;
  return Date.now() - at < ELSEWHERE_MS ? at : 0;
}

/** An account game as a card's slot: its picture, facts and name. */
export function cardOf(g: AccountGame): SaveSlot {
  const f = g.facts ?? {}, k = `${g.id}:${g.pictureRev}`, thumb = g.pictureRev ? accountPictures.value[k] : undefined;
  return {
    loading: !!g.pictureRev && !thumb && !picturesTried.value[k],
    key: "account:" + g.id, name: g.name, at: typeof f.at === "number" ? f.at : g.savedAt * 1000, day: f.day ?? 0, thumb, panels: thumb ? f.panels : undefined, shade: f.shade,
    cities: f.cities ?? [], lines: f.lines, stations: f.stations, cash: f.cash, mode: f.mode, release: typeof f.release === "string" ? f.release : undefined, ...(damagedAccount.value.has(g.id) ? { damaged: true } : {}),
  };
}

/** What a failed download of account game `id` says: damaged (T-3395), or `fallback`. */
export const downloadFailure = (id: string, fallback: string) => damagedAccount.peek().has(id) ? t("clockWorker.saveDamaged") : fallback;

async function pictures(list: AccountList, slots: SaveSlot[]) {
  const ctx = cloudContext();
  if (!ctx) return;
  const have = { ...accountPictures.peek() }, tried = { ...picturesTried.peek() };
  const here = new Set(slots.map((s) => s.cloud?.id).filter(Boolean));
  try {
    for (const g of list.games) {
      const k = `${g.id}:${g.pictureRev}`;
      if (!g.pictureRev || here.has(g.id) || have[k]) continue;
      const p = await gamePicture(ctx, g.id).catch(() => undefined);
      if (p) have[k] = p;
      tried[k] = true;
    }
  } finally {
    for (const g of list.games) tried[`${g.id}:${g.pictureRev}`] = true;
    accountPictures.value = have;
    picturesTried.value = tried;
  }
}

let listing: Promise<void> | null = null;
/** List the account's games again (the saves panel opening, after a change), with their pictures. */
export function refreshAccountGames(): Promise<void> {
  const ctx = cloudContext();
  if (!ctx?.on) { accountList.value = null; return Promise.resolve(); }
  listing ??= (async () => {
    try {
      const list = await listGames(ctx);
      if (list) accountList.value = list;
      if (list) await pictures(list, saveSlotsState.peek().slots);
    } finally { listing = null; }
  })();
  return listing;
}

/** Wait until the page knows whether accounts are on (the config answered, or not). */
export function accountKnown(): Promise<void> {
  return new Promise((done) => {
    const stop = effect(() => { if (accountState.value !== "checking") { queueMicrotask(() => stop()); done(); } });
  });
}

let picked = false;
/** The start menu's pick is made: its settling stops before the next slot. */
export function stopStartSettle() { picked = true; }

/** The start menu's settling (T-988 "On load"): every slot this page can lock settled against the
 * account before the clock worker starts, then the account's list and pictures. Resolves (never
 * rejects) once done or found unreachable. */
export function settleOnStart(again = false): Promise<void> {
  const acct = session.peek()?.account.id ?? "";
  if (!again && settling && settlingFor === acct) return settling;
  settlingFor = acct;
  return settling = settleNow();
}
let settling: Promise<void> | null = null, settlingFor = "";
async function settleNow(): Promise<void> {
  await accountKnown();
  if (removing()) return removeOnStart();
  const ctx = cloudContext();
  if (!ctx?.on && !picked) await stampAll(null); // T-2037: signed in, `settle` stamps with the account's list
  if (!ctx?.on || picked) return;
  // once a game is picked no other slot is locked here, so the clock worker can take the picked one
  const list = await settle(ctx, "", () => picked).catch(() => null);
  // T-2738: a game deleted here (the one played, say, as the page left it) still on the account
  deleteOwed.value = (await owedDeletes(ctx)).length > 0;
  if (!list) return;
  accountList.value = list;
  slotsChanged.value++;
  await pictures(list, await listSlots().catch(() => []));
}

/** An account game downloaded into a new slot; its key, or null with nothing done. */
export async function downloadAccountGame(g: AccountGame): Promise<string | null> {
  const ctx = cloudContext();
  if (!ctx?.on) return null;
  if (!BETA_BUILD && isBetaAccountGame(g)) return null;
  if (!BETA_BUILD && OTHER_SAVE_DB) {
    const otherIds = await listOtherDbCloudIds(OTHER_SAVE_DB);
    if (otherIds.has(g.id)) return null;
  }
  return downloadGame(ctx, g, accountList.peek());
}

/** T-2738: versions of a game deleted (a card's every version, or one), in this browser and on the
 * account. The account's copies are owed first (`owe`), so neither a reload nor a refused call leaves
 * one behind as a game only on the account, and they leave the list at once; then this browser's
 * slots go but `playing`, which the caller has the clock worker delete (that sends what is owed, and
 * the page goes to the start menu); then what is owed is sent. A reason to show, or "". */
export async function deleteVersions(versions: Version[], playing = ""): Promise<string> {
  const ctx = cloudContext();
  const slots = versions.flatMap((v) => v.kind === "slot" ? [v.slot] : []);
  if (!BETA_BUILD && versions.some((v) => v.kind === "account" && isBetaAccountGame(v.game))) {
    slotsChanged.value++;
    return t("savesPanel.deleteFailed");
  }
  const otherIds = !BETA_BUILD && OTHER_SAVE_DB && versions.some((v) => v.kind === "account")
    ? await listOtherDbCloudIds(OTHER_SAVE_DB) : null;
  if (otherIds && versions.some((v) => v.kind === "account" && otherIds.has(v.game.id))) {
    slotsChanged.value++;
    return t("savesPanel.deleteFailed");
  }
  const only = versions.flatMap((v) => v.kind === "account" && !(BETA_BUILD ? is04AccountGame(v.game) : isBetaAccountGame(v.game)) ? [v.game.id] : []);
  const gone = new Set([...only, ...slots.flatMap((s) => s.cloud?.id ? [s.cloud.id] : [])]);
  const list = accountList.peek();
  if (list) accountList.value = { ...list, games: list.games.filter((g) => !gone.has(g.id)) };
  try { if (ctx) await owe(ctx.acct, only); } catch { void refreshAccountGames(); return t("savesPanel.deleteFailed"); }
  let why = "";
  for (const s of slots) {
    if (s.key === playing) continue;
    const lease = await leaseSlot(s.key);
    if (!lease) { why = t("startMenu.openElsewhere"); continue; }
    try { await removeSlot(s.key); } catch { why ||= t("savesPanel.deleteFailed"); } finally { lease.release(); }
  }
  slotsAltered();
  if (!ctx?.on || slots.some((s) => s.key === playing)) return why;
  const owed = await sendDeletes(ctx).catch(() => [...gone]);
  deleteOwed.value = false; // the answer below says it
  void refreshAccountGames();
  return why || (owed.some((id) => gone.has(id)) ? t("cloud.deleteOwed") : "");
}

const slotChannel = typeof BroadcastChannel === "undefined" ? null : new BroadcastChannel(`${SAVE_DB}-save-slots`);
/** Slots changed from this thread: the start menu lists them again, and every clock worker (this
 * page's and other tabs') publishes them again. */
function slotsAltered() {
  slotsChanged.value++;
  slotChannel?.postMessage({});
}

// ---------------------------------------------------------------- the sign-in question

/** Ask about this browser's untied games, if there are any (signing in, or a load signed in). */
export async function checkMerge() {
  const ctx = cloudContext();
  if (!ctx?.on) { mergeAsk.value = null; return; }
  const list = untied(await listSlots().catch(() => []));
  mergeAsk.value = list.length ? list : null;
  if (list.length) accountOpen.value = true;
}

/** The sign-in question answered: the games added to the account (they go up now), or kept here only. */
export async function answerMergeAsk(add: boolean) {
  const ctx = cloudContext(), slots = mergeAsk.peek();
  mergeAsk.value = null;
  if (!ctx || !slots) return;
  if (add) return addToAccount(slots);
  await answerMerge(ctx, slots, false);
  slotsChanged.value++;
}

/** Games kept only in this browser (or never asked about) added to the account; they go up now. */
export async function addToAccount(slots: SaveSlot[]) {
  const ctx = cloudContext();
  if (!ctx?.on) return;
  const keys = new Set(slots.map((s) => s.key)), ask = mergeAsk.peek()?.filter((s) => !keys.has(s.key));
  if (ask) mergeAsk.value = ask.length ? ask : null;
  await answerMerge(ctx, slots, true);
  if (clockRunning()) postAccount(ctx, true);
  else await settleOnStart(true);
}

// ---------------------------------------------------------------- account backups

/** An account backup of game `id` as a file named `name`, or null if it could not be downloaded. */
export async function accountBackupFile(id: string, name: string, b: AccountBackup): Promise<File | null> {
  const ctx = cloudContext();
  if (!ctx?.on) return null;
  const bytes = await fetchBackup(ctx, id, b.rev);
  return bytes ? new File([bytes as BlobPart], `${name}.save`) : null;
}

/** T-3395: game `id`'s pinned copy (its last undamaged copy) as a file named `name`, or null. */
export async function pinnedFile(id: string, name: string): Promise<File | null> {
  const ctx = cloudContext();
  if (!ctx?.on) return null;
  const bytes = await fetchPinned(ctx, id);
  return bytes ? new File([bytes as BlobPart], `${name}.save`) : null;
}

/** T-4126: account game `g`'s current copy downloaded as a file, as stored (one that does not open too); false if it
 * could not be downloaded. */
export async function exportAccountGame(g: AccountGame): Promise<boolean> {
  const ctx = cloudContext();
  const bytes = ctx?.on ? await fetchGameBytes(ctx, g.id).catch(() => null) : null;
  if (!bytes) return false;
  downloadSave([bytes], g.name, g.facts?.day ?? 0);
  return true;
}

/** T-3395: the pinned copy opened as a new version of game `origin` (as an account backup is), saved
 * `savedAt` (unix seconds); the damaged copy stays as it is. False if it could not be downloaded. */
export async function restorePinned(id: string, name: string, origin: string, savedAt: number): Promise<boolean> {
  const file = await pinnedFile(id, name);
  if (!file) return false;
  await importGame(file, { origin, edit: savedAt * 1000 });
  return true;
}

/** An account backup opened as a new version of game `origin` under its name (T-2037), the game in
 * hand saved first; it goes on the account as a game of its own. False if the backup could not be
 * downloaded. */
export async function restoreAccountBackup(id: string, name: string, origin: string, b: AccountBackup): Promise<boolean> {
  const file = await accountBackupFile(id, name, b);
  if (!file) return false;
  await importGame(file, { origin, edit: b.savedAt * 1000 });
  return true;
}

// ---------------------------------------------------------------- signing out

/** sessionStorage: the account whose games leave this browser at the start menu, then signs out */
const REMOVE_KEY = "trainworld.signout-remove";
const removing = (): string => { try { return sessionStorage.getItem(REMOVE_KEY) ?? ""; } catch { return ""; } };

/** Sign out, removing this account's games from this browser: from a game the page goes to the start
 * menu first (the game saved), where `removeOnStart` finishes. */
export function signOutRemoving() {
  const acct = session.peek()?.account.id;
  if (!acct) return;
  const mark = () => { try { sessionStorage.setItem(REMOVE_KEY, acct); } catch { /* removed here, now */ } };
  if (clockRunning()) { leaveToMenu(mark); return; }
  mark();
  void settleOnStart(true);
}

/** The removal at sign-out: unsent changes go up first, then every slot of the account whose latest
 * version is on it leaves this browser (one with changes the server could not take stays, tied, for the
 * next sign-in), its figures kept on the account; then the page signs out. */
async function removeOnStart() {
  const acct = removing(), ctx = cloudContext();
  if (ctx?.acct === acct) {
    if (ctx.on) await settle(ctx).catch(() => null);
    const gone: string[] = [];
    for (const s of await listSlots().catch(() => [] as SaveSlot[])) {
      if (s.cloud?.acct !== acct || s.cloud.local) continue;
      const lease = await leaseSlot(s.key);
      if (!lease) continue; // open in another tab
      try {
        const [stored, rec] = await Promise.all([readStored(s.key), readSync(s.key)]);
        if (!stored || !rec || rec.acct !== acct || (changedHere(stored, rec) && !rec.gaveWay)) continue;
        await deleteSlot(s.key);
        gone.push(s.key);
      } catch { /* stays */ } finally { lease.release(); }
    }
    if (OTHER_SAVE_DB) await removeOtherDbAccountSlots(OTHER_SAVE_DB, acct).catch(() => {});
    forgetScoreSlots(gone);
    mergeAsk.value = null;
    signOut();
  }
  try { sessionStorage.removeItem(REMOVE_KEY); } catch { /* blocked */ }
  accountList.value = null;
  slotsChanged.value++;
}

let watching = false;
/** Ask the sign-in question whenever someone signs in here (and once on a load already signed in). */
export function watchMerge() {
  if (watching) return;
  watching = true;
  let asked = "";
  effect(() => {
    const acct = session.value?.account.id ?? "", on = accountState.value === "on";
    if (!acct) asked = "";
    if (!acct || !on || acct === asked || removing()) return;
    asked = acct;
    void checkMerge();
    // signed in on the start menu: the account's games come in now
    if (!clockRunning()) void settleOnStart();
  });
}
