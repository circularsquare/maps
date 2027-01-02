// T-988: the account's games on the main thread (notes/T-988.md): the list the start menu and the
// saves panel draw the account's other games from, their pictures, the start menu's settling before
// the clock worker starts, downloading and deleting an account game, the sign-in question,
// adding a game kept here only, and the account's backups.

import { effect, signal } from "@preact/signals";
import { accountId, accountOpen, accountState, cloudContext, deviceId, session } from "./account";
import { answerMerge, damagedGames, writeFetched, ELSEWHERE_MS, fetchBackup, fetchGame, fetchGameBytes, fetchPinned, gamePicture, isOtherChannelGame, listGames, onDamagedGame, owe, owedDeletes, removeSlot, sendDeletes, settle, stampAll, tiedTo, untied, type AccountBackup, type AccountGame, type AccountList, type SharedLists, type SharedMine } from "../workers/cloud";
import { betaSavesMoved, leaseSlot, listSlots, writeClonedSlot, type BetaLeft, type SaveSlot } from "../workers/saveFile";
import type { Version } from "../workers/versions";
import { t } from "../i18n";
import { clockRunning, downloadSave, postAccount, saveSlotsState } from "../workers/clockClient";
import { BETA_BUILD, SAVE_DB } from "./trackBuild";

/** The account's games and tombstones, as last listed; null signed out, unreachable or not yet listed. */
export const accountList = signal<AccountList | null>(null);
/** Pictures by game id and picture rev ("id:rev"), as data URLs. */
export const accountPictures = signal<Record<string, string>>({});
/** Pictures whose fetch is over, found or not (T-2569): a card without one reads "Loading..." until then. */
const picturesTried = signal<Record<string, true>>({});
/** The slots the sign-in question is about; null when there is nothing to ask. */
export const mergeAsk = signal<SaveSlot[] | null>(null);
/** Moves on whenever this browser's slots changed under the start menu, in any tab (it lists them again). */
export const slotsChanged = signal(0);
/** The start menu's sync left deletions owed to the account (it could not be reached). */
export const deleteOwed = signal(false);

/** T-3395: the account games whose copy failed the check when downloaded on this page, by id. */
export const damagedAccount = signal<ReadonlySet<string>>(new Set());
onDamagedGame(() => { damagedAccount.value = new Set(damagedGames.keys()); });

/** Whether the account's games are in use on this page (signed in, a server that keeps them). */
export const gamesOn = () => !!cloudContext()?.on;

/** T-7482: the released beta's games that could not be moved into this browser's list; null until the move is over. */
export const betaLeft = signal<BetaLeft[] | null>(null);

/** The account's games not in this browser (no slot here holds their id), newest first, but another channel's (T-5215), and
 * those whose slot is still in the beta's saves; none until that is known. */
export function accountOnly(slots: SaveSlot[]): AccountGame[] {
  const left = betaLeft.value;
  if (!left) return [];
  const here = new Set([...slots.map((s) => s.cloud?.id), ...left.map((b) => b.id)].filter(Boolean));
  return (accountList.value?.games ?? []).filter((g) => !here.has(g.id) && !isOtherChannelGame(g));
}

/** The account signed in and its games as last listed (versions.ts `groupVersions`); null signed out or unlisted. */
export function accountHeld(): { id: string; games: AccountGame[] } | null {
  const ctx = cloudContext(), list = accountList.value;
  return ctx?.on && list ? { id: ctx.acct, games: list.games } : null;
}

/** T-5215: the account's games the beta offers a copy of, but those also in `otherSlots`. */
export function accountOtherOnly(otherSlots: SaveSlot[]): AccountGame[] {
  if (!BETA_BUILD) return [];
  const here = new Set(otherSlots.map((s) => s.cloud?.id).filter(Boolean));
  return (accountList.value?.games ?? []).filter((g) => isOtherChannelGame(g) && !here.has(g.id));
}

/** The sharing of whichever of these account games is shared. */
export const mineOf = (ids: string[]): SharedMine | undefined => accountList.value?.shared?.mine.find((m) => ids.includes(m.game));

/** When another device opened or saved slot's game in the last ten minutes: that time, else 0. */
export function elsewhereAt(slot: SaveSlot): number {
  const ctx = cloudContext(), g = ctx && tiedTo(slot.cloud, ctx) ? accountList.value?.games.find((x) => x.id === slot.cloud!.id) : undefined;
  // (a shared game's other writer is a friend or the sharing itself, never only another device)
  if (!g || g.writer === deviceId() || g.writer === "friend" || g.writer === "shared" || mineOf([g.id])) return 0;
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

async function pictures(slots: SaveSlot[]) {
  const ctx = cloudContext(), list = accountList.peek();
  if (!ctx || !list) return;
  // what this run found, merged at the end: a run for another account may be writing too
  const found: Record<string, string> = {}, tried: Record<string, true> = {};
  const here = new Set(slots.map((s) => s.cloud?.id).filter(Boolean));
  try {
    for (const g of list.games) {
      if (accountId.peek() !== ctx.acct) break;
      const k = `${g.id}:${g.pictureRev}`;
      if (!g.pictureRev || here.has(g.id) || accountPictures.peek()[k]) continue;
      const p = await gamePicture(ctx, g.id).catch(() => undefined);
      if (p) found[k] = p;
      tried[k] = true;
    }
  } finally {
    accountPictures.value = { ...accountPictures.peek(), ...found };
    picturesTried.value = { ...picturesTried.peek(), ...tried };
  }
}

/** One run of pictures after another, so none is fetched twice. A run reads the list and the account when it
 * starts; those still waiting when the account changes are dropped with their queue. */
let queue = { tail: Promise.resolve() };
function queuePictures(slots: () => SaveSlot[] | Promise<SaveSlot[]>): Promise<void> {
  const mine = queue;
  return mine.tail = mine.tail.then(async () => {
    const here = await slots();
    if (mine === queue) await pictures(here);
  }).catch(() => {});
}

/** Counts the sharing changes answered, so a list asked before one keeps the newer `shared`. */
let shareChanges = 0;
function putList(list: AccountList, asked: number) {
  const had = accountList.peek();
  accountList.value = asked === shareChanges || !had ? list : { ...list, shared: had.shared };
}
let changing: Promise<unknown> = Promise.resolve();
/** Asks for a change of sharing, one after another, so the last answer is the newest; it is the lists as they are now,
 * dropped if another account has signed in. */
export function changeShared(ask: () => Promise<SharedLists>): Promise<void> {
  const acct = accountId.peek();
  const mine = changing.then(async () => {
    if (acct !== accountId.peek()) return;
    const shared = await ask();
    if (acct !== accountId.peek()) return;
    shareChanges++;
    const list = accountList.peek();
    if (list) accountList.value = { ...list, shared };
  });
  changing = mine.catch(() => {});
  return mine;
}

let listing: Promise<boolean> | null = null;
/** List the account's games again (the saves panel opening, after a change). Ends when the list is in, true if it came;
 * the pictures follow. */
export function refreshAccountGames(): Promise<boolean> {
  const ctx = cloudContext();
  if (!ctx?.on) { accountList.value = null; return Promise.resolve(false); }
  if (listing) return listing;
  const asked = shareChanges;
  const mine: Promise<boolean> = listing = listGames(ctx).then((list) => {
    if (!list || accountId.peek() !== ctx.acct) return false;
    putList(list, asked);
    void queuePictures(() => saveSlotsState.peek().slots);
    return true;
  }).finally(() => { if (listing === mine) listing = null; });
  return mine;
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
  const ctx = cloudContext();
  if (!ctx?.on && !picked) await stampAll(null); // T-2037: signed in, `settle` stamps with the account's list
  if (!ctx?.on || picked) return;
  // once a game is picked no other slot is locked here, so the clock worker can take the picked one
  const gone = () => accountId.peek() !== ctx.acct;
  const asked = shareChanges;
  const list = await settle(ctx, "", () => picked || gone()).catch(() => null);
  // T-2738: a game deleted here (the one played, say, as the page left it) still on the account
  const owed = (await owedDeletes(ctx)).length > 0;
  // this browser's slots may have changed whoever is signed in by now
  if (list) slotsChanged.value++;
  if (gone()) return;
  deleteOwed.value = owed;
  if (!list) return;
  putList(list, asked);
  await queuePictures(() => listSlots().catch(() => []));
}

// nothing listed for one account, or under way for it, serves the next
effect(() => {
  void accountId.value;
  accountList.value = null;
  deleteOwed.value = false;
  listing = settling = null;
  queue = { tail: Promise.resolve() };
});

export async function fetchAccountGame(g: AccountGame) {
  const ctx = cloudContext();
  if (!ctx?.on) return null;
  const got = await fetchGame(ctx, g);
  return got && { ctx, got, clone: isOtherChannelGame(g), name: g.name };
}

export async function writeAccountGame({ ctx, got, clone, name }: NonNullable<Awaited<ReturnType<typeof fetchAccountGame>>>) {
  if (clone) return writeClonedSlot(name, got.stored, ctx.acct);
  const key = "slot-" + crypto.randomUUID();
  await writeFetched(ctx, key, got);
  await stampAll(accountList.peek());
  return key;
}

/** T-2738: versions of a game deleted (a card's every version, or one), in this browser and on the
 * account. The account's copies are owed first (`owe`), so neither a reload nor a refused call leaves
 * one behind as a game only on the account, and they leave the list at once; then this browser's
 * slots go but `playing`, which the caller has the clock worker delete (that sends what is owed, and
 * the page goes to the start menu); then what is owed is sent. A reason to show, or "". */
export async function deleteVersions(versions: Version[], playing = ""): Promise<string> {
  const ctx = cloudContext();
  const slots = versions.flatMap((v) => v.kind === "slot" ? [v.slot] : []);
  const only = versions.flatMap((v) => v.kind === "account" && !isOtherChannelGame(v.game) ? [v.game.id] : []);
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
slotChannel?.addEventListener("message", () => { slotsChanged.value++; });
/** Slots changed from this thread: the start menu lists them again, and every clock worker (this
 * page's and other tabs') publishes them again. */
function slotsAltered() {
  slotsChanged.value++;
  slotChannel?.postMessage({});
}
// here, so a page that opens straight into a game brings the beta's saves in too
void betaSavesMoved().then(({ moved, left }) => {
  betaLeft.value = left;
  if (moved) slotsAltered();
});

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

export async function exportAccountGame(g: AccountGame) {
  const ctx = cloudContext();
  const bytes = ctx?.on ? await fetchGameBytes(ctx, g.id).catch(() => null) : null;
  return bytes && (() => downloadSave([bytes], g.name, g.facts?.day ?? 0));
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
    if (!acct || !on || acct === asked) return;
    asked = acct;
    void checkMerge();
    // the account's games come in now: settled on the start menu, else listed for a panel already open
    void (clockRunning() ? refreshAccountGames() : settleOnStart());
  });
}
