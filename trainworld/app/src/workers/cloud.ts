// T-988: games on the account (notes/T-988.md; the routes in shonei-server's docs/trainworld-api.md).
// The browser stays the working copy; a signed-in player's slots are also kept on the account, so
// they follow the player to other devices. Each slot's tie is its `SyncRecord` (`sync:<slot>`).
//
// Plain functions of a `CloudContext`, so both threads use them: the clock worker uploads after each
// write and claims the game it opens (slots.ts); the main thread settles every slot on the
// start menu before the worker starts, and downloads or deletes the account's other games.

import { t, tNumber } from "../i18n";
import { backupBeforeReplace, changeCloudDeletes, checkSave, checkSlot, deleteSlot, markDamaged, newGameId, rescueGood, leaseSlot, listSlots, readCloudDeletes, readStored, readSync, SAVE_LEVEL, stampOrigins, StorageReadError, withRoom, writeSlot, writeSync, type GameMode, type SaveCheck, type SaveSlot, type StoredSave, type SyncRecord, type ThumbPanel } from "./saveFile";
export { newGameId };
import { accountEditOf, assignOrigins, editOf, syncedEditOf, tieOf, withoutForkTime } from "./versions";
import { patientFetch, CLOUD_STALL_MS, SAVE_UPLOAD_STALL_MS } from "./patientFetch";
import { BETA_CHANNEL, isBetaChannel, MERGED_BETA } from "../game/trackBuild";

/** What a page needs to reach the account: the server, the session and this browser's device id.
 * `on`: the server keeps games (`/noritetsu/config`'s `trainworldGames`); records are still tied
 * while it is not, and go up once it is. `ids`: the leaderboards' game ids by slot from before T-988
 * (`trainworld.score-games.v1`), so one id keeps naming a game's figures and its save. */
export interface CloudContext { base: string; token: string; acct: string; device: string; on: boolean; ids?: Record<string, string> }

/** The card's facts sent with each save, so another device draws its card without opening it. */
export interface GameFacts {
  at: number; day: number; city?: string; mode?: GameMode; cities?: string[]; /** T-7505: those of `cities` */ inactive?: string[]; lines?: number; stations?: number; cash?: number;
  panels?: ThumbPanel[]; shade?: "light" | "dark";
  /** T-2037: the game's origin and its latest player change (versions.ts); the server stores facts unread */
  origin?: string; edit?: number;
  /** T-5799: `SlotSummary.release` */
  release?: string;
  /** T-4014: the save level of the build that sent it (`SAVE_LEVEL`), so an older build knows not to write over it
   * even from a server that does not say (`AccountGame.level`) */
  level?: number;
  /** T-5215: the beta series that sent it (`BETA_CHANNEL`); absent from the main game */
  channel?: string;
}

/** T-4706: 0.4's fixed save level. */
export const LEGACY_04_LEVEL = 41;
/** T-5215: an account game of another channel, kept out of this one's games. A beta owns only the games it marked, and
 * offers a copy of the rest; the main game owns the unmarked ones and those of the beta it has taken in (T-7482). */
export function isOtherChannelGame(g: Pick<AccountGame, "facts">): boolean {
  const channel = g.facts?.channel;
  return isBetaChannel() ? channel !== BETA_CHANNEL : !!channel && channel !== MERGED_BETA;
}
/** One of a game's account backups (newest first in `backups`): no picture or facts, only its bytes. */
export interface AccountBackup { rev: number; savedAt: number; bytes: number; writer: string; /** T-3395 */ check?: string }
export interface AccountGame {
  id: string; name: string; rev: number; writer: string; writerAt: number; savedAt: number;
  facts?: Partial<GameFacts>; saveBytes: number; pictureRev?: number; backups?: AccountBackup[];
  /** T-3395 (a server with `trainworldSaveCheck`): the server's check of the current rev, absent for a rev
   * stored before it; and the newest rev that passed, kept whatever the backups do, absent when none has */
  check?: string; pinned?: AccountBackup;
  /** T-4014 (a server that records it): the save level of the build that sent the current rev */
  level?: number;
}
export interface SharedPerson { id: string; name: string; at: number }
/** One of the account's games as shared; `people` are only those who can open it now, so it can be empty. */
export interface SharedMine { map: string; game: string; people: SharedPerson[] }
/** A friend's game shared with this account. `facts` come from another player's page: check each before use. */
export interface SharedWithMe { map: string; name: string; facts?: Partial<GameFacts>; rev: number; savedAt: number; at: number; owner: { id: string; name: string } }
/** T-5138: who shares what with me, both ways. */
export interface SharedLists { mine: SharedMine[]; withMe: SharedWithMe[] }
export interface AccountList {
  games: AccountGame[];
  /** left out by the server when nothing is shared either way */
  shared?: SharedLists;
  tombstones: { id: string; at: number }[];
  used: number;
  limit: number;
  maxGames: number;
  /** T-3230: seconds the account has played; absent until the server says */
  played?: number;
}

/** Wall ms between two uploads of an autosaved game (the leaderboards' gap). */
export const GAP_MS = 120_000;
/** Match the server's MaxTwSaveBytes here because a browser can report a 413 as a network error
 * when the server closes the connection on an oversized request. */
const MAX_SAVE = 6 << 20, MAX_PICTURE = 512 << 10, MAX_NAME = 200, MAX_CITIES = 64;
/** A card whose game another device saved this recently says so. */
export const ELSEWHERE_MS = 10 * 60_000;

export const WHY_OFFLINE = "Offline"; // i18n-ignore: stored with the slot; shown through whyText
export const WHY_UNREACHABLE = "The server could not be reached"; // i18n-ignore: stored with the slot; shown through whyText
export const WHY_FULL = "Your account is full. Delete a game to make room."; // i18n-ignore: stored with the slot; shown through whyText
export const WHY_TOO_BIG = "This game is too big to keep on your account."; // i18n-ignore: stored with the slot; shown through whyText
export const WHY_DAMAGED = "This copy is damaged, so your account kept the last good one"; // i18n-ignore: stored with the slot; shown through whyText
/** T-4014: the account's copy was saved by a newer build, so this one does not write over it */
export const WHY_NEWER = "The account has this game from a newer version"; // i18n-ignore: stored with the slot; shown through whyText

/** A stored upload failure (one of the WHY_ texts above, or any other) as the page shows it. */
export function whyText(why: string): string {
  switch (why) {
    case WHY_OFFLINE: return t("cloud.offline");
    case WHY_UNREACHABLE: return t("cloud.unreachable");
    case WHY_FULL: return t("cloud.full");
    case WHY_TOO_BIG: return t("cloud.tooBigLimit", { limit: t("accountPanel.megabytes", { size: tNumber(MAX_SAVE / 1048576) }) });
    case WHY_DAMAGED: return t("cloud.damaged");
    case WHY_NEWER: return t("clockWorker.newer");
    default: return why;
  }
}

export function whySentence(why: string): string {
  return whyText(why).replace(/([^.!?。！？])$/u, "$1.");
}

/** Called on a 401: the session is dead (the main thread drops the token). */
let tokenGone: (token: string) => void = () => {};
export function onTokenGone(f: (token: string) => void) { tokenGone = f; }

/** A slot tied to this account and synced (not kept here only). */
export const tiedTo = (rec: SyncRecord | null | undefined, ctx: CloudContext): rec is SyncRecord => !!rec && rec.acct === ctx.acct && !rec.local;
/** T-2030: a player change made here since its last sync; the clock's own saves are not one. */
export const editedHere = (slot: { at: number; edit?: number }, rec: SyncRecord) => editOf(slot) > syncedEditOf(rec);
/** T-2030: the account's copy has a player change this slot neither had at its last sync nor sent itself (an upload whose
 * answer a reload cut off, T-7505). */
export const editedThere = (g: AccountGame, rec: SyncRecord) => g.rev !== rec.rev && accountEditOf(g) > syncedEditOf(rec) && accountEditOf(g) !== rec.sent;

// ---------------------------------------------------------------- HTTP

interface Answer { status: number; json?: any; bytes?: Uint8Array; headers?: Headers }

async function call(ctx: CloudContext, method: string, path: string, body?: BodyInit | object, want: "json" | "bytes" = "json", stallMs = CLOUD_STALL_MS): Promise<Answer> {
  const headers: Record<string, string> = { Authorization: "Bearer " + ctx.token }; // i18n-ignore
  let payload: BodyInit | undefined;
  if (body instanceof FormData) payload = body;
  else if (body !== undefined) { headers["Content-Type"] = "application/json"; payload = JSON.stringify(body); }
  let r: Response;
  try {
    r = await patientFetch(ctx.base + path, { method, headers, body: payload, cache: "no-store" }, stallMs);
  } catch {
    return { status: 0 };
  }
  if (r.status === 401) tokenGone(ctx.token);
  const out: Answer = { status: r.status, headers: r.headers };
  try {
    if (r.ok && want === "bytes") out.bytes = new Uint8Array(await r.arrayBuffer());
    else if (r.status !== 204 && r.status !== 304) out.json = await r.json();
  } catch { /* no body */ }
  return out;
}

const failure = (status: number) => status === 0 ? (typeof navigator !== "undefined" && navigator.onLine === false ? WHY_OFFLINE : WHY_UNREACHABLE)
  : status === 507 ? WHY_FULL : status === 413 ? WHY_TOO_BIG : WHY_UNREACHABLE;

/** Why the last list failed, for "Not on your account yet". */
let listFailure = WHY_UNREACHABLE;
export const lastListFailure = () => listFailure;

/** The account's games, but those deleted here whose deletion has not reached the account (T-2738:
 * else a slot deleted here came back as a game only on the account). */
export async function listGames(ctx: CloudContext): Promise<AccountList | null> {
  if (!ctx.on) return null;
  const a = await call(ctx, "GET", "trainworld/games");
  if (a.status === 200 && a.json) {
    const list = a.json as AccountList, owed = new Set(await owedDeletes(ctx));
    for (const g of list.games) seeLevel(g.id, Math.max(g.level ?? 0, g.facts?.level ?? 0));
    return owed.size ? { ...list, games: list.games.filter((g) => !owed.has(g.id)) } : list;
  }
  listFailure = failure(a.status);
  return null;
}

/** A game's picture as a data URL (the card's `thumb`); undefined without one. */
export async function gamePicture(ctx: CloudContext, id: string): Promise<string | undefined> {
  const a = await call(ctx, "GET", `trainworld/games/${id}/picture`, undefined, "bytes");
  if (a.status !== 200 || !a.bytes) return undefined;
  let bin = "";
  for (let k = 0; k < a.bytes.length; k += 0x8000) bin += String.fromCharCode(...a.bytes.subarray(k, k + 0x8000));
  return "data:image/png;base64," + btoa(bin);
}

/** T-3395: account games whose copy failed the check when downloaded here, by id: the rev that failed. */
export const damagedGames = new Map<string, number>();
let damagedSeen: () => void = () => {};
export function onDamagedGame(f: () => void) { damagedSeen = f; }

export interface Fetched { stored: StoredSave; id: string; rev: number; savedAt: number }
/** An account game as a slot's record, from its bytes, facts and picture; null if it cannot be read, or
 * fails the check (T-3395: then `damagedGames` has it, and nothing is written over a slot). */
export async function fetchGame(ctx: CloudContext, g: AccountGame): Promise<Fetched | null> {
  const a = await call(ctx, "GET", `trainworld/games/${g.id}`, undefined, "bytes");
  if (a.status !== 200 || !a.bytes) return null;
  const rev = Number(a.headers?.get("X-Rev")) || g.rev, savedAt = Number(a.headers?.get("X-Saved-At")) || g.savedAt;
  if (await checkSave(a.bytes) === "damaged") {
    damagedGames.set(g.id, rev);
    damagedSeen();
    return null;
  }
  if (damagedGames.delete(g.id)) damagedSeen();
  const f = g.facts ?? {};
  const thumb = g.pictureRev ? await gamePicture(ctx, g.id) : undefined;
  const stored: StoredSave = {
    bytes: a.bytes, at: typeof f.at === "number" ? f.at : savedAt * 1000, day: f.day ?? 0, city: f.city, name: g.name,
    thumb, panels: thumb ? f.panels : undefined, shade: f.shade, cities: f.cities ?? [], lines: f.lines ?? 0, stations: f.stations ?? 0, cash: f.cash ?? 0, mode: f.mode,
    origin: typeof f.origin === "string" ? f.origin : undefined, edit: typeof f.edit === "number" ? f.edit : undefined,
    release: typeof f.release === "string" ? f.release : undefined,
    ...(Array.isArray(f.inactive) && f.inactive.length ? { inactive: f.inactive } : {}),
  };
  return { stored, id: g.id, rev, savedAt };
}

/** A downloaded game written into slot `key` (whose lock the caller holds), its record synced to it;
 * what the slot held is kept as its `pull` backup first (T-1826). */
export async function writeFetched(ctx: CloudContext, key: string, got: Fetched) {
  await backupBeforeReplace(key, got.stored);
  const sync = { id: got.id, acct: ctx.acct, rev: got.rev, syncedAt: got.stored.at, edit: editOf(got.stored), okAt: got.savedAt * 1000 };
  await withRoom(() => writeSlot(key, got.stored, undefined, undefined, { sync }));
}

/** The account's copy of `g` written into slot `key` (whose lock the caller holds); null if it could
 * not be downloaded. */
export async function takeInto(ctx: CloudContext, key: string, g: AccountGame): Promise<StoredSave | null> {
  const got = await fetchGame(ctx, g);
  if (!got) return null;
  await writeFetched(ctx, key, got);
  return got.stored;
}

/** The bytes of game `id`'s account backup of rev `rev`; null if it has gone. The route names a backup
 * by its place (0 the newest; 2 and 3 the day and week ones, T-1830), which a save meanwhile shifts, so
 * the rev picks between them. */
export async function fetchBackup(ctx: CloudContext, id: string, rev: number): Promise<Uint8Array | null> {
  for (const i of [0, 1, 2, 3]) {
    const a = await call(ctx, "GET", `trainworld/games/${id}/backups/${i}`, undefined, "bytes");
    if (a.status === 200 && a.bytes && Number(a.headers?.get("X-Rev")) === rev) return a.bytes;
  }
  return null;
}

/** T-3395: game `id`'s pinned copy (the newest rev that passed the server's check), checked here too;
 * null if there is none or it cannot be downloaded. */
export async function fetchPinned(ctx: CloudContext, id: string): Promise<Uint8Array | null> {
  const a = await call(ctx, "GET", `trainworld/games/${id}/pinned`, undefined, "bytes");
  if (a.status !== 200 || !a.bytes || await checkSave(a.bytes) === "damaged") return null;
  return a.bytes;
}

/** T-4126: game `id`'s current copy on the account as stored, unchecked (a damaged or newer one too, for a player to
 * send in); null if it cannot be downloaded. */
export async function fetchGameBytes(ctx: CloudContext, id: string): Promise<Uint8Array | null> {
  const a = await call(ctx, "GET", `trainworld/games/${id}`, undefined, "bytes");
  return a.status === 200 && a.bytes ? a.bytes : null;
}

/** Delete a game from the account (its backups and figures go too); true once it is gone. */
export async function deleteGame(ctx: CloudContext, id: string): Promise<boolean> {
  const a = await call(ctx, "DELETE", `trainworld/games/${id}`);
  return a.status === 204 || a.status === 404;
}

/** Games `ids` of account `acct` to delete from it, now or at the next chance (`sendDeletes`). */
export async function owe(acct: string, ids: string[]) {
  if (!ids.length) return;
  // unrecorded, the slot stays: deleted here alone, its account copy would come back as a game of its own
  if (!await changeCloudDeletes((list) => [...list, ...ids.filter((id) => !list.some((d) => d.id === id)).map((id) => ({ id, acct }))])) throw new Error(t("savesPanel.deleteFailed"));
}
/** The deletions this browser owes account `ctx.acct`. */
export const owedDeletes = async (ctx: CloudContext) => (await readCloudDeletes()).filter((d) => d.acct === ctx.acct).map((d) => d.id);
/** A slot deleted in this browser: its account game goes too, now or at the next chance. Call before
 * the slot (and its record) is deleted. */
export async function forgetSlot(key: string) {
  const tie = tieOf(await readSync(key));
  if (tie) await owe(tie.acct, [tie.id]);
}
/** A slot deleted from this browser (T-1612: the clock worker's and the start menu's delete), its
 * account game with it. The caller holds the slot's lock. */
export async function removeSlot(key: string) {
  await forgetSlot(key);
  await deleteSlot(key);
}
/** Send the deletions this browser owes the account; those still owed after (the server refused or
 * could not be reached). */
export async function sendDeletes(ctx: CloudContext): Promise<string[]> {
  if (!ctx.on) return owedDeletes(ctx);
  for (const id of await owedDeletes(ctx)) {
    if (await deleteGame(ctx, id)) await changeCloudDeletes((list) => list.filter((x) => x.id !== id));
  }
  return owedDeletes(ctx);
}

// ---------------------------------------------------------------- uploads

const clip = (name: string) => {
  let s = name;
  while (new TextEncoder().encode(s).length > MAX_NAME) s = s.slice(0, -1);
  return s;
};
function pictureOf(thumb?: string): Blob | null {
  const m = thumb && /^data:image\/png;base64,(.*)$/.exec(thumb);
  if (!m) return null;
  const bin = atob(m[1]), b = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) b[i] = bin.charCodeAt(i);
  return b.length <= MAX_PICTURE ? new Blob([b], { type: "image/png" }) : null;
}
export function factsOf(s: StoredSave): GameFacts {
  const cities = s.cities?.slice(0, MAX_CITIES), inactive = s.inactive?.filter((id) => cities?.includes(id));
  return {
    at: s.at, day: s.day, city: s.city, mode: s.mode, cities, ...(inactive?.length ? { inactive } : {}), lines: s.lines, stations: s.stations, cash: s.cash,
    panels: s.panels, shade: s.shade, origin: s.origin, edit: s.edit, release: s.release,
  };
}

/** "ok"; "elsewhere": another device has the game open; "failed": not sent (the record says why);
 * "newer": not sent, as the account's copy is a newer build's (T-4014; not tried again here); "skip": nothing to send
 * (the slot went, or is not tied). */
export type Upload = "ok" | "elsewhere" | "failed" | "newer" | "skip";

/** T-4014: the account games whose copy a newer build saved (a level above `SAVE_LEVEL`), by id, as the last list or
 * upload found them; this page's memory only, so the newer build a reload brings starts without them. Every upload
 * checks it, and the server refuses such a write too (shonei-server `storeGameLocked`, "newer"). */
const newerThere = new Set<string>();
function seeLevel(id: string, level: number) {
  if (level > SAVE_LEVEL) newerThere.add(id); else newerThere.delete(id);
}

/** T-3395: each slot's copy as last checked here (its `at` and size), so a copy is unpacked once */
const checked = new Map<string, { at: number; size: number; check: SaveCheck }>();
async function checkCopy(key: string, stored: StoredSave): Promise<SaveCheck> {
  const c = checked.get(key);
  if (c && c.at === stored.at && c.size === stored.bytes.length) return c.check;
  const check = await checkSave(stored.bytes);
  if (check !== "unchecked") checked.set(key, { at: stored.at, size: stored.bytes.length, check });
  return check;
}

/** Upload slot `key` as stored now. A "moved" (this device's own write whose answer was lost) is sent
 * again on the account's rev; a game deleted on the account is kept as a new account game. */
export async function upload(ctx: CloudContext, key: string, force = false): Promise<Upload> {
  if (!ctx.on) return "skip";
  for (let attempt = 0; attempt < 3; attempt++) {
    const [stored, rec] = await Promise.all([readStored(key), readSync(key)]);
    if (!stored || !tiedTo(rec, ctx)) return "skip";
    // T-3395: a copy known to be damaged is never sent (the same bytes again would only be refused)
    if (stored.damaged || rec.refused === stored.at) {
      if (rec.error !== WHY_DAMAGED) await writeSync(key, { ...rec, error: WHY_DAMAGED });
      return "failed";
    }
    if (stored.bytes.length > MAX_SAVE) {
      await writeSync(key, { ...rec, error: WHY_TOO_BIG });
      return "failed";
    }
    // T-4014: whatever the conflict rules say (a save by hand, a fork's base), never over a newer build's copy
    if (newerThere.has(rec.id)) {
      if (rec.error !== WHY_NEWER) await writeSync(key, { ...rec, error: WHY_NEWER });
      return "newer";
    }
    // T-3395: checked here before anything is sent, whatever the server (one from before its check stores
    // what it is given): a damaged copy is marked and never sent; one that could not be checked waits
    const check = await checkCopy(key, stored);
    if (check === "unchecked") return "failed";
    if (check === "damaged") {
      await markDamaged(key, stored.at);
      await rescueGood(key);
      await writeSync(key, { ...rec, error: WHY_DAMAGED });
      return "failed";
    }
    const fd = new FormData();
    // i18n-ignore: a stored name or a developer diagnostic
    fd.append("meta", JSON.stringify({ name: clip(stored.name || "Saved game"), facts: { ...factsOf(stored), level: SAVE_LEVEL, ...(isBetaChannel() ? { channel: BETA_CHANNEL } : {}) }, baseRev: rec.rev, device: ctx.device, force, level: SAVE_LEVEL }));
    fd.append("save", new Blob([stored.bytes as BlobPart], { type: "application/octet-stream" }), "game.save");
    const pic = pictureOf(stored.thumb);
    if (pic) fd.append("picture", pic, "game.png");
    await writeSync(key, { ...rec, sent: editOf(stored) });
    const a = await call(ctx, "PUT", `trainworld/games/${rec.id}`, fd, "json", SAVE_UPLOAD_STALL_MS);
    const now = await readSync(key); // a rename or delete may have come meanwhile
    if (!now) return "skip";
    if (a.status === 200 && a.json) {
      // a slot written again while this went up stays changed here, and goes next time
      await writeSync(key, { ...now, rev: a.json.rev, syncedAt: stored.at, edit: editOf(stored), upAt: Date.now(), okAt: a.json.savedAt * 1000, gaveWay: undefined, error: undefined, refused: undefined });
      return "ok";
    }
    const code = a.json?.code;
    if (a.status === 422 && code === "damaged") {
      // T-3395: the account kept its copy; this slot is left as it is, and checked here
      await writeSync(key, { ...now, error: WHY_DAMAGED, refused: stored.at });
      await checkSlot(key);
      return "failed";
    }
    if (a.status === 409 && code === "newer") {
      newerThere.add(rec.id);
      await writeSync(key, { ...now, error: WHY_NEWER });
      return "newer";
    }
    if (a.status === 409 && code === "elsewhere") return "elsewhere";
    // sent again on the account's rev, unless (T-4014) a newer build saved that rev
    if (a.status === 409 && code === "moved" && typeof a.json?.rev === "number") { await writeSync(key, { ...now, rev: a.json.rev }); await listGames(ctx); continue; }
    if (a.status === 410) { await writeSync(key, { ...now, id: newGameId(), rev: 0, syncedAt: 0 }); continue; }
    await writeSync(key, { ...now, error: failure(a.status) });
    return "failed";
  }
  return "failed";
}

/** Claim the game this device is opening. "ok"; "moved": the account's copy is newer than this
 * slot's (download it, or fork); "gone": the account does not have it (or deleted it); "failed". */
export async function claim(ctx: CloudContext, rec: SyncRecord): Promise<"ok" | "moved" | "gone" | "failed"> {
  const a = await call(ctx, "POST", `trainworld/games/${rec.id}/claim`, { device: ctx.device, baseRev: rec.rev });
  if (a.status === 200) return "ok";
  if (a.status === 409) return "moved";
  if (a.status === 404 || a.status === 410) return "gone";
  return "failed";
}

// ---------------------------------------------------------------- settling

/** T-2037: a conflict (a player change here while the account's copy moved on with one of its own, or
 * another device opened it from this rev): slot `key` keeps its version and is tied to a new account
 * game of the same origin and name, uploaded now; the account's copy stays under the old id, another
 * version of the same game. The caller holds the slot's lock. */
export async function splitOff(ctx: CloudContext, key: string): Promise<Upload> {
  const [stored, rec] = await Promise.all([readStored(key), readSync(key)]);
  if (!stored || !rec) return "skip";
  // the origin before the id changes, or a save from before T-2037 would read as a game of its own
  if (!stored.origin) await stampOrigins(new Map([[key, rec.id]]));
  await writeSync(key, { id: newGameId(), acct: ctx.acct, rev: 0, syncedAt: 0 });
  return upload(ctx, key);
}

/** T-2037: an origin for every slot in this browser without one (`assignOrigins` over the slots and
 * the account's games, an account game's uploaded origin first). */
export async function stampAll(list: AccountList | null): Promise<void> {
  const slots = (await listSlots().catch(() => [] as SaveSlot[])).filter((s) => !s.unreadable); // T-3610: no record to stamp
  if (slots.every((s) => s.origin)) return;
  const games = list?.games ?? [];
  const factsOrigin = (id?: string) => { const o = id ? games.find((g) => g.id === id)?.facts?.origin : undefined; return typeof o === "string" ? o : undefined; };
  const here = new Set(slots.map((s) => s.cloud?.id).filter(Boolean));
  const origins = assignOrigins([
    ...slots.map((s) => ({ id: s.cloud?.id || s.key, name: s.name, origin: s.origin ?? factsOrigin(s.cloud?.id) })),
    ...games.filter((g) => !here.has(g.id)).map((g) => ({ id: g.id, name: g.name, origin: factsOrigin(g.id) })),
  ]);
  const fresh = slots.filter((s) => !s.origin);
  // a fork's or restore's time on the name goes with it: the card is one game under one name
  const names = new Map(fresh.filter((s) => withoutForkTime(s.name) !== s.name).map((s) => [s.key, withoutForkTime(s.name)]));
  await stampOrigins(new Map(fresh.map((s) => [s.key, origins.get(s.cloud?.id || s.key)!])), names);
}

/** A record for a slot first written while signed in: tied to the account. Always a new id: the page's score entry for
 * this key (`ctx.ids`) is that of an earlier game in a reused slot, the original `autosave` (T-3720). */
export async function tieNew(ctx: CloudContext, key: string): Promise<SyncRecord> {
  const rec: SyncRecord = { id: newGameId(), acct: ctx.acct, rev: 0, syncedAt: 0 };
  await writeSync(key, rec);
  return rec;
}

/** Settle slot `key`, whose lock the caller holds, against the account's list (T-2030, T-2037): a
 * player change here goes up; a slot with none (the clock's own saves at most) takes a newer account
 * copy; one deleted on the account is deleted unless changed here. Changed on both sides, or opened on
 * another device from this rev, this version splits off (`splitOff`); a copy that moved on by the clock
 * alone is saved over. True if anything was written.
 * T-6420: a slot the browser cannot read gives its account game up (a new id of the same origin), so that game is listed
 * and opened as one not in this browser. The slot itself is never written: it may read again, and then goes up as one
 * more version of the game. */
export async function settleSlot(ctx: CloudContext, key: string, list: AccountList): Promise<boolean> {
  const stored = await readStored(key).catch((err) => { if (err instanceof StorageReadError) return "unreadable" as const; throw err; });
  // after the slot: storage failing as a whole gives no record here, and nothing is given up
  let rec = await readSync(key);
  if (!stored || !tiedTo(rec, ctx)) return false;
  const id = rec.id, g = list.games.find((x) => x.id === id);
  // T-7482: the card says so only while the account's copy is above this build's level
  if (rec.error === WHY_NEWER && !(g && newerThere.has(id))) await writeSync(key, rec = { ...rec, error: undefined });
  if (stored === "unreadable") {
    if (!g || isOtherChannelGame(g)) return false;
    return await writeSync(key, { id: newGameId(), acct: ctx.acct, rev: 0, syncedAt: 0, origin: typeof g.facts?.origin === "string" ? g.facts.origin : g.id });
  }
  const edited = editedHere(stored, rec);
  if (!g && list.tombstones.some((t) => t.id === rec.id)) {
    if (!edited) { await deleteSlot(key); return true; }
    await writeSync(key, { ...rec, id: newGameId(), rev: 0, syncedAt: 0, edit: undefined });
    return await upload(ctx, key) === "ok";
  }
  if (!g) return edited || rec.rev > 0 ? await upload(ctx, key) === "ok" : false;
  if (!edited) return g.rev === rec.rev ? false : !!await takeInto(ctx, key, g);
  if (g.rev === rec.rev && g.writer === ctx.device) return await upload(ctx, key) === "ok";
  if (g.rev !== rec.rev && !editedThere(g, rec)) return await upload(ctx, key, true) === "ok";
  return await splitOff(ctx, key) === "ok";
}

/** On load: every slot this page can lock (but `skip`, the one it plays) settled against the
 * account, and the deletions owed sent. The account's list afterwards, or null when unreachable. */
export async function settle(ctx: CloudContext, skip = "", stop = () => false): Promise<AccountList | null> {
  if (!ctx.on) return null;
  await sendDeletes(ctx);
  const list = await listGames(ctx);
  if (!list) return null;
  await stampAll(list);
  let wrote = false;
  for (const s of await listSlots().catch(() => [] as SaveSlot[])) {
    if (stop()) break;
    if (s.key === skip || !tiedTo(s.cloud, ctx)) continue;
    // T-6420: nothing to give up, and trying to read it takes two seconds the start menu's clicks wait for
    if (s.unreadable && !list.games.some((g) => g.id === s.cloud?.id)) continue;
    const lease = await leaseSlot(s.key);
    if (!lease) continue; // open in another tab, whose worker settles it
    try { wrote = await settleSlot(ctx, s.key, list) || wrote; } catch { /* left for next time */ } finally { lease.release(); }
  }
  return wrote ? await listGames(ctx) ?? list : list;
}

/** The slots the sign-in question is about: tied to no account and not kept here only. */
export const untied = (slots: SaveSlot[]) => slots.filter((s) => !s.cloud?.acct && !s.cloud?.local);

/** The sign-in question's answer for `slots`: added to the account (they go up at the next settle),
 * or kept in this browser only. */
export async function answerMerge(ctx: CloudContext, slots: SaveSlot[], add: boolean) {
  for (const s of slots) {
    const id = s.cloud?.id || ctx.ids?.[s.key] || newGameId();
    await writeSync(s.key, add ? { id, acct: ctx.acct, rev: 0, syncedAt: 0 } : { id, rev: 0, syncedAt: 0, local: true });
  }
}
