// T-2887: Community, stage 1 (notes/T-2887.md; shonei-server's docs/trainworld-api.md "Community"). A player shares a
// game's schematic as drawing data; anyone can browse them, and signed-in players can like and report. Everything waits
// for `/noritetsu/config` to say `trainworldCommunity`: with the server's flag off nothing here is called or shown.

// T-3115: a share has a link (`shareLink`; it ends in `?share=<id>` when opened) that opens the game on it in Community, and, while its
// player leaves "Let others open a copy" ticked (the default), its save goes up too so anyone can open a copy as a
// game of their own (game/sharedSave.ts checks it both ways).

import { effect, signal } from "@preact/signals";
import { accountConfig, accountId, accountState, api,ApiError, fetchBytes, gameForShare, loadBoardSetting, playingGameId, renameRefused, session, slotOfGame } from "./account";
import { diagramForShare } from "../diagram/view";
import { decodeShared, packShared, type DecodedShare, type SharedDrawing } from "../diagram/shared";
import { prepareView } from "../workers/clockSaves";
import { calculateTrips, exportForShare, manageSaveSlot, queryClock, saveSlotsState } from "../workers/clockClient";
import { dropShare, runDaily, setDaily } from "./dailyShare";
import { awayIn, watchPlayer } from "./playerAway";
import { scoreSettled } from "./points";
import { copyFromShare, CopyRefused, forShare, MAX_SHARED_SAVE } from "./sharedSave";
import { t, tDate } from "../i18n";
import { accountList } from "./accountGames";
import { playedText } from "./gameTime";
import { runningRelease } from "./release";
import { BETA_BUILD } from "./trackBuild";

/** T-3132: Random, Biggest (`top`, by points) and Most liked; T-3652: Newest, shown only when the server says it has it */
export type ShareView = "random" | "newest" | "top" | "liked" | "bookmarked" | "friends";
export type ReportReason = "offensive" | "fake-score" | "other";

export interface ShareLineageNode {
  share: string;
  name: string;
  flag?: string;
  title?: string;
  live: boolean;
}
export interface ShareLineage {
  root: ShareLineageNode;
  parent?: ShareLineageNode;
  depth: number;
  copies?: number;
}

export interface ShareRow {
  release?: string;
  id: string; rev: number; name: string; city: string; points: number; lines: number; stations: number; day: number; likes: number; at: number;
  /** what the sharer calls it (T-3144); none on a share from before titles */
  title?: string;
  /** T-3269: the sharer's flag, none while their name is hidden */
  flag?: string;
  sandbox?: boolean; copied?: boolean; copy?: boolean; liked?: boolean; mine?: boolean; rank?: number; game?: string; hidden?: unknown;
  /** T-3413: server-issued hop signature for copyFromShare and server-resolved attribution (Stage 2) */
  sig?: string;
  lineage?: ShareLineage;
}
export interface ShareList { view: string; city: string; seed: string; count: number; rows: ShareRow[]; left?: number; perDay?: number }

export const communityOpen = signal(false);
/** the Share dialog is open */
export const shareAsk = signal(false);
/** this account's shares, for Share or Stop sharing on the game's card */
export const myShares = signal<ShareRow[]>([]);
/** T-3132: shares this account has left today, of how many a day (the server's count); null until read */
export const sharesLeft = signal<{ left: number; perDay: number } | null>(null);
/** counts this page's shares and stops, so an open Community list reloads after one */
export const shareTick = signal(0);
export interface ShareTyped { name: string; copy: boolean; title: string; daily: boolean }
/** The last share or Stop sharing: running until `end` says how it went. It outlives the Share dialog, which clears it
 * on closing once the end has shown there; an end reached with the dialog closed is `told` by a notice (ui/ToolNotes.tsx). */
export interface ShareJob {
  phase: "" | "drawing" | "sending";
  /** what the dialog's fields held, for one opened again; none for Stop sharing */
  typed?: ShareTyped;
  end?: { text: string; bad: boolean; code?: string; told: boolean };
}
export const shareJob = signal<ShareJob | null>(null);

// A server in preview (SHONEI_COMMUNITY=preview) says `trainworldCommunityPreview` instead, and Community shows only
// on a page opened with `?community` in its address; the server takes writes from its tester accounts alone.
// T-5243: beta builds disable Community and sharing so beta saves/drawings stay out of live Community.
const FLAG = /[?&]community(?:[=&]|$)/.test(location.search);
const available = (c: typeof accountConfig.value) => !BETA_BUILD && (c?.trainworldCommunity === true || (FLAG && c?.trainworldCommunityPreview === true));
export const communityOn = () => accountState.value === "on" && available(accountConfig.value);
const on = () => accountState.peek() === "on" && available(accountConfig.peek());
const communityLive = on;

const SHARE_ID = /^[a-z2-9]{8}$/;
/** The share a `?share=<id>` link opened, until Community shows it. The switch leaves the address bar at once, so a
 * reload, or the reload into a copy opened from it, does not open it again. */
export const linkedShare = signal<string | null>((() => {
  const q = new URLSearchParams(location.search), id = q.get("share");
  if (id === null) return null;
  const u = new URL(location.href);
  u.searchParams.delete("share");
  history.replaceState(history.state, "", u.href);
  return SHARE_ID.test(id) ? id : null;
})());
// Community opens on the linked share once the server says Community is there (preview: on a `?community` page only).
effect(() => { if (linkedShare.value && communityOn()) communityOpen.value = true; });

/** T-3685: the share the game in hand was opened from (T-3257's view), for a like button on the map. It lasts while the
 * network is unsaved and, once saved from the view, while that slot is the game in hand; any other game ends it. The
 * reload into a view carries it in sessionStorage. */
const VIEWED_KEY = "tw.community.viewed";
export const viewedShare = signal<{ id: string; seen: boolean; name: string; slot: string } | null>((() => {
  try {
    const id = sessionStorage.getItem(VIEWED_KEY);
    sessionStorage.removeItem(VIEWED_KEY);
    return id && SHARE_ID.test(id) ? { id, seen: false, name: "", slot: "" } : null;
  } catch { return null; }
})());
/** that share's card as the server has it: its likes, and whether this player liked it */
export const viewedRow = signal<ShareRow | null>(null);
effect(() => {
  const v = viewedShare.value, s = saveSlotsState.value;
  if (!v) return;
  if (s.viewing) { try { sessionStorage.removeItem(VIEWED_KEY); } catch { /* none */ } if (!v.seen || v.name !== s.viewing.name) viewedShare.value = { ...v, seen: true, name: s.viewing.name }; return; }
  if (!v.seen) return;
  const saved = v.slot ? null : s.slots.find((x) => x.key === s.active && x.name === v.name);
  if (saved) viewedShare.value = { ...v, slot: saved.key };
  else if (!v.slot || v.slot !== s.active) viewedShare.value = null;
});
effect(() => {
  const id = viewedShare.value?.id, live = communityOn(), who = session.value;
  if (!id || !live) { viewedRow.value = null; return; }
  void who;
  let current = true; // a later run's answer stands, and an earlier one's refusal must not clear it
  fetchShare(id).then((r) => { if (current) viewedRow.value = r; }, () => { if (current) viewedRow.value = null; });
  return () => { current = false; };
});

/** A share's link, and in preview the flag that shows Community. On anita.garden it is its own path, `s/<id>` beside the
 * game's page, which the link-preview Worker answers with the share's tags and a redirect to `?share=<id>` (T-3738,
 * tools/sharepreview); anywhere else no Worker is there, so the link is the game's address with `?share=<id>`. */
export function shareLink(id: string): string {
  const flag = accountConfig.peek()?.trainworldCommunity === true ? "" : "community";
  if (location.hostname === "anita.garden") return `${location.origin}${location.pathname.replace(/[^/]*$/, "")}s/${id}${flag && `?${flag}`}`;
  return `${location.origin}${location.pathname}?share=${id}${flag && `&${flag}`}`;
}

/** One share's card, for a link; an Error to show when it is not there (hidden, banned or gone answer alike). */
export async function fetchShare(id: string): Promise<ShareRow> {
  try { return await api<ShareRow>("GET", `trainworld/community/${encodeURIComponent(id)}`); }
  catch (e) { throw plain(e, "share"); }
}

/** Asks for the linked share's card. `linkedShare` stays until an answer is accepted: `api` refuses one the account
 * moved under (no message), as an expired session's sign-out on page load does, so ask again on a change of account.
 * Returns the cancel. */
export function takeLinkedShare(got: (r: ShareRow) => void, failed: (why: string) => void): () => void {
  const id = linkedShare.peek();
  let current = true;
  if (id) fetchShare(id).then(
    (r) => { if (current) { got(r); linkedShare.value = null; } },
    (e: Error) => { if (current && e.message) { failed(e.message); linkedShare.value = null; } },
  );
  return () => { current = false; };
}

/** T-3851: whether View calculates the network's trips (the tick beside it), remembered in this browser; off by
 * default, so a network opens in seconds with no demand loaded */
const VIEW_TRIPS_KEY = "tw.community.viewTrips";
export const viewTrips = signal<boolean>((() => { try { return localStorage.getItem(VIEW_TRIPS_KEY) === "1"; } catch { return false; } })());
export function setViewTrips(on: boolean) {
  viewTrips.value = on;
  try { localStorage.setItem(VIEW_TRIPS_KEY, on ? "1" : "0"); } catch { /* kept for this page only */ }
}
/** T-3851: the game in hand, opened without its trips, opened again with them; the share it came from rides the reload
 * so its heart stays. A reason to show, "" once the reload is under way. */
export async function calculateViewTrips(): Promise<string> {
  const v = viewedShare.peek();
  if (v && saveSlotsState.peek().viewing) { try { sessionStorage.setItem(VIEWED_KEY, v.id); } catch { /* the heart waits for the next view */ } }
  const why = await calculateTrips();
  if (why) { try { sessionStorage.removeItem(VIEWED_KEY); } catch { /* none */ } }
  return why;
}

export async function openSharedView(row: ShareRow, name: string) {
  let bytes: Uint8Array;
  try {
    const gz = await fetchBytes(`trainworld/community/${encodeURIComponent(row.id)}/${row.rev}/save`, MAX_SHARED_SAVE); // i18n-ignore: URL or file path
    bytes = await copyFromShare(gz, {
      share: row.id,
      rev: row.rev,
      ...(row.name ? { by: row.name.slice(0, 40) } : {}),
      ...(row.title ? { title: row.title.slice(0, 40) } : {}),
      ...(row.sig ? { sig: row.sig } : {}),
    });
  } catch (e) {
    if (e instanceof CopyRefused) return e.why === "version" ? t("community.errCopyVersion") : t("community.errCopyBad");
    const err = e as ApiError;
    if (err.code === "too-big") return t("community.errCopyBad");
    if (err.status === 404) return t("community.errGone");
    if (err.status === 429) return t("community.errBusy");
    return err.message;
  }
  const ready = await prepareView(bytes, name, viewTrips.peek());
  if (!ready || typeof ready === "string") return ready;
  return { ...ready, open: () => {
    viewedShare.value = { id: row.id, seen: false, name: "", slot: "" };
    try { sessionStorage.setItem(VIEWED_KEY, row.id); } catch { /* storage disabled */ }
    ready.open();
  } };
}

/** What went wrong, in plain words, for each of the server's codes. */
export function plain(e: unknown, act: "share" | "like" | "report" | "friends"): Error {
  const err = e as ApiError, code = err.code;
  switch (code) {
    case "bad-upload": case "bad-drawing": case "bad-save": return new Error(t("community.errSend"));
    case "too-small": return new Error(t("community.errTooSmall"));
    case "need-name": return new Error(t("community.errNeedName"));
    case "bad-name": return new Error(t("community.errBadName"));
    case "bad-title": return new Error(t("community.errBadTitle"));
    case "too-new": {
      const sec = err.extra?.played ?? accountList.peek()?.played, known = typeof sec === "number" ? "yes" : "no", time = typeof sec === "number" ? playedText(sec) : "";
      if (act === "friends") return new Error(t("friends.tooNew", { known, time }));
      return new Error(act === "share" ? t("community.errNewShare", { known, time }) : t("community.errNewLike", { known, time }));
    }
    case "preview": return new Error(t("community.errPreview"));
    case "banned": return new Error(t("community.errBanned"));
    case "too-many": return new Error(t("community.errTooMany"));
    case "too-big": return new Error(t("community.errTooBig"));
    case "daily": return new Error(t("community.errDaily"));
    case "full": return new Error(t("community.errFull"));
    case "broken": return new Error(t("community.errDown"));
    case "own": return new Error(t("community.errOwn"));
    case "rename-limit": return renameRefused(e)!;
  }
  if (err.status === 404) return new Error(act === "friends" ? t("community.errDown") : t("community.errGone"));
  if (err.status === 429) return new Error(t("community.errBusy"));
  if (err.status === 503) return new Error(t("community.errDown"));
  return new Error(err.message);
}

// the shares, the viewed share's like, and the Share job with what its dialog's fields held are one account's
effect(() => {
  void accountId.value;
  myShares.value = [];
  sharesLeft.value = null;
  viewedRow.value = null;
  shareJob.value = null;
});

/** True when the list was read now. */
export async function refreshMyShares(): Promise<boolean> {
  if (!on() || !session.peek()) { myShares.value = []; return false; }
  try {
    const l = await api<ShareList>("GET", "trainworld/community/list?view=mine");
    myShares.value = l.rows ?? [];
    sharesLeft.value = l.left !== undefined && l.perDay ? { left: l.left, perDay: l.perDay } : null;
    return true;
  }
  catch { return false; /* keeps the last list; a 401 has signed out */ }
}

/** the playing game's share, read as a signal */
export function currentShare(): ShareRow | null {
  const rows = myShares.value;
  const id = playingGameId();
  return (id && rows.find((r) => r.game === id)) || null;
}

/** When a share went up, short, in the player's language: "11/10, 5:25 PM". */
export const sharedWhen = (row: ShareRow) => tDate(row.at * 1000, { month: "numeric", day: "numeric", hour: "numeric", minute: "2-digit" });

/** T-3144: the name of a copy opened from a share, "<title> - <their display name>"; either alone when the other is missing. */
export const copyName = (row: ShareRow) => [row.title, row.name].filter(Boolean).join(" - ");

/** the longest title the server keeps */
export const TITLE_MAX = 40;

// T-3132: Share again on one of the player's own shares whose game is another in this browser opens that game, and
// the Share dialog once it is playing. The wish rides the reload in sessionStorage.
const SHARE_AFTER = "tw.community.shareAfter";
/** Share again from an opened share of the player's own: the Share dialog for the playing game, else that game opened
 * first; "" when under way, or why not (a game not in this browser). */
export function shareAgain(row: ShareRow): string {
  const mine = myShares.peek().find((r) => r.id === row.id), game = mine?.game;
  if (game && game === playingGameId()) { shareAsk.value = true; return ""; }
  const slot = game ? slotOfGame(game) : null;
  if (!game || !slot) return t("community.openToShare");
  try { sessionStorage.setItem(SHARE_AFTER, game); } catch { /* opens the game only */ }
  communityOpen.value = false;
  manageSaveSlot("open", slot);
  return "";
}
// Read once as the page starts: the page that set it is still running its game until the reload, so it must not act on it.
let shareAfter = (() => {
  try { const v = sessionStorage.getItem(SHARE_AFTER); sessionStorage.removeItem(SHARE_AFTER); return v; } catch { return null; }
})();
effect(() => {
  void saveSlotsState.value;
  if (!shareAfter || !communityOn()) return;
  const id = playingGameId();
  if (!id) return;
  if (id === shareAfter) shareAsk.value = true;
  shareAfter = null;
});

/** a daily update's upload under way (T-8524): the player's own share or stop goes after it, so a stop comes last */
let dailyUpload: Promise<unknown> = Promise.resolve();
const jobRunning = () => { const j = shareJob.peek(); return !!j && !j.end; };

/** `wanted` throws once another account is signed in: `f` asks it before anything goes up, and the job is dropped. */
async function runShareJob(f: (wanted: () => void) => Promise<void>, done: string, typed?: ShareTyped): Promise<void> {
  if (jobRunning()) return;
  const who = accountId.peek(), wanted = () => { if (accountId.peek() !== who) throw new Error("not wanted"); }; // i18n-ignore: never shown
  shareJob.value = { phase: "", typed };
  let end: ShareJob["end"];
  try { await dailyUpload; wanted(); await f(wanted); end = { text: done, bad: false, told: false }; }
  catch (e) { end = { text: (e as Error).message, bad: true, code: (e as { code?: string }).code, told: false }; }
  if (accountId.peek() === who) shareJob.value = { phase: "", typed, end };
}
const setPhase = (phase: ShareJob["phase"]) => { shareJob.value = { ...shareJob.peek(), phase }; };

/** Share or Share again on the playing game, `name` when the account has none, with its save when `copy` (Let others
 * open a copy), under `title` (the game's name when blank). `shareJob` has how it goes. */
export const shareGame = (typed: ShareTyped) => runShareJob((wanted) => sendShare(typed, wanted), t("community.shared"), typed);
export const stopSharing = (id: string) => runShareJob(() => takeDown(id), t("community.stopped"));

const playingSlotCard = () => { const st = saveSlotsState.peek(); return st.slots.find((s) => s.key === st.active); };
const editedAt = async () => (await queryClock({ what: "editedAt" }))?.[0] ?? null;

/** The upload for the game as it is now, under `title` (none when blank). `wanted` throws once the share is no longer
 * wanted, asked after each step. `replaces` is the share a daily update is of: the server changes that one, at that
 * rev, and keeps its place in Newest, or changes nothing. */
async function makeShare(game: string, { name, copy, title }: Omit<ShareTyped, "daily">, wanted: () => void = () => {}, replaces?: ShareRow): Promise<FormData> {
  const got = await diagramForShare();
  wanted();
  if (!got) throw new Error(t("community.errDraw"));
  const blob = await packShared(got.d, got.names);
  wanted();
  if (!blob) throw new Error(t("community.errTooBig"));
  let save: Uint8Array | "big" | null = null;
  if (copy) {
    const bytes = await exportForShare();
    wanted();
    if (!bytes) throw new Error(t("community.errSend"));
    save = await forShare(bytes);
    wanted();
    if (save === "big") throw new Error(t("community.errCopyTooBig"));
    if (!save) throw new Error(t("community.errSend"));
  }
  // T-3114: the card counts what the saves list counts, every line and station, bus and ferry ones too
  const slot = playingSlotCard();
  const counts = slot && slot.lines !== undefined && slot.stations !== undefined ? { lines: slot.lines, stations: slot.stations } : {};
  const form = new FormData();
  form.append("meta", JSON.stringify({ game, release: runningRelease(), ...(name ? { name } : {}), copy, ...counts, ...(slot?.cities?.length ? { zones: slot.cities.slice(0, 64) } : {}), ...(title ? { title } : {}), ...(replaces ? { replaces: { id: replaces.id, rev: replaces.rev } } : {}) }));
  form.append("drawing", blob, "drawing.json.gz");
  if (save) form.append("save", new Blob([save as BlobPart]), "game.save");
  return form;
}

// `anyAccount`: the share is up, so its id is taken whoever is signed in by now (the daily tick is kept by game)
const postShare = async (form: FormData) => (await api<{ id: string }>("POST", "trainworld/community", undefined, { form, anyAccount: true })).id;

async function sendShare({ name, copy, title, daily }: ShareTyped, wanted: () => void): Promise<void> {
  try {
    const game = await gameForShare();
    wanted();
    if (!game) throw new Error(t("community.errNoGame"));
    setPhase("drawing");
    const edit = await editedAt();
    // T-3144: the title is the game's name unless the player typed another
    const form = await makeShare(game, { name, copy, title: (title.trim() || playingSlotCard()?.name || "").slice(0, TITLE_MAX) }, wanted);
    wanted();
    setPhase("sending");
    const id = await postShare(form);
    setDaily(game, daily ? { share: id, edit: edit ?? 0 } : null);
    await Promise.all([refreshMyShares(), loadBoardSetting()]);
    shareTick.value++;
  } catch (e) {
    throw e instanceof ApiError ? Object.assign(plain(e, "share"), { code: e.code }) : e;
  }
}

/** when the playing game is next looked at for its daily update, ms */
let dailyNext = 0, dailyLooking = false;
/** T-8524: the daily update of the playing game, while the player is away. It never touches `shareJob` or `shareTick`,
 * so nothing is shown. */
async function lookDaily(): Promise<void> {
  const game = playingGameId(), who = session.peek()?.account.id;
  if (dailyLooking || Date.now() < dailyNext || !on() || !who || !game || !scoreSettled.peek()) return;
  const wanted = () => on() && session.peek()?.account.id === who && playingGameId() === game && awayIn() === 0 && !jobRunning();
  const check = (ok: () => boolean) => () => { if (!ok()) throw new Error("not wanted"); }; // i18n-ignore: never shown
  dailyLooking = true;
  try {
    dailyNext = await runDaily(game, {
      wanted,
      editedAt,
      read: async () => await refreshMyShares() ? { rows: myShares.peek(), left: sharesLeft.peek()?.left ?? null } : null,
      make: async (row, still) => {
        if (await gameForShare() !== game || !still()) return null;
        const form = await makeShare(game, { name: "", copy: !!row.copy, title: row.title ?? "" }, check(still), row);
        return () => postShare(form);
      },
      remove: async (id) => { await api("DELETE", `trainworld/community/${encodeURIComponent(id)}`); }, // i18n-ignore: URL or file path
      refresh: refreshMyShares,
      hold: (upload) => {
        const p = upload();
        dailyUpload = p.catch(() => {});
        return p;
      },
    });
  } finally { dailyLooking = false; }
}
let dailyTimer = 0;
effect(() => {
  if (!communityOn() || dailyTimer) return;
  watchPlayer();
  dailyTimer = window.setInterval(() => void lookDaily(), 60_000);
});

async function takeDown(id: string): Promise<void> {
  try {
    await api("DELETE", `trainworld/community/${encodeURIComponent(id)}`);
    dropShare(id);
    await refreshMyShares();
    shareTick.value++;
  } catch (e) { throw plain(e, "share"); }
}

/** T-3224: the server's list takes a search (`q`, in titles and display names); an older one ignores it and the box is hidden */
/** T-3402: the server's Random list takes an `offset`, so every game is on some page */
export const communityPagesOn = () => accountConfig.value?.trainworldCommunityPages === true;
export const communitySearchOn = () => accountConfig.value?.trainworldCommunitySearch === true;
export const communityNewestOn = () => accountConfig.value?.trainworldCommunityNewest === true;
/** the longest search the server takes */
export const SEARCH_MAX = 40;

export async function fetchShares(view: ShareView, city: string, seed: string, search = "", offset = 0): Promise<ShareList> {
  if (view === "bookmarked") return fetchBookmarked(offset);
  const q = new URLSearchParams({ view, city, seed });
  if (offset) q.set("offset", String(offset));
  if (search) q.set("q", search.slice(0, SEARCH_MAX));
  const j = await api<ShareList>("GET", `trainworld/community/list?${q}`); // i18n-ignore: URL or file path
  return { ...j, rows: j.rows ?? [] };
}

// T-4005: bookmarks. The browser keeps the list (newest first); signed in, the account keeps it too through
// shonei-server's `.../bookmark` and `list?view=bookmarked`. A server without them answers 404 or 400, and the list
// stays in the browser alone until a later page load tries again. The first time an account is seen here, the two
// lists are merged; after that the account's is the list. A bookmark made signed out clears that mark, so the next
// sign-in merges again.
const BOOKMARKS_KEY = "tw.community.bookmarks", MERGED_KEY = "tw.community.bookmarksMerged";
const readKey = (k: string) => { try { return localStorage.getItem(k); } catch { return null; } };
const writeKey = (k: string, v: string) => { try { localStorage.setItem(k, v); } catch { /* kept for this page only */ } };
export const bookmarks = signal<string[]>((() => {
  try { const v = JSON.parse(readKey(BOOKMARKS_KEY) ?? "[]"); return Array.isArray(v) ? v.filter((x): x is string => typeof x === "string" && SHARE_ID.test(x)) : []; } catch { return []; }
})());
function setBookmarks(ids: string[]) { bookmarks.value = ids; writeKey(BOOKMARKS_KEY, JSON.stringify(ids)); }
/** a server without bookmarks: 404 "not found" on the mark, 400 on the list's view */
const noBookmarkRoute = (e: unknown) => e instanceof ApiError && (e.status === 400 || (e.status === 404 && e.code !== "no-share"));
let serverBookmarks = true;

export async function setBookmarked(id: string, on: boolean): Promise<void> {
  const rest = bookmarks.peek().filter((x) => x !== id);
  setBookmarks(on ? [id, ...rest] : rest);
  if (!session.peek()) { writeKey(MERGED_KEY, ""); return; }
  if (!serverBookmarks || !communityLive()) return;
  try { await api(on ? "PUT" : "DELETE", `trainworld/community/${encodeURIComponent(id)}/bookmark`); } // i18n-ignore: URL or file path
  catch (e) { if (noBookmarkRoute(e)) serverBookmarks = false; }
}

let syncing = "";
/** Merge or read the account's bookmarks once Community is on and someone is signed in. */
async function syncBookmarks(acct: string) {
  if (syncing === acct || !serverBookmarks) return;
  syncing = acct;
  try {
    const l = await api<{ rows?: { id: string }[] }>("GET", "trainworld/community/list?view=bookmarked");
    const there = (l.rows ?? []).map((r) => r.id), merged = readKey(MERGED_KEY) === acct;
    if (merged) { setBookmarks(there); return; }
    const here = bookmarks.peek(), gone = new Set<string>();
    for (const id of here.filter((x) => !there.includes(x)).reverse()) {
      try { await api("PUT", `trainworld/community/${encodeURIComponent(id)}/bookmark`); } // i18n-ignore: URL or file path
      catch (e) {
        if (e instanceof ApiError && e.code === "no-share") gone.add(id);
        else throw e;
      }
    }
    setBookmarks([...here, ...there.filter((x) => !here.includes(x))].filter((x) => !gone.has(x)));
    writeKey(MERGED_KEY, acct);
  } catch (e) { if (noBookmarkRoute(e)) serverBookmarks = false; /* else tried again next time */ }
  finally { syncing = ""; }
}
effect(() => { const acct = session.value?.account.id; if (acct && communityOn()) void syncBookmarks(acct); });

/** One page of the Bookmarked list: each share's card, asked for one by one. One that is hidden or gone (404) is
 * dropped from the list. */
async function fetchBookmarked(offset: number): Promise<ShareList> {
  const ids = bookmarks.peek(), page = ids.slice(offset, offset + 12);
  const got = await Promise.all(page.map((id) => api<ShareRow>("GET", `trainworld/community/${encodeURIComponent(id)}`).catch((e) => {
    if (e instanceof ApiError && e.status === 404) return null;
    throw e;
  })));
  const gone = page.filter((_, i) => !got[i]);
  if (gone.length) setBookmarks(bookmarks.peek().filter((x) => !gone.includes(x)));
  return { view: "bookmarked", city: "", seed: "", count: ids.length - gone.length, rows: got.filter((r): r is ShareRow => !!r) };
}

export const newSeed = () => Math.random().toString(36).slice(2, 12);

/** decoded drawings, the newest kept; each row's URL changes with its rev */
const cache = new Map<string, Promise<DecodedShare>>();
const CACHE_SIZE = 60;
// T-3680: the server answers 429 past 60 drawings at once and 4 more a second, and a page is 12, so a few tab
// switches or shuffles in a row tripped it for about half the cards. Drawings are asked for four at a time, a 429
// holds the queue for a second, and a card nobody shows any more drops out of the queue unasked.
interface DrawingJob { key: string; row: { id: string; rev: number }; refs: number; tries: number; resolve: (s: DecodedShare) => void; reject: (e: unknown) => void }
const DRAWINGS_AT_ONCE = 4, DRAWING_TRIES = 10, DRAWING_HOLD_MS = 1000;
const waiting: DrawingJob[] = [], pending = new Map<string, DrawingJob>();
let drawingsActive = 0, drawingsHeldUntil = 0, drawingTimer: ReturnType<typeof setTimeout> | undefined;
function pumpDrawings() {
  while (drawingsActive < DRAWINGS_AT_ONCE && waiting.length) {
    const hold = drawingsHeldUntil - Date.now();
    if (hold > 0) { clearTimeout(drawingTimer); drawingTimer = setTimeout(pumpDrawings, hold); return; }
    const job = waiting.shift()!;
    if (job.refs <= 0) { pending.delete(job.key); job.reject(new Error("not wanted")); continue; } // i18n-ignore: never shown
    drawingsActive++;
    api<SharedDrawing>("GET", `trainworld/community/${encodeURIComponent(job.row.id)}/${job.row.rev}`, undefined, { auth: false }).then(decodeShared).then( // i18n-ignore: URL or file path
      (s) => { pending.delete(job.key); job.resolve(s); },
      (e) => {
        const status = e instanceof ApiError ? e.status : -1;
        if ((status === 0 || status === 429 || status >= 500) && ++job.tries < DRAWING_TRIES && job.refs > 0) {
          if (status === 429) drawingsHeldUntil = Date.now() + DRAWING_HOLD_MS;
          waiting.push(job);
        } else { pending.delete(job.key); job.reject(e); }
      },
    ).finally(() => { drawingsActive--; pumpDrawings(); });
  }
}
/** A card or the viewer asks for a drawing; pair each call with `releaseDrawing` when it stops looking. */
export function loadDrawing(row: { id: string; rev: number }): Promise<DecodedShare> {
  const key = `${row.id}/${row.rev}`;
  let p = cache.get(key);
  if (p) { const job = pending.get(key); if (job) job.refs++; return p; }
  p = new Promise<DecodedShare>((resolve, reject) => {
    const job: DrawingJob = { key, row, refs: 1, tries: 0, resolve, reject };
    pending.set(key, job);
    waiting.push(job);
  });
  p.catch(() => cache.delete(key));
  cache.set(key, p);
  if (cache.size > CACHE_SIZE) cache.delete(cache.keys().next().value!);
  pumpDrawings();
  return p;
}
export function releaseDrawing(row: { id: string; rev: number }) {
  const job = pending.get(`${row.id}/${row.rev}`);
  if (job) job.refs--;
}

export async function setLiked(id: string, liked: boolean): Promise<{ liked: boolean; likes: number }> {
  try { return await api(liked ? "PUT" : "DELETE", `trainworld/community/${encodeURIComponent(id)}/like`); } // i18n-ignore: URL or file path
  catch (e) { throw plain(e, "like"); }
}

export async function reportShare(id: string, reason: ReportReason): Promise<void> {
  try { await api("POST", `trainworld/community/${encodeURIComponent(id)}/report`, { reason }); } // i18n-ignore: URL or file path
  catch (e) { throw plain(e, "report"); }
}
