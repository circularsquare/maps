// T-5138: sharing a game with friends. Who shares what with me is `accountList.shared`, which comes with the account's
// games and is replaced whole by each answer; nothing here keeps a list of its own.

import { effect, signal } from "@preact/signals";
import { accountConfig, accountId, api, ApiError, cloudContext, friendsState, localServer } from "./account";
import { accountList, changeShared, mineOf, refreshAccountGames } from "./accountGames";
import { friendError, friendsOn, loadFriends } from "./friends";
import { choosing } from "./loading";
import { fetchShared, isOtherChannelGame, newGameId, stampAll, writeShared, type GameFacts, type SharedLists, type SharedWithMe } from "../workers/cloud";
import { slotOfMap, withMap } from "../workers/sharedSlot";
import { tieOf, type Copy } from "../workers/versions";
import { newerKey } from "../workers/saveFile";
import { t, tList } from "../i18n";

/** Only against a test server until friends can take turns (T-5138-A5 to A7): a page that shares but cannot save a
 * shared game would leave its owner unable to save. */
export const sharingOn = () => localServer && friendsOn() && accountConfig.value?.trainworldShared === true;

/** The account games these copies of a game are. */
export function gameIds(copies: Copy[]): string[] {
  const ctx = cloudContext();
  return copies.flatMap((c) => {
    if (c.kind === "account") return [c.game.id];
    const tie = tieOf(c.slot.cloud);
    return tie && tie.acct === ctx?.acct ? [tie.id] : [];
  });
}

/** The sharing of whichever of these games is shared. */
export const sharedAs = (ids: string[]) => sharingOn() ? mineOf(ids) : undefined;

export const nameList = (people: { name: string }[]) => tList(people.map((p) => p.name || t("community.anon")));

// ---------------------------------------------------------------- games shared with me

export interface SharedRow { map: string; name: string; from: string; at: number; day?: number; cities: string[]; lines?: number; stations?: number; sandbox: boolean; cash?: number }

const num = (v: unknown) => typeof v === "number" && Number.isFinite(v) ? v : undefined;

function row(g: SharedWithMe): SharedRow {
  const f = g.facts ?? {};
  return {
    map: g.map, name: g.name, from: g.owner.name, at: g.at, day: num(f.day), lines: num(f.lines), stations: num(f.stations), sandbox: f.mode === "sandbox",
    cities: Array.isArray(f.cities) ? f.cities.filter((c) => typeof c === "string") : [],
    cash: f.mode === "sandbox" ? undefined : num(f.cash),
  };
}

const incoming = () => sharingOn() ? accountList.value?.shared?.withMe ?? [] : [];
export const sharedRows = () => incoming().filter((g) => !isOtherChannelGame(g)).map(row);
/** The newest `at` of every game shared with me, those another channel keeps off the list too. */
export const newestShared = () => Math.max(0, ...incoming().map((g) => g.at));

const SEEN_KEY = "trainworld.shared-seen.v1";
const readSeen = (): Record<string, number> => {
  try { return JSON.parse(localStorage.getItem(SEEN_KEY) ?? "{}") ?? {}; } catch { return {}; }
};
const seen = signal(readSeen());
/** The newest `at` this account has been shown here. */
export const seenAt = () => seen.value[accountId.value] ?? 0;
export function markSeen(at: number) {
  const acct = accountId.peek();
  if (!acct || at <= (seen.peek()[acct] ?? 0)) return;
  seen.value = { ...readSeen(), [acct]: at };
  try { localStorage.setItem(SEEN_KEY, JSON.stringify(seen.peek())); } catch { /* this page only */ }
}
export const sharedDot = () => sharedRows().some((r) => r.at > seenAt());

// `/me` only says when something was last shared: the games are asked for once for that time, and the rows decide
// about the dot. Not under the start menu, which lists them itself.
let askedFor = "";
effect(() => {
  const at = friendsState.value?.shared, acct = accountId.value;
  if (!sharingOn() || !at || choosing.value || at <= seenAt() || at <= newestShared()) return;
  const key = `${acct}:${at}`;
  if (key === askedFor) return;
  askedFor = key;
  void refreshAccountGames();
});

/** The slot of a game shared with me, if this browser has one. */
export async function slotOfShared(r: SharedRow): Promise<string | undefined> {
  return accountId.peek() ? slotOfMap(r.map, accountId.peek()) : undefined;
}
/** The newest version of a game shared with me, for a slot of its own; or a reason to show. */
export async function fetchSharedGame(r: SharedRow) {
  const ctx = cloudContext();
  if (!ctx?.on) return t("startMenu.downloadFailed");
  const facts: Partial<GameFacts> = { day: r.day, cities: r.cities, lines: r.lines, stations: r.stations, cash: r.cash, mode: r.sandbox ? "sandbox" : undefined };
  const got = await fetchShared(ctx, r.map, { name: r.name, facts });
  if ("end" in got) return t("clockWorker.mapClosed");
  if ("failed" in got) return t(got.failed === "damaged" ? "clockWorker.saveDamaged" : got.failed === "newer" ? newerKey() : "startMenu.downloadFailed");
  return { got, acct: ctx.acct };
}
/** Its slot, found or made: another tab may have opened it meanwhile. */
export function writeSharedGame(map: string, { got, acct }: Exclude<Awaited<ReturnType<typeof fetchSharedGame>>, string>): Promise<string> {
  return withMap(map, async () => {
    const there = await slotOfMap(map, acct);
    if (there) return there;
    const key = "slot-" + crypto.randomUUID();
    await writeShared(key, got, null, { id: newGameId(), local: true }, { map, acct });
    await stampAll(accountList.peek());
    return key;
  });
}

// ---------------------------------------------------------------- changes

const change = (method: string, path: string, body?: unknown) => changeShared(() => api<SharedLists>(method, "trainworld/shared" + path, body));

/** The whole list of who has `game`; nobody stops sharing it. Throws an Error to show. */
export async function shareWith(game: string, people: string[]) {
  try { await change("PUT", "", { game, people }); }
  catch (e) {
    const code = (e as ApiError).code;
    if (code === "gone") { void loadFriends(); throw new Error(t("withFriends.notFriend")); }
    if (code === "cant-add") throw new Error(t("withFriends.cantAdd"));
    await friendError(e);
  }
}

export async function leaveShared(map: string) {
  try { await change("DELETE", `/${encodeURIComponent(map)}/me`); }
  catch (e) {
    // no longer shared with me anyway
    if ((e as ApiError).code === "gone") await refreshAccountGames();
    else await friendError(e);
  }
}
