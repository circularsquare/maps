// T-2037: one card per game. Every save carries its game's origin (the id of the game it descends
// from); the saves of one origin are versions of one game, and the version with the latest player
// change is the game. Plain functions, used by both threads.

import type { SaveSlot, SlotBackup, SyncRecord } from "./saveFile";
import type { AccountBackup, AccountGame } from "./cloud";

/** The wall time of the latest player change in a save; a save from before T-2037 counts its save
 * time, the latest its last change can be. */
export const editOf = (s: { edit?: number; at: number }): number => s.edit ?? s.at;
/** The same for an account game, from its facts. */
export const accountEditOf = (g: AccountGame): number => {
  const f = g.facts ?? {};
  return typeof f.edit === "number" ? f.edit : typeof f.at === "number" ? f.at : g.savedAt * 1000;
};
/** The player change a slot had when it last synced (a record from before T-2037: its save time then). */
export const syncedEditOf = (rec: { edit?: number; syncedAt: number }): number => rec.edit ?? rec.syncedAt;

/** A trailing " at 3:28 AM" (or "at 03:28", "at 15:28") that a fork or restore added before T-2037,
 * or " copy" from Make a copy. */
const SUFFIX = /(?:\s+at\s+\d{1,2}[:.]\d{2}(?:[\s  ]*[ap]\.?\s?m\.?)?|\s+copy)$/i;
/** A name without the time a fork or restore added before T-2037 (those now keep the game's name);
 * " copy" stays, a name Make a copy still gives. */
export function withoutForkTime(name: string): string {
  const at = /\s+at\s+\d{1,2}[:.]\d{2}(?:[\s  ]*[ap]\.?\s?m\.?)?$/i;
  let base = name.trim();
  while (at.test(base)) base = base.replace(at, "");
  return base || name;
}

/** A name without the fork, restore and copy endings. */
export function baseName(name: string): string {
  let base = name.trim();
  while (SUFFIX.test(base)) base = base.replace(SUFFIX, "");
  return base || name;
}

/** The first game's slot; every later one is "slot-...". */
export const ORIGINAL_SLOT = "autosave";
export const isSlotKey = (k: string): boolean => k === ORIGINAL_SLOT || k.startsWith("slot-");

/** One save to give an origin: `id` its account game id, or its slot key when it has none. */
export interface OriginEntry { id: string; name: string; origin?: string }

/** A save from before origins: it has none, or the one it was stamped with then, its account id or a slot
 * key. A game started since has a random one. */
const fromBeforeOrigins = (e: OriginEntry): boolean => !e.origin || e.origin === e.id || isSlotKey(e.origin);

/** T-1447: each slot's game origin as its card has it (`groupVersions` without account games), by slot key: the
 * origin clips are kept under. */
export function slotOrigins(slots: SaveSlot[]): Map<string, string> {
  const o = assignOrigins(slots.map((s) => ({ id: s.cloud?.id || s.key, name: s.name, origin: s.origin })));
  return new Map(slots.map((s) => [s.key, o.get(s.cloud?.id || s.key)!]));
}

/** Origins for saves from before T-2037 (T-2037 decision): a save that has one keeps it; a name with no
 * fork, restore or copy ending is a game of its own (its id); a name with one belongs to the save named
 * as its base name ("Tokyo at 6:17 PM" and "Tokyo copy" to "Tokyo"), the one with an origin already or
 * else the lowest id; with no save of that name, the saves sharing the base name go together under the
 * lowest id among them. Only saves from before origins are joined, so a new game never takes in an old
 * one's versions. The same list gives the same answer on every device. */
export function assignOrigins(entries: OriginEntry[]): Map<string, string> {
  const old = entries.filter(fromBeforeOrigins);
  const out = new Map<string, string>();
  const byId = (a: OriginEntry, b: OriginEntry) => (a.origin ? 0 : 1) - (b.origin ? 0 : 1) || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0);
  const rootOf = (e: OriginEntry) => e.origin ?? e.id;
  for (const e of entries) {
    if (e.origin) { out.set(e.id, e.origin); continue; }
    const base = baseName(e.name);
    if (base === e.name.trim()) { out.set(e.id, e.id); continue; }
    const named = old.filter((x) => x.name.trim() === base).sort(byId);
    if (named.length) { out.set(e.id, rootOf(named[0])); continue; }
    const kin = old.filter((x) => baseName(x.name) === base).sort(byId);
    out.set(e.id, rootOf(kin[0]));
  }
  return out;
}

/** A slot's tie to an account's game, which goes with the slot when it is deleted; none for a slot kept in this browser only. */
export const tieOf = (rec: SyncRecord | null | undefined): (SyncRecord & { acct: string }) | undefined =>
  rec?.acct && !rec.local ? { ...rec, acct: rec.acct } : undefined;

/** A backup of a copy. `pinned` (T-3395): the account's newest rev that passed the server's check. `lastGood`: the last
 * undamaged copy of a damaged one. */
export type Backup = ({ kind: "backup"; backup: SlotBackup } | { kind: "accountBackup"; backup: AccountBackup; game: AccountGame } | { kind: "pinned"; game: AccountGame })
  & { at: number; lastGood?: true };
/** A copy of a game: a slot in this browser (with its account game, if tied to one), or a game on the account not in this
 * browser. Deleting it deletes its `backups`, and only those. `counted`: they are all known. */
export type Copy = ({ kind: "slot"; slot: SaveSlot } | { kind: "account"; game: AccountGame })
  & { at: number; edit: number; backups: Backup[]; counted: boolean };
export type Version = Copy | Backup;

/** A game's card: `top` is the copy shown (the playing slot if any, else the latest player change), `others` its other
 * copies, newest first. `listOpen`, the list starts open: the top failed the check (T-3395), or a backup of a slot the
 * browser cannot read has a later player change than the top (T-6420); `noneLeft`, the top damaged with no undamaged
 * copy known to be left. */
export interface GameGroup { origin: string; top: Copy; others: Copy[]; at: number; listOpen: boolean; noneLeft?: boolean }

/** A copy's backups, newest first, one for each save: `kept` the records beside `slot`, and those of its account game.
 * With the copy damaged (`bad`) its last undamaged copy comes first: the slot's good copy or the account's pinned one,
 * the newer. */
function backupsOf(bad: boolean, slot: SaveSlot | undefined, kept: SlotBackup[], game: AccountGame | undefined): Backup[] {
  const rank = (b: SlotBackup) => (b.good ? (bad ? 0 : 3) : b.original ? 1 : 2);
  const here = new Map<number, Backup & { kind: "backup" }>();
  for (const b of kept.slice().sort((x, y) => rank(x) - rank(y))) {
    // a damaged slot's own save may still be whole in a backup
    if (!here.has(b.at) && (bad || b.at !== slot?.at)) here.set(b.at, { kind: "backup", backup: b, at: b.at });
  }
  const all: Backup[] = [...here.values()];
  let last: Backup | undefined = bad ? all.find((v) => v.kind === "backup" && v.backup.good) : undefined;
  if (game) {
    const pin = game.pinned, pinned: Backup | undefined = pin && { kind: "pinned", game, at: pin.savedAt * 1000 };
    // the account's current rev is the damaged copy itself, unless the damage is the slot's
    if (bad && pinned && (slot || pin!.rev !== game.rev) && pinned.at > (last?.at ?? 0)) last = pinned;
    const listed = (game.backups ?? []).filter((b) => last !== pinned || b.rev !== pin?.rev);
    all.push(...listed.map((b): Backup => ({ kind: "accountBackup", backup: b, game, at: b.savedAt * 1000 })));
    if (pinned && last !== pinned && pin!.rev !== game.rev && !listed.some((b) => b.rev === pin!.rev)) all.push(pinned);
  }
  const rest = all.filter((v) => v !== last).sort((a, b) => b.at - a.at);
  return last ? [{ ...last, lastGood: true }, ...rest] : rest;
}

/** Every slot and the account's games not in this browser (`only`) as copies with their backups, grouped by origin, the
 * group with the latest save first. `account`: the account signed in and all its games, null while that is not known;
 * `backups`: each slot's backups in this browser, null or without the slot until read; `playing`: the slot being
 * played, which heads its card. Saves with no origin get one by `assignOrigins`. `damaged` (T-3395): the account games
 * whose copy failed the check here. */
export function groupVersions(slots: SaveSlot[], only: AccountGame[], account: { id: string; games: AccountGame[] } | null, backups: Record<string, SlotBackup[]> | null, damaged: ReadonlySet<string>, playing = ""): GameGroup[] {
  const entries: OriginEntry[] = [
    ...slots.map((s) => ({ id: s.cloud?.id || s.key, name: s.name, origin: s.origin })),
    ...only.map((g) => ({ id: g.id, name: g.name, origin: typeof g.facts?.origin === "string" ? g.facts.origin : undefined })),
  ];
  const origins = assignOrigins(entries);
  const groups = new Map<string, Copy[]>();
  const add = (o: string, c: Copy) => { const l = groups.get(o); if (l) l.push(c); else groups.set(o, [c]); };
  const gameOf = (s: SaveSlot) => { const tie = tieOf(s.cloud); return tie && tie.acct === account?.id ? account.games.find((g) => g.id === tie.id) : undefined; };
  for (const s of slots) {
    const kept = backups?.[s.key], tie = tieOf(s.cloud), game = gameOf(s);
    // a list from before the slot's last upload may lack the backup that upload made
    const listed = !tie || (tie.acct === account?.id && (game?.rev ?? 0) >= tie.rev);
    add(origins.get(s.cloud?.id || s.key)!, { kind: "slot", slot: s, at: s.at, edit: editOf(s), backups: backupsOf(!!s.damaged, s, kept ?? [], game), counted: !!kept && listed });
  }
  for (const g of only) add(origins.get(g.id)!, { kind: "account", game: g, at: g.savedAt * 1000, edit: accountEditOf(g), backups: backupsOf(damaged.has(g.id), undefined, [], g), counted: true });
  const out: GameGroup[] = [];
  for (const [origin, copies] of groups) {
    const top = copies.find((c) => c.kind === "slot" && c.slot.key === playing)
      ?? copies.slice().sort((a, b) => b.edit - a.edit || b.at - a.at)[0];
    const others = copies.filter((c) => c !== top).sort((a, b) => b.at - a.at);
    const bad = top.kind === "slot" ? !!top.slot.damaged : damaged.has(top.game.id);
    const newer = copies.some((c) => c.kind === "slot" && c.slot.unreadable && c.backups.some((b) => b.kind === "backup" && editOf(b.backup) > top.edit));
    // an undamaged copy may be left unlisted: a save the browser cannot read with others beside it, or an account game whose
    // current rev the server never checked (its missing pin says nothing)
    const game = top.kind === "slot" ? gameOf(top.slot) : top.game;
    const maybe = (!!game && !game.check) || (top.kind === "slot" && !!top.slot.unreadable && others.length + top.backups.length > 0);
    out.push({ origin, top, others, at: Math.max(...copies.map((c) => c.at)), listOpen: bad || newer,
      ...(bad ? { noneLeft: !maybe && !copies.some((c) => c.backups.some((b) => b.lastGood)) } : {}) });
  }
  return out.sort((a, b) => b.at - a.at);
}

/** The copies a card's delete removes, each with its backups. */
export const groupHeads = (g: GameGroup): Copy[] => [g.top, ...g.others];
