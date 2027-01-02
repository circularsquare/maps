// The slot of a map shared with friends, and its record, in this browser's storage (docs/architecture.md "Taking turns on a shared
// map"). Each change of the two is one transaction, as a save under way, a write of the slot and a turn all change them.

import { deleteSlot, lastSync, leaseSlot, listSlots, newGameId, req, retried, seeSync, slotName, store, SYNC_PREFIX, together, withRoom, type SharedTie, type StoredSave, type SyncRecord } from "./saveFile";
import { copyOf, unsent } from "./turn";
import { editOf, syncedEditOf } from "./versions";
import { saveDb } from "../game/trackBuild";

/** T-8659: slot `key` and its record in one read, so neither is from before a write the other has. */
export async function readShared(key: string): Promise<{ stored: StoredSave; rec: SyncRecord & { shared: SharedTie } } | null> {
  const [stored, rec] = await retried(`slot ${key}`, async () => {
    const s = await store("readonly");
    return Promise.all([req<StoredSave | undefined>(s.get(key)), req<SyncRecord | undefined>(s.get(SYNC_PREFIX + key))]);
  });
  return stored && rec?.shared ? { stored, rec: { ...rec, shared: rec.shared } } : null;
}

/** T-8659: `readShared` for the tab that just got the slot's lock. Bytes an older build's tab wrote, without the record's write id,
 * get one here, on no version and all of them unsent: with none, a second such write would look like the bytes this tab read. */
export async function adoptShared(key: string): ReturnType<typeof readShared> {
  const at = await readShared(key);
  if (!at || at.stored.write === at.rec.shared.write) return at;
  await together(await store("readwrite"), async (s) => {
    const stored = await req<StoredSave | undefined>(s.get(key)), rec = await req<SyncRecord | undefined>(s.get(SYNC_PREFIX + key));
    if (!stored || !rec?.shared || stored.write === rec.shared.write) return;
    const write = newGameId();
    await req(s.put({ ...stored, write }, key));
    await req(s.put({ ...rec, rev: 0, edit: 0, syncedAt: 0, shared: { ...rec.shared, write, sent: [] } } satisfies SyncRecord, SYNC_PREFIX + key));
  });
  return readShared(key);
}

/** The slot of shared map `map` in this browser for account `acct`, by its tie and never by the record's `id`; one the browser
 * can't read is left alone. Found or made, it is under the browser lock named after the map (`withMap`). */
export async function slotOfMap(map: string, acct: string): Promise<string | undefined> {
  return (await listSlots()).find((s) => !s.unreadable && s.cloud?.shared?.map === map && s.cloud.shared.acct === acct)?.key;
}
/** `f` with no other tab finding or making the slot of map `map` meanwhile. */
export async function withMap<T>(map: string, f: () => Promise<T>): Promise<T> {
  return navigator.locks ? await navigator.locks.request(`${saveDb()}-map-${map}`, f) : f();
}

/** The slot of an account game is from now on shared map `map`'s, on the version it is built on already. False for any other slot. */
export async function shareSlot(key: string, map: string, acct: string): Promise<boolean> {
  const next = await together(await store("readwrite"), async (s) => {
    const stored = await req<StoredSave | undefined>(s.get(key)), rec = await req<SyncRecord | undefined>(s.get(SYNC_PREFIX + key));
    if (!stored || rec?.acct !== acct || rec.local) return null;
    const write = newGameId();
    const next: SyncRecord = { ...rec, edit: syncedEditOf(rec), error: undefined, gaveWay: undefined, shared: { map, acct, write, sent: [] } };
    await req(s.put({ ...stored, write }, key));
    await req(s.put(next, SYNC_PREFIX + key));
    return next;
  });
  if (next) seeSync(key, next);
  return !!next;
}

/** The owner's slot of a map that isn't shared any more is an ordinary game again, built on the version its record has (`copyOf`),
 * so the account's own rules take it from there. Tied to no account when the map's was deleted. False if it isn't such a slot, or
 * doesn't hold the bytes `write`, which the caller read. */
export async function unshareSlot(key: string, write: string): Promise<boolean> {
  const next = await together(await store("readwrite"), async (s) => {
    const stored = await req<StoredSave | undefined>(s.get(key)), rec = await req<SyncRecord | undefined>(s.get(SYNC_PREFIX + key));
    if (!stored || !rec?.shared || rec.local || stored.write !== write) return undefined;
    const c = copyOf(stored, rec), { write: _, ...game } = stored, { shared, ...own } = rec;
    const next: SyncRecord | null = shared.acct ? { ...own, rev: c.rev, edit: c.savedEdit, syncedAt: c.savedAt, error: undefined } : null;
    await req(s.put(game, key));
    if (next) await req(s.put(next, SYNC_PREFIX + key));
    else await req(s.delete(SYNC_PREFIX + key));
    return next;
  });
  if (next !== undefined) seeSync(key, next);
  return next !== undefined;
}

/** The changes in slot `key`, which nobody plays, made a game of the player's own. */
export async function copyToOwn(key: string): Promise<void> {
  const to = "slot-" + crypto.randomUUID(), lease = await leaseSlot(to);
  if (!lease) throw new Error("no lock for the copy"); // i18n-ignore: internal
  try { await ownCopy(key, to); } finally { lease.release(); }
}

/** The map of slot `key` is closed to this browser for good. Nobody plays it, and the caller holds its lock: the owner's is an
 * ordinary game again, and a friend's goes, what is unsent in it as a game of their own. */
export async function closeShared(key: string): Promise<void> {
  const at = await adoptShared(key);
  if (!at) return;
  if (!at.rec.local) return void await unshareSlot(key, at.stored.write!);
  if (unsent(copyOf(at.stored, at.rec))) await copyToOwn(key);
  await deleteSlot(key);
}

/** Account `acct` was deleted: its shared maps are closed, and what is left of them here is tied to no account. True if a tab is
 * playing slot `key`, which ends the map there itself. */
export async function accountLeft(key: string, acct: string): Promise<boolean> {
  if (!await changeShared(key, (rec, tie) => tie.acct === acct ? { ...rec, acct: undefined, shared: { ...tie, acct: "" } } : null)) return false;
  const lease = await leaseSlot(key);
  if (!lease) return true;
  try { await closeShared(key); } finally { lease.release(); }
  return false;
}

/** T-8659: a shared slot's record changed by `f` in one transaction (null: left as it is), as a save under way, a write of the
 * slot and a turn all change it. True once the change is in storage. */
export async function changeShared(key: string, f: (rec: SyncRecord, tie: SharedTie) => SyncRecord | null): Promise<boolean> {
  try {
    const next = await together(await store("readwrite"), async (s) => {
      const rec = await req<SyncRecord | undefined>(s.get(SYNC_PREFIX + key));
      const next = rec?.shared ? f(rec, rec.shared) : null;
      if (next) await req(s.put(next, SYNC_PREFIX + key));
      return next;
    });
    if (next) seeSync(key, next);
    return !!next;
  } catch {
    return false;
  }
}

/** T-8659: a shared map's changes the server will not get, made a game of the player's own in the new slot `to` (whose lock the
 * caller holds), all of it or nothing in one transaction. Copied is `memory`, the game in hand (`write`: the id of the slot's
 * bytes as it last read or wrote them), else the slot as it is. The shared slot then has nothing unsent and is on no version,
 * so the next load replaces it; not when what was copied may lack something of it (`memory` of a tab without the slot's lock,
 * or another tab wrote it since). Call it in the game's message queue, so no change falls between `memory` and the move to `to`. */
export async function ownCopy(key: string, to: string, memory?: { save: StoredSave; write: string; locked: boolean }): Promise<void> {
  const [own, left] = await withRoom(async () => together(await store("readwrite"), async (s) => {
    const old = await req<StoredSave | undefined>(s.get(key)), rec = await req<SyncRecord | undefined>(s.get(SYNC_PREFIX + key));
    const from = memory?.save ?? old, tie = (rec ?? lastSync(key))?.shared;
    if (!from || !tie || (await req(s.getKey(to))) !== undefined) throw new Error("The shared map's slot has gone."); // i18n-ignore: internal
    const { write: _, ...copy } = from;
    const own: SyncRecord = { id: newGameId(), acct: tie.acct || undefined, rev: 0, syncedAt: 0 };
    await req(s.put({ ...copy, name: copy.name ?? slotName(key, old), origin: copy.origin ?? old?.origin } satisfies StoredSave, to));
    await req(s.put(own, SYNC_PREFIX + to));
    if (!old || !rec || (memory && !(memory.locked && memory.write === old.write))) return [own, null] as const;
    const write = newGameId();
    const left: SyncRecord = { ...rec, rev: 0, edit: editOf(old), syncedAt: old.at, error: undefined, shared: { map: tie.map, acct: tie.acct, write, sent: [] } };
    await req(s.put({ ...old, write }, key));
    await req(s.put(left, SYNC_PREFIX + key));
    return [own, left] as const;
  }));
  seeSync(to, own);
  if (left) seeSync(key, left);
}
