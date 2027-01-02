import { signal } from "@preact/signals";
import { useEffect, useRef } from "preact/hooks";
import { t } from "../i18n";
import { session } from "../game/account";
import { accountBackupFile, downloadFailure, exportAccountGame, fetchAccountGame, pinnedFile, writeAccountGame } from "../game/accountGames";
import { fetchSharedGame, slotOfShared, writeSharedGame, type SharedRow } from "../game/withFriends";
import { choosing } from "../game/loading";
import { overBudget } from "../game/memoryEstimate";
import { saveRefusal } from "../game/memoryCheck";
import { display, dropMarket } from "../game/ui";
import type { AccountGame } from "../workers/cloud";
import { backupPending, exportSlot, filePending, leaveViewed, readFailed, saveThen, toOtherChannel, slotReady, storageErrorText, switchNow, type GameChoice } from "../workers/clockSaves";
import { readOtherSlot, slotName, StorageReadError, writeClonedSlot, writePending, type OtherSlot, type Pending, type SaveSlot } from "../workers/saveFile";
import type { GameGroup, Version } from "../workers/versions";
import { MemoryWarn } from "./MemoryWarn";
import { Spinner } from "./Spinner";

type Steps = { warn?: string; write?: () => Promise<string | void>; open: (key: string) => void };
type Answer = string | Steps | null;
type Status = { id: string } & (
  | { loading: true; stage: "initial" | "visible" }
  | { loading: false; stations: number; died?: boolean; go: () => void }
  | { loading: false; text: string; go?: (lite?: boolean) => void }
);
export const saveRun = signal<Status | null>(null);
export const loadingSave = (id: string) => saveRun.value?.id === id && saveRun.value.loading;
export function endSaveRun() { saveRun.value = null; }
export function saveAndReturn() {
  endSaveRun();
  saveThen(toOtherChannel);
}
export function topNotice(text: string | null) { saveRun.value = text ? { id: "top", loading: false, text } : null; }

function saveErrorText(err: unknown, writing: boolean) {
  const menu = choosing.peek();
  if (writing || err instanceof DOMException || err instanceof StorageReadError) return storageErrorText(err, menu);
  return menu ? t("loadText.failed") : readFailed(false);
}

// A slow read needn't hold up another choice. Only storage writes have to wait for each other.
let tail = Promise.resolve();
export async function runSave(id: string, prepare: () => Promise<Answer>, guard?: { stations?: number; died?: boolean }) {
  if (guard && (guard.died || overBudget(guard.stations))) {
    saveRun.value = { id, loading: false, stations: guard.stations ?? 0, died: guard.died, go: () => void runSave(id, prepare) };
    return;
  }
  let run: Status = { id, loading: true, stage: "initial" };
  saveRun.value = run;
  const live = () => saveRun.peek() === run;
  // A fast read shouldn't move the centered menu.
  const loading = setTimeout(() => {
    if (live()) saveRun.value = run = { id, loading: true, stage: "visible" };
  }, 150);
  let writing = false;
  try {
    const ready = await prepare();
    if (!live()) return;
    if (!ready) return endSaveRun();
    if (typeof ready === "string") {
      saveRun.value = { id, loading: false, text: ready };
      return;
    }
    const { warn, write, open } = ready;
    if (warn) {
      const go = (off?: boolean) => void runSave(id, async () => ({
        write, open: (key) => { if (off) dropMarket(); open(key); },
      }));
      saveRun.value = { id, loading: false, text: warn, go };
      return;
    }
    let key = "";
    if (write) {
      writing = true;
      const next = tail.then(() => live() ? write() : undefined);
      tail = next.then(() => {}, () => {});
      key = await next || "";
      writing = false;
    }
    if (!live()) return;
    open(key);
    if (live()) endSaveRun();
  } catch (err) {
    if (live()) saveRun.value = { id, loading: false, text: saveErrorText(err, writing) };
  } finally { clearTimeout(loading); }
}

export function SaveSays({ id }: { id: string }) {
  const run = saveRun.value, menu = choosing.value;
  const line = useRef<HTMLDivElement>(null);
  useEffect(() => { line.current?.scrollIntoView({ block: "nearest" }); }, [id, run]);
  if (run?.id !== id || (run.loading && run.stage === "initial")) return null;
  if (run.loading) return <div ref={line} class="small muted save-status save-loading" role="status">
    <Spinner /> {t("savesPanel.loading")}
  </div>;
  if ("stations" in run) return <div ref={line} class="save-status">
    <MemoryWarn stations={run.stations} died={run.died} onGo={run.go} onCancel={endSaveRun} />
  </div>;
  const go = run.go;
  return <div ref={line} class={"small save-status save-refused" + (go ? "" : " bad") + (menu ? " start-refused" : "")} role="alert">
    {run.text}
    {go && <div class="save-choices">
      <button class="btn" onClick={() => go()}>{t("startMenu.loadAnyway")}</button>
      {display.value.intercityTrips && <button class="btn" onClick={() => go(true)}>{t("startMenu.loadWithoutIntercity")}</button>}
    </div>}
  </div>;
}

export function download(id: string, slot: SaveSlot, account?: AccountGame) {
  return runSave(id, async () => {
    const open = account ? await exportAccountGame(account) : await exportSlot(slot);
    return open ? { open } : account ? t("startMenu.downloadFailed") : readFailed(choosing.peek());
  });
}

export type Source = File | { group: GameGroup; version: Version } | { slot: SaveSlot } | { other: OtherSlot } | { game: AccountGame } | { shared: SharedRow };
type Ready = { warn?: string; slot?: string; pending?: Pending; write?: () => Promise<string> };

async function prepareSave(source: Source, menu: boolean): Promise<Ready | string> {
  if (source instanceof File) return filePending(source, undefined, menu);
  if ("group" in source) {
    const { group: { top, origin }, version: v } = source;
    if (v.kind === "slot" || v.kind === "account") return prepareSave(v, menu);
    const name = top.kind === "slot" ? top.slot.name : top.game.name;
    if (v.kind === "backup") return backupPending(v.backup.key, name, origin, menu);
    const file = v.kind === "pinned" ? await pinnedFile(v.game.id, name) : await accountBackupFile(v.game.id, name, v.backup);
    const savedAt = v.kind === "pinned" ? v.game.pinned!.savedAt : v.backup.savedAt;
    return file ? filePending(file, { origin, edit: savedAt * 1000 }, menu) : t("savesPanel.backupDownloadFailed");
  }
  if ("game" in source) {
    const fetched = await fetchAccountGame(source.game);
    if (!fetched) return downloadFailure(source.game.id, t("startMenu.downloadFailed"));
    const why = await saveRefusal(fetched.got.stored, menu);
    return why && !why.soft ? why.text : { warn: why?.text, write: () => writeAccountGame(fetched) };
  }
  if ("shared" in source) {
    const here = await slotOfShared(source.shared);
    if (here) return slotHere(here, menu);
    const fetched = await fetchSharedGame(source.shared);
    if (typeof fetched === "string") return fetched;
    const why = await saveRefusal(fetched.got.stored, menu);
    return why && !why.soft ? why.text : { warn: why?.text, write: () => writeSharedGame(source.shared.map, fetched) };
  }
  if ("other" in source) {
    const stored = await readOtherSlot(source.other);
    if (!stored) return readFailed(menu);
    const why = await saveRefusal(stored, menu);
    return why && !why.soft ? why.text : { warn: why?.text, write: () => writeClonedSlot(slotName(source.other.key, stored), stored, session.peek()?.account.id) };
  }
  return slotHere(source.slot.key, menu);
}
async function slotHere(key: string, menu: boolean): Promise<Ready | string> {
  const ready = await slotReady(key, menu);
  return typeof ready === "string" ? ready : { ...ready, slot: key };
}

export async function prepareOpen(source: Source, target: { pick: (choice: GameChoice) => void } | { close: () => void }): Promise<Answer> {
  const ready = await prepareSave(source, "pick" in target);
  if (typeof ready === "string") return ready;
  const { warn, pending, write, slot } = ready;
  if ("pick" in target) return {
    warn, write: pending ? () => writePending(pending) : write,
    open: (key) => target.pick(pending ? { pending: pending.id } : { slot: slot ?? key }),
  };
  if (!await leaveViewed()) return null;
  return { write, open: (key) => {
    switchNow(pending ? { load: pending.load.kind === "restore" ? "restore" : "file" } : { slot: slot ?? key }, pending);
    target.close();
  } };
}
