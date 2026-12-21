# T-7332 plan: clicking a save always opens it or says why

Written 12-21 against master d6fa9bcba. Nothing was run. Paths are under `trainworld/app/src/` unless they start with another folder.

**Builds on T-7333** (notes/T-7333-plan.md), which lands first: there `writeSlot` keeps the 0.4 original in the same transaction that replaces it, and `saveConverted` is gone. Line numbers here are from before it.

## Model and invariant
**Every click on a save is one `runSave(id, work)`; the card with that id shows what it is doing or why it stopped.**
- One signal holds the state: which save, busy or not, the message, and the "Load anyway" offer where there is one. One component, `SaveSays`, draws it under the clicked save. It replaces `refused`/`warned`/`cloning`/`cloningRef` for saves in the start menu and the separate `msg`/`busy` states in the saves panel.
- `runSave` catches everything `work` throws and turns it into text (`saveErrorText`).
- **The newest click wins.** A click on another save takes over; the older one checks `live()` before it writes a copy and before it opens, and stops. So there is no lock that a hang can leave on. A second click on the save already busy does nothing.
- Below it, two waits that can last forever get a limit where they start (the storage open and the unzip worker), so every caller gets an error.
- Why nothing simpler: a catch at each caller is today's design, and most callers have none (findings 1, 2 and 9). A catch alone leaves the hangs. One time limit on the whole click would have to cover a slow download, and the copy could still land after "failed" was shown.

## The six findings, checked
1. **Copy fails with no message: holds.** `openOther`, `openOtherAccount` and `go` have `finally` and no catch, and nothing on this path calls `makeRoom`. The saves panel's `OtherSlotItem` and `OtherAccountItem` have the same fault.
2. **Account save fails with no message: holds.** `open`, `VersionsLine`'s `run`, `AccountActions` and `CopyActions`.
3. **Silent wait, message out of sight: holds.** Up to 10 s for the account, then the download and a full unzip. The message is above the whole list.
4. **Unzip worker never answers: holds for a script that stalls while downloading.** A script that fails to load already ends in `onerror`. `onmessageerror` can't realistically fire for plain bytes. The permanent lock is real (`cloningRef`).
5. **Storage open blocked by another tab: the hang is possible, but the suggested fix would not work.** Browsers send `blocked` only when an open has to change the database version. These opens never do, so an `onblocked` handler would not run. Only a time limit ends it.
6. **The paths said to be fine: hold.** A load that fails in the clock worker returns to the menu with a notice and a reason on the card. The `localStorage` caveat is dropped: a browser that refuses it refuses the saves too, and the page visibly reloads.

Found on the way:
- **7.** A 0.4 save can be overwritten without its kept copy: now T-7333.
- **8.** The menu itself waits on `listSlots`, so a stuck storage open means no menu at all.
- **9.** `file.arrayBuffer()` can reject (file moved or deleted) with nothing shown, in `fileChoice` and `importGame`. `writePending` never makes room.

**The task's background needs one correction.** Once 0.5.1 is the main build it uses the main database, where 0.4 saves already are. They open directly (`open`) and are converted in the clock worker (T-7333). "Copy from" then lists the beta's saves. Both clicks are covered here.

## Callers of `runSave`
Every place that starts opening, copying or downloading a save:

| Where | Action | Id |
|---|---|---|
| StartMenu.tsx:374, :385 | open a slot or account save, also after the memory question | `s.key` |
| StartMenu.tsx:365 | Load anyway, Load without intercity trips | same as the save |
| StartMenu.tsx:402, :407, :415, :420 | copy from the other version, browser or account | `other:` / `other-acct:` |
| StartMenu.tsx:331-343, through SavesPanel.tsx:365 | open a version, backup, pinned copy, account backup | `versionId(v)` |
| StartMenu.tsx:315 | Load from file | `file` |
| StartMenu.tsx:379 | download as a file | `s.key` |
| SavesPanel.tsx:219, :221 | download, open a slot | slot key |
| SavesPanel.tsx:451 | Open a file | `file` |
| SavesPanel.tsx:474-487 | open a version | `versionId(v)` |
| SavesPanel.tsx:558, :595 | Copy and open | `other:` / `other-acct:` |
| SavesPanel.tsx:649, :651 | account save: download, open | slot key |
| SavesPanel.tsx:715 | Open after Copy here | slot key |

Not moved: Community's `openSharedView` (its own busy state and catch; only its storage text changes), `shareAgain` (opens a slot, writes nothing, refusals show as a notice), and the playing game's own Save, Make a copy and Download (the clock worker answers them).

## Changes
- **ui/saveRun.tsx (new)**: `saveRun` signal, `runSave`, `SaveSays`, `saveErrorText`.
  - Busy shows the existing `Spinner` and "Loading...", and that save's button is disabled. A message scrolls itself into view (`nearest`).
  - The state clears when `work` succeeds, so nothing carries over into the game's saves panel.
  - In the start menu a message, and only a message, has the class `start-refused`: checks/lib/reads.mjs:269 reads any text there as a refusal.
  - `saveErrorText`: full (`QuotaExceededError`), unavailable (any other storage error), else "Failed to load :(".
- **ui/StartMenu.tsx `Menu`**: the openers become `work` functions. One `settled()` helper replaces six copies of the 10 s race. The top line stays for the notice after a failed load and for deletes.
- **ui/SavesPanel.tsx** `VersionsLine`, `SlotActions`, `AccountActions`, `OtherSlotItem`, `OtherAccountItem`, `CopyActions`, `Saves`: through `runSave`. The panel closes only once the open is handed over, as now. `VersionsLine` keeps `msg` for deletes.
- **workers/waitLimit.ts (new) `withLimit`**: rejects after so many ms awake. It counts in 1 s steps and skips a step over 3 s, so a sleeping phone or frozen tab doesn't use up the limit (the rule `watchStart` has, clockClient.ts:510).
- **workers/saveFile.ts**
  - `open`, `openExistingDb`: `withLimit`. A late success closes its connection. `open` rejects with `StorageReadError`, which `store` and `retried` throw at once instead of trying again (else 8 waits in a row). The menu then comes up with its existing "Could not read your saved games" line. Drop `openExistingDb`'s `onblocked`, which can't fire.
  - `withRoom(write)`: the retry now inline at slots.ts:589. Try, `makeRoom`, try once more; never after `SlotTakenError`. `makeRoom` becomes private.
  - `dropDemandCaches`: both databases (they share one quota). Only `demand:` and `ahead:` keys.
  - `writeSlot`: `drop` becomes `extras: { drop?, sync? }`, all in the slot's one transaction. Keep parentheses out of its signature (checks/t3734-two-tabs.mjs:46 matches on it).
  - `writeClonedSlot`: `withRoom`, with its sync record in `extras`.
  - `writePending`: `withRoom`, and it throws instead of returning false.
- **workers/cloud.ts** `writeFetched`: `withRoom`, sync record in `extras`. `downloadGame`'s copy of a 0.4 account save calls `writeClonedSlot` instead of repeating it.
- **workers/slots.ts**
  - `autosave` uses `withRoom` and keeps its lease check on each try. `leaveNow` keeps its present text when `writePending` throws.
- **workers/gzip.ts `call`**: one limit on the worker's silence while calls wait, started again by each answer. On expiry it does what `onerror` does: end the worker, reject every waiting call; the next call starts a new one. `onmessageerror` goes to the same place.
- **game/memoryCheck.ts `saveRefusal`**: when the slot's record lists its cities, don't unzip the save. `zonesOf` ignores the header then anyway. This takes the unzip worker off nearly every click and makes the click faster.
- **workers/clockSaves.ts** `fileChoice`, `backupChoice`, `openView`, `importGame`; **workers/clockClient.ts `leave`**; **game/community.ts `openSharedView`**: take the thrown storage error and show its text.
- **game/trackBuild.ts**: `otherSaveDb()`, a function like `saveDb()`, since the clock worker learns its version late.

## Storage full: what happens, and what protects saves
| Path | Room made today | After |
|---|---|---|
| Copy from the other version | no | yes |
| Account save | no | yes |
| File, backup | no | yes |
| Autosave | yes | yes, same function |

- **Making room deletes only kept trip results** (`demand:`, `ahead:`), which the game works out again. No path deletes or replaces a slot, backup, `old-model-` or `unreadable-` record to make room. The cost: other saves calculate their trips once more when next opened.
- **The source of a copy**: today and after, the other database's saves are only read, and the account's copy is only downloaded.
- **No half copy**: today the slot is one transaction, so it is whole or absent, but its account tie is a second one that can fail alone. After, both are in one.
- **The 0.4 original**: T-7333. This plan's `withRoom` keeps its order: make room, try the whole write once more, and leave the slot as it was if that fails.

## The two limits
- **Storage open, 10 s.** Opening reads no save, so the size of a save doesn't matter. 10 s is what the menu already lets a click wait for the account (`SETTLE_WAIT_MS`). It is a judgement; nobody has measured a slow phone.
- **Unzip worker, 60 s of silence.** The wait is the script's download plus one unzip. 60 s is the limit the clock worker's script has (`BOOT_LIMIT_MS`). The biggest save an account takes is 4 MB. Anita's biggest is 1.25 MB and unzips to 5.6 MB, so 4 MB is about 18 MB. At an assumed 5 MB/s on a slow phone that is about 4 s.
- **Account download**: already ends after 120 s of silence (`CLOUD_STALL_MS`). The card says "Loading..." meanwhile. Unchanged.
- **Not limited**: a read or write that never answers on a storage connection already open. The card stays on "Loading...", and every other save, New game and Load from file still work.

## Strings
| Key | Old | New |
|---|---|---|
| `savesPanel.storageFull` | (new) | Browser storage is full. Delete saves you don't need or free up space on this device, then try again. |
| `clockClient.noStorage` | Browser storage is unavailable. | Browser storage is unavailable. Reload the page and try again. |
| `savesPanel.readFailed` | This game could not be read. | This game could not be read. Reload the page and try again. |
| `startMenu.downloadFailed` | This game could not be downloaded. | This game could not be downloaded. Check your connection and try again. |
| `savesPanel.backupDownloadFailed` | This backup could not be downloaded. | This backup could not be downloaded. Check your connection and try again. |

- Reused as they are: "Loading..." (`savesPanel.loading`), "Failed to load :( Try reloading the page." (`loadText.failed`), "This save is damaged."
- The panel's account downloads switch to `startMenu.downloadFailed`. `savesPanel.downloadFailed` keeps its old text for exporting the game being played (clockSaveOpen.ts:491), where the connection plays no part.
- Update the notes in context.json for the changed keys and for `savesPanel.loading`.
- Changelog (`--fix`): "clicking a save shows that it is loading, and says why if it can't open".

## What the player will see
A clicked save shows a small spinner and "Loading..." at once. If it can't open, the reason is under that save, with what to do. Other saves stay clickable, and clicking one opens it instead. With storage full, the game first clears its kept trip results and tries again. If browser storage never answers, the menu still appears after 10 s and says the saves could not be read.

## Not asked for
None. The spinner and "Loading..." are how the task's goal is met.

## Readers of what changes
- `writeSlot`: cloud.ts:200, :222; saveFile.ts:1063; slots.ts:588, :641, :698; checks/t1826-saves.mjs:129, checks/t3734-two-tabs.mjs:140 (first two arguments only).
- `writePending`: clockSaves.ts:176, :241, :249; clockClient.ts:687; slots.ts:490.
- `makeRoom`: slots.ts:589. `dropDemandCaches`: saveFile.ts:804.
- `openExistingDb`: saveFile.ts:989, :1019, :1045, :1072.
- `writeClonedSlot`: StartMenu.tsx:272; SavesPanel.tsx:566, :604.
- `downloadGame`: accountGames.ts:166. `writeFetched`: cloud.ts:209; slots.ts:453.
- `saveRefusal`: StartMenu.tsx:257, :266; SavesPanel.tsx:564, :602; clockSaves.ts:168, :187, :238, :246, :350.
- gzip `call`: saveFile.ts:524, :613; game/sharedSave.ts:42; diagram/shared.ts:90.
- `.start-refused`: checks/lib/reads.mjs:269; checks/t3395-saves.mjs:239, :268, :327, :412; checks/t3734-load-gap.mjs:324.

## Deletes
- StartMenu `cloning`, `cloningRef`, `warned`, `wait` and the repeated 10 s races.
- SavesPanel's `busy` in the two copy cards, and `msg` for opening and downloading.
- `makeRoom`'s export and its always-true result; `downloadGame`'s second clone code; `openExistingDb`'s `onblocked`.
- `startMenu.backupDownloadFailed`, a duplicate, with `node trainworld/checks/l10n.mjs drop`.

## Edit time and derived state
- Edit time: unchanged.
- Derived state: none.
- Track rules: 0 rows added, 0 removed. Goals: none made less true.

## Production files
`app/src/ui/saveRun.tsx#*` (new), `app/src/workers/waitLimit.ts#*` (new), `app/src/ui/StartMenu.tsx#Menu`, `app/src/ui/SavesPanel.tsx#VersionsLine#SlotActions#Saves#OtherSlotItem#OtherAccountItem#AccountActions#CopyActions`, `app/src/workers/saveFile.ts#open#store#makeRoom#dropDemandCaches#retried#openExistingDb#writeClonedSlot#writeSlot#writePending`, `app/src/workers/slots.ts#autosave#keepOtherTabs#manageSlot#leaveNow`, `app/src/workers/cloud.ts#writeFetched#downloadGame`, `app/src/workers/gzip.ts#call`, `app/src/workers/clockSaves.ts#openView#importGame#fileChoice#backupChoice`, `app/src/workers/clockClient.ts#leave`, `app/src/game/memoryCheck.ts#saveRefusal`, `app/src/game/community.ts#openSharedView`, `app/src/game/trackBuild.ts#otherSaveDb`, `app/src/ui/style-main.css`, `app/src/i18n/messages/en.json`, `app/src/i18n/context.json`, `docs/architecture.md` ("Storage full or cleared while open"), `docs/ui-panels.md` ("Start menu", "Saved games").

Overlap: t7299 edits saveFile.ts (`SaveHeader` only) and t6366 edits en.json. T-7333 edits saveFile.ts and slots.ts, so this launches after it has landed.

## Done
- `npm run check --prefix trainworld/app`, then `node trainworld/checks/gates.mjs --change fix`.
- **One game run**, a scratch script (never in checks/) with `launchChrome` on the builder's Vite. Open `?beta=1` with `checks/fixtures/t3302-tokyo-day60.save` put in the `anitabuilder` database as a slot, plus a `demand:` record in each database. Click the real cards:
  1. **Full for real**: DevTools `Storage.overrideQuotaForOrigin` with a 1-byte quota, then click the 0.4 save. "Loading...", then the full message under it; no new slot; the source's bytes unchanged. Screenshot.
  2. Lift the quota and click the same save: it opens, which shows nothing stayed locked.
  3. **Room made**: an init script makes `IDBObjectStore.put` throw `QuotaExceededError` for `slot-` keys while any `demand:` record is left. The save opens; both `demand:` records are gone; every slot is still there.
  4. **Refused**: the same script throws `UnknownError` every time: the unavailable message.
  5. **Stuck open**: `indexedDB.open` returns a request that never answers. Set before the page loads: the menu appears with its unreadable line. Set after, for `anitabuilder` only: the clicked save says it could not be read, and another save still opens.
  6. **Stuck unzip**: hold the request for the unzip worker's script, then Load from file: an error after 60 s.
- **Save checks**, since writing and loading saves change: `node trainworld/checks/t1826-saves.mjs` (about 3 min, with T-7333's new part, which must still pass through `withRoom`) and `node trainworld/checks/t3395-saves.mjs`. At landing the orchestrator runs `checks/held-saves.mjs`.
- No new standing check: nobody has shown this bug happening, and CLAUDE.md asks for one that did.

## Estimate
**45-55 min for Astra**, one landing, about 260 lines added and 175 removed. Similar Astra tasks: T-7238 29 min (+315/-163), T-7289 42 min (+209/-391), T-7292 47 min (+85/-41). The six-case game run is the extra.

VERDICT: simplest
