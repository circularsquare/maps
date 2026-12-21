# T-7332 plan: clicking a save always opens it or says why

**Call made mid-build, 12-21 04:56 (orchestrator, to t7332):** Both reviews passed it with fixes, well done on the model: artifacts/trainworld/review/t7332-neon-review.md (code) and artifacts/trainworld/review/t7332-visual.md (looks). Check each finding against the code first, then: code findings 1 (closing the Saves panel or Community, or Back in Community, ends the run, so a slow save never opens after the player has moved on; add this case to your browser cases) and 2 (blocked storage, SecurityError, still opens cleanly on the New game sheet as on master, unless the plan says otherwise: then say so), and move startMenu.savesSlow beside its own block. Visual findings 1 to 6 and 8 all; for 7 show the loading line only after about 150 ms, so a fast load doesn't flicker or shift the menu. In visual 4 use only the first sentence, 'Browser storage is unavailable.', which is already in the game. Take the three screenshots the visual review names, each under artifacts/trainworld/scratch/t7332/ with a plain name, look at them yourself and fix what is off. T-7294 and others have landed: run node trainworld/checks/agent-tree.mjs rebase t7332, then the closing steps. End with Fate: done.

**Call made mid-build, 12-21 05:21 (orchestrator, answering t7332's question 1):** Good question. Not blind: the last green run was before both the rebase and your review fixes, so either could be the cause, and one of them changed exactly what a fresh profile sees (blocked storage opening on the New game sheet, the unread flag, the 150 ms delay, endSaveRun). Read that path first: with no saves and nobody signed in, what should show at line 293, and can your fixes leave the menu waiting? Then rerun t3395 once with one addition that changes no expectation: if .start-menu hasn't come after 20 s, it saves a screenshot and the page's visible text. Green: carry on and say so in the report. Red: the screenshot says which it is; fix your own code if it is yours, and carry on. If it is the machine (page still loading, no fault in sight), say so with the load at the time and finish the rest; I'll rerun it on a quiet machine before landing. Question: "T-7332 named check stop report: after rebase all review cases and screenshots, gates, typecheck, WASM, held saves, t1826 passed. t3395 passed signed-in cases then timed out at line 293 waiting 120s for .start-menu in fresh signed-out profile before injection, no page errors. Passed before rebase. Original brief says stop on named failure, resumed brief asks to fix and finish. May I rerun unchanged once for a possible machine timeout and continue if green, or report left now? I recommend unchanged rerun."

**Call made mid-build, 12-21 05:36 (orchestrator, answering t7332's question 2):** Thank you, that is the right evidence. Twice at the same line while the signed-in half passes on the same machine isn't settled as load yet, so I'll run t3395 on master and on your tree one after the other to tell them apart. Finish t3734 and the rest, leave the tree as it is, and end with 'Fate: left: t3395-saves' signed-out half, the orchestrator runs it on master and this tree'. Add to the report how your Vite was started and on which port, and the last lines of its log around the timeout. Question: "T-7332 retry passed all signed-in cases then timed out at line 293 again. At 20s signed-out.txt records interactive, empty body text, 172 resources and no root classes, before main.ts sets choosing ahead of showStartMenu. Screenshot itself timed out waiting for fonts. No page errors. 13 of 14 cores claimed at cleanup including benchmark hold. Diagnostic removed, no test changes. I recommend the quiet rerun you offered. The resume request says Fate: done and the original says left for any failing check. Which fate for the machine rerun if remaining t3734 is green?"

**Call made mid-build, 12-21 05:41 (orchestrator, to t7332):** Your report has the likely answer: the Vite on 6136 was started at 04:56:32, before the rebase, and it runs with file watching off, so after the rebase it could serve a mix of old and new modules. The check passed before the rebase and failed twice after it on that same server. Test that, one variable at a time: (1) stop that server (your own, PID 36304, after checking its command line is dev-nowatch.mjs 6136; if stopping it is refused, use a new port), start a fresh one from this tree on port 6188, wait for its first page to load, and run t3395-saves once against it. Green: that was it, the task is done, end with Fate: done. (2) Red at the same line: write down what the page is waiting on: which modules or requests are unanswered at 20 s (performance entries without an end, Vite's log), and whether anything your change added runs before main.ts sets choosing (opening the other channel's database in a profile that never had one, in particular). Then stop with Fate: left and that finding, and I compare with master. Change no expectation.

## Last fixes from the recheck (orchestrator 2, 12-21; notes/T-7332-check2.md item 5; they win over the text below)
- Community's Open from the start menu: writing the pending game is `runSave`'s write step and the page change its open step. `openView` stays as it is for a running game and t3734-load-gap.
- `endSaveRun()` also runs on the Saves panel's beta return link and when the new game sheet opens.
- A failed write never blocks the writes queued after it.

## Wording, settled (orchestrator 2, 12-21, after Neon's text review; it wins over the strings below)
Review: artifacts/trainworld/review/t7332-text.md.
- `savesPanel.slow`: "This is taking a while. If it doesn't finish, reload the page to try again."
- `startMenu.savesSlow`: "Your saved games are still loading. If they don't show up, reload the page."
- `savesPanel.storageFull`: "Browser storage is full. Delete saved games you don't need or free up space on this device, then try again."
- `clockClient.noStorage`: "Browser storage is unavailable. Reload the page to try again."
- `savesPanel.readFailed`: "This game could not be read. Reload the page to try again."
- `startMenu.downloadFailed`, `savesPanel.backupDownloadFailed`: each adds "Check your connection and try again."
- **While a game is running, no text tells the player to reload**, since that could lose their changes: the slow line is only "This is taking a while.", a read failure stays "This game could not be read.", and unavailable storage reuses the game's existing advice to download the game as a file.
- Reuse `loadText.failed` and `savesPanel.loading`; add no second copy of either.

Rewritten 12-21 after Neon's check (notes/T-7332-check.md): late work stops, no new time limits, the panel waits for the check, one message at a time. Written against master d6fa9bcba. Nothing was run. Paths are under `trainworld/app/src/` unless they start with another folder.

**Builds on T-7333** (notes/T-7333-plan.md), which lands first: there `writeSlot` keeps the 0.4 original in the same transaction that replaces it, and `saveConverted` is gone. Line numbers here are from before it.

## Model and invariant
**Every click on a save is one `runSave(id, prepare)`. The save with that id shows that it is loading, or why it stopped. Only the newest click may write or open.**
- **One signal, `saveRun`**, holds one id with its state: loading, a message, or the "Load anyway" offer. One component, `SaveSays`, draws it under that save. Because there is one, a new click replaces whatever was shown, the notice at the top of the menu included (its id is `top`).
- **Three steps, kept apart:**
  1. `prepare` reads, downloads and checks. It writes nothing and opens nothing. It answers a reason, a warning with "Load anyway", or the next two steps.
  2. `write` (only for a copy, a download, a file or a backup) puts the slot or the waiting file in storage.
  3. `open` hands the game over.
- `runSave` alone checks, right before `write` and again right before `open`, that this click is still the newest. No `prepare` has to remember to.
- **Writes wait for each other** in one queue, and the check is made when a write's turn comes, so two opens never write at once.
- **Anything else that leaves counts as a newer click**: `endSaveRun()` is called by the menu's `pick` (New game included), and by the panel's New game, Main menu and deleting the game being played.
- `runSave` catches everything the steps throw and turns it into text (`saveErrorText`).
- **No new time limits.** A wait that never ends blocks nothing, since any other save can be clicked. After 15 s the save says that it is taking a while and what to do.
- Why nothing simpler: a catch at each caller is today's design, and most callers have none. One function that both downloads and writes (`downloadGame` today) leaves no place to stop a late click.

One case is left: a click that comes while an older click's write is already under way. That write finishes, so a whole copy of the older save may appear in the list. It isn't opened. Deleting it again would mean deleting saves on a guess.

## The findings
1. **Copy fails with no message: holds.** `openOther`, `openOtherAccount` and `go` have no catch, and nothing there calls `makeRoom`. The same in the panel's `OtherSlotItem` and `OtherAccountItem`.
2. **Account save fails with no message: holds.** `open`, `VersionsLine`'s `run`, `AccountActions`, `CopyActions`.
3. **Silent wait, message out of sight: holds.** Up to 10 s for the account, then the download and a full unzip; the message is above the whole list.
4. **Unzip worker never answers: holds for a script that stalls while downloading.** The permanent lock after it (`cloningRef`) is the real harm, and it goes.
5. **Storage open that never answers: possible.** An `onblocked` handler would not run: browsers send `blocked` only when an open changes the database version, and these never do.
6. **A load that fails in the clock worker: already shows a notice and a reason on the card.**

Found on the way: a 0.4 original can be lost (T-7333); the menu waits on `listSlots`, so a stuck storage open means no menu at all; a moved or deleted file fails silently in `fileChoice` and `importGame`; `writePending` never makes room.

Neon's points, against the code: all four hold.
- Late work: `downloadGame` (cloud.ts:216) downloads and writes in one go; `fileChoice`, `backupChoice`, `restorePinned` and `restoreAccountBackup` write or navigate with no check.
- Time limits: a file from disk has no 4 MB cap, and the same worker also compresses, which is slower. The limits are gone, not raised.
- `manageSaveSlot("open")` and `openBackup` return nothing and check the save afterwards (clockSaves.ts:109, :121).
- The top notice stays up in the menu.

**0.5.1:** as the main build it uses the main database, where 0.4 saves already are. They open directly and are converted in the clock worker (T-7333). "Copy from" then lists the beta's saves. Both clicks are covered here.

## Callers of `runSave`
| Where | Action | Id |
|---|---|---|
| StartMenu.tsx:374, :385 | open a slot or account save, also after the memory question | `s.key` |
| StartMenu.tsx:365 | Load anyway, Load without intercity trips | same as the save |
| StartMenu.tsx:402, :407, :415, :420 | copy from the other version, browser or account | `other:` / `other-acct:` |
| StartMenu.tsx:331-343, button at SavesPanel.tsx:346 | open a version, backup, pinned copy, account backup | `versionId(v)` |
| StartMenu.tsx:315 | Load from file | `file` |
| StartMenu.tsx:379 | download as a file | `s.key` |
| SavesPanel.tsx:219, :221 | download, open a slot | slot key |
| SavesPanel.tsx:451 | Open a file | `file` |
| SavesPanel.tsx:474-487 | open a version | `versionId(v)` |
| SavesPanel.tsx:558, :595 | Copy and open | `other:` / `other-acct:` |
| SavesPanel.tsx:649, :651 | account save: download, open | slot key |
| SavesPanel.tsx:715 | Open after Copy here | slot key |
| Community.tsx:245 | Open a shared network | `share:` and its id |

Not moved: Community's `shareAgain` (reads one slot, writes nothing, refusals show as a notice), and the playing game's own Save, Make a copy and Download (the clock worker answers them).

## Changes
- **ui/saveRun.tsx (new)**: `saveRun`, `runSave`, `endSaveRun`, `SaveSays`, `saveErrorText`.
  - Loading shows the existing `Spinner` and "Loading...", and only that save's button is disabled. After 15 s the slow line is added under it. A message scrolls itself into view.
  - `saveErrorText`: full (`QuotaExceededError`), unavailable (any other storage error), else "Failed to load :(".
  - A message has the class `save-refused`, and in the start menu `start-refused` too, which the checks read. Loading and the slow line have neither: checks/lib/reads.mjs:269 takes any text there as a refusal.
- **ui/StartMenu.tsx**
  - `Menu`: the openers become `prepare` functions; one `settled()` helper replaces six copies of the 10 s wait. The notice after a failed load and the answer to a delete are `saveRun`'s `top`. The "still on your account" line shows only while there is no message, as now.
  - `showStartMenu`: the menu comes up when the saves are listed, or after 3 s without them. It then shows the loading line where the cards go, and fills in when the list arrives. If the list fails it shows the existing "Could not read your saved games" line. A menu still waiting counts as "played before", so it never opens on the new game sheet as for a first visit.
- **ui/SavesPanel.tsx** `VersionsLine`, `SlotActions`, `AccountActions`, `OtherSlotItem`, `OtherAccountItem`, `CopyActions`, `Saves`: through `runSave`. The save is read and checked in `prepare`, so a refusal shows on that save and the panel stays open. It closes in `open`, when the save is handed over. `VersionsLine` keeps `msg` for deletes.
- **workers/clockSaves.ts**
  - `slotReady(key)`, `filePending(file, version, warn)`, `backupPending(key, ...)`: read and check, and answer a reason, a warning or what to open. Nothing is written.
  - The menu writes the waiting file in `write` and picks it in `open`. The panel hands it to `switchGame` in `open`; `leave` writes it, and the newest `leave` already wins (clockClient.ts `leave`).
  - These replace `fileChoice`, `backupChoice` and `openBackup`. `importGame` stays for the checks that call it, as `filePending` then `switchGame`. `manageSaveSlot("open")` stays for `shareAgain`.
- **workers/cloud.ts, game/accountGames.ts**: `downloadGame` and `downloadAccountGame` split. `fetchAccountGame` downloads, with the checks `downloadAccountGame` makes first; `writeAccountGame` writes what was fetched, then stamps origins. The copy of a 0.4 account save calls `writeClonedSlot` instead of repeating it. `restorePinned` and `restoreAccountBackup` go: the panel uses `pinnedFile` and `accountBackupFile` with `filePending`, as the menu does.
- **game/community.ts `openSharedView`**: split the same way, download and check apart from `openView`. Community.tsx drops its own `opening` and `msg` for this button.
- **workers/saveFile.ts**
  - `withRoom(write)`: the retry now inline at slots.ts:589. Try, `makeRoom`, try once more; never after `SlotTakenError`. `makeRoom` becomes private.
  - `dropDemandCaches`: both databases, which share one quota. Only `demand:` and `ahead:` keys.
  - `writeSlot`: `drop` becomes `extras: { drop?, sync? }`, all in the slot's one transaction. Keep parentheses out of its signature (checks/t3734-two-tabs.mjs:46 matches on it).
  - `writeClonedSlot`: `withRoom`, with its sync record in `extras`.
  - `writePending`: `withRoom`, and it throws instead of returning false.
- **workers/cloud.ts `writeFetched`**: `withRoom`, sync record in `extras`.
- **workers/slots.ts**: `autosave` uses `withRoom` and keeps its lease check on each try. `leaveNow` keeps its present text when `writePending` throws.
- **workers/clockClient.ts `leave`**, **clockSaves.ts `openView`**: show the text of a thrown storage error.
- **game/memoryCheck.ts `saveRefusal`**: when the slot's record lists its cities, don't unzip the save. `zonesOf` ignores the header then anyway. Opening a save in this browser then never needs the unzip worker, so a stuck one can't hold it.
- **game/trackBuild.ts**: `otherSaveDb()`, a function like `saveDb()`, since the clock worker learns its version late.

## Waits
| Wait | What ends it | What the player sees |
|---|---|---|
| Account settling | goes on after 10 s, as now | "Loading..." |
| Account download | 120 s without a byte, as now: a dead connection ends no other way | "Loading...", the slow line, then the download message |
| Unzip | nothing; it may finish at any time | "Loading...", then the slow line |
| Storage, on a click | nothing | "Loading...", then the slow line |
| Storage, as the menu starts | nothing | the menu after 3 s with the loading line; the cards when they arrive |

- No limit is added. The two that exist stay.
- 3 s is just over the 2.1 s that a failing list takes to try four times (`READ_BACKOFF_MS`). 15 s is past the 10 s account wait, so an ordinary click never shows the slow line for that alone. Both only decide when a text appears, so a wrong guess costs nothing.
- A write that never finishes holds later writes, in the queue as in the browser itself. Opening a save already in this browser writes nothing here, so it still works.

## Storage full
| Path | Room made today | After |
|---|---|---|
| Copy from the other version | no | yes |
| Account save | no | yes |
| File, backup | no | yes |
| Autosave | yes | yes, same function |

- **Making room deletes only kept trip results** (`demand:`, `ahead:`), which the game works out again. No path deletes or replaces a slot, backup, `old-model-` or `unreadable-` record to make room. The cost: other saves calculate their trips once more when next opened.
- **The source of a copy** is only read, today and after.
- **No half copy**: today the slot is one transaction, whole or absent, but its account tie is a second one that can fail alone. After, both are in one.
- **The 0.4 original**: T-7333. `withRoom` keeps its order: make room, try the whole write once more, and leave the slot as it was if that fails.

## Strings
| Key | Old | New |
|---|---|---|
| `savesPanel.slow` | (new) | This is taking a while. If it doesn't finish, reload the page and try again. |
| `startMenu.savesSlow` | (new) | Your saved games are still loading. If they don't show up, reload the page. |
| `savesPanel.storageFull` | (new) | Browser storage is full. Delete saves you don't need or free up space on this device, then try again. |
| `clockClient.noStorage` | Browser storage is unavailable. | Browser storage is unavailable. Reload the page and try again. |
| `savesPanel.readFailed` | This game could not be read. | This game could not be read. Reload the page and try again. |
| `startMenu.downloadFailed` | This game could not be downloaded. | This game could not be downloaded. Check your connection and try again. |
| `savesPanel.backupDownloadFailed` | This backup could not be downloaded. | This backup could not be downloaded. Check your connection and try again. |

- Reused as they are: "Loading..." (`savesPanel.loading`), "Failed to load :( Try reloading the page." (`loadText.failed`), "This save is damaged.", "This file is not a saved game.", "Could not read your saved games from browser storage. Reload the page to try again."
- The panel's account downloads switch to `startMenu.downloadFailed`. `savesPanel.downloadFailed` keeps its old text for exporting the game being played (clockSaveOpen.ts:491), where the connection plays no part.
- Update context.json for the new and changed keys and for `savesPanel.loading`.
- Changelog (`--fix`): "clicking a save shows that it is loading, and says why if it can't open".

## What the player will see
- A clicked save shows a small spinner and "Loading..." at once. If it can't open, the reason is under that save, with what to do.
- **On a slow phone** nothing is cut off. After 15 s the save also says "This is taking a while. If it doesn't finish, reload the page and try again.", and it still opens when it is ready. If the saves themselves are slow to list, the menu appears after 3 s with "Your saved games are still loading. If they don't show up, reload the page.", and the cards fill in when they arrive.
- Other saves stay clickable. Clicking one opens that one, and the first never opens later.
- A new click clears the old message, the notice at the top of the menu included.
- In a game, the Saved games panel stays open until the save has been checked. A file that is damaged or isn't a save says so there, without leaving the game.

## Not asked for
None. The spinner, "Loading..." and the two slow lines are how the task's goal is met without cutting anyone off.

## Readers of what changes
- `writeSlot`: cloud.ts:200, :222; saveFile.ts:1063; slots.ts:588, :641, :698; checks/t1826-saves.mjs:129, checks/t3734-two-tabs.mjs:140 (first two arguments only).
- `writePending`: clockSaves.ts:176, :241, :249; clockClient.ts:687; slots.ts:490.
- `makeRoom`: slots.ts:589. `dropDemandCaches`: saveFile.ts:804.
- `writeClonedSlot`: StartMenu.tsx:272; SavesPanel.tsx:566, :604.
- `downloadGame`: accountGames.ts:166. `downloadAccountGame`: StartMenu.tsx:253; SavesPanel.tsx:480, :654, :717. `fetchAccountGame`: StartMenu.tsx:300; SavesPanel.tsx:600.
- `writeFetched`: cloud.ts:209; slots.ts:453; checks/t1826-saves.mjs:130 (signature unchanged).
- `fileChoice`: StartMenu.tsx:317, :320, :339, :342. `backupChoice`: StartMenu.tsx:336. `openBackup`: SavesPanel.tsx:478.
- `importGame`: SavesPanel.tsx:451; accountGames.ts:280, :290; checks/t3109-loopclick.mjs:60, checks/t3149-clicks.mjs:415.
- `restorePinned`, `restoreAccountBackup`: SavesPanel.tsx:485, :486. `openSharedView`: Community.tsx:248.
- `saveRefusal`: StartMenu.tsx:257, :266; SavesPanel.tsx:564, :602; clockSaves.ts:168, :187, :238, :246, :350.
- `.start-refused`: checks/lib/reads.mjs:269; checks/t3395-saves.mjs:239, :268, :327, :412; checks/t3734-load-gap.mjs:324.
- The panel's refusals move from a notice to the save, so `STATE.fileReady` (checks/lib/reads.mjs:269) also reads `.save-refused`.
- Two checks call deleted functions by name and move to the new ones, expected results unchanged: checks/t3395-saves.mjs (`fileChoice`) and checks/t3734-load-gap.mjs.

## Deletes
- StartMenu `cloning`, `cloningRef`, `refused`, `warned`, `wait` and the repeated 10 s waits.
- SavesPanel's `busy` in the two copy cards, and `msg` for opening and downloading; Community's `opening`.
- `fileChoice`, `backupChoice`, `openBackup`, `restorePinned`, `restoreAccountBackup`, `downloadAccountGame`; `downloadGame`'s second copy code; `makeRoom`'s export and its always-true answer.
- `startMenu.backupDownloadFailed`, a duplicate, with `node trainworld/checks/l10n.mjs drop`.

## Edit time and derived state
- Edit time: unchanged. Derived state: none.
- Track rules: 0 rows added, 0 removed. Goals: none made less true.

## Production files
`app/src/ui/saveRun.tsx#*` (new), `app/src/ui/StartMenu.tsx#Menu#showStartMenu`, `app/src/ui/SavesPanel.tsx#VersionsLine#SlotActions#Saves#OtherSlotItem#OtherAccountItem#AccountActions#CopyActions#MainMenuButton#SavesPanel`, `app/src/ui/Community.tsx#openView`, `app/src/workers/saveFile.ts#makeRoom#withRoom#dropDemandCaches#writeClonedSlot#writeSlot#writePending`, `app/src/workers/slots.ts#autosave#keepOtherTabs#manageSlot#leaveNow`, `app/src/workers/cloud.ts#writeFetched#downloadGame`, `app/src/workers/clockSaves.ts#slotReady#filePending#backupPending#fileChoice#backupChoice#openBackup#importGame#openView`, `app/src/workers/clockClient.ts#leave`, `app/src/game/accountGames.ts#fetchAccountGame#writeAccountGame#downloadAccountGame#restorePinned#restoreAccountBackup`, `app/src/game/memoryCheck.ts#saveRefusal`, `app/src/game/community.ts#openSharedView`, `app/src/game/trackBuild.ts#otherSaveDb`, `app/src/ui/style-main.css`, `app/src/i18n/messages/en.json`, `app/src/i18n/context.json`, `checks/lib/reads.mjs#STATE`, `checks/t3395-saves.mjs`, `checks/t3734-load-gap.mjs`, `docs/architecture.md` ("Storage full or cleared while open"), `docs/ui-panels.md` ("Start menu", "Saved games").

Overlap: t7299 edits saveFile.ts (`SaveHeader` only) and t6366 edits en.json. T-7333 edits saveFile.ts and slots.ts, so this launches after it has landed.

## Done
- `npm run check --prefix trainworld/app`, then `node trainworld/checks/gates.mjs --change fix`.
- **One game run**, a scratch script (never in checks/) with `launchChrome` on the builder's Vite. Open `?beta=1` with `checks/fixtures/t3302-tokyo-day60.save` put in the `anitabuilder` database as a slot, a second save in the beta's own (with `cities` on its record, as real ones have), and a `demand:` record in each. Click the real cards:
  1. **Full for real**: DevTools `Storage.overrideQuotaForOrigin` with a 1-byte quota, then click the 0.4 save. "Loading...", then the full message under it; no new slot; the source's bytes unchanged. Screenshot. Lift the quota and click it again: it opens.
  2. **Room made**: an init script makes `IDBObjectStore.put` throw `QuotaExceededError` for `slot-` keys while any `demand:` record is left. The save opens; both `demand:` records are gone; every slot is still there.
  3. **Refused**: the same script throws `UnknownError` every time: the unavailable message.
  4. **Late click**: hold the request for the unzip worker's script, choose Load from file, wait for the slow line, then click a save. That save opens. Let the script through: no `pending-load:` record appears and the game stays.
  5. **Slow, not cut off**: the same hold with no second click, let through after the slow line shows: the file opens.
  6. **Slow storage at start**: the page's `indexedDB.open` answers after 6 s. The menu is up after about 3 s with the loading line, then the cards fill in.
  7. **Old notice**: start with an unseen failed load in `tw-open-failures`. The notice is at the top; click the save from case 3: one `.start-refused` on the page, under that save.
  8. **Panel**: in a game, delay the read of another slot by 3 s and press Open. The panel stays open with "Loading...", then the page goes to that game. Open a file that isn't a save: the reason shows in the panel and the game plays on.
- **Save checks**, since writing and loading saves change: `node trainworld/checks/t1826-saves.mjs` (with T-7333's new part, which must still pass through `withRoom`), `node trainworld/checks/t3395-saves.mjs` and `node trainworld/checks/t3734-load-gap.mjs` (opens by file, backup and Community). At landing the orchestrator runs `checks/held-saves.mjs`.
- No new standing check: nobody has shown this bug happening, and CLAUDE.md asks for one that did.

## Estimate
**60-75 min for Astra**, one landing, about 300 lines added and 230 removed. Similar Astra tasks: T-7238 29 min (+315/-163), T-7289 42 min (+209/-391), T-7292 47 min (+85/-41). The eight-case run and three save checks are the extra. If it runs long, the split is storage first (`withRoom`, `writeSlot`'s extras, `writePending`, both databases' trip results), then the clicks.

VERDICT: simplest
