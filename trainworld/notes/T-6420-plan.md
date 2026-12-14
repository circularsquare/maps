# T-6420 plan: a broken save never blocks its copies

**Build it with the fixes in item 5 of notes/T-6420-check.md (Neon, PASS WITH FIXES, 12-14); where they differ from this plan, the check wins.**
**Anita, 12-14: yes** to the first question under "Not asked for": reloading a page whose address names a broken save goes to the start menu with "X could not be opened." at the top, not the failure screen. Build it in this landing. The broken row gets no delete button.

Read 2026-12-14 on master 4bc1118d9, from the code only: nothing was run and the failure was not reproduced. Paths are under
`trainworld/app/src/` unless they start with `checks/` or `docs/`. One landing. "Broken" means the browser cannot read the
slot's record (`readStored` throws `StorageReadError` after four tries). A save that reads but does not decode is the
"damaged" case of T-3395, which already works.

## Invariant
**A copy opens from its own record alone, and a record the browser cannot read is never written, never deleted by us, and
never holds the account's game.**

- **Copies.** The card knows the game's name and origin, so the page sends them with the copy's key (as it already does for
  an account backup). Opening a copy then reads one record: the copy's.
- **Account.** A broken slot's record `sync:<slot>` is separate and readable. Today it says "this browser has game G", so the
  menu hides the account's G. Settling gives that tie up once. G is then an account game not in this browser, and the
  existing card, download and version code does the rest.

Why nothing simpler works:
- **Only catching the slot read in `pendingGame`** fixes one of three reads: `clock.worker.ts` init reads the slot again, and
  so does `manageSlot` "restore".
- **Only leaving broken slots out of `accountOnly`** shows G, but the broken slot stays tied to G. Deleting it would then
  delete G from the account (`forgetSlot`), and the next settle would delete the downloaded copy too (tombstone, no edit).
- **Writing the account's copy into the broken slot** (the task note's wording) fails today: `writeSlot` reads the old record
  in the same transaction. Forced through, it would destroy a record that might read again and hold later play.
- **Downloading G into a new slot by itself** needs the same untie, plus a second write that can be cut off halfway.

## What is read, written, replaced or deleted
| Step | Reads | Writes | Replaces or deletes |
|---|---|---|---|
| Menu lists saves | each slot, backup and sync record, each in its own transaction | nothing | nothing |
| Menu settles, signed in, slot broken, G on the account | the slot (4 tries), its sync record, the account's list | `sync:<broken slot>`: a new game id, rev 0, G's origin | that one sync record; the slot, its backups and G are untouched |
| Same, but G is not on the account, was deleted there, or the list can't be fetched | the same | nothing | nothing |
| Player opens the account's copy | G from the account, checked (`fetchGame`) | a new slot, tied to G | nothing |
| Player opens a browser copy | that backup's record | `pending-load:<id>`, then a new slot | its own pending, once the slot is written |
| That copy can't be read or is gone | that record | the failure note in localStorage | its own pending; back on the start menu |
| The broken record reads again later | the slot and its sync record | goes up as a new account game of the same origin | nothing: it is one more version on the card |
| Player deletes the whole card | - | `cloud-deletes` | every version, after the station count is typed, as today |

- **Not a storage-wide failure:** `readSync` gives null when storage fails as a whole, so `settleSlot` stops before the untie.
- **Open in another tab:** `settle` takes the slot's lock first and skips a slot another tab is playing.

## Changes
- **workers/saveFile.ts**
  - `SyncRecord`: optional `origin`, set only by the untie.
  - `listSlots`: a broken row takes its `origin` from the sync record, so it stays on the game's card.
  - `PendingLoad`: "restore" gets `name` and `origin`; `from` goes from "restore" and "import".
- **workers/cloud.ts**
  - `settleSlot`: on `StorageReadError` for a tied slot whose game is in the list and is one this channel shows, write the
    sync record above and return true. Any other case returns false. Never `deleteSlot`, `takeInto` or `upload` there.
  - `isOtherChannelGame`: the test `accountOnly`, `accountOtherOnly` and `deleteVersions` each spell out. Used by the
    untie too, so a game the menu would hide is never untied.
- **workers/slots.ts**
  - `pendingGame`: reads only the backup. Name from the pending, else `slotName`. Origin from the backup, else the pending.
    A missing backup throws instead of giving null, so no other game opens in its place.
  - `manageSlot`: the "restore" branch goes. The app never reaches it (`manageSaveSlot` reloads the page instead).
- **workers/clock.worker.ts `processMessage`** (init)
  - With a picked game, hold no slot and skip the first `publishSlots` (it would say "opened in another tab"). The old slot
    was held so a failed open could fall back to it; since T-3773 a failed open goes to the menu.
  - `pendingGame` moves inside the try that already ends in `openFailed`. An unreadable copy says "This save is damaged."
- **workers/clockSaves.ts**: `openBackup(key, name, origin)` replaces `manageSaveSlot("restore")`; `backupChoice` takes
  name and origin; `openView`, `importGame` and `fileChoice` drop `from`. **clockClient.ts** re-exports `openBackup`.
- **workers/protocolEdits.ts**: "restore" leaves the `saveSlot` actions.
- **workers/versions.ts `groupVersions`**: `GameGroup.damaged` becomes `listOpen`: the top is damaged (as now), or a broken
  slot's browser copy has a later player change than the top.
- **ui/SavesPanel.tsx**: `Saves` calls `openBackup`. In `VersionsLine` a broken slot's row reads "This save is damaged."
  with no Open and no bin. The bin would also delete the browser copies kept under that slot, perhaps the newest ones.
- **ui/StartMenu.tsx `Menu`**: passes the card's name and origin to `backupChoice`.
- **docs/architecture.md** ("Damaged saves", "Versions of one game", "Switching games", "On load") and **docs/ui-panels.md**
  ("A damaged game"): the rule above. **DECISIONS.md**: why the broken slot gives up its tie and is never written over.

## Readers (from grep)
- **The slot read while opening a copy** (owner after: none): slots.ts:473, slots.ts:740, clock.worker.ts:324.
- **`PendingLoad.from`**: read at clock.worker.ts:308 only. Written at clockSaves.ts:103, :161, :219, :229, :237.
- **`pendingGame`**: clock.worker.ts:307. **`backupChoice`**: StartMenu.tsx:335, clockClient.ts:73.
- **"restore"**: SavesPanel.tsx:482, clockSaves.ts:103, protocolEdits.ts:562, slots.ts:737, checks/t3734-load-gap.mjs:102.
  `openFailed`'s own `from: "restore"` (protocolState.ts:873, openFailures.ts:11, clock.worker.ts:339) stays.
- **`GameGroup.damaged`**: set at versions.ts:137, read at SavesPanel.tsx:326.
- **`SaveSlot.unreadable`**: SavesPanel.tsx:103, clockClient.ts:1276, cloud.ts:428, versions.ts:137.
- **A slot's tie (`cloud.id`)**, all right with a new id on the broken slot:
  - lists: accountGames.ts:43, :53, :66, :89, :188; versions.ts:49, :94, :101, :106, :120; cloud.ts:432, :434, :499.
  - figures: account.ts:405, :408, :431, :436, :448, :518, :582. `slotOfGame` (:436) can still find the broken slot through
    its old score entry until the account's copy is downloaded, as today.
- **Channel test**: accountGames.ts:45, :55, :187 move to `isOtherChannelGame`. :161, :177 and cloud.ts:216 are one-sided; leave them.

## Deletes
- `manageSlot`'s "restore" branch and the "restore" action in `ToClock` and `manageSaveSlot`.
- `PendingLoad.from`, and holding the old slot while a picked game opens.
- The whole-save read of the slot for its name on every backup open, and two of the three spelled-out channel tests.

## What the player will see
Signed in, with a save the browser can't read:
1. The start menu first lists a card "Saved game" with "This save is damaged.", as today.
2. Once the account answers, that card becomes the game's own: its name, picture, day and stations from the account's copy,
   with the cloud mark. Clicking it downloads and opens that copy, as for any game only on the account.
3. "N other versions" lists the account's backups, this browser's copies, and a last row "This save is damaged." The list
   starts open when a browser copy has a later change than the account's copy.
4. Open on any of them opens it as a new version under the game's name. If that copy can't be read either, the page is back
   on the start menu with the reason.

Signed out, or the game was never on the account: the card stays "Saved game", "This save is damaged.", with the browser's
copies listed open as today. Now they open. They are called "Saved game", since the name was only in the broken record.

No new strings ("This save is damaged." is reused). Changelog: one raw item, a fix: older copies of a saved game open when
the browser can't read the newest save.

## Not asked for (out of the build until she says yes)
- Reloading a page whose address names the broken save stops at the failure screen (Try again, Back to start). Should it go
  straight to the start menu with "X could not be opened.", as other failed opens do? I'd do it: her 11-19 words were "if we
  fail, we should end up on the menu".
- Should the "This save is damaged." row have its own delete? It would need a question saying this browser's older copies go
  with it. I'd leave it out: deleting the whole game already removes it.

## Edit time and derived state
- **Edit time:** none added. No whole-world scan, skipped cache or per-edit save work. Opening a copy reads one save fewer.
- **Derived state:** none. The broken slot's origin is written once, in its sync record.

## Files
```
trainworld/app/src/workers/saveFile.ts#listSlots#SyncRecord#PendingLoad
trainworld/app/src/workers/cloud.ts#settleSlot#isOtherChannelGame
trainworld/app/src/workers/slots.ts#pendingGame#manageSlot
trainworld/app/src/workers/clock.worker.ts#processMessage
trainworld/app/src/workers/clockSaves.ts#openBackup#manageSaveSlot#backupChoice#openView#importGame#fileChoice
trainworld/app/src/workers/clockClient.ts
trainworld/app/src/workers/protocolEdits.ts#ToClock
trainworld/app/src/workers/versions.ts#groupVersions#GameGroup
trainworld/app/src/ui/SavesPanel.tsx#Saves#VersionsLine
trainworld/app/src/ui/StartMenu.tsx#Menu
trainworld/app/src/game/accountGames.ts#accountOnly#accountOtherOnly#deleteVersions
trainworld/checks/t3734-load-gap.mjs
trainworld/docs/architecture.md, trainworld/docs/ui-panels.md, trainworld/DECISIONS.md
```
- **T-6511** (uncommitted in its tree) changes `clockSaveOpen.ts` (`slotSummary`, `drawSummary`, `loadGame`, `newGame`,
  `whole`); this plan doesn't touch that file. Both change `clock.worker.ts` `processMessage`: T-6511 wraps it (the init code
  moves into a new `dispatch`) and edits the end of init. Launch this after T-6511 lands.
- **T-6462** has a branch change in `clock.worker.ts` too, outside init (`rowsOwed` moves out). No clash.

## Done command and tests
- `npm run check --prefix trainworld/app`, then `node trainworld/checks/gates.mjs --change fix`.
- **`checks/t3734-load-gap.mjs`**, a new part `ONLY=broken`, from its own set-up (slots A and SB, a backup of SB, the account
  server answered by routes; this part also answers `trainworldGames`, the game list and one game's bytes). The record is
  made unreadable by a patch that aborts the transaction of any `get` for that one key: an init script on the page, and the
  same lines put before the clock worker's script by a route. No probe in the app. It must show:
  - signed out: the broken slot's backup opens from the start menu and from the saves panel, in a new slot;
  - signed in: the menu's card for the game is the account's copy; it opens in a new slot tied to G; the broken slot is no
    longer tied to G;
  - deleting that card's other slots never sends a delete of G unless the whole card is deleted;
  - with the patch off, the broken slot's bytes are what they were before the part began.
  Run the signed-out case once before the fix. If it passes there, stop and report: the cause read from the code is wrong.
- The same file's `leave` and `retry` parts (the held slot is gone), and one screenshot of the signed-in card with its list.
- Budget row "App logic": no benchmarks, no figure diff.

## Found on the way (not in this landing)
- **A game being played can stop saving for good.** `writeSlot` reads the slot's old record in the write's transaction, so if
  that record turns unreadable mid-play every later save fails ("The browser could not save this game..."). `writeBackup` stops the same
  way, with no message, when one backup can't be read. Make a copy and Download still work. Worth a task of its own; how
  often it happens is unknown.
- **lost-saves-2026-12-14.md says a replaced slot is always backed up first. Not quite:** `writeFetched` ignores a failed
  `backupBeforeReplace`. Only a slot with no player change since its last sync is replaced, by a checked copy, so no edit is
  lost. I'd leave it.
- **Live 0.4.7.x (tw/t5900) is where mizushin is**, and its `pendingGame` has the same slot read. This plan is for master;
  a port to 0.4 is a separate call.

## Estimate
About 130 changed app lines plus the check part. The nearest finished task is T-6180 (same files, +160/-68 lines, 108 minutes,
Opus). With the design settled: **80-90 minutes, Claude Opus** (a wrong call here is quiet and costs a player a game). If it
runs long, stop after the app code and the signed-out case; the signed-in half of the check can be its own run.

VERDICT: simplest
edit time ok
derived state: none
