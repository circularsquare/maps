VERDICT: simplest
- Storing `origin` once in `sync:<broken>` on untie lets existing `accountOnly`, `groupVersions`, `downloadAccountGame`, and `deleteVersions` handle the rest without overwriting the broken record or adding a parallel sync table. Passing `name` and `origin` on `PendingLoad` `"restore"` (as `"import"` already does) removes all three redundant slot reads ([slots.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/slots.ts#L473), [slots.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/slots.ts#L740), [clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L324)) and dead `manageSlot` `"restore"` + `PendingLoad.from`.

2. edit time ok
- No track-edit path is touched; opening a backup reads one fewer save record.

3. derived state: none
- `SyncRecord.origin` is written once at untie for an unreadable slot (never edited); if the slot later becomes readable, `slotOf` ([saveFile.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/saveFile.ts#L1127)) uses `StoredSave.origin`.

4. visible: as asked
- Matches T-6420's goal in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L853-L856): browser copies open when the main save is broken, signed-in cards surface the account's copy (opening the versions list when a browser copy is newer), and the broken slot's row has no Open or bin. No new strings.

4b. limits: ok
- No fixed speed/memory stop rule, and no penalty, rule, or test limit removed.

5. gaps: three small implementation details and one check part
- Readers verified by grep: every reader/writer of `pendingGame`, `backupChoice`, `"restore"`, `PendingLoad.from`, `GameGroup.damaged`, `SaveSlot.unreadable`, `cloud?.id`, and the channel test matches the plan's table.
- **[clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L302-L343) (`init`):**
  - Moving `pendingGame(pending)` into the `try` means `cs.initIncoming` (line 313) must be set to `!!(pending && pending.kind !== "new")` (not `!!incoming`), or `t3734-load-gap.mjs` `leave` would skip the incoming game during a slow load.
  - Because `saves.activeSlot` initializes to `ORIGINAL_SLOT` ([slots.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/slots.ts#L67)), the picked-game branch must explicitly set `saves.activeSlot = ""` and `saves.activeLease = null` before `intoNewSlot`/`intoView`.
  - In `catch (err)` (lines 335-341), `g` is undefined if `pendingGame(pending)` throws, so `from` and `name` must fall back to `pending` (`pending.kind === "import" && pending.view`, `pending.name || slotName(backupSlot(pending.key))`), and `StorageReadError` must pass `SAVE_DAMAGED` to `openFailReason`.
- **[cloud.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/cloud.ts#L456-L471) (`settleSlot` & `isOtherChannelGame`):**
  - `isOtherChannelGame` must use `isBetaChannel()` ([trackBuild.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/trackBuild.ts#L40)), not `BETA_BUILD`, because `cloud.ts` also runs in the clock worker (`cloudKick` -> `settle`).
  - Fall back to `g.id` when `g.facts?.origin` is absent (pre-T-2037 account game) so `assignOrigins` still groups the untied broken slot on `G`'s card.
  - Return the boolean result of `await writeSync(...)` rather than unconditional `true`. (Minor: after untying, `acct: ctx.acct` remains set, so future `settle` passes will still retry `readStored` 4 times / ~2.1 s on that broken slot unless `settle` skips `s.unreadable` when `!list.games.some(g => g.id === s.cloud?.id)`; safe either way, just a 2.1 s start-menu settle delay per broken slot.)
- **Done command ([t3734-load-gap.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t3734-load-gap.mjs#L158-L171)):** also run `ONLY=score` (not just `broken`, `leave`, `retry`), since `score` calls `restore` (line 102) and watches `saveSlotsState.active` during the load gap.

## Save-safety check by step
- **Menu lists saves ([saveFile.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/saveFile.ts#L1106-L1123)):** Read-only (`readApart` per key). Cannot overwrite, delete, or hide any copy.
- **Menu/worker settles, signed in, slot broken, G on account ([cloud.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/cloud.ts#L456-L490)):** `leaseSlot` skips any slot open in another tab; global storage failure makes `readSync` return `null` and stops before writing; `isOtherChannelGame` (using `isBetaChannel()`) prevents untying a game the menu hides; only `sync:<broken>` is updated, leaving the broken slot, its `backup:<broken>:*` copies, and `G` untouched.
- **Same, G missing / tombstoned / list unreachable:** Returns `false` before the tombstone `deleteSlot` branch ([cloud.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/cloud.ts#L461-L465)); nothing written or deleted, browser backups stay intact and visible.
- **Player opens account's copy ([accountGames.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/accountGames.ts#L158-L167), [cloud.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/cloud.ts#L214-L227)):** `fetchGame` verifies bytes (`checkSave`) and writes a new `slot-<uuid>` tied to `G`; broken slot and backups untouched.
- **Player opens browser copy ([clockSaves.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSaves.ts#L103), [slots.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/slots.ts#L234-L269)):** Writes `pending-load:<id>`, loads into a new `slot-<uuid>` (with `saves.activeSlot = ""` so `autosave` is never touched), then drops only its own pending.
- **Browser copy unreadable or gone:** `pendingGame` throws inside the `try`, `letGoSlot()` releases any state, `openFailed` drops its own pending and returns to the start menu; no fallback slot is opened or overwritten.
- **Broken record reads again later:** `settleSlot` sees `rev: 0, syncedAt: 0`, uploads under its new id as another version on the same card (never overwriting `G`); damaged bytes are caught by `upload`'s `checkCopy` and not uploaded.
- **Deleting versions or whole card ([SavesPanel.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/SavesPanel.tsx#L340-L385), [accountGames.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/accountGames.ts#L174-L205)):** The broken slot row has no bin, so its browser backups cannot be deleted piecemeal by accident; deleting the whole card still gates on `biggestStations` (including browser backups) and removes all versions cleanly.

CHECK: PASS WITH FIXES
