1. Does a simpler model exist?
VERDICT: simplest
`prepare, write, open` is the simplest model that holds the invariant: callers never hand-check `live()` or manage locks, soft memory warnings ("Load anyway") reuse the already-prepared `write`/`open` without re-reading or re-downloading, and keeping `write` optional lets local slot opens bypass a stuck write.
- Checked hardest:
  - **Write queue cannot deadlock or hold back autosave:** the queue lives in main-thread `ui/saveRun.tsx` and only serializes `runSave`'s `write` steps (`writeClonedSlot`, `writeAccountGame`, menu `writePending`), none of which re-enter `runSave` or wait on the clock worker. `autosave` ([slots.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/slots.ts#L554-L591)) runs in the clock worker thread and calls `withRoom` directly, independent of `saveRun.tsx`.
  - **New game and Main menu counting as newer clicks breaks nothing:** `endSaveRun()` only bumps the run sequence and clears `saveRun.value`. Calling it in `StartMenu`'s `pick` ([StartMenu.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/StartMenu.tsx#L445-L455)), `SavesPanel`'s New game ([SavesPanel.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/SavesPanel.tsx#L757)), `MainMenuButton` ([SavesPanel.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/SavesPanel.tsx#L740-L743)), and active-slot delete ([SavesPanel.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/SavesPanel.tsx#L495)) cleanly cancels any earlier click even if `leaveViewed()` ([clockSaves.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSaves.ts#L198-L205)) is stayed or `host.leave` fails.

2. edit time ok
All edits are in menu/panel UI and IndexedDB save helpers; nothing touches track edits or demand solving. Skipping `decodeSave` in [memoryCheck.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/memoryCheck.ts#L97-L105) when `cities` is already on the record avoids unnecessary unzipping on save clicks.

3. derived state: none
Scattered `refused`/`warned`/`cloning`/`cloningRef`/`busy`/`msg` states are replaced by one `saveRun` signal; no derived state is synced after edits.

4. visible: as asked
Spinner + "Loading..." on the clicked card, the error and next step under that save, the 15 s slow line, the 3 s menu loading line, and keeping `SavesPanel` open until checked all directly serve [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L639-L641).

4b. limits: ok
No stop rules use fixed speed or memory numbers, no penalties/rules/test limits are removed, and 0 track rule rows are added or rewritten.

5. gaps:
Recheck of [T-7332-check.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7332-check.md#L17-L30) item 5:
- **Late writes / navigations (`downloadAccountGame`, `fileChoice`, `backupChoice`, `restorePinned`, `restoreAccountBackup`, concurrent writes): closed**, except one remaining path below (`openView` on the StartMenu). Splitting `fetchAccountGame`/`writeAccountGame` and replacing `fileChoice`/`backupChoice`/`restorePinned`/`restoreAccountBackup` with `filePending`/`backupPending` puts every write behind `runSave`'s queue and newest-click check.
- **60 s `gzip.ts` and 10 s `open()` limits: closed.** Both new timeouts are gone; 15 s and 3 s only display text without cancelling work.
- **`SavesPanel` fire-and-forget opens (`manageSaveSlot("open")`, `openBackup`): closed.** `slotReady` and `backupPending` check in `prepare` while the panel stays open, closing only in `open`.
- **Stale `.start-refused` banner: closed.** Top notices share `saveRun` (id `top`), so a new click replaces them; loading/slow lines omit `.start-refused` and `.save-refused` ([reads.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/lib/reads.mjs#L269)).
- **Minor typos (`SavesPanel.tsx:346`, `checks/t1826-saves.mjs:130`): closed.**

Small fixes remaining:
- **`openSharedView` / `openView` on the StartMenu:** when `!host?.running`, `openView` ([clockSaves.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSaves.ts#L175-L178)) awaits `writePending(pending)` and then unconditionally calls `location.replace(...)`. If `Community.tsx` runs `openView` in `open`, a StartMenu Community click bypasses `runSave`'s write queue and can still navigate after a newer click finishes. Fix: on the StartMenu (`!clockRunning()`), run `writePending` in `runSave`'s `write` step and `location.replace` in `open` (keeping `openView` intact for in-game `calculateTrips` and [t3734-load-gap.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t3734-load-gap.mjs#L136)).
- **Two missed `endSaveRun()` sites & queue-tail catch:** also call `endSaveRun()` on `SavesPanel`'s beta return link ([SavesPanel.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/SavesPanel.tsx#L504-L508), `saveThen`) and when opening `StartMenu`'s `NewGameSheet` ([StartMenu.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/StartMenu.tsx#L360)) so a slow click can't yank the player off the sheet; ensure the write-queue tail swallows rejections (`tail = next.then(() => {}, () => {})`) so one failed write cannot wedge later queued writes.
- *(Minor reader note, no breakage)*: [t3734-load-gap.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t3734-load-gap.mjs#L134) also calls `importGame` (signature unchanged).

6. goals: none further away
`T-7332` has no goal tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L639). None of the goals in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) are made less true.

CHECK: PASS WITH FIXES
