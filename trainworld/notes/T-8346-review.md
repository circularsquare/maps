**T-8346 review: no fault found that changes, loses or reorders a save. Three things to fix, none in save safety.** I read the code only and ran nothing.

**Faults**

1. **The pass opens each whole save to read a few header fields** (`app/src/workers/saveFile.ts:1270`, via `decodeSave` 659-686 and `gzipCore.ts:9-22`).
   - It runs on the clock worker, the thread that applies edits. The unpacked parts (about 100 MB), the joined copy (100 MB) and then a slice of the track are all allocated for one big save.
   - **Player sees:** the first time they open Achievements with big older saves, clicks and building wait behind each save, probably up to a second for the biggest (my estimate). On a phone near its memory limit, the tab can die. `failedEarned` (1261) lives only in that page, so reopening the view would try the same save again.
   - **Fix:** the header is at the front of the file (magic, length, JSON). Stop unpacking once the header and the first 4 track bytes are in, and keep the `isNewerSave` test. This removes most of the time and memory cost.
2. **Opening Achievements after the simulation has stopped shows an error** (`clock.worker.ts:470-473`, `clockClient.ts:1357`).
   - Any `saveSlot` message then answers `publishSlots(MODEL_DOWN)`, which the page shows as a notice. The new "earned" message is caught by this.
   - **Player sees:** "The train simulation stopped working..." again on each opening, on top of the standing notice, and older saves get no pale medals.
   - **Fix:** handle `earned` before that branch. The pass doesn't need the model.
3. **A long name without spaces runs out of the hover box** (`AchievementsView.tsx:35`, `ui/style-main.css:603`).
   - Names can be 80 characters. `.tool-tag` is at most 340 px wide, has no `overflow-wrap`, and `.ui-tag` (650) lets text overflow.
   - **Player sees:** the name past the box's edge, possibly off screen. Names with spaces, and Chinese or Japanese names, wrap normally.
   - **Fix:** `overflow-wrap: anywhere` on `.tool-tag`.

**Your points**

1. **Saves: PASS.**
   - **What it writes:** the record as it is at that moment plus `earned`. Bytes, `at`, `edit`, name, origin and the account tie are untouched, so order and sync don't move.
   - **Lock:** it takes no slot lease. One IndexedDB read-write transaction re-reads the record and skips it if it is gone, damaged, already filled or has another `at` (1272-1277). Any newer save, from this tab, another tab or the cloud, either makes it skip or replaces the record afterwards.
   - **Page closed or disk full:** the transaction is undone and the old record stays. It doesn't clear trip caches to make room.
   - **Unreadable, damaged or newer-version saves:** skipped, never marked.
2. **Cost: fix 1.** It runs only when the view opens and after the game has loaded, one unpacked save at a time, and the worker doesn't wait for the whole pass.
   - It ends: filled saves are skipped, two passes can't overlap in a tab, and the message to other tabs starts no pass there. Failed saves are retried once per page load.
   - Smaller waste: every opening calls `listSlots()` (1264), which reads all packed saves even with nothing missing. The page could send the message only when a listed slot lacks `earned`.
3. **Old build: PASS.** It ignores the field. A rename keeps it, and a save drops it so it is filled again. It isn't in the save file or the account's facts.
4. **Who counts: PASS.** Sandbox, modded and copied community games give an empty entry (1252). A deleted game leaves the list. The open game is left out, and a viewed network has no slot. The player's own copies count, as planned. A game's own medal wins, and points, n/N and toasts still read only this game.
   - A slot replaced by the account's copy loses its pale medals until the view is next opened.
5. **Hover: fix 3.** Names go in as text, so any script is safe. The highest region goal is picked correctly, with 10 when there is only a star.
6. **Reading: PASS.** Both lists are computed once per slot list, not per frame.
7. **Second copies: PASS.** `savedAwards` is shared by the header and the summary. `earned.goals` has no reader yet. The plan stores it for T-5764, so it can stay.
8. **Strings: PASS.** "Earned in {name}" is Anita's wording. The changelog line is plain, lowercase and short, with area `other` as the plan says.

**Simplicity:** the stored summary is the right model. Fix 1 makes the pass smaller and adds no stage.

VERDICT: FIX 3
