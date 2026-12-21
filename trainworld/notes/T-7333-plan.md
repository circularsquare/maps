# T-7333 plan: converting a 0.4 save never loses the original

**Call made mid-build, 12-21 03:35 (orchestrator, answering t7333's question 1):** Proceed with the app fix. Reproducing all four cases on master first was the right order, thank you. For the three older t1826 import checks that also fail on master: leave their expected results as they are and loosen nothing. After your fix is in, rerun once. If they still fail, read the code to find which it is: the check reads the slot list before an import or autosave has finished (then make it wait on the real signal, not a sleep), or an import really can hand back the wrong slot while an autosave is running. The second would be a fault in saves: don't fix it in this landing, report it with file and line and how a player would meet it. Say in your report whether master fails them every time or only sometimes, as far as your runs show. Question: "All four T-7333 cases reproduced on master 62ae702e2 with hosted :6186. Existing t1826 import checks also failed on master: the no-level import returned active autosave slots 1, then the next import saw its new slot and slots 2, cascading across three newer-save assertions. Plan says stop on a named test failure. Should I stop now, or proceed with the app fix and rerun unchanged expectations, investigating test synchronization if it recurs? I recommend proceeding since this happened before production edits."

## Fix from the plan check (orchestrator 2, 12-21; it wins over the text below)
`replacesOldSave` also asks that the save being replaced isn't marked damaged. Otherwise an account save written over a damaged 0.4 slot would put the damaged record over a good kept original. Add that case to the test. Check: notes/T-7333-check.md.

Written 12-21 against master d6fa9bcba. Read from the code; nothing was run. Paths are under `trainworld/app/src/workers/` unless they start with another folder. Lands before T-7332 and before 0.5.1.

## Who can meet it
0.4 saves hold the network as "TWT6"; 0.5 converts it to "TWT7" on load.
- **Live 0.4.7.4: no.** It has the same fault for saves older than TWT6 (its slots.ts:715, copy unchecked). But saves became TWT6 on 10-14 and the game was first published on 10-22, so no player has an older one.
- **Beta 0.5.0.5: the fault is there, but it can't lose the 0.4 save.** The beta converts its own copy, in its own database. The 0.4 save stays in the main database, or on the account, and the beta never writes to it.
- **0.5.1 as the main build: yes, every 0.4 player.** It opens the 0.4 slot itself and writes over it.

So nothing live needs a hotfix. It has to land before 0.5.1.

## The fault
`saveConverted` (slots.ts:758-762) copies the original to `old-model-<slot>` with `writeStored`, which returns false on failure (saveFile.ts:888). Nobody reads the answer. It then autosaves the converted game over the slot.

**Full storage makes the loss likely, not rare.** The copy fails and makes no room. The autosave that follows fails, clears the kept trip results (`makeRoom`, slots.ts:589), tries again and succeeds. The original is gone.

| Path that writes a converted game over a 0.4 slot | Original kept today |
|---|---|
| Opening from the start menu or an address: clock.worker.ts:382-383 | only if the copy fits |
| Opening without a page reload: slots.ts:723, :733 | only if the copy fits |
| Autosave, or saving as the page is hidden, while the copy is still being written: slots.ts:588 | yes, unless the page closes or crashes before the copy is done |
| Save and quit: `leaveNow`, `flushBeforeSwitch`, `autosave`, slots.ts:225, :588 | same as autosave |
| **Second tab**: the slot is held by another tab, so clock.worker.ts:383 skips the copy; pressing Save takes the slot and writes it: slots.ts `saveByHand`, `keepOtherTabs` | **never, even with free storage**, if the slot is still a 0.4 save. That is so when the other tab is a 0.4 page left open since before the update |
| **Account copy from a device still on 0.4**, taken in during play: slots.ts:446 ignores that the load converted; the next autosave writes over it | **never, even with free storage** |

A 0.4 account save downloaded in 0.5.1 becomes a 0.4 slot, so it is the first row. Not affected: "Copy from" (a new slot; the source is only read), a file (a new slot; the file is on disk), a backup (a new slot; the backup stays).

What softens a loss today: 0.4 backups of the slot, minutes to days older, stay listed under "other versions" for up to about a week, and a signed-in player's account keeps backups.

## Model and invariant
**The write that replaces a 0.4 save in a slot stores that save as the kept original, in the same transaction.**
- Owner: `writeSlot`, which every slot write goes through and which already reads the record it replaces.
- The rule: the new record has a `release` (every 0.5 record does), the old one has none (no 0.4 record does), and the old bytes are TWT4 to TWT6. Then put the old record under `old-model-<slot>` first, wait for it, then put the new one.
- Both or neither: a browser storage transaction is kept whole or dropped whole. Putting the copy first and waiting for it also stops the slot being written if the copy is refused outright.
- No caller has to remember anything, so both "never" rows are fixed too. `saveConverted` goes.
- Why nothing simpler: checking `writeStored`'s answer fixes the full storage case only. It leaves the second tab, the account copy and a crash. Remembering "this game was converted" in the worker is state that can go stale when another tab writes the slot.

## The other questions
- **Page closed or crashing between the two writes**: there is no between. The slot holds the 0.4 save until the transaction completes, and the next open converts it again.
- **Already converted, original lost**: it can't be rebuilt, and nothing tries. No player is in this state, since only 0.5.1 can cause it. Beta copies still have their source.
- **Can the kept original be deleted to make room? No, today or after.** `makeRoom` deletes only `demand:` and `ahead:` keys. The kept original goes only when its slot is deleted (`deleteSlot`, `removeOtherDbAccountSlots`, and `sweepDeleted` once the slot is gone).
- **A second 0.4 save in the same slot** (the account row above): the newer one replaces the kept one. Today the first stays, so the newer would be lost. The newer is the same game played further in 0.4, and the slot can only hold 0.4 bytes again if a 0.4 build wrote them.
- **When both don't fit**: the kept trip results are cleared and the write tried once more, as now. If that fails too, the game opens and plays, the slot still holds the 0.4 save, and the player sees the existing warning: "The browser could not save this game. Download it as a file to keep your changes." Save and quit says "This game could not be saved. Download it as a file before leaving." Every later autosave tries again.
- **The cost of that**: today such a player would get a working autosave and lose the original. After, autosave stays off until there is room.

## Changes
- **saveFile.ts**
  - `writeSlot`: the rule above. Keep parentheses out of its signature (checks/t3734-two-tabs.mjs:46 matches on it).
  - `replacesOldSave(old, v)` (new): checks `release` first, so the bytes are unpacked once per slot at most. It unpacks with `gzipCore`'s `decompressGzip`, which runs at once: waiting on the unzip worker would end the transaction. It uses `isOldTrackModel`. Bytes that are damaged are not a 0.4 save it can keep; any other failure (memory) fails the write.
  - `LoadConverted` goes: a load answers true or false.
  - `OLD_FRAME_PREFIX` stays for deleting and sweeping copies already there. New copies all go under `old-model-`.
- **slots.ts**: `saveConverted` goes. `manageSlot`'s open marks the game dirty and autosaves when the load converted.
- **clock.worker.ts, the `init` message**: the same, still only when it holds the slot.
- **clockSaveOpen.ts `loadGame`, `openSave`**: return a boolean.
- **docs/architecture.md** ("Older frames", "The old track model"), **docs/world.md** (the `old-frame-` sentence).

## What the player will see
Nothing in ordinary use. With storage full, a 0.4 save stays as it was and the autosave warning shows. No new strings. No changelog item: no player has met it.

## Not asked for
- The kept original is hidden: a player can't open it. Should it be listed under the game's "other versions", so a player who dislikes the converted game can go back to it? 0.5 would convert it again on opening, so its use would be the download, to play in 0.4 or send in.

## Readers of what changes
- `writeSlot`: cloud.ts:200, :222; saveFile.ts:1063; slots.ts:588, :641, :698; checks/t1826-saves.mjs:129; checks/t3734-two-tabs.mjs:140.
- `saveConverted`: clock.worker.ts:383; slots.ts:733.
- `LoadConverted`: clockSaveOpen.ts:14, :295, :321, :337; slots.ts:8, :29.
- `OLD_MODEL_PREFIX`: saveFile.ts:1091, :1252, :1331; slots.ts:760. `OLD_FRAME_PREFIX`: saveFile.ts:1090, :1251, :1331; slots.ts:759.
- `converted` on the "loaded" message (clockMain.ts:828, clockClient.ts:1205) stays as it is.

## Deletes
`saveConverted`, `LoadConverted`, and the writing of `old-frame-` copies.

## Edit time and derived state
- Edit time: one comparison per autosave. The first write over a 0.4 slot unpacks it once (Anita's biggest 0.4 save is 2.9 MB unpacked).
- Derived state: none.
- Track rules: 0 rows added, 0 removed. Goals: none made less true.

## Production files
`app/src/workers/saveFile.ts#writeSlot#replacesOldSave`, `app/src/workers/slots.ts#manageSlot#saveConverted`, `app/src/workers/clock.worker.ts#dispatch` (the `init` branch), `app/src/workers/clockSaveOpen.ts#loadGame#openSave`, `checks/t1826-saves.mjs`, `docs/architecture.md`, `docs/world.md`.

Overlap: t7299 edits saveFile.ts (`SaveHeader` only).

## Tests
A new part of `checks/t1826-saves.mjs` (save safety), not a new check: a loss here is silent. Seed a slot with `checks/fixtures/t3302-tokyo-day60.save` (TWT6) and no `release`, plus a `demand:` record, and open it with `?slot=`. Storage is made to refuse inside the clock worker by adding to the served saveFile.ts, as checks/t3734-two-tabs.mjs:37-46 does.
1. **Full until room is made** (`put` throws `QuotaExceededError` until a `demand:` key has been deleted): the slot is converted, and `old-model-<slot>` holds the original's exact bytes. **Fails on master**: the slot is converted and there is no copy.
2. **The copy never fits** (`put` throws for `old-model-` keys only): the slot still holds the original's exact bytes, the warning shows, and after a reload without the refusal it opens and keeps its original. **Fails on master**: the slot is overwritten.
3. **Second tab**, storage fine: hold the slot's lock from another page that never converts it, open the slot, press Save. The copy is there. **Fails on master.**

Run the new part on master first, to see all three fail. The account row has no test of its own: it goes through the same `writeSlot`.

Done: `npm run check --prefix trainworld/app`; `node trainworld/checks/t1826-saves.mjs` and `node trainworld/checks/t3734-two-tabs.mjs`; `node trainworld/checks/gates.mjs --change fix`. The orchestrator runs `checks/held-saves.mjs` at landing.

## Estimate
**25-35 min for Astra**, about 90 lines added (most in the check) and 30 removed. Similar Astra tasks: T-7252 15 min (+51/-35), T-7238 29 min (+315/-163).

VERDICT: simplest
