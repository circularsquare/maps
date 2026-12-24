# T-7593 plan: the 0.4 original is one of the game's versions

I couldn't save this as a file because this session has no write tool, so the whole plan is here. It comes from reading the code; nothing was run.

## Context
0.5.1 converts a 0.4 save when it is opened and keeps the original in the browser, but nothing lists it. Later updates will convert more lines, so a player whose lines stopped needs a way to convert the original again.

## Simplest model
**The kept original already is an ordinary backup record. Only its name keeps it out of the list.** `writeSlot` stores the whole old save as `old-model-<slot>`, with its time, day, stations and game. `listBackups` only looks for names starting with `backup:<slot>:`.

**Rule: `old-model-<slot>` is one of the slot's backups.** `isBackupOf` and `backupSlot` learn that name, and listing, opening and deleting then work through the existing backup code.

- **Originals already kept** by 0.5.0.x and 0.5.1 appear as they are, with nothing to move. Beta games moved into the main game bring theirs along (`moveBetaSlot`).
- **Why not rename it to `backup:<slot>:...`:** existing originals would need a move step that rewrites a player's only copy, or both names would have to be read. The player would see no difference.
- **`old-frame-<slot>` stays unlisted.** It holds formats from before the game was first published, so no player has one.

## Steps
1. **`saveFile.ts`**
   - `isBackupOf` also accepts `OLD_MODEL_PREFIX + slot`, and `backupSlot` returns the slot for that name.
   - `besideSlot` drops its separate `OLD_MODEL_PREFIX` entry, now covered by `isBackupOf`.
   - `SlotBackup` gets `original?: true`, set by `listBackups` from the name.
   - `writeSlot`, `replacesOldSave` and `sweepDeleted` don't change.
2. **`versions.ts`, `groupVersions`**
   - **Show the original even if nothing was built since.** Today a backup with the same latest player change as its slot is hidden. Converting isn't a player change, so without this the row is missing for someone who opens the save, sees stopped lines and builds nothing. An original is hidden only if its save time equals the slot's.
   - **No double row.** Leave out another backup of that slot with the original's exact save time. A 0.4 autosave can write both, and so can an account copy replacing a 0.4 slot.
3. **`SavesPanel.tsx`, `versionFacts`**: an original always shows a version: `releaseOf(undefined, at) ?? "v0.4"`. Without the fallback, a save made in a 0.4 tab left open after 0.5.1 is published shows none.
4. **Docs**: architecture.md ("The old track model", "Backups") and ui-panels.md ("Other versions").

Open needs no code. `backupPending`, `pendingGame` and `intoNewSlot` already read a backup by its name, convert it with the running build and write a new slot of the same game. They never write to the backup or its slot.

## Is it ever dropped?

| Case | What happens to the original |
|---|---|
| Storage full | Kept. Only saved trip results are cleared. |
| Backup limit (four tiers, 8 MB) | Kept. It is outside both. |
| Opening it, any number of times | Kept. Each Open makes another version. |
| Deleting the game | Deleted, as now. |
| Deleting only the version it came from | Deleted with it, like that version's other backups. |
| Signing out and removing games from this browser | Deleted. Signing in again brings back only the account's copy. |
| A newer 0.4 copy arrives in the same slot and is converted | Replaced by that one, as now. |

**On the edge:** the "deleting only the version" row. A player could open the original, prefer the result, then delete the first conversion and lose the original. I'd keep the backup rule, because handing the original to another version adds a step just for this. The new version has no kept original of its own.

## Accounts and other devices
**The original exists only in the browser that converted the save. It is not uploaded.**
- If the account's copy is already converted, another device has no original to list.
- If the account's copy is still 0.4, the device that opens it converts it and keeps its own original.
- The account's own backups may include a 0.4 save for a while, and they are already listed.

## What the player sees
A row under "other versions": `Saved Dec 20 at 14:05 · Day 60 · 164 stations · v0.4.7.4`, then Open. It has no bin, like other backups. The "3 other versions" count and the delete question include it.

**Strings:** no new messages. The hover is the existing "A backup in this browser". `v0.4` can appear as a version when the exact one isn't known.

**Changelog (one item, draft):** "Games converted from v0.4 list the original under other versions. Open it to convert it again as a new version."

## What could go wrong with saves
- **Overwriting the original:** no new code writes or moves it.
- **A damaged current game:** `rescueGood` can now fall back to the original as the "Last undamaged copy" when no newer backup passes. That is better than "No undamaged copy of this game is left".
- **An unreadable beta slot:** it can now come in from its original when that is the only copy left.
- **No original was kept** (possible in 0.5.0.x with storage full): there is no row, and it can't be rebuilt.
- **More storage use:** each Open adds a full version, as opening any backup does.

## Check
Add one part to `checks/t1826-saves.mjs`, using its Tokyo 0.4 fixture. Seed its slot with a 0.4-era save time and a station count.
1. Open the slot and let it convert. Before building anything, the original's row is listed with day, stations and version. **This fails if the step 2 exception is missing.**
2. Build a line and save. Note the slot's latest change, lines and stations, and the original's hash.
3. Click Open on the row and wait for the page to reload into the game.
4. Confirm all of these:
   - The active slot is new, has the same origin, is TWT7 and lacks the new line.
   - The first slot still has the new line and the same latest change.
   - The original's hash is unchanged and its row is still listed.

**Done:**
- `npm run check --prefix trainworld/app`
- `node trainworld/checks/t1826-saves.mjs` and `node trainworld/checks/t3395-saves.mjs` (damaged saves use the same backup list), each with the tree's own Vite address
- one screenshot of the row
- `node trainworld/checks/gates.mjs --change feature`

It lands after 0.5.1 is cut.

## Production files
- trainworld/app/src/workers/saveFile.ts#besideSlot#SlotBackup#listBackups#isBackupOf#backupSlot
- trainworld/app/src/workers/versions.ts#groupVersions
- trainworld/app/src/ui/SavesPanel.tsx#versionFacts
- trainworld/docs/architecture.md
- trainworld/docs/ui-panels.md

Tests:
- trainworld/checks/t1826-saves.mjs

VERDICT: PASS - simplest model: the kept original counts as a backup under the name it already has, with nothing moved or stored twice.
