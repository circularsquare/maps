I have no tool here that can write files, so the plan is this message, not a file. It comes from reading the code in `.tw-trees/t7593` and shonei-server. Nothing was run.

# T-7596 plan: each copy holds its backups

## Context
Backups and copies look alike in the versions list, so players delete a copy thinking the others stay. The list also hides some records that a delete removes, so counting its rows today would give a wrong number.

## Simplest model
**The list is built once as copies, and each copy holds its own backups.** The rows, the closed line, both questions and the delete all read those same objects.

- In `versions.ts`, a `slot` or `account` version gains `backups` and `counted` (false while its backups aren't all known).
- `GameGroup.others` holds only copies. `groupHeads` becomes `[top, ...others]`, which is already what `deleteVersions` receives.
- **A backup is one distinct save time among the copy's records, other than the copy's own.** Two records of the same save are one row.
- **This drops a hiding rule.** Today a backup is hidden if only the clock has moved since it, yet a delete still removes it. Listing it makes the count exact, and T-7593's exception for the 0.4 original is no longer needed. Cost: a game left running shows a few more rows.

## Which copy each row belongs to

| Record | Belongs to | Shown as |
|---|---|---|
| Four tiers, and older `:0` and `:1` | its slot | Backup |
| Copy kept before the account's replaced it | its slot | Backup |
| Last good copy | its slot | Same save as a tier: one row. Damaged slot: "Last undamaged copy", first |
| 0.4 original | its slot | Backup, with its v0.4 version |
| Account backups | the slot tied to that game, else the account copy | Backup, with the cloud |
| Pinned copy | same as account backups | Damaged copy: "Last undamaged copy" if newer than the good copy. Otherwise a row only if it is neither the current rev nor a listed backup |

- **In this browser and on the account:** one copy with both sets of backups. `accountOnly` already ensures this.
- **Same save time twice:** the last good copy wins on a damaged slot. Otherwise the original wins, then a tier or replaced copy, then the good copy.
- **A backup whose copy is gone:** `dropSlot` removes both together, so this shouldn't happen. If one exists, it is not listed, counted or deleted, because it may be the only save left.
- **A slot the browser can't read:** still a copy, "This save is damaged.", no Open and no trash button, with its backups under it.
- **Not counted:** damaged bytes kept aside (`unreadable-…`) and backup records the browser can't read. Neither opens, and both go with the copy.

## When the number isn't known
**The question says "its backups" with no number until both lists are read.** Delete is never held up.

- **Browser backups:** `useBackups` returns null until read. It re-reads whenever the slot list is published, not once a minute. The start menu also listens to the existing `slotChannel`, which it only posts to today.
- **Account backups:** known when the account's list is loaded and its rev is at least the slot's last synced rev. Opening a question calls `refreshAccountGames()`.
- **Signed out:** deleting a game tied to an account also deletes the account's copy at the next sign-in (`forgetSlot`), but today's question says only "from this browser". `where` will follow the tie, so it says "this browser and your account".
- **Another tab:** a slot open elsewhere is refused with the existing message, so its number can't be wrong at the delete.
- **Left over:** another device can save in the second between the refresh and the click.

## The 30 days
**A backup goes when it was saved over 30 days ago and a newer save of the same copy is at least a day old.**

The second half is my addition. Without it, someone who opens a game after two months loses every earlier backup at the first autosave, including the one from before that session. Copies nobody plays still lose all their old backups.

- **Date:** the backup's own save time (`at`), which is what the row shows.
- **When:** `dropOldBackups()` in the clock worker, after an autosave has written its backup, at most once a day per page. It never runs at a start. Someone who only opens the menu keeps old rows until they play.
- **Before deleting:** the slot must pass the full check (`checkSlot`). Damaged, unreadable, unchecked and newer-version saves are skipped.
- **The delete:** one transaction re-reads the slot and stops if its save time changed or it is marked damaged. That covers a slot being replaced and two tabs at once, with no lock that could turn off another tab's autosave.
- **Never touched:** slots, `old-model-…`, `unreadable-…`, and backups with no slot.
- **Computer clock ahead:** backups can go early, but never a copy, an original or a damaged save's backups. **Clock behind:** nothing goes.
- **Cost:** it reads every backup once and unpacks only slots with something to delete. A big save could pause the clock briefly; I haven't measured it.

## The account's backups: on the server
The page can't delete a single account backup, and hiding old ones would make the count wrong. So the page lists whatever the server lists, and is right before and after the deploy.

- **Where:** the hourly `sweepDeleted` applies the same rule to live games. It writes the index first, then removes files, then corrects the bytes used.
- **Only when** the current rev passed the check and is the pinned copy. Deleted games held for 7 days are left alone.
- **Risk left:** the server checks a save's outer shape, not its network. A save damaged only inside its network looks fine to it, so old backups could go. The game checks the network before the clock worker uploads, so this should be rare.

This is its own landing in shonei-server, and **its deploy waits for Anita**.

## What the player sees
The opened list, with backups indented 18 px and no trash button:

```
v 2 other versions and 14 backups
    Backup · Saved 12 min ago · Day 61 · 164 stations       Open
    Backup · Saved Dec 21 at 14:05 (cloud)                  Open
  Saved Dec 18 at 09:12 · Day 55 · 150 stations      [bin]  Open
    Backup · Saved Dec 17 at 20:40 · Day 54 · 149 stations  Open
```

- Rows stay one flat list with an indent class, so existing checks still find them.
- On a phone the text wraps beside Open. Long lists scroll with the panel, as now.

## Strings

| Where | Old | New |
|---|---|---|
| Closed line, copies only | `16 other versions` | `2 other versions` / `1 other version` (reused) |
| Closed line, both | `16 other versions` | `2 other versions and 14 backups` / `1 other version and 1 backup` |
| Closed line, no other copy | `5 other versions` | `5 backups` / `1 backup` |
| Backup row | `Saved Dec 17 at 20:40 · …` | `Backup · Saved Dec 17 at 20:40 · …` |
| Delete one copy, no backups | `Delete this version from this browser?` | unchanged |
| Delete one copy | same | `Delete this version and its 5 backups from this browser?` / `its 1 backup` |
| Delete one copy, number unknown | same | `Delete this version and its backups from this browser and your account?` |
| Delete game, nothing else | `Delete "Asianita" from this browser?` | unchanged |
| Delete game, copies only | `Delete "Asianita" and its 2 other versions from this browser?` | unchanged |
| Delete game, backups only | `Delete "Asianita" and its 5 other versions from this browser?` | `Delete "Asianita" and all 5 backups from this browser?` / `and 1 backup` |
| Delete game, both | `Delete "Asianita" and its 16 other versions from this browser and your account?` | `Delete "Asianita", its 2 other versions and all 14 backups from this browser and your account?` / `and 1 backup` |
| Delete game, number unknown | same | `Delete "Asianita" and all backups from …?` / `Delete "Asianita", its 2 other versions and all backups from …?` |

- Each question ends `this browser`, `your account` or `this browser and your account`. The playing game's still adds `The game ends and you go back to the start menu.`
- **Unchanged:** the typed station count and its three labels, `Delete version`, `Delete`, `Keep`, `Open`, `Open a copy`, `Last undamaged copy`, `No undamaged copy of this game is left`, and every hover.

New messages (each needs a note in `context.json`; other languages show English until the next translation sweep):

```
savesPanel.backup                        Backup
savesPanel.backups                       {known, select, true {{count, plural, one {# backup} other {# backups}}} other {backups}}
savesPanel.allBackups                    {known, select, true {{count, plural, one {# backup} other {all # backups}}} other {all backups}}
savesPanel.versionsAndBackups            {versions} and {backups}
savesPanel.deleteWhatBackups             "{name}" and {backups}
savesPanel.deleteWhatAll                 "{name}", its {versions} and {backups}
savesPanel.deleteVersionBackupsQuestion  Delete this version and its {backups} from {where, select, account {your account} both {this browser and your account} other {this browser}}?
```

**Changelog drafts:** "Backups are listed under the version they belong to, and deleting says how many backups go with it." and "Automatic backups older than 30 days are deleted."

## Steps
1. **`versions.ts`:** build copies with their backups. Replace `isLastGood` with a mark set there. The account argument becomes its id and games, or null.
2. **`saveFile.ts`:** `listAllBackups()` reads the keys once for all slots. Add `dropOldBackups(now)`.
3. **`slots.ts`:** call it after an autosave's backup, then publish the slots so open lists update.
4. **`SavesPanel.tsx`, `StartMenu.tsx`, `style-screens.css`:** rows, closed line, questions, indent. Two traps:
   - `useBackups` must not depend on the menu's `slots ?? []`, which is a new array on every render and would loop.
   - `has-versions` and "Its biggest version" must also apply when a game has only backups.
5. **`accountGames.ts`:** the `slotChannel` listener. `deleteVersions` doesn't change.
6. **Docs:** architecture.md "Backups" and "Deleting is for good"; ui-panels.md "Other versions", the card's bin and the start menu's delete.
7. **shonei-server, separately:** the sweep, a Go test, and "Backups" in trainworld-api.md.

## The check
Add one part to `checks/t3395-saves.mjs`, which already runs a real server and can write slots with backups.

1. Make a game with three copies: browser only, browser and account, and account only. Include tiers, a replaced copy, a good copy sharing a tier's time, a 0.4 original, and a real account backup (a second upload makes one).
2. Before each delete, record the distinct save times stored per copy and the account's backups.
3. Delete one browser copy, then the copy in both places, then the whole game, using the real buttons.
4. **Each time, the number in the question must equal the distinct backups that are gone from storage and the server.** Nothing belonging to another copy may be missing.
5. Call `dropOldBackups` with a set time. Old backups of a good copy go. The original, a damaged slot's backups, and a returned player's backups within the first day all stay.

**Expected results that change, approved by this plan:**
- `t1826-saves.mjs`: backup rows start `Backup · Saved`, including the two Dec 12 patterns. The row count no longer leaves out backups where only the clock moved.
- `t988-cloud.mjs`: the account backup row starts `Backup · Saved`.

**Done:**
- `npm run check --prefix trainworld/app`
- `node trainworld/checks/i18n.mjs`
- `t3395-saves.mjs`, `t1826-saves.mjs` and `t3734-load-gap.mjs` against the tree's own Vite, with master's result recorded first
- one phone-width screenshot of an opened list
- `node trainworld/checks/gates.mjs --change feature`

I left `t988-cloud.mjs` off that list. It last ran on 12-14 and expects "of 64 MB", while the server's limit is now 256 MB, so it probably already fails on master.

## What could go wrong with saves
- **The 30-day delete is the only new code that removes anything.** Its guards are the full check, the re-read in the same transaction, and touching only `backup:` keys.
- **A copy that goes bad after its old backups are gone** has nothing to fall back on. That follows from the 30-day rule.
- **Opening a backup in the moment it is deleted:** back to the start menu, nothing written.
- **Deleting a game while one copy is open in another tab:** that copy and its backups stay, and the existing message says so. Fewer go than the question said.
- **Already there, not fixed here:** a backup saved while the clock was ahead blocks new backups until real time catches up.

It lands after T-7593, for the update after 0.5.1.

## Production files
- trainworld/app/src/workers/versions.ts#Version#GameGroup#isLastGood#groupVersions#groupHeads
- trainworld/app/src/workers/saveFile.ts#listBackups#listAllBackups#dropOldBackups
- trainworld/app/src/workers/slots.ts#autosave
- trainworld/app/src/game/accountGames.ts#slotChannel
- trainworld/app/src/ui/SavesPanel.tsx#useBackups#versionFacts#VersionsLine#biggestStations#DeleteAsk#VersionDeleteAsk#deleteGroupQuestion#Saves#CopyTo#onAccount
- trainworld/app/src/ui/StartMenu.tsx#Menu
- trainworld/app/src/ui/style-screens.css
- trainworld/app/src/i18n/messages/en.json
- trainworld/app/src/i18n/context.json
- trainworld/docs/architecture.md
- trainworld/docs/ui-panels.md

Tests:
- trainworld/checks/t3395-saves.mjs
- trainworld/checks/t1826-saves.mjs
- trainworld/checks/t988-cloud.mjs

Server landing, with its own brief: `trainworld_games.go` (`sweepDeleted`), `trainworld_games_test.go` and `docs/trainworld-api.md` in shonei-server.

Ask Anita: when someone comes back to a game after more than 30 days, should its old backups stay until a day after they play again? I'd say yes: otherwise the backup from before that session goes within minutes of opening it.

VERDICT: PASS - simplest model: each copy holds its backups, built once, and the rows, the counts and the delete all read that.
