# T-5138 A7 plan: earlier versions, restoring one, no ranking for a friend, and opening the build
2027-01-01, by reading maps master `d55a36feb`, the trees t8646, t8650 and turnrule, and `tw-shared-maps` `592f5f2`, whose part (`back`, turn copies, `by`) is built. The check and the text pass are worked in. Nothing built or run. After A4 and A5; landing 2 after A6's landing 1.
**Two invariants. Nothing that comes from a friend's map counts for anything of the friend's, wherever it is read: no score, no achievement, no goal, in that map, its copies or their other games. Restoring is a save like any other: made with the turn, on the newest version, after the owner's own work is in, so it can be undone the same way.**
## 1. Nothing from a friend's map counts
A friend's slot is known by its sync record (`friendsSlot(rec)`, one helper), since **its save must not carry a mark**: the server refuses a friend's save with one (`marked`). So where there is a record, the record is asked; where bytes or the open game leave it, they are marked. The mark is `copy: "friend"` in the save's header, which the game (`putLineage`) and the server already read as "a copy". Its card says "Copy", "Never on the leaderboards", as now.
- **The open map**: `unranked()`, beside `copyOf`: `copyOf` is set or the slot is a friend's. The money message's `copy` (`clockMoney.ts` 251) and `slotSummary`'s `earned` ask it; `sendScores`, the latch and `achievementCounts.ts` already stop at that `copy`.
- **Stored slots**: `slotOf`, which makes every card in the slot list, gives a friend's slot an empty `earned`. That closes the leak the check found: the slot arrives without `earned`, so `fillEarned` would unpack it and give the owner's achievements and goals to the friend's other games. With an empty one it is never unpacked, and everything that reads the list is covered at once.
- **The open game moves to a slot of the player's own** (Make a copy, and own copy when the memory is played on): nothing is loaded then, so the mark is set in the worker too, `putLineage(lineage, "friend")`, once the new slot is the active one. Without it the next autosave would write the mark away and the copy would rank.
- **Bytes that leave**: Make a copy and own copy (`saveBytes` with a flag; `ownCopy` is handed marked bytes, as its transaction can't wait for the packing), Download of the open game (`saveParts`, the same flag) and of a saved card (`exportSlot`), a browser backup opened (`pendingGame`). For stored bytes one function in `saveFile.ts` writes the mark.
- **The beta's list of the main game's slots** (`listOtherSlots`) leaves a friend's out: a copy made there would be unmarked, and the map is in "Shared with me" anyway. `keepOtherTabs` never runs on a shared map (A5's landing 3, `T-8659.md`).
- A friend can't share the map to Community: `shareableSlot` is null for it. Their marked copy can be shared, as any copy can. The owner's own copies aren't marked: it is their game. Someone who takes the bytes from the server by hand isn't stopped.
## 2. Earlier versions: who and when
- `AccountBackup` gains `by` and `tier`. In a card's list of versions a friend's row reads "Backup · Saved 2 h ago · by Bob"; the owner's rows have no name. The name comes from the shared list, then the friends list, else "someone else". Friends see no list: the server gives it to the owner only. **Anita's answer on names (a-2027-01-01-8) changes nothing here**: an owner sees everyone's.
- **`fetchBackup` starts at the version's place in the list it was given**, then tries the other places 0 to 9 if a save moved it; the version number decides. Today it downloads from 0 upwards, up to 4 whole saves; at 10 that would be up to 60 MB. Open stays and makes a separate game, as now.
## 3. Restore
- On each account version's row of a shared game, for the owner. It asks first. The version it replaces is kept, so it can be undone. **The map is open, with the turn**: in the worker's queue: gate shut, slot written, the owner's own save sent and confirmed (without `done`), then `back`, then the rule's row 3 loads the new version and the gate opens. If that save fails, nothing is restored and the reason shows. While watching, the button is off and its hover is the note's sentence on who is building: Take over comes first.
- **The map isn't open** (start menu, another game playing): the slot is settled first by A5's start menu rule, so unsent work is saved or is its own copy. Then `want` with a fresh id (up to 40 s if someone is building, and the question says so), `back`, `done`. This path has to exist: a version that won't load can only be left from here.
- **A lost answer needs nothing**: the next check has a newer version, and row 3 loads it. `no-rev`: the list is asked for again. `damaged`, `broken`: the reason, nothing changed. Everyone watching sees "{name} saved a new version." and Load newest (A6).
## 4. Opening the build, and the server's switch
Landing 3 takes `localServer` out of `sharingOn` (`withFriends.ts`), once A4 to A7 are in and A8's run has passed. Players still see nothing: `sharingOn` also needs the server's `trainworldShared`. **Before the switch goes on, all of these:**
1. Friends is on for players, and the server with `592f5f2` or later is deployed with `SHONEI_SHARED_MAPS` unset (two deploys, each Anita's yes).
2. The release with `sharingOn` open is out, **and the next one too**, so tabs from before the turn are few. An older tab's save of a shared game is refused and it can't say why.
3. A8: every scene of A5's section 7, and the last save of the big save inside 40 s on a slow line.
4. She has seen the texts of A4 to A7; other languages are in; `privacy.html` and `terms.html` say that friends get the whole game, drawings and money history included; a wiki page and the changelog item are ready.
5. Her answer on names is in the server. If yes, its line in the sharing window ships before the switch.
6. Room: up to 6 more versions of 6 MB for each shared game, against 40 GB in all. Look at the total on that day.
**Turning it off again is not free**: shared games then save only in their browser, as pages take the bare 404 for "no answer". So off is for a fault that loses work, and she should hear that before she says yes. Her **yes** changes no code. A **no** or "later" costs nothing: everything stays as in point 2.
## 5. Every new text (Anita sees this before the switch), landings, proof
A shared game's owner sees its backups under its card in Saved games, where each is called "Backup" today, so these texts say backup too. {name} is the friend who saved one, {when} a time such as "2 h ago".
| When | Text | Without a name |
|---|---|---|
| On a backup a friend saved; the button beside it | by {name}; button: Restore | by someone else |
| Pressing Restore on a friend's backup; on your own | Restore {name}'s backup from {when}? The newest version stays in this list. | Restore the backup from {when}? The newest version stays in this list. |
| Added to that question while someone is building; while you are, elsewhere | {name} is building and has 40 seconds to save. | Someone else is building and has 40 seconds to save. / You're building in another tab or on another device. (the map's note) |
| It failed; the backup is gone by now | Couldn't restore this backup. Nothing changed. / This backup isn't saved anymore. | |

**Landings**: 1, sections 1 and 2 (75 min, Opus: a missed way out ranks quietly). 2, Restore (60 min, Opus). 3, `sharingOn`, docs (20 min, Sonnet). Each alone shows players nothing; `fetchBackup` is the one live change, with the same answer for today's games.
**Proof**: unit tests: a friend's slot without `earned` lists an empty one, is never unpacked and its save is unmarked; each way out is marked, **and still is after Make a copy or own copy and one autosave**; the beta's list leaves it out; `fetchBackup` asks once when the list is right, and finds a version that moved. Two browsers, A5's server: b, whose own game lacks an achievement a's map has, opens a's map and doesn't get it; b builds an hour, a sees "by", restores with an unsent station (it is in the kept version), then undoes it; the same from the start menu while b builds; `back`'s answer cut off; no `/score` or `/achieved` request from b, in the map or its copy. **Edit time**: nothing. **Goals, track rules**: none. **Deletes**: none.
VERDICT: simplest
## Production files
- `trainworld/app/src/workers/clockState.ts#copyOf#putLineage`, `trainworld/app/src/workers/clockMoney.ts`
- `trainworld/app/src/workers/clockSaveOpen.ts#saveBytes#saveParts#slotSummary`
- `trainworld/app/src/workers/slots.ts#saveCopy#pendingGame`, `trainworld/app/src/workers/clockSaves.ts#exportSlot`
- `trainworld/app/src/workers/saveFile.ts#slotOf#ownCopy#listOtherSlots`, `trainworld/app/src/workers/saveFile.test.ts`
- `trainworld/app/src/workers/cloud.ts#AccountBackup#fetchBackup`, `trainworld/app/src/workers/cloud.test.ts`
- `trainworld/app/src/game/account.ts#shareableSlot#gameForShare`, `trainworld/app/src/game/accountGames.ts#accountBackupFile`
- `trainworld/app/src/ui/SavesPanel.tsx#VersionsLine`, `trainworld/docs/ui-windows.md`, `trainworld/app/src/i18n/messages/en.json`, `trainworld/app/src/i18n/context.json`
## Later landings' files
- 2: `workers/cloud.ts` (`back`), `slots.ts`, `clock.worker.ts`, `protocolState.ts`, `clockFollowUpOrder.ts`, `game/accountGames.ts`, `ui/SavesPanel.tsx`, `ui/StartMenu.tsx`, `en.json`, `context.json`, `docs/ui-windows.md`, `docs/architecture.md`
- 3: `game/withFriends.ts#sharingOn`, `docs/architecture.md`, `SPEC.md`
