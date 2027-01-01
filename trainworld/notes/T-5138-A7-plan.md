# T-5138 A7 plan: earlier copies, going back, no ranking for a friend, and opening the build
2027-01-01, by reading maps master `d55a36feb`, the trees t8646, t8650 and turnrule, and `tw-shared-maps` `2b16623`, whose part (`back`, turn copies, `by`) is built. Nothing built or run. After A5; landing 2 after A6's landing 1.
**Two invariants. A game counts for its owner only: every place that ranks, counts or awards asks one question, "is this a copy or a friend's map". Going back is a save like any other: made with the turn, on the newest version, after the owner's own work is in, so it can be undone the same way.**
## 1. A friend's page and copies never rank
- **The open map**: the worker tells the page `copy: true` (`clockMoney.ts` 251) when `copyOf` is set **or** the slot is a friend's. `sendScores`, the latch and `achievementCounts.ts` already stop at it, and a friend's page has sent nothing before, so no latch goes out either. `slotSummary`'s `earned` asks the same, so a friend's map awards nothing in the player's other games. One helper, `unranked()`, beside `copyOf`. **Its save must not carry the mark**: the server refuses a friend's save with one (`marked`).
- **What leaves the map carries it**: own copy, Make a copy, Download (playing card and saved card), and a browser backup opened. The mark is `copy: "friend"` in the save's header. The game already reads any text there as "a copy" (`putLineage`), and so does the server; it needs no Community share. Its card says "Copy", "Never on the leaderboards", as now. In the worker `saveBytes` gets a flag; elsewhere one function in `saveFile.ts` writes it into bytes (a browser backup is marked in `pendingGame`, where it is read). Both ask `friendsSlot(rec)`; `ownCopy` is handed marked bytes, as its transaction can't wait for the packing.
- A friend can't share the map to Community: `shareableSlot` is null for it. Their marked copy can be shared, as any copy can. The owner's own copies aren't marked: it is their game. Someone who takes the bytes from the server by hand isn't stopped.
## 2. Earlier copies: who and when
- `AccountBackup` gains `by` and `tier`. In a card's list of versions a friend's row reads "Backup · Saved 2 h ago · by Bob"; the owner's rows have no name. The name comes from the shared list, then the friends list, else "a friend". Friends see no list: the server gives it to the owner only. **Anita's answer on names changes nothing here**: an owner sees everyone's.
- **`fetchBackup` starts at the copy's place in the list it was given**, then tries the other places 0 to 9 if a save moved it; the version number decides. Today it downloads from 0 upwards, up to 4 whole saves; at 10 that would be up to 60 MB. Open stays and makes a separate game, as now.
## 3. Going back
- **Go back** on each account copy's row of a shared game, for the owner. It asks first. The version it replaces is kept, so it can be undone.
- **The map is open, with the turn**: in the worker's queue: gate shut, slot written, the owner's own save sent and confirmed (without `done`), then `back`, then the rule's row 3 loads the new version and the gate opens. If that save fails, nothing goes back and the reason shows. While watching, the button is off and its hover says who is building: Take over comes first.
- **The map isn't open** (start menu, another game playing): the slot is settled first by A5's start menu rule, so unsent work is saved or is its own copy. Then `want` with a fresh id (up to 40 s if someone is building, and the question says so), `back`, `done`. This path has to exist: a version that won't load can only be left from here.
- **A lost answer needs nothing**: the next check has a newer version, and row 3 loads it. `no-rev`: the list is asked for again. `damaged`, `broken`: the reason, nothing changed. Everyone watching sees "{name} saved new changes" and Load it (A6).
## 4. Opening the build, and the server's switch
Landing 3 takes `localServer` out of `sharingOn` (`withFriends.ts`), once A4 to A7 are in and A8's run has passed. Players still see nothing: `sharingOn` also needs the server's `trainworldShared`.
**Before the switch goes on, all of these:**
1. Friends is on for players, and the server with `2b16623` or later is deployed with `SHONEI_SHARED_MAPS` unset (two deploys, each Anita's yes).
2. The release with `sharingOn` open is out, **and the next one too**, so tabs from before the turn are few. An older tab's save of a shared game is refused and it can't say why.
3. A8: every scene of A5's section 7, and the last save of the big save inside 40 s on a slow line.
4. She has seen the texts of A4 to A7; other languages are in; `privacy.html` and `terms.html` say that friends get the whole game, drawings and money history included; a wiki page and the changelog item are ready.
5. Her answer on names is in the server. If yes, its line in the sharing window ships before the switch.
6. Room: up to 6 more copies of 6 MB for each shared game, against 40 GB in all. Look at the total on that day.
**Turning it off again is not free**: shared games then save only in their browser, as pages take the bare 404 for "no answer". So off is for a fault that loses work, and she should hear that before she says yes. Her **yes** changes no code. A **no** or "later" costs nothing: everything stays as in point 2.
## 5. Texts (drafts), landings, proof
- On a copy's row: **by {name}** / **by a friend**. Button: **Go back**. If someone is building, the question adds: **{name} is building and has 40 seconds to save.** Question: **Go back to {name}'s save from {when}? The newest version stays in this list.** / **Go back to the save from {when}? The newest version stays in this list.** Errors: **Couldn't go back. Nothing was changed.** / **This copy isn't kept anymore.**
**Landings**: 1, sections 1 and 2 (60 min, Sonnet). 2, going back (60 min, Opus). 3, `sharingOn`, docs (20 min, Sonnet). Each alone shows players nothing; `fetchBackup` is the one live change, with the same answer for today's games.
**Proof**: unit tests: a friend's slot is unranked and its save unmarked; each way out is marked, and is still marked after a save and load; `fetchBackup` asks once when the list is right, and finds a copy that moved. Two browsers, A5's server: b builds an hour, a sees "by", goes back with an unsent station (it is in the kept copy), then undoes it; the same from the start menu while b builds; `back`'s answer cut off; no `/score` or `/achieved` request from b. **Edit time**: nothing. **Goals, track rules**: none. **Deletes**: none.
VERDICT: simplest
## Production files
- `trainworld/app/src/workers/clockState.ts#copyOf`
- `trainworld/app/src/workers/clockMoney.ts`
- `trainworld/app/src/workers/clockSaveOpen.ts#saveBytes#slotSummary#whole`
- `trainworld/app/src/workers/slots.ts#saveCopy#pendingGame`
- `trainworld/app/src/workers/saveFile.ts#ownCopy`
- `trainworld/app/src/workers/saveFile.test.ts`
- `trainworld/app/src/workers/clockSaves.ts#exportSlot`
- `trainworld/app/src/workers/cloud.ts#AccountBackup#fetchBackup`
- `trainworld/app/src/workers/cloud.test.ts`
- `trainworld/app/src/game/account.ts#shareableSlot#gameForShare`
- `trainworld/app/src/game/accountGames.ts#accountBackupFile`
- `trainworld/app/src/ui/SavesPanel.tsx#VersionsLine`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`
- `trainworld/docs/ui-windows.md`
## Later landings' files
- 2: `workers/cloud.ts` (`back`), `slots.ts`, `clock.worker.ts`, `protocolState.ts`, `clockFollowUpOrder.ts`, `game/accountGames.ts`, `ui/SavesPanel.tsx`, `ui/StartMenu.tsx`, `en.json`, `context.json`, `docs/ui-windows.md`, `docs/architecture.md`
- 3: `game/withFriends.ts#sharingOn`, `docs/architecture.md`, `SPEC.md`
