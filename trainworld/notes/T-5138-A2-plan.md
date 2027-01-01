# T-5138 A2 plan: taking turns, and saving with the turn

Rewritten 2027-01-01 against `tw-shared-maps` after part one. It folds in `T-5138-A-check.md` and replaces the plan of 12-31 (in git, `8c26bd20c`). Nothing built or run.
Hers, settled: taking turns; the score counts for the owner only; whoever has the turn may do everything in the map; the owner can go back to before any of the last 5 turns.

**Only Anita can decide**
- Two of your friends who aren't friends with each other are both on your map: do they see each other's names? My pick: no, they see "another player", and you see everyone's.

**Invariant: a shared map is saved only by whoever holds the turn, on top of the newest version. Everything else is refused and changes nothing.**
So the server never overwrites work, and what is refused is still in that person's browser. The version number alone would let two people overwrite each other in turns; the turn alone would let a page save over a version it never loaded.

## 1. The turn
On disk, in the map's record: `turn: {id, account, device, at}`, or none. `id` is random and new for each turn. In memory, under `shared.mu`: when the holder was last seen, when they last changed something, and one waiting request. After a restart the holder counts as seen at the start.
**A holder who may not open the map holds nothing** (`sharedWith`, asked before the locks). So unfriending, a block, a ban, leaving and being taken off end a turn with no code of their own.

`turnStep(turn, live, caller, request, now)` is a pure function, so each row is a table test. A `want` is repeated every 5 s and forgotten after 60 s of silence. One waits at a time; "coming" pushes out "asked".

| Page sends | Case | Result |
|---|---|---|
| any check | it holds the turn | seen now; with `edited`, changed now |
| `done` | it holds the turn | given back: nobody holds it. Handing over is upload, wait for the answer, `done` |
| `want` | nobody holds it, the holder is unseen for 3 minutes, or is this same account and device | **yours**, with a new id |
| `want` | I own the map, the holder is me on another device, or the holder changed nothing for 10 minutes | **coming**: the holder's next check says so and it uploads; 40 s after this began, yours |
| `want` | anyone else | **asked**: the holder sees it and decides |

Turn changes and saves both hold `gamesMu`, so a save is wholly before a change of turn or refused. A new turn is on disk before it is answered. Times are the server's own, never a player's clock.

## 2. Requests
**`POST /trainworld/shared/<map>/check`** `{device, turn, edited, want, done}`, `turn` being the last turn id the page had, also a lost one. Answer: `{rev, savedAt, by, mine, state, id, who, since, wanted: {who, now}}`.
- `state`: `free`, `yours`, `coming`, `asked` or `taken`. `id` and `wanted` go only to the holder. `who` and `by` are `{id, name}`, empty by her answer above.
- **`mine`: the newest version was saved in the turn the page named.** Nobody saved after it, so the page's own copy is ahead of it and may be sent on top. This covers a lost answer, a reload and a crash.

**`PUT /trainworld/shared/<map>/save`**: today's body, with `turn` in `meta`. Order: `sharedAccess`, the body, the save check, `sharedAccess` again (an upload can take minutes), `gamesMu`, the turn, `storeGameLocked` on the owner's account.
- Refusals: 404 `gone`; 409 `elsewhere` (not your turn, `force` or not); 409 `moved` `{rev, mine}`; `newer`, `damaged`, `too-big` as today; 507 `full` (the owner's account); 429 `daily` (the sender's). A late holder whose turn nobody took may still save.
- Space counts for the owner, the day's uploads for the sender. A friend can't rename the map, and never gets `used`. A friend's device id is stored nowhere: `writer` is then the word `friend`, and the quarantine record leaves it out.
- The index gains `by` (a Friends id, only on a friend's save) and `turn`, both `omitempty`.

**Today's routes**: while a map is shared, `PUT /trainworld/games/<id>` answers 409 `elsewhere`, `force` or not. `claim` stays. With the switch off or `shared.json` unreadable it works as today. Stopping sets `writer` to the word `shared`, which no device matches.
**The file** becomes version 2 (version 1 is still read), so a rolled-back server refuses it and can't drop turns.
Check 120/min, 60 at once; save 30/min, 20 at once. A check reads the owner's index from disk: no copy of the version in memory to keep in step.

## 3. When it goes wrong (Bob is the friend, Alice the owner; "own copy" is a separate game on Bob's account)
| What | Result |
|---|---|
| Stale tab or sleeping laptop, nobody took the turn | the same turn still saves; nothing lost |
| The same, Alice took it and saved | `elsewhere`; Bob's unsent changes become his own copy, and he sees Alice's version |
| The same, Alice took it and saved nothing | Bob asks again, gets a new turn, and his changes go up |
| Alice's tab from an older version of the game | its `PUT` is refused and nothing is overwritten; some of its paths say nothing to her until she reloads |
| Crash before the upload is written | the index still names the old version; Bob's page sends it again in the same turn |
| Crash after it is written, answer lost | `mine`: his page takes the new number and carries on |
| Server restart | the turn is on disk; the waiting person's page asks again within 5 s |
| Unfriended, taken off or blocked mid-turn | Bob's next request is `gone`, unsent changes become his own copy; Alice gets the turn at once |
| Alice takes it back | 40 s for Bob's upload, then hers; what arrives later is refused and becomes his own copy |
| Alice deletes the map, or stops sharing | as unfriended. Sharing again has new turn ids, so no old page fits |
| Bob deletes his account | his place and his turn go in one change (`without`) |

## 4. Earlier versions
- When a save comes from another person than the version before it, that version is kept as a **turn copy**: the last 5, with who and when. A friend's bad hour can't push out the copy from before it.
- They sit in the game's `backups` with the tier `turn`, after today's three. The scan, the 30-day clean-up, the restore tool and the byte counts then cover them unchanged. A version is kept once: as a turn copy, or as a backup. Short of room, the oldest turn copies go first; the one just made never goes, and the save is refused `full`.
- **Going back** needs no new route: the owner's page takes the turn, loads a copy (`/games/<id>/backups/<n>`, up to 7 while the switch is on; the game's `fetchBackup` looks at 0 to 3 today) and saves. Owner only. At most 5 x 6 MB a map.
- This replaces task A3. Its check for modded and sandbox stays in the page: the server could only repeat what the page claims.

## 5. What the game's half needs (A5, before the switch goes on)
1. Keep the map id, the turn id and `rev` with the slot, and send the old turn id after a reload. One slot per map.
2. On a shared map use only `rev` and `mine`, never `editedThere` or a blind retry of `moved`. Load the newest version before the first edit if the number differs and it isn't `mine`.
3. Check in every 20 s, every 5 s while wanting, and at once after waking, from a thread that runs while trips calculate. **Measure it on the big save**: 3 minutes of silence gives the turn away.
4. Without the turn, refuse every edit at the clock worker's one entry. `done` only after the upload's answer.
5. A friend's page sends no scores or achievements, and can't rename, turn on sandbox or build modded. The owner's page sends the score when it has the newest version. A friend's own copy never ranks.

## 6. Tests and landings
**Landing 1, turns and saving** (`trainworld_turn_test.go`): every row of section 1, one second before and after each limit; every row of section 3; an upload held open across the 40 s; a failed write changes nothing; old `PUT` with and without `force` while shared, after stopping and with the switch off; share, save, stop, share, stale save; space, uploads, name, `used` and device ids; names for owner, friend, stranger and blocked; no access gives the unknown map's bytes.
**Landing 2, earlier versions**: five turns and a sixth; two saves by one person keep none; a full account; the clean-up and the scan; byte counts against the files on disk; an unshared game's index stays byte for byte as today.
Two landings, one server deploy. The second changes how everyone's backups are made, so it gets its own review. Each: `go vet`, `go test` with the switch off and on. Expected results that change: `TestSharedFriendCannotWrite` (`PUT` on a save is no longer 405), `TestSharedFiles` (version 2 is read, 3 isn't) and `TestTwEveryRouteIsRateLimited`.
About 30 minutes and 15 for an Opus agent, each with a review of 15 by another model that hunts for an order of calls that overwrites a version its sender never loaded.
**What the player will see**: nothing, the switch is off. No strings, goals or track rules touched. Deletes: none.

## Production files
None in the maps repo. In `C:/Users/anita/projects/shonei-server-shared/`:
- Landing 1: `trainworld_turn.go` (new), `trainworld_shared.go`, `trainworld_games.go`, `trainworld_quarantine.go`, `trainworld.go`, `docs/trainworld-api.md`, `CLAUDE.md`, and the tests named above
- Landing 2: `trainworld_games.go` (`backupsAfter`, `storeGameLocked`, `serveGame`), `trainworld_games_test.go`, `docs/trainworld-api.md`
