# T-5138 A2 plan: taking turns, and saving with the turn

Rewritten 2027-01-01 against `tw-shared-maps` after part one. It folds in `T-5138-A-check.md` and replaces the plan of 12-31 (in git, `8c26bd20c`). Neon's check (`T-5138-A2-check.md`) is worked in; what of it doesn't hold ends section 4. Nothing built or run.
Hers, settled: taking turns; the score counts for the owner only; whoever has the turn may do everything in the map; the owner can go back to before any of the last 5 turns.

**Only Anita can decide**
- Two of your friends who aren't friends with each other are both on your map: do they see each other's names? My pick: no, they see "another player", and you see everyone's.

**Invariant: a shared map is saved only by whoever holds the turn, on top of the newest version. Everything else is refused and changes nothing.**
So the server never overwrites work, and what is refused is still in that person's browser. The version number alone would let two people overwrite each other in turns; the turn alone would let a page save over a version it never loaded.

## 1. The turn
On disk, in the map's record: `turn: {id, account, device, at}`, or none. `id` is random and new for each turn. In memory, under `shared.mu`: when the holder was last seen, when they last changed something, and one waiting request. A server start counts as both seen and changed.
**A holder who may not open the map holds nothing** (`sharedWith`). So unfriending, a block, a ban, leaving and being taken off end a turn with no code of their own.

`turnStep(turn, live, caller, request, now)` is a pure function, so each row is a table test. A `want` is repeated every 5 s and forgotten after 60 s of silence. One waits at a time: the owner's pushes out anyone's (a 40 s already running goes on), then "coming" pushes out "asked", else the first stays.

| Page sends | Case | Result |
|---|---|---|
| any check | it holds the turn | seen now; with `edited`, changed now |
| `done`, in a check or in the last save | it holds the turn | given back: nobody holds it |
| `want` | nobody holds it, the holder is unseen for 3 minutes, or is this same account and device | **yours**, with a new id |
| `want` | I own the map, the holder is me on another device, or the holder changed nothing for 10 minutes | **coming**: the holder's next check says so and it uploads; 40 s after this began, yours |
| `want` | anyone else | **asked**: the holder sees it and decides |

**Locks**: `gamesMu`, then `shared.mu`; noritetsu is never asked under either. A request reads the record, gets the facts of the owner and everyone on the list, then takes the locks. If the record is no longer the same one (records are replaced, never changed) it lets go and starts over. Names are looked up after unlocking.
Saves and turn changes both hold `gamesMu`, so a save is wholly before a change of turn or refused. A new turn is on disk before it is answered. **Time**: the limits compare Go times from `s.now()`, which a corrected clock doesn't move, never `.Unix()` values. `at` on disk is only shown.

## 2. Requests
**`POST /trainworld/shared/<map>/check`** `{device, turn, edited, want, done}`. Answer: `{rev, savedAt, by, upload, state, id, who, since, wanted: {who, now}}`.
- `state`: `free`, `yours`, `coming`, `asked` or `taken`. `id` and `wanted` go only to the holder. `who` and `by` are `{id, name}`, empty by her answer above.

**`PUT /trainworld/shared/<map>/save`**: today's body, with `turn`, `upload` and maybe `done` in `meta`. Order: `sharedAccess`, the body, the save check, `sharedAccess` again (an upload can take minutes), the locks, the turn, `storeGameLocked` on the owner's account, then `done`.
- **`upload` is a random id for each upload**, kept in the index. The page keeps the ids it has had no answer to. If the newest version carries one of them, that version is the page's own and it goes on from there; any other number is someone's work.
- Refusals: 404 `gone`; 409 `elsewhere` (not your turn, `force` or not); 409 `moved` `{rev, upload}`; `newer`, `damaged`, `too-big` as today; 507 `full` (the owner's account); 429 `daily` (the sender's). A late holder whose turn nobody took may still save.
- Space counts for the owner, the day's uploads for the sender. A friend's save can't rename the map, never gets `used`, and frees no room by dropping the owner's deleted games or earlier versions: without room it is `full`. A friend's device id is stored nowhere: `writer` is then the word `friend`, and the quarantine record leaves it out.
- **A friend's save keeps the newest version's `channel`** in the facts, set or absent: the game hides maps of another channel, so a friend on the beta could hide the map from its owner, and the other way round.
- The index gains `by` (a Friends id, only on a friend's save) and `upload`, both `omitempty`.

**`POST /trainworld/shared/<map>/back`** `{turn, rev}`: the owner, holding the turn, puts a kept version back (section 4).
**Today's routes**: while a map is shared, `PUT /trainworld/games/<id>` answers 409 `elsewhere`, `force` or not. `claim` stays. With the switch off or `shared.json` unreadable it works as today. Stopping sets `writer` to the word `shared`, which no device matches.
**The file** becomes version 2 (version 1 is still read), so a rolled-back server refuses it and can't drop turns. **Limits**: check 120/min, 60 at once; save and back 30/min, 20 at once. A check reads the owner's index from disk: no copy of the version in memory to keep in step.

## 3. When it goes wrong (Bob is the friend, Alice the owner; "own copy" is a separate game on Bob's account)
| What | Result |
|---|---|
| Stale tab or sleeping laptop, nobody took the turn | the same turn still saves; nothing lost |
| The same, Alice took it and saved | `elsewhere`; Bob's unsent changes become his own copy, and he sees Alice's version |
| The same, Alice took it and saved nothing | Bob asks again, gets a new turn, and his changes go up |
| Alice's tab from an older version of the game | its `PUT` is refused and nothing is overwritten; some of its paths say nothing to her until she reloads |
| Crash before the upload is written | the index still names the old version; Bob's page sends it again in the same turn |
| Crash after it is written and the answer lost, or the same upload arrives twice | the second is `moved` and nothing is written; the newest version carries his `upload`, so his page takes its number and carries on |
| Server restart | the turn is on disk; the waiting person's page asks again within 5 s |
| Unfriended, taken off or blocked mid-turn | Bob's next request is `gone`, unsent changes become his own copy; Alice gets the turn at once |
| Alice takes it back | 40 s for Bob's upload, then hers; what arrives later is refused and becomes his own copy |
| Alice deletes the map, or stops sharing | as unfriended. Sharing again has new turn ids, so no old page fits |
| Bob deletes his account | his place and his turn go in one change (`without`) |

## 4. Earlier versions
- When a save comes from another person than the version before it, that version is kept as a **turn copy**: the last 5, with who and when. It sits in the game's `backups` with the tier `turn`, after today's, so the scan, the 30-day clean-up, the restore tool and the byte counts cover it.
- **What drops what**: a version is kept once, as a turn copy if the next save is another person's, else by today's rules. Today's rotation never touches a turn copy; a sixth one, or the clean-up, does. Short of room, the owner's own save gives up what it does today, then turn copies, oldest first, so turns never make the owner's account refuse a save it takes today.
- **Going back** is the server's swap: the kept version becomes the newest, under a new number, and the one it replaces takes its place among the copies. No bytes are added, so a full account can't stop it, and no level check applies: the level is read again from the kept save, so a friend's save that claimed a level no game has is undone too. It needs the turn, not the map open. The card's facts and picture catch up at the next save.
- `/games/<id>/backups/<n>` goes to 8 while the switch is on (`fetchBackup` in the game stops at 3), so a copy can be looked at first.
- This replaces task A3. Its check for modded and sandbox stays in the page: the server could only repeat what the page claims.

**Of Neon's check, not taken**: capping a friend's level (a friend on a newer build is normal, and a cap the server can test doesn't exist, as the save's own header can lie too; going back undoes it). Four backups today: it is three since T-3251, a fourth only in an old untouched game, but 8 covers both. A late retry overwriting by itself: `baseRev` already refuses it; the hole was a page acting on `mine`, now gone.

## 5. What the game's half needs (A5, before the switch goes on)
1. Keep the map id, the turn id, `rev` and the unanswered `upload` ids with the slot. One slot per map.
2. On a shared map use only `rev` and `upload`, never `editedThere` or a blind retry of `moved`. Load the newest version before the first edit if the number differs and the upload isn't its own.
3. Check in every 20 s, every 5 s while wanting, and at once after waking, from a thread that runs while trips calculate. **Measure it on the big save**: 3 minutes of silence gives the turn away.
4. Without the turn, refuse every edit at the clock worker's one entry. Hand over with `done` in the last save, also when the tab closes (the browser may cut that one; then the 3 minutes).
5. A page opens only shared maps of its own channel. A friend's page sends no scores or achievements, and can't rename, turn on sandbox or build modded. The owner's page sends the score when it has the newest version. A friend's own copy never ranks.

## 6. Tests and landings
**Landing 1, turns and saving** (`trainworld_turn_test.go`): every row of section 1, one second before and after each limit; every row of section 3; an upload held open across the 40 s; an owner's request over a friend's; the clock set an hour on; a check while an account is deleted; a friend's save from the beta on a main map and the reverse; a save with `done`; a failed write changes nothing; old `PUT` with and without `force` while shared, after stopping and with the switch off; share, save, stop, share, stale save; space, uploads, name, `used` and device ids; names for owner, friend, stranger and blocked; no access gives the unknown map's bytes.
**Landing 2, earlier versions**: five turns and a sixth; two saves by one person keep none; a full account, for a friend's save, the owner's and going back; going back from a level no game has, and twice; the clean-up and the scan; byte counts against the files on disk; an unshared game's index stays byte for byte as today.
Two landings, one server deploy. The second changes how everyone's backups are made, so it gets its own review. Each: `go vet`, `go test` with the switch off and on. Expected results that change: `TestSharedFriendCannotWrite` (`PUT` on a save is no longer 405), `TestSharedFiles` (version 2 is read, 3 isn't) and `TestTwEveryRouteIsRateLimited`. About 30 minutes and 20 for an Opus agent, each with a review of 15 by another model that hunts for an order of calls that overwrites a version its sender never loaded.
**What the player will see**: nothing, the switch is off. No strings, goals or track rules touched. Deletes: none.

## Production files
None in the maps repo. In `C:/Users/anita/projects/shonei-server-shared/`:
- Landing 1: `trainworld_turn.go` (new), `trainworld_shared.go`, `trainworld_games.go`, `trainworld_quarantine.go`, `trainworld.go`, `docs/trainworld-api.md`, `CLAUDE.md`, and the tests named above
- Landing 2: `trainworld_games.go` (`backupsAfter`, `storeGameLocked`, `serveGame`), `trainworld_turn.go` (`back`), `trainworld.go`, the tests, `docs/trainworld-api.md`
