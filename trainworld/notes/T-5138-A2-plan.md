# T-5138 A2 plan: taking turns, and saving with the turn

Rewritten 2027-01-01 against `tw-shared-maps` after part one. It folds in `T-5138-A-check.md` and replaces the plan of 12-31 (in git, `8c26bd20c`). Both checks (`T-5138-A2-check.md`, `T-5138-A2-check2.md`, F1 to F7 below) are worked in. Nothing built or run.
Hers, settled: taking turns; the score counts for the owner only; whoever has the turn may do everything in the map; the owner can go back to before any of the last 5 turns.

**Only Anita can decide**
- Two of your friends who aren't friends with each other are both on your map: do they see each other's names? **Settled 2027-01-01: yes** ("seeing names is not that big of a deal").

**Invariant: a shared map is saved only by whoever holds the turn, on top of the newest version. Everything else is refused and changes nothing.**
So the server never overwrites work, and what is refused is still in that person's browser. The version number alone would let two people overwrite each other in turns; the turn alone would let a page save over a version it never loaded.

## 1. The turn
On disk, in the map's record: `turn: {id, account, device, at}`, or none. `id` is random, new for each turn, and picked by the page that asks (`T-5138-A2.md`). In memory, under `shared.mu`: when the holder was last seen (a server start counts) and one waiting request.
**A holder who may not open the map holds nothing** (`sharedWith`). So unfriending, a block or a ban ends a turn with no code of its own. **A change to the list keeps the turn** (F5): `setShared` and `without` carry it over, unless its holder leaves the list or is put on it anew.

`turnStep(turn, live, caller, request, now)` is a pure function, so each row is a table test. A `want` is repeated every 5 s and forgotten after 60 s of silence, or at once when whoever waits sends `done` with their id. A plain check leaves it, since two tabs of one browser share a device id. One waits at a time, and meanwhile nobody else is given the turn: the owner's pushes out anyone's (a 40 s already running goes on), then "coming" pushes out "asked", else the first stays.

| Page sends | Case | Result |
|---|---|---|
| any check | it holds the turn | seen now |
| `done`, in a check or in the last save | it holds the turn | the turn is the waiting person's at once, with the id they asked with, and they count as seen from now; else nobody's |
| `want` | nobody holds it, the holder is unseen for 3 minutes, or is this same account and device | **yours**, with the id in `turn`. An id someone else has, or one that is over, is 409 `turn-used` |
| `want` | I own the map, or the holder is me on another device | **coming**: the holder's next check says so and it uploads; 40 s after this began, yours |
| `want` | anyone else | **asked**: the holder sees it and decides |

**Locks**: `gamesMu`, then `shared.mu` briefly, never through `storeGameLocked`; noritetsu is asked under neither. Every request, saves too, reads the record, gets the facts of the owner and everyone on the list, takes `gamesMu` and looks at the record again: gone is `gone`, another one (records are replaced, never changed) means starting over. Names are looked up after unlocking.
A change of turn is made on the record as it is then. Saves and turn changes hold `gamesMu`, so a save is wholly before a change of turn or refused. Only an account's deletion edits the file without it: the save then counts as just before. A new turn is on disk before it is answered. **Time**: limits compare Go times from `s.now()`, never `.Unix()` values, so a corrected clock moves nothing.

## 2. Requests
**`POST /trainworld/shared/<map>/check`** `{device, turn, want, done}`. Answer: `{rev, savedAt, by, upload, state, id, who, since, wanted: {who, now}}`. `state` is `free`, `yours`, `coming`, `asked` or `taken`. `id` and `wanted` go only to the holder. `who` and `by` are `{id, name}`, empty for someone blocked, gone or off the map (`T-5138-A2.md`, "Names").

**`PUT /trainworld/shared/<map>/save`**: today's body, with `turn`, `upload` and maybe `done` in `meta`. Order: `sharedAccess`, the body, the save check, the record and the turn as under Locks, `storeGameLocked` on the owner's account, then `done`. The answer has `state`: if giving back fails, the save still stands.
- **`baseRev` is always compared** (F7). `force` from the page is ignored and never set by the server: a new `twStoreOpts` field skips the `writer` check alone.
- **`upload` is a random id for each upload**, kept in the index (`omitempty`, like `by`, the Friends id on a friend's save). If the newest version carries an id the page had no answer to, that version is its own and it goes on from there; any other number is someone's work.
- Refusals: 404 `gone`; 409 `elsewhere` `{rev, upload}` (not your turn; after a lost answer to a save with `done` the page finds its own id there, N3); 409 `moved` `{rev, upload}`; `newer`, `damaged`, `too-big` as today; 507 `full` (the owner's account); 429 `daily` (the sender's). A late holder whose turn nobody took may still save.
- **409 `marked` `{why: modded | sandbox | copy}`** (F2): a friend's save with a mark the newest version hasn't, or whose marks can't be read (`unverified`, `why: unknown`, N2), or the owner's page would take the map off the leaderboards for good. Nothing changes; the friend keeps it in their own browser and the page says why. The save check returns the marks (`twSaveHeader` stops at 4 MB, and the biggest headers are longer), never in the quarantine record. A copy is known by `copy` or by `lineage.hops`, as the page does. The newest version is read before the locks, only when the friend's has a mark: `baseRev` proves it was the right one.
- **A friend's facts are rebuilt by the server** (F1, F3): only the card's known fields, each of its type; `at` and `edit` no later than now; `channel`, `origin` and `mode` from the newest version, set or absent; `level` the one the index gets.
- Space counts for the owner, the day's uploads for the sender. A friend's save can't rename the map, never gets `used`, and frees no room: without room, its turn copy included, it is `full`. Their device id is stored nowhere: `writer` is then the word `friend`, and the quarantine record leaves it out.

**`POST /trainworld/shared/<map>/back`** `{device, turn, rev}`: the owner, holding the turn, puts a kept version back (section 4).
**Today's routes**: while a map is shared, `PUT /trainworld/games/<id>` answers 409 `elsewhere`, `force` or not. `claim` stays. With the switch off or `shared.json` unreadable it works as today. Stopping writes `writer: shared` (no device matches it) to the index first, then `shared.json`, so a crash between leaves it shared.
**The file** becomes version 2 (version 1 is still read), so a rolled-back server refuses it and can't drop turns. **Limits**: check 120/min, 60 at once; save and back 30/min, 20 at once.

## 3. When it goes wrong (Bob is the friend, Alice the owner; "own copy" is a separate game on Bob's account)
| What | Result |
|---|---|
| Stale tab or sleeping laptop, nobody took the turn | the same turn still saves; nothing lost |
| The same, Alice took it and saved | `elsewhere`; Bob's unsent changes become his own copy, and he sees Alice's version |
| The same, Alice took it and saved nothing | Bob asks again, gets a new turn, and his changes go up |
| Alice's tab from an older version of the game | its `PUT` is refused and nothing is overwritten; some of its paths say nothing to her until she reloads |
| Crash before the upload is written | the index still names the old version; Bob's page sends it again in the same turn |
| Crash after it is written and the answer lost, or the same upload arrives twice | the second is `moved` and nothing is written; the newest version carries his `upload`, so his page takes its number and carries on |
| The same, and the save had `done` | `elsewhere` with his `upload`: his page knows it went in. If the next person has saved by then, he gets a needless own copy |
| The switch goes off mid-turn | a plain 404 without `gone`: the page keeps turn and changes, and tries again later |
| Server restart | the turn is on disk; the waiting person's page asks again within 5 s |
| A friend is added, or another leaves | Bob's turn goes on |
| Unfriended, taken off or blocked mid-turn | Bob's next request is `gone`, unsent changes become his own copy; Alice gets the turn at once |
| Alice takes it back | 40 s for Bob's upload, then hers; what arrives later is refused and becomes his own copy |
| Alice deletes the map, or stops sharing | as unfriended. Sharing again has new turn ids, so no old page fits |
| Bob deletes his account | his place and his turn go in one change (`without`) |

## 4. Earlier versions
- When a save comes from another person than the version before it, that version is kept as a **turn copy**: the last 5, and always the owner's own newest, with who and when. It sits in the game's `backups` with the tier `turn`, after today's and newest first, so the scan, the 30-day clean-up, the restore tool and the byte counts cover it. `backupsAfter` sets these aside before its `default` case.
- **What drops what**: a version is kept once, as a turn copy if the next save is another person's, else by today's rules. Only a sixth one or the clean-up drops a turn copy, or the owner's own save of this map when short of room: first what it gives up today, then this map's turn copies, oldest first and the owner's own newest last. The clean-up leaves that one while the newest version is a friend's. Another map's save never touches them, so there a full account is `full` as today.
- **Going back is `storeGameLocked`** with the kept version's bytes, read and checked before `gamesMu` and looked up again under it. Its option skips the `writer` and level checks and the day's upload count (neither checked nor added to), fills in the current `baseRev`, takes that copy off the list and keeps the replaced version as a turn copy. Pin, caps, file order and crash safety are then today's, and the account doesn't grow, so a full one can't stop it. A full disk can: 500, nothing changed.
- It **clears `upload` and `by`** (F4), so no waiting page takes it for its own, and sets `level` in the index and the facts to the kept save's own (F1), so the owner isn't locked out. The rest of the card catches up at the next save. It needs the turn, not the map open. This replaces task A3. **Deploy note**: a server rolled back to today's takes turn copies for recent backups and drops them at the next one.

**Left out of the first version**: looking at a copy before going back (going back can itself be undone); a friend taking the turn from an idle friend whose page won't give it back (the owner can, and so can anyone once the page is closed); a cap on a friend's level (the server doesn't know the highest real one; going back undoes it); freeing room from other maps' turn copies (a map's copies can take 36 MB of the 256, so another game can be refused as `full` where it fits today; the player is told and the browser keeps the game).

## 5. What the game's half needs (A5, before the switch goes on)
1. Keep the map id and the turn id with the slot. **`rev` and the unanswered `upload` ids belong to a copy of the map** (F6): the one in memory has its own, the slot's are written with its bytes in one step. `baseRev` is always the memory's. **Each write of the slot gets a random id** (N1): a tab may write the slot only while it holds the write that tab last read or made, else its changes become an own copy. Edit times are never compared on a shared map.
2. Never `editedThere` or a blind retry of `moved`. Load the newest version before the first edit if the number differs and the upload isn't its own.
3. Check in every 20 s, every 5 s while wanting, and at once after waking, from a thread that runs while trips calculate. **Measure it on the big save**: 3 minutes of silence gives the turn away.
4. Without the turn, refuse every edit at the clock worker's one entry. Hand over with `done` in the last save, also when the tab closes (the browser may cut that one; then the 3 minutes) and after 10 minutes without an edit.
5. A page opens only shared maps of its own channel. A friend's page sends no scores or achievements, and can't rename, turn on sandbox or build modded. The owner's page sends the score when it has the newest version. A friend's own copy never ranks.

## 6. Tests and landings
**Landing 1, turns and saving** (`trainworld_turn_test.go`): every row of section 1, one second before and after each limit; every row of section 3; an upload held open across the 40 s; an owner's request over a friend's; a plain check from a second tab leaves a request and its 40 s, `done` takes it back; `done` in a save with someone waiting; a clock set an hour on; a check and a save while an account is deleted; `force` with an old `baseRev`; each mark, new and already there; `cities: 5`, a far `at`, a level no game has, `channel` and `origin` in a friend's facts; the list changed mid-turn, with the owner holding too, and the holder taken off and put back; a failed write changes nothing, stopping too; old `PUT` with and without `force` while shared, after stopping and with the switch off; space, uploads, name, `used` and device ids; names for owner, friend, stranger and blocked; no access gives the unknown map's bytes.
**Landing 2, earlier versions**: five turns and a sixth; two saves by one person keep none; a full account, for a friend's save, the owner's and going back; going back from a level no game has, twice, with the pin on the kept version, and with a page still waiting on its `upload` (`moved`); the clean-up and the scan; byte counts against the files on disk; an unshared game's index stays byte for byte as today.
Two landings, one server deploy. The second changes how everyone's backups are made, so it gets its own review. Each: `go vet`, `go test` with the switch off and on. Expected results that change: `TestSharedFriendCannotWrite` (`PUT` on a save is no longer 405), `TestSharedFiles` (version 2 is read, 3 isn't), `TestSharedFileShape` (version 2 is written), `TestTwEveryRouteIsRateLimited`, and in `TestSharedWholeWay` the owner plays on with the turn. About 30 minutes and 20 for an Opus agent, each with a review of 15 by another model that hunts for an order of calls that overwrites a version its sender never loaded. **What the player will see**: nothing, the switch is off. No strings, goals or track rules touched. Deletes: none.

## Production files
None in the maps repo. In `C:/Users/anita/projects/shonei-server-shared/`:
- Landing 1: `trainworld_turn.go` (new), `trainworld_shared.go`, `trainworld_games.go`, `trainworld_savecheck.go`, `trainworld.go`, `docs/trainworld-api.md`, `CLAUDE.md`, and the tests named above
- Landing 2: `trainworld_games.go` (`backupsAfter`, `storeGameLocked`), `trainworld_turn.go` (`back`), `trainworld.go`, the tests, `docs/trainworld-api.md`
