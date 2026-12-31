# T-5138 A2 plan: whose turn it is, and saving with it

Written 12-31 against shonei-server `a4b2ee0` and maps master `cb898d80c`. Nothing was built or run. Builds on `T-5138-A1-plan.md`, on the same branch and in the same folder (its section 5), under the same switch. Server only.

**Invariant: a shared map is saved only by the page that holds the current turn number, on top of the newest version. Anything else is refused and changes nothing.**
So the server never overwrites someone's work. What is refused is still in that person's browser and becomes their own copy. Nothing simpler works: the version number alone would let two people take turns overwriting each other, and the turn alone would let a page that never loaded the newest version save over it.

## 1. The rule, as one function

The design has three calls (`check`, `take`, `release`). One is enough: **`POST /trainworld/shared/<map>/check`** `{device, n, edited, want, done}`.
`turnStep(turn, live, who, request, now)` is a pure function that gives the next state and the answer, so every row below is a table test.

**On disk**, in the map's record: `turn: {n, account, device}`. No account means nobody is building. `n` only goes up.
**In memory**: when the holder was last seen and last changed something, one waiting request, and the newest version's number, time and saver.

| The page sends | Case | Result |
|---|---|---|
| any check | it holds the turn: same account, device and `n` | seen now; with `edited`, changed now |
| `done` | it holds the turn | nobody holds it |
| `want` | nobody holds it; or the holder wasn't seen for 3 minutes; or it is the same account and device (a reload) | **yours**: `n` goes up by one, and the answer carries the newest version's number |
| `want` | I am the owner; or the holder is me on another device; or the holder changed nothing for 10 minutes | **coming**: the holder's next check says so. 40 s after this began it is **yours** |
| `want` | anyone else | **asked**: the holder sees it and decides |

- A page that wants the turn repeats `want` every 5 s. A request not repeated for 60 s is dropped, so there is no "cancel" and a restart needs no repair.
- One request waits at a time. "Coming" pushes out "asked"; otherwise the first stays. The 40 s start when it became "coming", so a holder always gets that notice.
- **Hand over** is upload, wait for the answer, then `done`. The asker's next `want` gets the turn.
- Every turn change is made under `gamesMu`, and so is every save. A save is therefore wholly before a take, whose answer then names it, or refused.
- All times are the server's, kept as Go times, so a corrected server clock doesn't end a turn. A change of `n` is on disk before it is answered. If the write fails nothing changed: 503, and the page asks again.

**The answer**: `{rev, savedAt, by, turn: {mine, n, who, since}, wanted: {who, now}, want}`. `n` and `wanted` go only to the holder. The version comes from memory, read once from the owner's index.

## 2. Saving

**`PUT /trainworld/shared/<map>/save`**: today's multipart body, with `n` in `meta`. In order: `sharedAccess`; read the body; the save check; `sharedAccess` again (an upload can take minutes); `gamesMu`; the record still exists; the turn; `storeGameLocked` on the owner's account.
- Not the current turn: 409 `elsewhere`. `force` is ignored.
- `baseRev` isn't the newest: 409 `moved` with `rev` and `mine`. `mine` is true when the newest version was saved under this same `n`: the page's own upload whose answer was lost. Then it may send again. When false it must never retry.
- `newer`, `damaged` and `too-big` as today. A holder not seen for 3 minutes whose turn nobody took may still save. A save counts as being seen.

**`storeGameLocked`** gets one optional part in `twStoreOpts` for a shared save, holding `n`, the sender's account and their Friends id. With it:
- the version rule above replaces the writer and `force` rule, and a game that isn't there is `gone`, never created;
- space counts for the owner, the day's uploads for the sender; a friend's save keeps the game's name, since a friend may not rename;
- the stored `writer` is the device only when the owner saves, else the word `friend`, which no device can match, so the owner's list never carries a friend's device id;
- `twGameMeta` gains `by` (a Friends id) and `turn` (the number); `used` is left out of a friend's answer, and `full` says the owner's account is full.

**Old routes**: while a map is shared, `PUT /trainworld/games/<id>` is always 409 `elsewhere`, `force` or not. An old tab then stops autosaving and says so (`giveWay`). `claim` is unchanged: it only marks a device, and a refusal there is swallowed by old builds. Reads and delete stay. If `shared.json` can't be read, or the switch is off, the old route works as today.

**The list and the turn**: a holder who is taken off or leaves loses the turn; stopping sharing deletes the record. Account deletion takes the record out before the games folder, so a save under way can't bring the folder back. After an ended friendship the turn runs out by itself in 3 minutes, and their saves are `gone` at once.

## 3. Every way a turn can break

Bob is a friend, Alice the owner. "Own copy" is a separate game in Bob's account. Nothing is ever merged, so work in an own copy has to be built again by hand.

| What happens | Server | Bob sees and keeps | Alice sees and keeps |
|---|---|---|---|
| Bob's laptop sleeps with unsent changes; nobody takes the turn | still his, same `n` | wakes, uploads, keeps all | "nobody is building" after 3 minutes, then his version |
| The same, Alice took it and saved | his save: `elsewhere` | a notice; his unsent changes (up to 2 minutes of building, or all since he lost the network) become his own copy; the map shows Alice's version | her version, untouched |
| The same, Alice took it, saved nothing and let go | version unchanged | his page asks, gets the turn and uploads. Keeps all. While she still holds it his changes wait in his browser, and become his own copy if she saves | his version |
| Two tabs in one browser | the later `want` gets a new `n` | the first tab turns to watching. The browser's lock on a saved game already stops both opening one slot; A4 must keep one slot a map | nothing |
| Same person, two computers | "coming": the first uploads and lets go | the second loads the newest and builds. All kept | nothing |
| Alice takes over while Bob's upload runs, and it arrives within 40 s | stored, then she gets the turn | all kept | loads the version with his last work |
| It arrives after 40 s (6 MB on a slow line) | refused whole | his last changes become his own copy | the version before that upload |
| Bob's network is cut during a hand-over | 40 s, then the turn passes | as asleep: own copy if anything was unsent | the last version that arrived |
| The server restarts | the turn is on disk; the holder counts as just seen; requests are repeated within 5 s | keeps building; a cut upload goes again under the same `n` | waits up to 40 s more |
| An upload is stored but its answer is lost | `moved`, `mine: true` | sends again, keeps all | an extra version, no loss |
| Bob's computer clock is wrong | not used: turns go by the server's clock, conflicts by version number | nothing | nothing |
| Alice removes Bob, or they stop being friends, mid-turn | 404 `gone` | unsent changes become his own copy, the map leaves his list | the last version that arrived |
| Alice deletes the map or her account | 404 `gone` | the same | the map is gone |
| Alice has the map open in an old tab | old `PUT` refused | nothing | that tab says the game is open on another device; its changes stay in that browser, or become a separate version once the map moves on |
| Bob closes the tab with changes unsent | the turn runs out in 3 minutes | sent at his next visit if the map hasn't moved on, else his own copy | "nobody is building" after 3 minutes |

**What A5 must do, or work is lost in spite of this**
1. On a shared map never use `editedThere`, and never retry `moved` unless `mine`. Today's `upload` retries every `moved` on the newer number, which would overwrite Alice.
2. Load the newest version before the first edit when the turn's answer names another number.
3. Send `done` only after the upload's answer; closing with unsent changes sends none. Store `n` with the slot, one slot per map.
4. Check in at once after waking, and from a thread that keeps running while trips calculate. **Measure this on the big save**: over 3 minutes of silence gives the turn away.

## 4. Left out, and what it costs

| Left out | Cost |
|---|---|
| The list of who has the map open (`here`) | The owner can't see who is watching. Building at the same time would add it later |
| A reserved turn for the person who asked | A third friend opening the map in those 5 s gets it first. Rare with 5 people |
| "Keep building" telling the asker no | They go on seeing "asked" |
| Waiting longer than 40 s for a running upload | The slow line row above: an own copy, no loss |
| Separate `take` and `release` calls; renaming without the turn | None; the owner takes the turn first |

Not cut: the turn on disk. In memory only, a restart would start `n` again, and an old page's number could match. A3 must be in before the switch goes on: until then a friend's bad hour alone can push out the older copy.

## 5. Privacy

- Someone on the map can learn: whether **someone is building right now**, since when, when it was last saved, and by whom. That is the only sign of being online. Who is watching is never told, and the holder learns of a waiting person only when they press the button.
- **Names**: `who` and `by` carry a name only when that person is my friend or me (`relation`), else they are empty and the page says "another player". So two friends of Alice who are strangers, or have blocked each other, don't learn each other's names. The owner sees the name of everyone still on the list.
- No account id, device id, or space used in any answer. No access: the same 404 bytes as an unknown map, on both calls, decided before the body is read.

## 6. Load and disk (estimates from the code and the sizes in the notes, not measured)

Assumed: everyone has a shared map open all day, half build, a save every 2 minutes, watchers load one every 10. Typical save 111 KB, big 1 MB.

| | 100 people | 1,000 people |
|---|---|---|
| Check-ins (800 bytes) | 5 a second | 50 a second; about 1% of a core, as each one counts up to 5,000 Community shares for the friend facts |
| Saves in | 0.4 a second | 4 a second. The same people playing alone would send more, since watchers send none |
| Traffic out a month: check-ins + downloads | 10 + 24 GB | 104 + 240 GB; with big saves only, 104 GB + 2.2 TB |
| Turn changes written | under 1 a second | about 1 a second, a 0.2 MB file |
| Memory, new disk | 10 KB, 40 KB | 100 KB, 0.4 MB. No copies of saves until A3 |

The plan has 1 TB out a month and was heading for 410 GB on 12-27. **Traffic is what runs out first**: 1,000 people day and night add about 340 GB, past our 500 GB warning line, and big maps far more. If it grows, watchers can check once a minute (A5's number).
For A3: 5 turn copies on 500 maps are 0.3 GB typical, 2.5 GB big, 15 GB at the 6 MB limit, of 40 GB for everyone.

## What the player will see

Nothing: the switch is off and no game calls this. No strings, no changelog item. Edit time, goals and track rules: untouched, 0 rows. **Derived state**: the newest version's number, time and saver in memory. Only the shared save writes it while a map is shared; a restart reads it again.

## Tests, `trainworld_turn_test.go` (new)

1. `TestTurnRule`: every row of section 1 on `turnStep`, each limit one second before and after; "coming" pushes out "asked"; an ask that turns into "coming" starts its own 40 s.
2. `TestTurnAsleep`: the three sleeping rows. `TestTurnTwoTabs`: the first tab's save is refused. `TestTurnFailedWrite`: a take that can't be written changes nothing.
3. `TestTurnTakenDuringUpload`: a body held open by the test. Finished before 40 s, the take's answer names it; after, 409 and no file left (`gameFiles`).
4. `TestTurnRestart`: a new server on the same folder. Same `n` saves, the holder isn't timed out, a waiting request comes back by repeating.
5. `TestTurnSave`: old `n`, no turn, `force`, an old `baseRev` with `mine` true and false. Nothing is written on a refusal.
6. `TestTurnOldRoutes`: old `PUT` with and without `force` is refused, `claim` works, both as before after sharing stops, with the switch off, and with `shared.json` unreadable.
7. `TestTurnSaveCounts`: space to the owner, uploads to the sender, the name kept, no `used` for a friend, `writer` never a friend's device.
8. `TestTurnEnds`: taken off, left, unfriended, map deleted, account deleted during an upload. The deleted owner's folder doesn't come back.
9. `TestTurnNames`: owner, friend, a friend's friend, someone blocked. No account or device id in any answer; no access gives the unknown map's bytes.

Expected results that change: A1's `TestSharedFriendCannotWrite` (the map's save `PUT` is no longer 405), and `TestTwEveryRouteIsRateLimited` (one path, two calls, `+12` to `+13`). `TestTwGamesConflicts` and `TestTwOlderBuildNeverWritesOverNewer` pass unchanged.

## Done when

`go vet ./...`, `go test ./...` and `go test -race -run "TestTurn|TestShared" .` pass in the branch's folder (skip `-race`, and say so, if it needs a C compiler this PC lacks), `gofmt -l .` prints nothing, and a second model has tried to find an order of calls that overwrites a version its sender never loaded.

## Server files

All under `C:/Users/anita/projects/shonei-server-shared/`:
- `trainworld_turn.go` (new): `twTurn`, `twTurnLive`, `turnStep`, `sharedNameFor`, `handleSharedCheck`, `handleSharedStore`
- `trainworld_turn_test.go` (new)
- `trainworld_shared.go`: `twSharedMap`, `handleSharedPut`, `handleSharedLeave`, `deleteAccount`, `registerTwSharedRoutes` (check 120/min, 60 at once; save 30/min, 20 at once)
- `trainworld_games.go`: `twGameMeta`, `twPutMeta`, `twStoreOpts`, `storeGameLocked`, `handleGamePut`, the comment at the top
- `trainworld.go`: `twRoutes`; `trainworld_test.go`: `TestTwEveryRouteIsRateLimited`; `trainworld_shared_test.go`; `docs/trainworld-api.md`, `CLAUDE.md`

## Production files

None in the maps repo; started by hand, as A1. Deletes: none.

## Time and builder

About 30 minutes for an Opus agent, the one that built A1 if it is still there, then 15 for the review by another model. Basis: Friends' server part is logged at 17 minutes; this is smaller, but its tests are harder.

VERDICT: simplest

## After the check (orchestrator, 12-31; overrides the text above)

From `T-5138-A-check.md`:
- **A turn has a random id, not a number.** With a number, stopping and sharing again starts at 1, and a page that still says turn 1 could overwrite the friend's version (a restored
  `shared.json` does the same). Test: share, save, stop, share, stale save is refused.
- **Row added, shared to not shared:** stopping sets `writer` to a word no device matches, so the owner's old pages can't send again blindly. Test it. A5 settles a formerly shared
  slot by version, never by two computers' clocks.
- **Rows added, no loss:** a friend deleting their account mid-turn loses place and turn in one change; a save refused as `full`, `daily`, `too-big` or `newer` ends as an own copy;
  after a reload before the answer, compare `rec.sent` as today, so no needless copy.
- The old-tab row is partly wrong: a forced write that gets `elsewhere` in `openOnAccount` or `settleSlot` tells the player nothing. The game half (A5) mends it before the switch goes on.
- `handleSharedCheck` follows A1's lock rule; the plan's in-memory turn state is guarded by `shared.mu` (say so in the code).
- `by` and `turn` are `omitempty`: with the switch off every player's list and index stay byte for byte as today.
- A friend's damaged upload stores no device id in the owner's quarantine record.
- **Done when, added:** the whole suite also passes once with the switch on.
