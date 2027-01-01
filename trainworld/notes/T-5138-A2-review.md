# T-5138 A2, landing 1: review of `9ab9cf2` (branch `tw-shared-maps`, shonei-server)
By reading, 2027-01-01. Files are the server's unless a path says otherwise. `go vet` is clean. The Shared and Turn tests pass with
the switch off; the games, save check and latch tests pass with it on. F1 and F2 were not run, they come from the code.

**F1. A second tab on the same device stops the owner from getting the turn.** `trainworld_turn.go:118-123`: a check without `want`
withdraws the request of the same account and device. The device id is one per browser profile (`app/src/game/account.ts:96-97`), so
the server can't tell two tabs apart. Alice waits in one tab and has the map open in another: that tab's plain check every 20 s
clears the request, the first tab asks again within 5 s, and the 40 s start over each time. If Bob's page checks in but doesn't
hand over, Alice waits until Bob is unseen for 3 minutes. If it does hand over, it may see the request a check or two late. A friend's
request goes on and off in the same way. This came from my own remark in the plan check, and the plan (line 16) says "that page".
Fix: withdraw only when the one who waits says so, for example `done: true` from someone without the turn. A closed tab's request
still lapses after 60 s. The test row at `trainworld_turn_test.go:179` changes with it, and so does the plan's line 16.

**F2. An altered page can get past the copy mark and take the owner's game off the leaderboards for good.**
`trainworld_savecheck.go:79-85` reads `lineage` into a struct, and Go matches a struct's field names in any case, the last one winning.
`"lineage":{"hops":[{"share":"abcd1234"}],"Hops":[]}` has no hops for the server and one for the game (`saveFile.ts cleanLineage`),
so the owner's page opens a copy and sends the latch. Fix: read `lineage` into a `map[string]json.RawMessage` and take `hops` from it,
as the header's other fields already are. One more row in `TestTurnMarks`.

**Small, no need to wait for them**
- `trainworld_turn.go:162-196`: `step` asks `mayOpen` about the holder and whoever waits, never about the asker. An account deleted
  between `lockShared`'s look and `gamesMu` can be written back into `shared.json` as the turn (account and device id), after
  `trainworld_shared.go:228` took it out. It can't save, and the next to ask replaces it. One line: refuse when `!mayOpen(m, ask.account)`.
- `friendFactsOf` can make facts several times larger than what was sent (escaped characters). Bounded by the request's limit.

**Looked for and not found**
- Two people who can both save: the turn is checked, the save stored and the turn changed under one hold of `gamesMu`; `baseRev` is always compared.
- Locks: `gamesMu`, then `shared.mu`, never back. Noritetsu is asked before `gamesMu`. The newest save is unpacked for its marks outside
  the locks. Under both locks only `shared.json` (small) is written.
- Switch off: `isShared` is false at once, the routes answer 404, the new index fields are left out when empty, `Marks` is never stored.
- File version 2: version 1 is read. A server from part one refuses version 2, so sharing stops there and no file is lost; master's has no
  shared maps. An older server drops `by` and `upload` at its next index write; at worst the page makes a needless copy.
- Facts: types are checked by exact name, and the card skips cities it doesn't know (`app/src/ui/SavesPanel.tsx`).

**`trainworld_latch.go` reads `copy`, not `lineage.hops`: no fault today.** The game writes `copy` beside `lineage` in every save of a copy
(`app/src/workers/clockSaveOpen.ts:55`) and when a shared game is opened (`app/src/game/sharedSave.ts:161-165`), so it isn't only in older
saves, as the builder's note says. `T-3413.md` planned to drop it, which would make this real. Even then only Anita's own list of latched
games would call a right latch wrong; players would notice nothing.

VERDICT: FIX 2

# Part two: `80e31b0` and `1171fe8` (turn copies, going back)
By reading, 2027-01-01; F1 and F2 were not run. `go vet` is clean and the turn, shared, games, save check and clean-up tests pass with the switch off; the turn, games and clean-up ones also with it on. Someone was editing that
folder by then (the A4 server step, 5 files), so this was the commit plus their changes. Line numbers are those of the commit.
The three fixes in `80e31b0` are right: `done` takes a request back, `hops` is read by exact name, and `step` asks about the asker.
**F1. The owner's own last version can go while only friends play.** Alice saves and leaves. Two ways:
- The map changes hands six times between her, Bob and Cat (`withTurnCopy`, `trainworld_games.go:244`). That takes minutes if they mean it (or one friend with two accounts), a week of evenings if they don't. What
  is left of hers is an ordinary backup, up to about a day older, or none for a young game: a version kept as a turn copy is never offered to those (`:1205`).
- Alice is away for a month and Bob saves. `oldBackups` (`trainworld_expire.go:100`) counts 30 days from when a version was saved, so hers goes a day after Bob's save (with `TRAINWORLD_EXPIRE=on`).

Fix, one rule: the newest turn copy with an empty `by` always stays. It comes on top of the last five when it isn't among them, `oldBackups` skips it while the newest version is a friend's, and
`dropTurnCopy` takes it last (today a full account drops her good version before the wrecked one it just kept). Tests: six passes without the owner; 31 days away.

**F2. After sharing stops, most turn copies can't be reached.** Stopping is what an owner does first after a friend wrecks a map, and then `back` is gone (no map). `GET .../backups/<k>` takes 0 to 3
only (`trainworld_games.go:845`), so with three ordinary backups just the newest turn copy is left. The rest stay on disk and count for space, and only sharing again gets them back. The same when the switch is turned off.
Fix: let the route take every place in the list (a game never shared has no more places, so still 404). `fetchBackup` in the game (`cloud.ts:216`) asks for 0 to 3 too: for A7.

**The four calls**
- Pinned copy: right, it is the only good one when the newest can't be vouched for. Name, picture and facts: fine, the next save puts them right. Forced save after stopping: right.
- Five by turn: keep it, plus the owner's last (F1). That is at most one more file a game, 6 MB of her 256. One per person costs about the same but loses her good version once she opens a wrecked map and
  saves. One per day loses the turns within a day, and Anita settled "before any of the last 5 turns".

**Looked for and not found**
- Space: each file is counted once, also when the pinned copy is gone back to; going back adds nothing. A friend's save with no room for her version is refused, and her own save of that map makes room.
  Another game of hers can be `full` because of turn copies; the plan chose that, and they are few.
- Going back while someone saves: both looks are under `gamesMu` and need the turn; a save of hers between them is kept as a turn copy, and a version gone meanwhile is `no-rev`.
- Not shared, or switch off: `by` is empty on both sides, so the old rules run as before; new fields are left out when empty.

VERDICT: FIX 2
