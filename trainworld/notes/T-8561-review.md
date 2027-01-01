# T-8561 review: shared maps, server part one (commit `204ff3c`, branch `tw-shared-maps`)

Reviewed 2027-01-01, read only, from the code before the builder's note. Nothing there was changed. Line numbers are in `trainworld_shared.go`
unless another file is named. `go vet ./...` clean, `go test ./...` passes (67 s). I also ran the `TestShared*` and `TestFriend*` tests a second
time to see each name: all pass. No race run (no C compiler here). Everything below is read from the code; no finding was reproduced by running it.

## Who can read a save, or learn that a map exists: nothing found
- Both ways to a save or a row, `sharedAccess` (262) and `sharedView` (362), need: the record, me on its list, friends in both directions, and a date not older than
  the friendship. Unfriending, a block and friends off delete the yeses (`part`); a ban or a deleted account makes `relation` answer none.
- A new friendship always has a newer date: both yeses are deleted together, and asking again while friends doesn't touch them (`twFriendAsk`).
- A request caught between two states takes its time before reading the words (239), so it can't give an old place a newer date than a new friendship.
- No access, a deleted game, an invented id and a malformed id get the same status, headers and body. `broken`, `off`, `banned` don't depend on the map.
  A wrong method is 405 before any lookup. Ids are 12 random characters of 32.
- A friend can't write: no write route, and `/trainworld/games/<id>` takes the account from the caller's own token.

## Losing or corrupting a save, the index or shared.json: nothing found that touches a save or an index
- The new code never writes a save or an index. `shared.json` is written to a temp file, synced, renamed, and published in memory only after that.
- Lock order holds: `gamesMu` then `shared.mu`; nothing under either asks noritetsu. `deleteAccount` takes `shared.mu` and lets go before `gamesMu`.

## Findings, all low, none blocks
1. **A dead record can hold one of a friend's 20 places** (168-184, 424, 556). `games/` is on its own volume and `shared.json` on the system disk. If that disk is full when a
   shared game is deleted, the index write works and the list write doesn't; a restart before the next list write brings the record back. It opens nothing and is in no
   list, but the limit counts it (522), and neither side can remove it: the owner gets `no-game`, the friend `gone`. It ends with the friendship or the account.
   Fix: stop and leave don't need the game to exist, so let them skip that check. A friend would still need the map id. Fine to leave as it is.
2. **A file from a later version is read as version 1** (97-111). Part two adds `turn` to each record. If the server is then rolled back to this build, the first list
   change drops every turn, and its number `n` must only go up. The same gap takes `{}` or `null` for an empty store and overwrites it. Fix: one line,
   `V != 1` counts as unreadable, and part two writes 2. It only helps if it is in this build, so do it now if part one can go live before part two.
3. **The whole list wins, also from an old page** (478). Bob leaves, or the owner takes him off on their phone; the owner's other tab, still showing Bob, adds Cat: Bob is back on.
   The plan accepts this and the owner did send it. Fix in the game's half (A4): read the list again when the window opens.
4. **A failed game deletion still ends the sharing** (`trainworld_games.go:1334`). If the index write fails, the player is told "could not delete" and the game stays, unshared.
   This is the plan's chosen order and the safe side. Sharing again gives a new map id. No fix.
5. **A deleted account's id can stay in the file**: a crash between a list write and `settleShared` (472), or a failed write and then a restart. It opens nothing. Friends has the
   same gap. No clean-up at start, please: with a missing accounts file it would empty every list. Soften "a deleted account goes from every list" in the API doc.
6. **The map's name reaches friends unfiltered** (367), while Community titles and player names are filtered. The first plan sent a refused name empty; the A1 plan
   doesn't mention it and the builder says so. The save carries the name too, so I'd leave it.

## With the switch off
Same as today: config has the same bytes, both delete hooks find nothing and return before writing, and `friendRefused` keeps `friendCaller`'s order and answers. What
differs: one start log line, `shared.json` is read at start, and the new addresses answer a JSON 404 (429 past the limit) instead of Go's plain one.

## Deletion and limits
- Game and account deletion both take the record out, also with the switch off. A restored game has a new id, so it isn't shared.
- 5 people, 20 maps, 4 KB body and the rates are enforced. 20 can be passed by one in a race (the builder says so), or by more when a banned owner is let back in.
- `CLAUDE.md:267` in the server repo still gives the old limits (4 MB a save, 128 MB an account, 16 GB). The API doc was corrected, this wasn't.

## Tests that prove less than they seem to
7. `TestSharedOff` tries deletes with a filled file and with no store. The state a deploy really starts in, switch off and no file, isn't tried. Add: delete a game
   and an account, then `shared.json` must not exist.
8. `TestSharedAtOnce` ignores every answer, so it would pass if each share were refused. Count the 200s for share and save and want at least one of each.
9. `TestSharedNeverAsksNoritetsuUnderGamesMu` watches the clock, not noritetsu. A new `accountGone` under `gamesMu` with no clock read beside it passes it.

## More complex than needed
- `twSharedCant` (55) is `twFriendCantAdd` word for word: use that one.
- `sharedAccess` returns three values where two do: the refusal already says none, and `m.Owner == me` says owner. Keep it if part two uses the word.
- The rest earns its place. The second JSON store is a planned copy of Friends'.

VERDICT: PASS
