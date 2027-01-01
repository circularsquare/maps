# T-8714 plan: four small mends from the 0.6 release review

Plan, 2027-01-01, read on master 94ddf5989. Nothing was run. [R] = read in the code, [E] = estimate. Findings are numbered as in `release-review-0.6.md`, second half.
One landing. Built: 7, 8, 9, 10. Closed: 5, 11. Number 4 is true but needs a decision on what the signs show, so it gets a task of its own (below).

## Rule for each mend
- **7. What is open for an account closes when nobody is signed in.** True [R]: `ShareDialog` opens only for someone signed in, but stays when the session ends in another tab or by a dead token, and then says "Open a saved game to share it".
  Mend: the `accountId` effect in `community.ts` that already empties the shares also closes `shareAsk` when the id is empty. Changing to another account leaves it open, as now.
- **8. An answer asked for under another account is dropped, and nobody is an account too.** True [R]: `accountId`'s own comment says so, but `api` compares only when the request had a session. A board asked for signed out and answered after signing in is kept as fresh for a minute, without the player's row.
  Mend: `api` remembers `accountId` at the start and compares it always, with today's exceptions (`auth: false`, `anyAccount`). `fetchBoards` already asks again after "moved". Signing in itself is `auth: false`, and sending feedback is `anyAccount`, so neither is refused.
- **9. A cable goes on from the one open end its station has.** True [R]: the rule is in `docs/ui-building.md` "Drawing cable" (the side the cable goes to decides only if both ends qualify). `openEnd` in `cableStart.ts` keeps it for a click. With Shift, or with the setting that keeps placing on, the next part starts at the station itself (`route_next`), and `branch_end` in `wasm/draw.rs` picks the side by direction alone, so a part that bends back by more than 90 degrees runs into the cable just laid and is refused.
  Mend: in `branch_end`'s case for a station standing on its piece, where the piece is a cable and exactly one of its two ends is loose, go toward that end. Both or neither loose: as now.
- **10. The platforms clicked at a station keep their look until every click there is answered.** True [R]: `guessPlat` counts waiting clicks per platform, but `settlePlatform` takes one off every platform of the station, so the first answer also ends the wait of the second click. Edits on a big save take long enough to see it.
  Mend: one count of waiting clicks per line and station, raised by `guessPlat`, lowered by `settlePlatform`. The guesses there go only once it is 0 and the platforms asked after that are in. This replaces the count per platform.

## Closed
- **5. Schedule window after switching saves.** No player can meet it. Opening another save reloads the page (`switchGame`, `switchNow`, `reloadIntoGame` in `clockSaves.ts`), so the window and its last answer go. The one swap inside a page, the account's newer copy of the same game (`slots.ts`), has the same game's lines, and the new timetable comes with the next answer.
- **11. Weekend-only lines the update stops aren't named.** True, too rare: it takes a 0.5 save, last played Tuesday to Friday, opened for the first time, with a weekend-only line that the update stops. 1 running line in 27,637 was stopped at all. Saves from 0.6 on list what ran.

## Number 4, its own task
True [R]. `TurnEnd::at` (`wasm/platforms.rs`) finds an end where trains turn at the station, or go past and stop on the way back. Where they stop on the way out and turn beyond, with no platforms picked, it finds none: no turn back signs at a Terminal, though `docs/ui-building.md` promises them, and no click makes the trains turn there. A line with its crossover past the last station is like that.
It isn't the 20 minutes of the review. In the case that works, the stop's arrow is lit on the other side of the signs. Here the platform trains stop at is on the signs' own side, so its sign would show unlit and nothing at the stop would be lit. What that button shows and what a click on it does has to be settled first (R93).

Proposed:
- Title: Turn back signs at a Terminal whose trains turn past it
- Context: Release review 0.6, second half, can wait 4; `notes/T-8714-plan.md` "Number 4". Trains that stop on the way out and turn beyond a Terminal get no signs.
- Goal: At a Terminal where trains stop on the way out and turn farther on, the signs show, the platform they stop at is still recognisable, and a click on a sign turns them there.

## What the player will see
The Share window closes when you are signed out. The leaderboard has your row right after signing in. A cable drawn in one go can bend back at a station. Two quick clicks on platforms both stay lit. Nothing else changes and no text is added. Not asked for: nothing.

## Readers
| Thing | Places |
|---|---|
| `shareAsk` | `community.ts:59, 279, 296`; `Community.tsx:440, 505, 506`; `ToolNotes.tsx:414` |
| "moved" | `account.ts:161, 402`; `account.test.ts:175, 261`. The ones in `cloud.ts` and `saveFile.ts` are other things |
| signed-out requests `api` now checks | `account.ts:244, 249, 250, 251, 253, 274, 397`; `community.ts:142, 436, 493` |
| `branch_end` | its callers keep its result; only the direction it picks changes |
| `platGuess` | `stopMarkers.ts:302, 499, 546, 551, 748-754, 763-769`; `guessPlat` called at `:1561`; `settlePlatform` called at `lineTool.ts:306` |

The builder reads each of those `api` calls for what it does on "moved": nothing may show an empty error. All of them can already get it today when one account follows another.
Number 6 is T-8712's, in `Community.tsx`. This plan doesn't touch that file.

## Tests and done command
- 8: `account.test.ts`, the T-8643 block: a request asked signed out and answered after signing in is refused as "moved", and one with `anyAccount` isn't. Its stand-in for `api` (`communityPage`) gets the same rule.
- 7: same file, `communityPage`: `shareAsk` is false after the session ends, and stays true after a change of account.
- 9: `edit_table_tests.rs`, in `t7883_what_a_cable_refuses` (named by R116), where its cable goes on with more stations: from a station on open ground with one end taken, a part to a point behind it is laid from the open end. Premise in the same test: starting at that end itself is accepted for the same point. If it isn't, 9 is wrong: close it and report.
- 10: no unit test. One game run: a line ending at a Terminal, two platforms clicked at once, the second button's look read each frame until the edits settle. It never goes back. If the fault doesn't show without the mend in 2 runs, keep the mend and say so.
- Done: `npm run test:ts --prefix trainworld/app src/game/account.test.ts`, the typecheck, and `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t7883_what_a_cable_refuses`. The landing runs the rest.

## Edit time, derived state, rules
Edit time: nothing added; 9 reads two ends of one piece. Derived state: none, and 10 keeps one count where there was one per platform.
Track rule rows: 0 added, 0 removed. Goals: none further away; 9 takes a refusal away (Track 4). Stops and waypoints: 10 is about platform buttons, which waypoints don't have.
Docs: none, `ui-building.md` already says what 9 does. Changelog: one raw item for 9; the others are too small.

## Deletes
- The waiting count per platform in `platGuess`.

## Production files
trainworld/app/src/game/account.ts#api
trainworld/app/src/game/account.test.ts#*
trainworld/app/src/game/community.ts#shareAsk
trainworld/app/src/map/stopMarkers.ts#guessPlat#settlePlatform#askPlats#platGuess
trainworld/sim/src/track/wasm/draw.rs#branch_end
trainworld/sim/src/track/wasm/edit_table_tests.rs#t7883_what_a_cable_refuses

Estimate: 50 minutes [E]. Builder: Sonnet.

VERDICT: simplest
