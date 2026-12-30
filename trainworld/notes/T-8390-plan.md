# A planned station no longer recounts the network's money

**Call made mid-build, 12-29 22:22 (orchestrator, to t8390):** The baseline is good enough, no repeat: each of the seven edits made one new object, which is what the plan needs to be true ("stop if fewer than 7" is about the fault not being there). The eighth came from the interruption. Write that into the note and go on with the plan's steps. Then the plan's tests, typecheck and gates, and the same count once on your tree at the end: planned stations off built track make no new money figures; one that does change the money (on built track, or bought) still does. If cores don't come within ten minutes for that last game run: Code written, with it under Left.

**Call made mid-build, 12-29 22:35 (orchestrator, to t8390):** The cause and the way out are in trainworld/notes/T-8390-diagnosis.md (Neon); the rest of the draft passes its review. Two changes: 1. No gameStamp and no effect at module level: they close the circle clockSaves > memoryCheck > demandClient > clockClient > money, which would also break the app at the next change of import order. Instead export forgetMoneyWorld() from money.ts and call it in workers/clockClient.ts beside this.forgetSent() (case "loaded"), as demandFeed's forget() does. 2. A restarted worker can give the same version number: compare with <= when it is another view. A test row for it. Then the test, typecheck, gates, and the count in the game as the last note said, or under Left if cores don't come within ten minutes.

T-8333, package L. For a big save, mostly with Track display on Profit. One production file, about 20 lines. Sonnet, about 30 minutes. No plan M: see the end.

## Measured (Anita's recording of 12-29, a build from before T-8312 and T-8338)
- The page needs a middle value of 129 ms to take in a placed station (22 of 22, 101 to 157) and 126 ms for a removed one (3 of 3). For drawn track it is 33 ms, counting only the 45 of 105 that took over 30 ms.
- So a station costs about 95 ms more, 2.4 s over the recording. By the order of the edits, nearly all of these stations were placed while drawing planned track.
- One run of `stretchMoneyOf` (game/stretchMoney.ts) took 55 to 138 ms on her save (T-8338's replays). In the profiles of placing track it does not run when a state is taken in.

## From the code, on today's master
`moneyWorld` (game/money.ts) keeps the last world while `sameShape` holds. `sameShape` compares the number of stations and every station, so a planned station that no line stops at gives a new `moneyWorld`. Then fare income (every kind of day), the region shares and, in Profit, `stretchMoney` are worked out again. None of their figures can change.
T-8338 holds back trip results only. A new network still recounts at once.

## Inferred
- That the 95 ms is this recount. The recorder stores neither the function nor the coloring; there is no profile of placing a station. Size, regularity and the other edits that change the shape (moveNode 154, constructLine 133, toggleStop 292) fit.
- The other candidate, the whole search grid (88 ms), was built once per cell size, not at every station, and T-8312 removed it.
- Outside Profit the gain is smaller and unknown.

## Rule
`sameShape` compares only the stations that count: built, or a stop of any line in that world, or on built track. The last means a node with `builtPorts > 0`, or an `anchor` whose edge is built (`edgesById`): there even a planned station cuts a Profit stretch today, and that stays.
- Each world is filtered by its own lines, nodes and edges, then the two lists are compared as now, in order. Skip the filter when both worlds have the same stations array, lines array, nodes and edges. Keep the last filtered list for the held world.
- A world with a lower `version` than the held one always replaces it (another game was opened). Without this, two games with only uncounted stations would look the same, and `moneyCaughtUp` would wait for the old game's version.
- Nothing else changes: lines, stop positions, bus lines and the memos below stay as they are.

## Orders of events that could leave something uncounted, each a test
1. Planned station placed, then a line stops at it: new `moneyWorld`, and it holds the station.
2. Planned station placed, then built with no line: new one.
3. Two planned stations placed, one removed, the other moved: the same object throughout.
4. Planned station on built track, once at a node and once in the middle of a piece: new one each time, and again when it is moved or removed.
5. Planned station on planned track, then that track is built while the station stays planned: new one.
6. A line drops its stop at a planned station, then the station is moved: new at the first, the same at the second.
7. Another game with a lower version, both with only planned stations: new one.
8. For 1 to 6, `incomeFor` on the held world equals `incomeFor` on the live one, with one running line and riders.

## Tests and commands (no save needed)
- New `game/money.test.ts` on small hand-made worlds, after `moneyRules.test.ts`; its comment cites docs/ui-map.md "Track display". `npm run test:ts --prefix trainworld/app src/game/money.test.ts`, and `npm run check --prefix trainworld/app`.
- One game run on any city with one running line, Profit on, riders worked out: draw planned track away from the line, place 5 stations on it, remove 2. Count the distinct objects `stretchMoney` gives. **First without the change:** if it isn't 7 new ones there, stop and report, because the cause is then wrong.
- App logic only: no `edit-work.mjs`, no timed run. How many ms it saves on her save is for the orchestrator's next recording.

## Done when
The same steps give 0 new objects, then constructing one of the stations gives at least 1, and the colors equal those after a reload.

## Why there is no plan M
- **Dash and traffic marks of every segment** (`fullAttr`, rendererStrokes.ts) is the next largest I can name: 10 to 13 ms of each new network, plus 23 to 43 ms in slices of about 9. That alone is no freeze, and the file is T-8363's. Look again once that has landed.
- **The other large parts** are landed (T-8310, T-8312, T-8334, T-8335, T-8338), planned (T-8339, T-8363, T-8380, T-8381) or in files held by T-3418 and T-8350. What remains is spread thin or has no known cause. A new recording on a build with these will show more than this one.

## After the check (this wins over the steps)
From `T-8390-check.md` (pass with fixes):
- **Another game opens:** `version` never goes back on master, so it can't tell. Watch `gameStamp` (`clockSaves.ts`, set before the new game's first world; the same pattern as `modesHeld.ts`) and take the first new world after it moves. The lower `version` stays only as a fallback. Test 7 covers it with two games that have only uncounted stations.
- **A stop of any line** means `runsOf(l.stops, w.lineStats[l.id])` (`lineRuns.ts`), so a stop made only on the way back counts. One more test: a planned station that only the way back stops at.
- `edgesById(w)` is asked only when an unbuilt station no line stops at has an anchor.
- Count the recounts first, as the plan says; fewer than 7 on master: stop and report.

## Production files
- `trainworld/app/src/game/money.ts`
- `trainworld/app/src/game/money.test.ts`
