# T-8345 · Thirteen new achievements

**Call made mid-build, 12-29 18:33 (orchestrator, to t8345):** Neon's review: trainworld/notes/T-8345-review.md in the main checkout, four fixes with file and line. Fix 1 (Tourist missed when attractions.json arrives after the trip results), fix 2 (Octuple tracks on wide-spaced tracks and before the drawn points arrive) and fix 3 (Scenic route takes ends that aren't built): as it says. Fix 4 matters most, Anita has us taking whole-network scans out of edits: the figures that walk every station, line stop or track piece are worked out once per final trip result, as the plan's table says, and never on an edit that leaves the trips as they were (a planned station, a rename, a color). Make that one rule for all of demandFiguresOf: it is keyed on the final result, not on the world; what fix 1 and 2 wait for (the attractions, the drawn points) asks for it once more when it arrives. Also: nothing of it runs in a sandbox game or for an achievement already earned, unbuilt pieces don't count toward a corridor's width, and the track pieces are walked once, not twice. A test that a rename and a planned station after a final result do no such walk, failing first. The transfers change is approved. Strings stay. Typecheck, the unit tests, gates, then report without waiting for a game; our look agent does it.

**Call made mid-build, 12-29 19:05 (orchestrator, to t8345):** Second review: trainworld/notes/T-8345-review-2.md in the main checkout. Your four fixes hold; one thing is left, its fix 2. A queued demandFigures task can read the world after a newer line edit together with the trip figures from before it, and then award One line wonder wrongly. Rule: the figures of a final result are worked out from the world that result belongs to. Take the world and complexes when the result arrives, or drop the queued task when the world has changed since, whichever is less code; the same for tracks and attractions that arrive later. One test with the review's path, failing first. Its fix 1 (Stairs world comes only with the next trip result when the fifth level isn't served) stays as it is: late, never lost. Typecheck, the unit tests, gates, then report.

One landing, after T-8343 (same strings, view and points file). Cited code is in tree t5266. Design and rules:
notes/achievements-round-2.md; Anita is fine with the names, points and hovers (12-29). No split: Octuple tracks looked like the costly
one, but the bundle and each line's tracks are already on the page.

**The rule.** Each of the thirteen is worked out from the network or from the final trip result, once per result, and kept like
every other achievement. Nothing new runs per edit except two small checks on the lines that edit changed.

## The two open questions

- **Ferry stops and cable car stations join a complex: yes, both.** A complex takes every station within 100 m, or linked by a passage, or in
  one building (`game/complexes.ts`). A ferry port is a station with `port`, a cable car station one of kind cable. A bus stop by the
  road is not a station. A bus line counts for a complex when it stops at one of its stations (the stop then has the station's id).
- **Whether running lines use all 8 tracks:** a running line's `runRows` say which track of which piece each run takes (`runTracks` in
  `map/runRows.ts`), and pieces laid side by side share `TrackEdge.bundle`, each with its own `slot` across.

## Where each figure comes from

| # | Id | Name | Figure | Looked at |
|---|---|---|---|---|
| 1 | `moneyPit` | Money pit | the lowest of the profits `profitFigures` already works out, rail and bus and ferry; the line's `lineDays` (days it has paid) must start at least two days ago | each final result and game hour |
| 2 | `scenic` | Scenic route | `st.km` over `metresBetween` the first and last stop, 20 km or more apart, no `st.loop`, not ending where it starts | per changed line, `netPartOf` |
| 3 | `tourist` | Tourist | attractions within 500 m of a served station (below) | each final result |
| 4 | `equator` | Equator | a piece of the line's path whose ends have latitudes of different sign | per changed line, `netPartOf` |
| 5 | `town` | Trains town | a zone view with `tripsPerDay` under 1M and `split.train` of 20 or more | each final result, in the loop over built cities |
| 6 | `oneSeat` | One seat ride | `railTripsPerDay` of 10M or more, transfers per trip under 0.2 | each final result |
| 7 | `everything` | Everything station | the modes of the running lines at one complex | each final result |
| 8 | `octuple` | Octuple tracks | used tracks side by side (below) | each final result |
| 9 | `cableCity` | Cable car city | `boardingsByMode` with one more mode, cable, at 6% | each final result |
| 10 | `stairs` | Stairs world | different whole levels (`Math.round(level)`) of a complex's built stations | each final result |
| 11 | `oneLine` | One line wonder | one running line of any kind in the game, and `trips` of 3M or more | each final result |
| 12 | `stationsWorld` | Stations world | served stations per region (`stationZone`) | each final result |
| 13 | `grandCentral` | Grand central | the running lines at one complex | each final result |

"Served" for 3 and 12: a built station where a running line that isn't a bus stops (train, tram, cable car, ferry). Any kind but tram,
bus, ferry and cable car is a train for 7. Every kind is read with `modeOf(st)`.

## Steps

1. **`game/placeFeats.ts`, new.** `placeFeats(stations, linesAt, running, complexOf, zoneOf)`: one loop over the built stations, adding up per
   complex the levels, lines and modes, and per region the served stations. It returns the best of 7, 10, 12 and 13 and the list of
   served stations. No page state in it, so the unit test calls it as it is. `linesAt` is `linesAtMap(w)`, which counts a bus line at a
   station it stops at.
2. **Tourist**, in the same file: `attractionsNear(served, points, cap)`. The attractions (`attractionsLoaded()`, 50,378, already on the page
   for the map's marks) go in cells of 500 m once, on the first result after they load. Each served station then looks in the cells
   around it, and the count stops at 100. So a city full of attractions stops after a few stations, and a network that never reaches 100
   has few to look at.
3. **`demandFiguresOf`**: calls both, then 5, 6, 9 and 11 from figures it already has. It runs in `laterTask`, once per final result.
   - `boardingsByMode`: `Mode` gets `cable`, and the loop takes the lines whose `modeOf` has a share in `MODE_SHARE`, in place of `st.tram`.
   - **Transfers at bus stops by the road are left out of today's count** (`stationRowsOf` knows stations only), which would hand One seat ride
     to a bus network. Sum `transfers` over every stop of the view for both it and Transfers world. Transfers world's hover figure
     can then rise in a game with many buses: say so in the report. (`busSnapshot` in `workers/clockDemand.ts` puts a line's
     roadside stops in the solve's `stations`; confirm that they reach the view.)
4. **Octuple tracks**: `usedAcross(w)` in `map/trackPick.ts`, beside `bundled(w)`, which already groups the pieces by bundle once per world.
   - A bundle with fewer than 8 tracks in all is passed over, which is nearly every one. A lone piece of 8 or more counts too.
   - For the rest, a piece's used tracks are the different slots its running `lines` take in `runTracks(rr).get(piece)`.
   - At the middle of each piece, add the used tracks of the nearest piece of every other slot of the bundle, if the nearest point on it is
     not one of its ends (so it runs alongside there). 8 or more earns it.
   - Not `tracksAt`: it takes only pieces within 15 m, and 8 tracks are 28 m across at the closest spacing. **So the track count icon in the
     track hover should come out too low on a very wide bundle; not run, a line in the report if the builder sees it.**
5. **`netPartOf`**: `scenic` and `equator` on `NetPart`; `netFigures` keeps the best line of each.
6. **`profitFigures`**: `worst`, the lowest `net` over both loops among lines whose `lineDays` start on or before two days ago. `metNow` turns it into
   `moneyPit` at $50M. Construction and new trains are not in `net`, and it is null while trips are calculated.
7. `FirstId`, `FIRSTS` and `shop.ts` `firsts`: thirteen entries (the typecheck wants a price for each). Points as in the design: 3, 5, 10, 5, 10,
   15, 15, 15, 15, 10, 15, 15, 10. In the view they go after Sleeper, before trainsfan, in the design's order. All are listed, none hidden.

**On opening an old save** the ones it already meets are earned with the first result and show as one notice ("5 more achievements") with
one sound, as every achievement added so far has. No code for it.

**Edit time.** Per edit: two sums for each line the edit changed. Per final result: one pass over stations, one over the pieces in bundles
(`bundled(w)`, shared with the hover) and the capped attractions count. Per pointer move: nothing.

## How hard each is

From files only: 89 games shared by players (T-7491's survey), 32 of them with 100 or more lines. City sizes are by nearest city
center, and complexes by the 100 m rule alone, so both are close, not exact.

| Achievement | Games that have it now | Of the 32 big ones | Reading |
|---|---:|---:|---|
| Stations world, 300 (hers) | 54 | 29 | **too easy for 15 points.** 500: 36 games, 800: 14, 1,000: 8 |
| Tourist, 100 (hers) | 44 | 24 | easy for 10 points. 200: 23 games, 300: 15 |
| Grand central, 10 (approved) | 31 | 20 | on the easy side. 15: 16 games, 20: 8 |
| Scenic route, 3 times | 15 | 8 | right |
| Money pit, $50M | 12 | 7 | right (days in the saves, upkeep left out, so a few more) |
| Trains town, 20% under 1M | 1 (Ceuta) | 1 | right for 10 |
| Equator | 1 | 1 | a matter of where you play, right for 5 |
| Everything station, 5 modes | 0 (one has 4) | 0 | hard, reachable |
| One line wonder, 3M (hers) | unknown | | 8 games had a line of 3M riders among others, so reachable |
| One seat ride, 0.1 at 10M | unknown | | **may be out of reach**: the two networks measured had 0.73 and 0.97, and 37 games have 10M trips |
| Cable car city, Stairs world, Octuple tracks | unknown | | the survey keeps no figure for them. Its widest piece has 4 tracks |

So none is held by every big save, and Stations world comes close. The plan builds the numbers as approved. Each is one constant.

## Strings, for Anita's review

Names and rules (the hover before it is earned) are the approved ones. New here: what the hover says once earned.

| Key | Old | New |
|---|---|---|
| `nameMoneyPit` / `ruleMoneyPit` / `textMoneyPit` | (new) | Money pit / A line that loses {amount} in a day / {of} lost {amount} today |
| `nameScenic` / `ruleScenic` / `textScenic` | (new) | Scenic route / A line {n} times longer than the straight line between its ends / {of} is {n} times longer than the straight line between its ends |
| `nameTourist` / `ruleTourist` | (new) | Tourist / {n} attractions near your stations (also once earned) |
| `nameEquator` / `ruleEquator` / `textEquator` | (new) | Equator / A line that crosses the equator / {of} crosses the equator |
| `nameTown` / `ruleTown` | (new) | Trains town / A region with under {trips} trips/day and {share}% of them by transit |
| `textCity`, for Trains town | (reused) | {share} of trips within {of} go by transit |
| `nameOneSeat` / `ruleOneSeat` | (new) | One seat ride / Under {n} transfers per trip, with {trips} trips/day |
| `textChange`, for One seat ride | (reused) | {n} transfers per trip |
| `nameEverything` / `ruleEverything` / `textEverything` | (new) | Everything station / A station with train, tram, bus, ferry and cable car / {of} has train, tram, bus, ferry and cable car |
| `nameOctuple` / `ruleOctuple` | (new) | Octuple tracks / {n} tracks side by side with trains on all of them (also once earned) |
| `nameCableCity` / `ruleCableCity` / `textCableCity` | (new) | Cable car city / A city with {share}% of its trips by cable car / {share} of trips in {of} go by cable car |
| `nameStairs` / `ruleStairs` / `textStairs` | (new) | Stairs world / A station complex with platforms on {n} different levels / {of} has platforms on {n} levels |
| `nameOneLine` / `ruleOneLine` / `textOneLine` | (new) | One line wonder / {trips} trips/day with only one line / {trips} trips/day with only {of} |
| `nameStationsWorld` / `ruleStationsWorld` / `textStationsWorld` | (new) | Stations world / {n} stations in one city / {n} stations in {of} |
| `nameGrandCentral` / `ruleGrandCentral` / `textGrandCentral` | (new) | Grand central / {n} lines at one station complex / {n} lines at {of} |

All keys start with `achievements.` and each new one gets a note in `context.json`. English only until she has seen them.

Changelog, one item, area `schematic` (T-5266's): "added 13 achievements, like Scenic route, Stairs world and Octuple tracks"

## Docs and wiki

- `docs/ui-windows.md` "Achievements": the thirteen in the list of firsts with their exact rules (20 km, 500 m, what counts as a station),
  "91 steps worth 1,112 points" -> "104 steps worth 1,255 points", and Transfers world counting transfers at bus stops.
- `SPEC.md`: the achievements paragraph's count of firsts. `docs/code-map.md`: `placeFeats.ts`.
- Wiki: no page lists the achievements or their total, so none changes.

## Tests and commands

Budget row: App logic. One game run: lay 8 tracks side by side with a line on each, wait for final trips, and see Octuple tracks earned, and
not with one track unused. In the same game a complex with stations on 5 levels.

- `app/src/game/placeFeats.test.ts`, new (docs/ui-windows.md "Achievements"): a port, a cable car station, a tram and a train station in one complex
  with a bus stopping there make five modes, and four without the bus; 0 and 0.4 are one level; a station served only by a bus is not
  in the region's count; the attractions count stops at its cap.
- `app/src/game/shop.test.ts`, expected results this plan approves: `awards.size` 91 -> 104, the total 1112 -> 1255 (in "all achievement awards"
  and "all prices"). The two saves' 40 and 123 points stay.

```
npm run test:ts --prefix trainworld/app src/game/placeFeats.test.ts
npm run test:ts --prefix trainworld/app src/game/shop.test.ts
npm run check --prefix trainworld/app
node trainworld/checks/gates.mjs --change feature
```

**Done when** the goal of T-8345 holds: each can be earned, none adds a scan per edit, and the report lists the strings above.

## From the plan check (wins over the text above)

- **Octuple tracks, the cheap skip:** sum the largest `e.tracks` per distinct `e.slot` of the bundle and skip under 8. Counting the tracks of all pieces would let every
  four-track corridor into the slow comparison. Beside "not an end point", ask that the near point lies within the bundle's width, so branches that have split don't count.
- `usedAcross` would be the first runtime import from map/ in game/: put the function where both can read it, or hand its result in from the page, and answer "no" while
  `edgePts` isn't there yet.
- `running` handed to `placeFeats` is `w.running` and `w.buses` together (ferries sit in `w.buses`); buses still don't count for Stations world and Tourist.
- `attractionsNear`: scale the cell's width by cos(latitude), as busLinks.ts does.
- **Both thresholds are settled (Anita, 12-29): Stations world is 1,000 stations ("ok lets raise to 1000"), One seat ride is under 0.2 transfers per trip ("okay lets do 0.2").** Wherever this plan still says 300 or 0.1, these count.

## Which network a result belongs to

**Rule.** A trip result counts for the network on screen when no line waits for new riders and the last whole final covers the newest world in which a running line went. One owner: `game/lineFigures.ts`, which already compares each world's lines with the last and settles them by `finalWorld` (the world version the demand client gives each final). A rename, a color or a blueprint changes nothing there. No key on the page, no version compare in the achievements. This replaces "drop the queued task when the world has changed" in the call of 19:05.

1. `lineFigures.ts`: beside `linesPending`, `const lineGoneAt = signal(-1)` and `export const figuresCurrent = computed(() => !demandUpdating.value && !demandHeld.value && !linesPending.value.size && finalWorld.value >= lineGoneAt.value)`. In `world.subscribe`, where a running line stopped or went (`lineStopped(); break;`), also `lineGoneAt.value = w.version`; back to -1 where a new game calls `settleAll()`. That loop runs per world already. The 8 s wait doesn't release this one: a running line that goes always changes demand's key, so its network always comes.
2. `achievements.ts`: `finalDay` becomes `figuresCurrent.value ? settledDemand.value : null` (profits read it too). Delete the whole guard at the top of the `demandFigures` task with its comment: the effect cancels the task when `result` goes null and replaces it for a new day, so a queued task is always the current day's. Being held makes `result` null; coming true again makes a new one, which queues the check again. `result.version` stays only as the oldest drawing `drawnForResult` takes.
3. `demandClient.ts` `submitNetwork`: a network that waited for borders or station zones is stamped with the world of the moment it goes on, which can be a later one. Set `networkWorld` at the top instead, only when `snap !== this.lastSnap` (before `lastSnap` is set), and read `wv` from it. `settleIdle` then takes the network in hand, `this.pub.netWorld.get(this.latest()!) ?? -1`, since `networkWorld` may be one still waiting.

How each comes out: **delete, then undo**: the same key comes back, `finalWorld` moves on and the check runs. **Paused**: `demandHeld`, as now. **A save opened with final trips**: a game's first world marks nothing. **Late attractions or drawings**: they run the check on the same result, renamed or not.
Left as is: joining stations marks nothing. Only Busiest station adds trips up by complex, and the next final gives nearly the same sum.

Tests, each failing on the tree as it is. `achievements.test.ts` (call `startLineFigures()`, with `setTimeout` stubbed; its last-but-one case also sets `finalWorld` to 6 before the new final):
- two lines, trips being calculated; the world with one line arrives, then the old final with `finalWorld` 5: no One line wonder; the next final at 6 gives it.
- a final, then a rename before the queued task runs: the figures are there.
- a final, a rename, then the attractions: Tourist. The same with `setTrackCheck`: Octuple tracks.
- a final, a line deleted before the task runs, undone, `finalWorld` at the undone world: the figures are there.
- `demandKept.test.ts`: a network held by `bordersPending` at world 5 and submitted again at world 6 ends with `finalWorld` 5.

`npm run test:ts --prefix trainworld/app src/game/achievements.test.ts`, then `src/game/lineFigures.test.ts` and `src/workers/demandKept.test.ts` the same way.

### After the check of this design (this wins, notes/T-8345-design-check.md)

- The line signature in `lineFigures.ts` also holds `l.tphP`, `st?.restTph`, `st?.daily`, `st?.stopRuns`, `st?.stopOnly` and `st?.backRun`: a headway changed in one period, on weekends or in an exact timetable, and a skipped or board-only stop, count as a line waiting for its riders. A case for a period headway: no Money pit on the old fares with the new running cost.
- `demandClient.ts`: the microtask that stamps `networkWorld` first asks `this.lastSnap === s`, as the other two do, so an older network never stamps over a newer one.
- Test 4 (delete, then undo) passes on the tree already: keep it as a guard, don't look for its failure. Calling `startLineFigures()` in the tests makes earlier cases wait too: give those the `finalWorld` they need, expected results unchanged.

## Production files

- `trainworld/app/src/game/achievements.ts`
- `trainworld/app/src/game/achievements.test.ts`
- `trainworld/app/src/game/lineFigures.ts`
- `trainworld/app/src/workers/demandClient.ts`
- `trainworld/app/src/workers/demandKept.test.ts`
- `trainworld/app/src/game/placeFeats.ts`
- `trainworld/app/src/game/placeFeats.test.ts`
- `trainworld/app/src/game/shop.ts`
- `trainworld/app/src/game/shop.test.ts`
- `trainworld/app/src/map/trackPick.ts`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`
- `trainworld/changelog/next.json`
- `trainworld/docs/ui-windows.md`
- `trainworld/docs/code-map.md`
- `trainworld/SPEC.md`
