# T-8573: Real railways get the number of tracks the map shows

From master's code; the rule was tried in a scratch copy on eight saved plans. Nothing was built, no save made. Scripts and trial: `artifacts/trainworld/scratch/t8573p/` (`trial.patch`; its switch `VAR=O` is the form below).
**Small**: about 12 lines of Python in one file, two tests. After 0.6, for the next rebuild. The 63 shipped networks stay as they are.
Worth building for Ladozhsky and for steady counts; most of the invented track stays until T-8638.
**What a player gets:** in a rebuilt Saint Petersburg the line out of Ladozhsky has its 3 double tracks again. In Osaka and Moscow some double tracks that exist only on our side go. PATH is not in this task (see below). **Goal, suggested:** "A main line's double tracks don't depend on which of the map's two tracks each line was drawn on, and its trains run as well as in the shipped networks."

## Where the count comes from (`realcorridors.build`, the loop that sets `cap` and `fresh`)
1. `cap` starts from the map: half the parallel tracks within 30 m, rounded up.
2. `apart` raises it to the number of line groups that share no mapped track. The map draws a double track as two tracks, so lines on the up track and lines on the down track count as two railways. **This is the fault.**
3. If a double track is still over `APART_LOAD` (1.15 of what it can carry), `cap` goes to the number of routes, and `pack` fills each to `PACK_LOAD_RAIL` (0.6).
- **Ladozhsky:** the map has one double track for 29 km. Shipped: all lines on one of its two tracks, far too full, so step 3 gives 3 double tracks at under 0.6. New plan: the shapes moved a few metres, the lines split over both tracks, step 2 gives 2 at 0.8 and step 3 never runs.
- **Second fault:** a piece partly in tunnel counts only tracks with its first stretch's tunnel tag, so some count 0 (Osaka 87 km, New York 36, Moscow 25). Compare each sample with the tunnel tag of the mapped track nearest it instead.

## The rule
**Main-line trains of one company share whatever tracks are there.** On a piece where every line is main line and of one operator, `apart` is not used. Steps 1 and 3 stay, and so does the fill of 0.6. Anything else keeps `apart`: metros, trams, two companies side by side, a metro and a main line on one piece.

## Which limit is right: 0.6
Evidence: 652 suburban lines in 15 saves already built (`real63/out`, `real63old/out`; script `fill.mjs`). "Full" is the planner's own load for the trains asked, on the double track each line was really laid on.

| Busiest double track | Lines | Run under 90% of the trains asked | Held for over a fifth of the trip |
|---|---|---|---|
| 0.45-0.6 | 122 | 1% | 1% |
| 0.6-0.75 | 56 | 0% | 9% |
| 0.75-0.9 | 55 | 9% | 31% |
| 0.9-1.05 | 68 | 25% | 29% |
| 1.05-1.2 | 37 | 73% | 35% |

- Where we add track we choose how full it gets, so fill to 0.6. Filling to 0.9 would have put Ladozhsky and Vitebsky at 0.75-0.9. That part of the earlier trial is dropped. **When to add stays 1.15, as today.** Between 0.9 and 1.15 the plan trims trains to fit, as it does now. Adding from 0.9 gives more invented track than today: Moscow 279 km against 218, Osaka 161 against 118.

## Tried on the saved plans (`real63/out`, main line only)
Extra track is km of double track over the map's count. Trains are suburban trains an hour the plan can hold, by its own estimate.

| | Extra track, now | With the rule | Trains, now | With the rule |
|---|---|---|---|---|
| Saint Petersburg | 209 | 228 (Ladozhsky's third) | 261 | 261 |
| Moscow | 218 | 200 | 274 | 271 |
| Osaka | 118 | 65 | 764 | 768 |
| Tokyo | 74 | 63 | 1,208 | 1,208 |
| Sapporo, Rome, London, New York | 70, 16, 4, 0 | 70, 16, 0, 0 | 37, 85, 323, 93 | the same |

Ladozhsky: 3 double tracks for 26.8 of 29.7 km, under 0.6 except the first 0.7 km. On the other 2.9 km no crossover joins the two mapped tracks, so they stay two corridors. Vitebsky keeps 6, Paveletsky 2 to 6. No line's way changes by over 300 m. Tokyo and Osaka were run with the operator test; the others without it; Moscow and Saint Petersburg have one operator, so the same there, and London is to be checked.
**Joining up and down tracks inside `apart`, for every kind of line:** the same main-line counts in Moscow, Saint Petersburg, Osaka and Tokyo (within 2 km). Not taken: in London it puts the Bakerloo and the Northern on one double track for 0.6 km and the Tube holds 220 trains an hour, not 233; trams lose 17 an hour in Moscow and 17 in Saint Petersburg. It also sends Keisei's main line and JR's Narita branch 3 km round, which the operator test avoids.

## The check's other points
- **Metro and main line on one piece:** as today. 2-5 km each in Barcelona, Berlin, Chongqing, London, Rome and Tokyo. A neighbour within 30 m adding to the count is also as today.
- **One way drawn for two tracks:** two such railways side by side would share one double track until 1.15. In the 63 plans that could touch 1.6 km, in Osaka. **Express and local 15-30 m apart, and directions over 15 m apart:** true, and the same on master. **`cap < len(units)` and the `l["feed"]` crash:** true of the old trial only; both pieces of code are gone. Read the operator with `.get`: the test's lines have none.

## PATH: left out
All three patterns run on the subway's track from 33 St to 23 St (1 km), because the track graph doesn't say whose track it is. Guessing from who used it can take a company's own spare track, as the check says. What it takes: noritetsu's `ways.json` lists the mapped lines on each track, but `realgraph.py` keeps only the track ids. Keep the lines too, match them to our lines, prefer a line's own track, and cut the graphs again.

## Checks
- **Tests** in `test_realcorridors.py`, in the way of `TrackFamilyTests`: six suburban lines over two joined parallel tracks get the same double tracks whether they lie on one or are split over both; two operators side by side keep one each. **Plans, no build:** `cap.py <city> real63/out <tag> <pipeline folder>`, then `lost.py` and `cmp.py`: the tables above, for Saint Petersburg, Osaka, Tokyo and London.
- **Proof before any rebuild, with T-8572 in** (without it lines pile onto one double track whatever the plan says). Suburban trains an hour that run:

| Build with `realsave` | Shipped | Last rebuild | Must reach |
|---|---|---|---|
| Saint Petersburg: all, Ladozhsky, Vitebsky | 250, 56, 86 | 227, 34, 85 | 238, 51, 77 |
| Osaka: all (loses the most track) | 767 | 779 | 730 |
| Moscow: all, Paveletsky | 252, 66 | 217, 31 | 239, 59 |

Also no line marked STOP by `realcompare.py`. `runs.mjs` gives these sums. If Osaka misses, add track from a lower load than 1.15; if Ladozhsky or Paveletsky misses, look in T-8572 first.

## Order
T-8573 and T-8572 in either order (no shared code), then the proof, then T-8574, then one rebuild. T-8572's Rome targets stand: FL4's and FL7's double tracks barely change. T-8638 removes the rest of the invented track.

## Production files
- `trainworld/pipeline/realcorridors.py`
- `trainworld/pipeline/test_realcorridors.py`
- `trainworld/docs/architecture.md`
